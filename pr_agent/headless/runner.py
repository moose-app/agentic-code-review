"""Run one review or question, write one JSON document, exit with a code that names the outcome."""

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from pr_agent.algo.agentic.sandbox import kill_running_commands
from pr_agent.algo.run_output import get_version
from pr_agent.config_loader import get_settings
from pr_agent.headless import errors, output
from pr_agent.headless.ask import Question, engine_request, read_input
from pr_agent.headless.state import (
    ExtraConfigError,
    HeadCommitMismatchError,
    HeadlessRun,
    InvalidConfigError,
    headless_run,
)
from pr_agent.log import get_logger

DEFAULT_TOTAL_TIMEOUT_SEC = 1800
DEFAULT_EXPLORE_TIMEOUT_SEC = 600
# Cancellation cannot interrupt a blocking GitLab request or git command, so past this margin the process is ended.
HARD_STOP_GRACE_SEC = 30
_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


@dataclass(frozen=True)
class Limits:
    total_timeout_sec: int
    explore_timeout_sec: int
    max_cost_usd: Decimal | None


@dataclass
class Outcome:
    data: dict | None = None  # the engine's structured review or answer
    reviewed_commit: str = ""
    skip_reason: str | None = None
    warnings: tuple[str, ...] = ()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pr_agent.headless", allow_abbrev=False,
        description="Review, or answer a question about, one GitLab merge request or GitHub pull request "
                    "without publishing anything, and write the result as JSON.")
    parser.add_argument("--pr_url", required=True, help="URL of the GitLab merge request or GitHub pull request")
    parser.add_argument("--json-output", required=True, help="File that receives the result or the error")
    parser.add_argument("--command", choices=("review", "ask"), default="review", help="What to run (default: review)")
    parser.add_argument("--input-file", default=None,
                        help="ask: JSON file {question, lines?: {path, start, end, side}}, at most 16 KB")
    parser.add_argument("--head-commit", default=None,
                        help="Full SHA to review (default: headless_review.head_commit, else the current head). "
                             "GitLab reviews it even if the merge request has moved on; "
                             "on GitHub it must be the current head")
    parser.add_argument("--traceparent", default=os.environ.get("TRACEPARENT", ""),
                        help="W3C traceparent of the caller's span (default: the TRACEPARENT environment variable)")
    parser.add_argument("--tracestate", default=os.environ.get("TRACESTATE", ""),
                        help="W3C tracestate (default: the TRACESTATE environment variable)")
    parser.add_argument("overrides", nargs="*", metavar="--section.key=value",
                        help="Setting overrides, placed after a '--' separator; host-only keys are rejected")
    return parser


def _number(value, name: str, *, minimum: int) -> Decimal:
    """Read a limit strictly: silently using a default would lift a limit the operator meant to set."""
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        number = None
    if isinstance(value, bool) or number is None or not number.is_finite() or number < minimum:
        raise InvalidConfigError(f"{name} must be a number of at least {minimum}.")
    return number


def load_limits(settings) -> Limits:
    total = int(_number(settings.get("headless_review.total_timeout_sec", DEFAULT_TOTAL_TIMEOUT_SEC),
                        "headless_review.total_timeout_sec", minimum=1))
    explore = int(_number(settings.get("headless_review.explore_timeout_sec", DEFAULT_EXPLORE_TIMEOUT_SEC),
                          "headless_review.explore_timeout_sec", minimum=0))
    cost = _number(settings.get("headless_review.max_cost_usd", 0), "headless_review.max_cost_usd", minimum=0)
    if explore:
        explore = max(1, min(explore, total // 2))  # leave time for the review itself
    return Limits(total, explore, cost or None)


def _head_commit(args, settings) -> str:
    value = args.head_commit if args.head_commit is not None else settings.get("headless_review.head_commit", "")
    commit = str(value or "").strip().lower()
    if commit and not _COMMIT_RE.fullmatch(commit):
        raise InvalidConfigError("The head commit must be a full 40 or 64 character SHA.")
    if args.head_commit is not None and not commit:
        raise InvalidConfigError("--head-commit is empty.")
    return commit


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    if "@" in parts.netloc:
        raise ValueError("userinfo")
    return parts.scheme, parts.hostname or "", parts.port or (443 if parts.scheme == "https" else 80)


def _check_pr_url(pr_url: str, web_url: str) -> None:
    """The exploration clones from the host in ``pr_url`` and sends the token there."""
    try:
        same = _origin(pr_url) == _origin(web_url)
    except ValueError:  # userinfo or a malformed port
        same = False
    if not same:
        raise InvalidConfigError("--pr_url must have the provider URL's scheme, host and port, and no user name.")


def _without_userinfo(url: str) -> str:
    scheme, separator, rest = url.partition("://")
    if not separator:
        return url
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    return f"{scheme}://{authority.rpartition('@')[2]}{rest[len(authority):]}"


def _is_override(argument: str) -> bool:
    """Whether ``argument`` is --section.key=value. Not a regex: the obvious one backtracks quadratically."""
    key, separator, _ = argument.partition("=")
    name = key[3:-1]
    return (bool(separator) and key.startswith("--") and ("." in name or "_" in name)
            and not any(character.isspace() for character in key))


def _check_request(args) -> None:
    from pr_agent.agent.pr_agent import _validation_args
    from pr_agent.algo.cli_args import CliArgs
    from pr_agent.git_providers import get_git_provider
    from pr_agent.git_providers.utils import apply_host_settings

    if not apply_host_settings():  # it may set the provider's URL, which the check below reads
        raise ExtraConfigError("PR_AGENT_EXTRA_CONFIG_URL could not be loaded.")
    try:
        provider_class = get_git_provider()
    except ValueError as error:
        raise InvalidConfigError("config.git_provider is unknown.") from error
    if not provider_class.supports_headless_review:
        raise InvalidConfigError("config.git_provider does not support headless reviews; set it to gitlab or github.")
    _check_pr_url(args.pr_url, provider_class.headless_web_url())
    # Anything else, such as "-i", would change what is reviewed.
    if not all(_is_override(argument) for argument in args.overrides):
        raise InvalidConfigError("Only --section.key=value overrides are accepted.")
    allowed, _ = CliArgs.validate_user_args(_validation_args(args.overrides))
    if not allowed:
        raise InvalidConfigError("An override sets a host-only key; use the environment or a host configuration file.")


def _loaded_provider(pr_url: str):
    from starlette_context import context

    return (context.get("git_provider") or {}).get(pr_url)


async def _run_engine(args, run: HeadlessRun, work_dir: str, question: Question | None) -> Outcome:
    """Run the engine's /review, or /ask for a question, unpublished; raise on any failure."""
    from pr_agent.agent.pr_agent import PRAgent
    from pr_agent.agent.request_policy import RequestOutcome
    from pr_agent.algo.ai_handlers.litellm_helpers import (
        DEFAULT_CALLBACK_TIMEOUT_SECONDS,
        drain_litellm_callbacks,
        litellm_callbacks_registered,
    )
    from pr_agent.algo.artifacts import inject_artifact_context
    from pr_agent.algo.review_json_output import hosted_markdown_export, review_json_output_path
    from pr_agent.telemetry.remote_parent import remote_parent

    result_path = os.path.join(work_dir, "result.json")
    # Context variables, not reset: this coroutine owns the event loop's context.
    headless_run.set(run)
    review_json_output_path.set(result_path)
    # The existing "unpublished hosted review" mode: no progress, per-commit or configuration-error comments,
    # no incremental review and no push_outputs sinks.
    hosted_markdown_export.set(True)
    if question is None:
        inject_artifact_context()
        request = ["review", *args.overrides, "--config.publish_output=false"]
    else:
        request = engine_request(question, args.overrides)  # no artifacts: the asker could have them quoted
    with remote_parent(args.traceparent, args.tracestate):
        result = await PRAgent().handle_request(args.pr_url, request, propagate_command_errors=True)
    if litellm_callbacks_registered():
        await drain_litellm_callbacks(
            get_settings().litellm.get("callback_timeout_seconds", DEFAULT_CALLBACK_TIMEOUT_SECONDS))

    if result is RequestOutcome.SKIPPED:
        return Outcome(skip_reason="policy")
    data = None
    if os.path.exists(result_path):
        with open(result_path, encoding="utf-8") as fh:
            data = json.load(fh)
    # A refused call that only cost some chunks leaves a partial review, which is returned.
    partial = bool(data and (data.get("coverage") or {}).get("failed_chunks"))
    if run.budget_error is not None and not partial:
        raise run.budget_error
    if run.error is not None:
        raise run.error
    if result is not True or getattr(run.details, "command_failed", False):
        raise RuntimeError("the review failed without reporting an error")
    if data is None:
        return Outcome(skip_reason="lines_not_in_diff" if question and question.lines else "nothing_to_review")

    # The provider answers with the head of the diff the model was given, not with the requested commit.
    reviewed_commit = data["head_sha"] if question else _loaded_provider(args.pr_url).get_pr_head_sha()
    if not reviewed_commit or (run.head_commit and reviewed_commit != run.head_commit):
        raise HeadCommitMismatchError(f"Reviewed {reviewed_commit or 'an unknown commit'}.")
    warnings = ("repo_config_invalid",) if run.config_error else ()
    return Outcome(data=data, reviewed_commit=reviewed_commit, warnings=warnings)


class _Job:
    """One run: its output file, its clock and its scratch directory."""

    def __init__(self, args, out: output.OutputFile, exit_process=os._exit):
        self.args, self.out, self._exit_process = args, out, exit_process
        self.question: Question | None = None
        self.run = HeadlessRun()
        self.started = time.monotonic()
        self.work_dir = tempfile.mkdtemp(prefix="pr-agent-headless-")

    def finish(self, status: str, exit_code: int, **fields) -> int:
        document = output.build_output(
            status, pr_url=_without_userinfo(self.args.pr_url), engine_version=get_version(), run=self.run,
            duration_sec=time.monotonic() - self.started, command=getattr(self.args, "command", "review"),
            **fields)
        return self.out.write(document, exit_code)

    def fail(self, error_type: str, error: BaseException | None = None) -> int:
        payload = errors.error_payload(error_type, error)
        exit_code = self.finish(output.STATUS_ERROR, payload["exit_code"], error=payload)
        # After the write: loguru raises when a signal handler logs while the interrupted code holds its lock.
        with contextlib.suppress(Exception):
            get_logger().error(f"Headless review failed: {error_type}", artifact={"causes": payload["causes"]})
        return exit_code

    def stop_now(self, error_type: str) -> None:
        """Report and end the process without waiting for threads that may be blocked in a request."""
        exit_code = errors.EXIT_CODES[errors.INTERNAL]
        try:
            exit_code = self.fail(error_type)
            kill_running_commands()  # they lead their own process groups and would outlive os._exit
            shutil.rmtree(self.work_dir, ignore_errors=True)
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            self._exit_process(exit_code)

    async def supervise(self, limits: Limits) -> int:
        """Run the review within the total time limit and write the document before the event loop shuts down."""
        timeout = asyncio.timeout(limits.total_timeout_sec)
        try:
            async with timeout:
                outcome = await _run_engine(self.args, self.run, self.work_dir, self.question)
        except Exception as error:
            if timeout.expired():
                return self.fail(errors.TIMEOUT)
            provider_loaded = _loaded_provider(self.args.pr_url) is not None
            return self.fail(errors.classify_error(error, provider_loaded=provider_loaded), error)
        if outcome.skip_reason:
            return self.finish(output.STATUS_SKIPPED, 0, skip_reason=outcome.skip_reason)
        return self.finish(output.STATUS_OK, 0, data=outcome.data, reviewed_commit=outcome.reviewed_commit,
                           warnings=outcome.warnings)

    def execute(self) -> int:
        from pr_agent.cli import _cli_settings_scope

        with _cli_settings_scope():
            settings = get_settings()
            settings.set("CONFIG.CLI_MODE", True)
            settings.set("CONFIG.CONFIG_BRANCH", (os.environ.get("PR_AGENT_CONFIG_BRANCH") or "").strip() or None)
            settings.set("CONFIG.EXTRA_CONFIG_URL", os.environ.get("PR_AGENT_EXTRA_CONFIG_URL"))
            settings.set("CONFIG.PUBLISH_OUTPUT", False)
            try:
                self.run.head_commit = _head_commit(self.args, settings)
                limits = load_limits(settings)
                _check_request(self.args)
                if (self.args.command == "ask") != (self.args.input_file is not None):
                    raise InvalidConfigError("--input-file is required with --command ask, and only then.")
                if self.args.input_file is not None:
                    self.question = read_input(self.args.input_file)
            except InvalidConfigError as error:
                return self.fail(errors.INVALID_CONFIG, error)
            except ExtraConfigError as error:
                return self.fail(errors.FETCH_FAILED, error)  # worth a retry
            self.run.explore_timeout_sec = limits.explore_timeout_sec
            self.run.max_cost_usd = limits.max_cost_usd

            watchdog = threading.Timer(limits.total_timeout_sec + HARD_STOP_GRACE_SEC, self.stop_now,
                                       args=(errors.TIMEOUT,))
            watchdog.daemon = True
            watchdog.start()
            try:
                return asyncio.run(self.supervise(limits))
            finally:
                watchdog.cancel()


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    out = output.OutputFile(args.json_output)
    try:
        out.prepare()
    except OSError as error:
        parser.error(f"cannot write --json-output: {type(error).__name__}")

    job = _Job(args, out)
    previous_tempdir, tempfile.tempdir = tempfile.tempdir, job.work_dir  # clones land here and are removed with it
    # As PID 1 of a container, Python would otherwise ignore SIGTERM until it is killed.
    previous_handler = signal.signal(signal.SIGTERM, lambda *_: job.stop_now(errors.INTERRUPTED))
    try:
        return job.execute()
    except Exception as error:
        get_logger().exception("Headless review failed")
        return job.fail(errors.INTERNAL, error)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        tempfile.tempdir = previous_tempdir
        shutil.rmtree(job.work_dir, ignore_errors=True)
