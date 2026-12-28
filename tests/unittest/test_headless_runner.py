"""The headless entry point: every outcome ends in one JSON document and its exit code."""

import asyncio
import json
import os
import tempfile
import time
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import jsonschema
import pytest
from starlette_context import context

from pr_agent.agent import pr_agent as agent_module
from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.ai_handlers import litellm_helpers
from pr_agent.algo.chunk_runner import run_chunk_batch
from pr_agent.algo.review_json_output import hosted_markdown_export, write_review_json_output
from pr_agent.algo.run_details import init_run_details, record_ai_call
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.config_security import is_repo_host_only_key
from pr_agent.headless import errors, output, runner
from pr_agent.headless.state import (
    BudgetExceededError,
    HeadCommitMismatchError,
    HeadlessRun,
    check_cost_budget,
    cost_is_limited,
    current_headless_run,
    headless_run,
    record_config_error,
    record_run_error,
)

URL = "https://gitlab.example.com/group/repo/-/merge_requests/7"
SHA = "a" * 40
OTHER = "b" * 40
SCHEMA = json.loads(output.SCHEMA_PATH.read_text(encoding="utf-8"))
REVIEW = {"review": {"key_issues_to_review": []}}


@pytest.fixture(autouse=True)
def gitlab_settings(monkeypatch):
    original = global_settings.get("config.git_provider")
    global_settings.set("config.git_provider", "gitlab")
    original_url = global_settings.get("gitlab.url")
    global_settings.set("gitlab.url", "https://gitlab.example.com")
    monkeypatch.setattr(litellm_helpers, "litellm_callbacks_registered", lambda: False)
    for name in ("TRACEPARENT", "TRACESTATE", "PR_AGENT_EXTRA_CONFIG_URL", "PR_AGENT_CONFIG_BRANCH"):
        monkeypatch.delenv(name, raising=False)
    yield
    global_settings.set("config.git_provider", original)
    global_settings.set("gitlab.url", original_url)


@pytest.fixture
def limits():
    """Set [headless_review] keys for one test."""
    original = dict(global_settings.get("headless_review"))
    yield lambda **values: global_settings.set("headless_review", {**original, **values}, merge=False)
    global_settings.set("headless_review", original, merge=False)


@pytest.fixture
def execute(monkeypatch, tmp_path):
    """Run main() with ``handler`` in place of the engine; return the exit code and the document."""
    def call(handler, *arguments, before=()):
        class FakeAgent:
            async def handle_request(self, pr_url, request, propagate_command_errors=None):
                assert propagate_command_errors is True
                return await handler(pr_url, request)

        monkeypatch.setattr(agent_module, "PRAgent", FakeAgent)
        path = tmp_path / "result.json"
        code = runner.main(["--pr_url", URL, "--json-output", str(path), *before, *arguments])
        document = json.loads(path.read_text(encoding="utf-8"))
        assert [e.message for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(document)] == []
        return code, document
    return call


def _engine(reviewed=SHA, result=True, error=None, write=True):
    async def handler(pr_url, request):
        init_run_details()
        context["git_provider"] = {pr_url: SimpleNamespace(get_pr_head_sha=lambda: reviewed)}
        if error is not None:
            record_run_error(error)
            return False
        if write:
            write_review_json_output(REVIEW)
        return result
    return handler


def test_a_review_returns_the_commit_it_reviewed(execute):
    seen = {}

    async def handler(pr_url, request):
        seen.update(request=request, url=pr_url, unpublished=hosted_markdown_export.get(),
                    publish=get_settings().config.publish_output, commit=current_headless_run().head_commit,
                    scratch=tempfile.gettempdir())
        return await _engine()(pr_url, request)

    code, document = execute(handler, "--head-commit", SHA.upper(), "--", "--pr_reviewer.num_max_findings=5")

    assert code == 0
    assert (document["status"], document["requested_commit"], document["reviewed_commit"]) == ("ok", SHA, SHA)
    assert seen["request"] == ["review", "--pr_reviewer.num_max_findings=5", "--config.publish_output=false"]
    assert seen["unpublished"] is True and seen["publish"] is False and seen["commit"] == SHA
    assert not os.path.exists(seen["scratch"]) and tempfile.gettempdir() != seen["scratch"]
    assert current_headless_run() is None


def test_publishing_cannot_be_turned_on_by_an_override(execute):
    async def handler(pr_url, request):
        assert request[-1] == "--config.publish_output=false"
        return await _engine()(pr_url, request)

    assert execute(handler, "--", "--config.publish_output=true")[0] == 0


def test_another_reviewed_commit_is_an_error(execute):
    code, document = execute(_engine(reviewed=OTHER), "--head-commit", SHA)
    assert (code, document["error"]["type"], document["review"]) == (14, "commit_mismatch", None)


def test_the_commit_can_come_from_the_configuration(execute, limits):
    limits(head_commit=SHA)
    assert execute(_engine())[1]["requested_commit"] == SHA


def test_without_a_pinned_commit_the_current_head_is_reported(execute):
    code, document = execute(_engine())
    assert (code, document["requested_commit"], document["reviewed_commit"]) == (0, None, SHA)


@pytest.mark.parametrize(("handler", "reason"), [
    (_engine(result=RequestOutcome.SKIPPED, write=False), "policy"),
    (_engine(write=False), "nothing_to_review"),
])
def test_skipped_reviews_succeed_with_a_reason(execute, handler, reason):
    code, document = execute(handler)
    assert (code, document["status"], document["skip_reason"]) == (0, "skipped", reason)


@pytest.mark.parametrize(("error", "expected"), [
    (agent_module.IncompleteProviderPullRequestFilesError("incomplete"), "fetch_failed"),
    (HeadCommitMismatchError("moved"), "commit_mismatch"),
    (KeyError("bug"), "internal"),
])
def test_engine_errors_are_typed(execute, error, expected):
    code, document = execute(_engine(error=error))
    assert (code, document["error"]["type"]) == (errors.EXIT_CODES[expected], expected)


def test_a_failure_the_engine_did_not_explain_is_still_a_failure(execute):
    assert execute(_engine(result=False, write=False))[0] == 1


def test_a_budget_stop_wins_over_the_error_it_caused(execute):
    async def handler(pr_url, request):
        current_headless_run().budget_error = BudgetExceededError("cost limit of 1 USD reached")
        return await _engine(error=KeyError("follow-up"))(pr_url, request)

    code, document = execute(handler)
    assert (code, document["error"]["type"]) == (13, "over_budget")


def test_an_invalid_repository_configuration_is_a_warning(execute):
    async def handler(pr_url, request):
        await asyncio.to_thread(record_config_error)  # repository settings are applied in a worker thread
        return await _engine()(pr_url, request)

    assert execute(handler)[1]["warnings"] == ["repo_config_invalid"]


def test_the_total_time_limit_ends_the_run(execute, limits):
    limits(total_timeout_sec=1)

    async def handler(pr_url, request):
        await asyncio.sleep(60)

    code, document = execute(handler)
    assert (code, document["error"]["type"]) == (12, "timeout")
    assert document["duration_sec"] < 30


def test_a_timeout_inside_the_engine_is_not_the_total_time_limit(execute):
    async def handler(pr_url, request):
        raise TimeoutError

    assert execute(handler)[1]["error"]["type"] != "timeout"


@pytest.mark.parametrize("arguments", [
    ("--head-commit", "abc123"),
    ("--head-commit", ""),
    ("--", "-i"),
    ("--", "--headless_review.max_cost_usd=0"),
    ("--", "--gitlab.url=https://other.example.com"),
])
def test_unusable_arguments_are_refused_before_anything_runs(execute, arguments):
    async def handler(pr_url, request):
        raise AssertionError("the engine must not start")

    code, document = execute(handler, *arguments)
    assert (code, document["error"]["type"]) == (2, "invalid_config")


def test_a_provider_without_headless_support_is_refused(execute):
    global_settings.set("config.git_provider", "bitbucket")
    code, document = execute(_engine())
    assert (code, document["error"]["type"]) == (2, "invalid_config")
    assert "does not support headless reviews" in document["error"]["message"]


def test_an_unwritable_output_path_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as error:
        runner.main(["--pr_url", URL, "--json-output", str(tmp_path / "missing" / "result.json")])
    assert error.value.code == 2


def test_a_hard_stop_reports_before_ending_the_process(tmp_path):
    path, codes = tmp_path / "result.json", []
    job = runner._Job(SimpleNamespace(pr_url=URL), output.OutputFile(str(path)), exit_process=codes.append)
    job.stop_now(errors.INTERRUPTED)
    assert codes == [143]
    assert json.loads(path.read_text())["error"]["type"] == "interrupted"
    assert not os.path.exists(job.work_dir)

    job.stop_now(errors.TIMEOUT)  # a later stop keeps the first document and its code
    assert codes == [143, 143]


def test_a_failing_log_call_cannot_lose_the_document(tmp_path, monkeypatch):
    """loguru raises when a signal handler logs while the interrupted code holds its lock."""
    logger = Mock(error=Mock(side_effect=RuntimeError("deadlock avoided")))
    monkeypatch.setattr(runner, "get_logger", lambda: logger)
    path, codes = tmp_path / "result.json", []
    job = runner._Job(SimpleNamespace(pr_url=URL), output.OutputFile(str(path)), exit_process=codes.append)
    job.stop_now(errors.INTERRUPTED)
    assert codes == [143]
    assert json.loads(path.read_text())["error"]["type"] == "interrupted"


# --- limits ------------------------------------------------------------------------------------

def _settings(**values):
    return {f"headless_review.{key}": value for key, value in values.items()}


def test_limits_accept_every_setting_shape():
    parsed = runner.load_limits(_settings(total_timeout_sec="900", explore_timeout_sec=300, max_cost_usd=1.5))
    assert parsed == runner.Limits(900, 300, Decimal("1.5"))


def test_exploration_leaves_half_of_the_time_and_zero_cost_means_no_limit():
    assert runner.load_limits(_settings(total_timeout_sec=100, explore_timeout_sec=600, max_cost_usd=0)) == (
        runner.Limits(100, 50, None))


@pytest.mark.parametrize("values", [
    {"max_cost_usd": "ten"}, {"max_cost_usd": -1}, {"max_cost_usd": "nan"}, {"max_cost_usd": True},
    {"total_timeout_sec": 0}, {"explore_timeout_sec": ""},
])
def test_an_unusable_limit_is_an_error_not_a_default(values):
    with pytest.raises(runner.InvalidConfigError):
        runner.load_limits(_settings(**values))


@pytest.mark.parametrize("key", ["head_commit", "total_timeout_sec", "explore_timeout_sec", "max_cost_usd"])
def test_limits_are_host_only(key):
    assert is_repo_host_only_key("headless_review", key)


# --- the merge request URL ---------------------------------------------------------------------

@pytest.mark.parametrize("pr_url", [
    "https://evil.example.com/group/repo/-/merge_requests/7",
    "https://gitlab.example.com.evil.example.com/group/repo/-/merge_requests/7",
    "http://gitlab.example.com/group/repo/-/merge_requests/7",
    "https://gitlab.example.com:8443/group/repo/-/merge_requests/7",
    "https://oauth2:secret@gitlab.example.com/group/repo/-/merge_requests/7",
    "https://evil.example.com\\@gitlab.example.com/group/repo/-/merge_requests/7",
    "https://gitlab.example.com:bad/group/repo/-/merge_requests/7",
])
def test_a_url_of_another_origin_or_with_a_user_is_refused(pr_url):
    with pytest.raises(runner.InvalidConfigError):
        runner._check_pr_url(pr_url, "https://gitlab.example.com")


@pytest.mark.parametrize("gitlab_url", [
    "https://gitlab.example.com", "https://GitLab.example.com:443/", "https://gitlab.example.com/gitlab"])
def test_a_url_of_the_configured_origin_is_accepted(gitlab_url):
    runner._check_pr_url("https://gitlab.example.com/group/repo/-/merge_requests/7", gitlab_url)


@pytest.mark.parametrize(("url", "expected"), [
    ("https://oauth2:secret@host/a/b", "https://host/a/b"),
    ("https://a@b@host:8080/x?y=@z", "https://host:8080/x?y=@z"),
    ("https://host/@group", "https://host/@group"),
    ("not a url", "not a url"),
])
def test_credentials_in_the_url_are_not_written_out(url, expected):
    assert runner._without_userinfo(url) == expected


def test_the_engine_never_runs_for_another_host(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_module, "PRAgent", Mock(side_effect=AssertionError("the engine must not run")))
    path = tmp_path / "result.json"
    url = "https://oauth2:secret@evil.example.com/group/repo/-/merge_requests/7"
    assert runner.main(["--pr_url", url, "--json-output", str(path)]) == 2
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["error"]["type"] == "invalid_config"
    assert "secret" not in json.dumps(document)


# --- chunked reviews under a cost limit --------------------------------------------------------

@pytest.mark.parametrize(("limit", "parallel"), [(Decimal(1), False), (None, True)])
def test_chunk_calls_run_one_at_a_time_only_under_a_cost_limit(limit, parallel):
    token = headless_run.set(HeadlessRun(max_cost_usd=limit))
    try:
        assert (not cost_is_limited()) is parallel
    finally:
        headless_run.reset(token)


async def test_serial_chunks_stop_at_the_cost_limit():
    details = init_run_details()
    run = HeadlessRun(max_cost_usd=Decimal(1), details=details)

    async def call(_item):
        check_cost_budget()
        await asyncio.sleep(0)
        record_ai_call(None, model="m", cost_usd=Decimal("0.6"))

    token = headless_run.set(run)
    try:
        results = await run_chunk_batch(range(6), call, parallel=not cost_is_limited())
    finally:
        headless_run.reset(token)

    assert [isinstance(result, BudgetExceededError) for result in results] == [False, False, True, True, True, True]


# --- overrides ---------------------------------------------------------------------------------

@pytest.mark.parametrize(("argument", "allowed"), [
    ("--pr_reviewer.num_max_findings=5", True), ("--pr_reviewer__num_max_findings=a=b\nc", True),
    ("--section.key=", True), ("-i", False), ("--no_value", False), ("--plain=1", False), ("--a .b=1", False),
    ("--.=1", False), ("x.y=1", False),
])
def test_override_shape(argument, allowed):
    assert runner._is_override(argument) is allowed


def test_a_hostile_override_is_rejected_in_linear_time():
    started = time.monotonic()
    assert not runner._is_override("--" + "." * 200_000)
    assert time.monotonic() - started < 1


def test_a_hard_stop_kills_the_running_commands(tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(runner, "kill_running_commands", lambda: killed.append(True))
    job = runner._Job(SimpleNamespace(pr_url=URL), output.OutputFile(str(tmp_path / "r.json")),
                      exit_process=lambda _code: None)
    job.stop_now(errors.INTERRUPTED)
    assert killed == [True]
