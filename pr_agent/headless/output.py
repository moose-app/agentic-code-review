"""The versioned JSON document a headless run writes (review_output.schema.json)."""

import contextlib
import json
import os
import re
import resource
import sys
import tempfile
import threading
from pathlib import Path

SCHEMA_VERSION = "1.1"
SCHEMA_PATH = Path(__file__).with_name("review_output.schema.json")

STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
STATUS_ERROR = "error"

_EXPLORATION_KEYS = ("outcome", "wall_clock_sec", "clone_sec", "index", "index_sec", "iterations", "prompt_tokens",
                     "completion_tokens", "citations_dropped")
_ISSUE_TEXT_KEYS = ("relevant_file", "issue_header", "issue_content")
_ISSUE_LINE_KEYS = ("start_line", "end_line")
# A fixed adjective list: "no validation causes problems" is a finding.
_NO_ISSUES_RE = re.compile(
    r"(?:(?:no|none|n/a|nothing|(?:there (?:are|were) )?no(?: (?:major|critical|significant|key|serious|notable))?"
    r" (?:issues?|concerns?|bugs?|problems?)(?: (?:were|was))?(?: (?:found|detected|identified))?)\.?)?",
    re.IGNORECASE)


def _peak_rss_mb(who: int) -> float:
    peak = resource.getrusage(who).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)  # bytes on macOS, KiB on Linux


def _usage(details) -> dict:
    return {
        "ai_calls": getattr(details, "num_ai_calls", 0),
        "prompt_tokens": getattr(details, "prompt_tokens", 0),
        "completion_tokens": getattr(details, "completion_tokens", 0),
        "total_tokens": getattr(details, "total_tokens", 0),
    }


def _cost(details, limit) -> dict:
    status = getattr(details, "cost_status", "unavailable")
    return {
        "usd": None if status == "unavailable" else float(details.total_cost_usd),
        "status": status,
        "limit_usd": None if limit is None else float(limit),
    }


def normalize_findings(review: dict) -> tuple[dict, int]:
    """Return ``review`` with only findings of the promised shape, and how many were dropped.

    The engine only warns when a model's answer misses its schema, so check the part consumers rely on here.
    """
    kept, dropped = [], 0
    issues = review.get("key_issues_to_review")
    for issue in issues if isinstance(issues, list) else []:
        try:
            lines = {key: int(str(issue[key]).strip()) for key in _ISSUE_LINE_KEYS}
            valid = all(isinstance(issue[key], str) for key in _ISSUE_TEXT_KEYS)
        except (KeyError, TypeError, ValueError):
            valid = False
        if valid:
            # YAML block scalars end in a newline, which would break a consumer's path lookup.
            text = {key: issue[key].strip() for key in _ISSUE_TEXT_KEYS}
            kept.append({**issue, **text, **lines})
        else:
            dropped += 1
    if isinstance(issues, str):
        dropped += not _NO_ISSUES_RE.fullmatch(issues.strip())  # prose can hold a real finding
    elif issues and not isinstance(issues, list):
        dropped += 1
    return {**review, "key_issues_to_review": kept}, dropped


def build_output(status: str, *, pr_url: str, engine_version: str, run, duration_sec: float,
                 reviewed_commit: str | None = None, data: dict | None = None, error: dict | None = None,
                 skip_reason: str | None = None, warnings=(), command: str = "review") -> dict:
    """Assemble the document. Every key is always present, so consumers never probe for one.

    ``command`` and ``answer`` appear only for ask: a review's document stays as it was.
    """
    data, warnings = data or {}, list(warnings)
    review = None
    if status == STATUS_OK and command == "review":
        review, dropped = normalize_findings(data.get("review") or {})
        if dropped:
            warnings.append("invalid_findings_dropped")
    exploration = {key: run.exploration[key] for key in _EXPLORATION_KEYS if key in run.exploration}
    cost = _cost(run.details, run.max_cost_usd)
    if str(exploration.get("outcome", "")).startswith("failed"):
        warnings.append("exploration_failed")
    if cost["usd"] is not None and cost["limit_usd"] is not None and cost["usd"] > cost["limit_usd"]:
        warnings.append("cost_limit_exceeded")
    if status == STATUS_OK and (data.get("coverage") or {}).get("failed_chunks"):
        warnings.append("partial_review")
    document = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "pr_url": pr_url,
        "requested_commit": run.head_commit or None,
        "reviewed_commit": reviewed_commit or None,
        "engine_version": engine_version,
        "model": getattr(run.details, "model_used", None),
        "review": review,
        "coverage": data.get("coverage"),
        "exploration": exploration or None,
        "usage": _usage(run.details),
        "cost": cost,
        "duration_sec": round(duration_sec, 1),
        "resources": {
            "peak_rss_mb": _peak_rss_mb(resource.RUSAGE_SELF),
            # The largest finished child process, normally the codegraph indexer.
            "peak_child_rss_mb": _peak_rss_mb(resource.RUSAGE_CHILDREN),
        },
        "warnings": warnings,
        "skip_reason": skip_reason,
        "error": error,
    }
    if command == "ask":
        document |= {"command": command, "answer": data.get("answer")}
    return document


class OutputFile:
    """Write the document once and atomically: a reader sees a complete file or none."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.exit_code: int | None = None  # set by the first write; later writes are ignored
        # Reentrant: the signal handler runs on the main thread, possibly inside write().
        self._lock = threading.RLock()

    def prepare(self) -> None:
        """Drop an earlier run's file, so that a crash cannot pass it off as this run's; raise if not writable."""
        if os.path.isdir(self.path):
            raise IsADirectoryError(self.path)
        with tempfile.TemporaryFile(dir=os.path.dirname(self.path)):
            pass
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)

    def write(self, document: dict, exit_code: int) -> int:
        """Write ``document`` unless one was written already; return the exit code that belongs to the file."""
        with self._lock:
            if self.exit_code is not None:
                return self.exit_code
            text = json.dumps(document, indent=2) + "\n"
            temporary = f"{self.path}.{os.getpid()}.tmp"
            try:
                with open(temporary, "w", encoding="utf-8") as fh:
                    fh.write(text)
                os.replace(temporary, self.path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
            self.exit_code = exit_code
            return exit_code
