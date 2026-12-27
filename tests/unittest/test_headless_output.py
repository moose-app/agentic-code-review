"""The output contract of a headless review: schema, error types, exit codes and the cost limit."""

import json
from decimal import Decimal
from types import SimpleNamespace

import gitlab
import jsonschema
import openai
import pytest

from pr_agent.algo.pr_processing import AllModelsFailedError
from pr_agent.algo.run_details import init_run_details
from pr_agent.git_providers.gitlab_provider import IncompleteGitLabDiffError
from pr_agent.headless import errors, output
from pr_agent.headless.state import (
    BudgetExceededError,
    HeadCommitMismatchError,
    HeadlessRun,
    check_cost_budget,
    headless_run,
)

SHA = "a" * 40
SCHEMA = json.loads(output.SCHEMA_PATH.read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)
ISSUE = {"relevant_file": "a.py", "issue_header": "Bug", "issue_content": "Breaks", "start_line": 3, "end_line": 4}
DATA = {
    "review": {"key_issues_to_review": [ISSUE], "security_concerns": "No"},
    "usage": {},
    "coverage": {"total_chunks": 1, "failed_chunks": 0, "files_not_reviewed": [], "files_partially_reviewed": []},
}


@pytest.fixture
def run():
    run = HeadlessRun(head_commit=SHA)
    token = headless_run.set(run)
    yield run
    headless_run.reset(token)


def _build(status, run=None, **fields):
    return output.build_output(status, pr_url="https://gitlab.example.com/g/p/-/merge_requests/7",
                               engine_version="1.2.3", run=run or HeadlessRun(), duration_sec=1.234, **fields)


def _violations(document):
    return [error.message for error in VALIDATOR.iter_errors(json.loads(json.dumps(document)))]


def test_schema_is_valid_and_carries_the_code_version():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    assert SCHEMA["properties"]["schema_version"]["const"] == output.SCHEMA_VERSION


def test_successful_output_matches_the_schema(run):
    details = init_run_details()
    details.num_ai_calls = details.known_cost_call_count = 2
    details.total_cost_usd = Decimal("0.25")
    details.model_used = "gpt-5"
    run.max_cost_usd = Decimal(2)
    run.exploration = {"outcome": "ok", "wall_clock_sec": 12.5, "index": "ok", "iterations": 3, "tool_log": ["secret"]}

    document = _build("ok", run, data=DATA, reviewed_commit=SHA, warnings=("repo_config_invalid",))

    assert _violations(document) == []
    assert document["requested_commit"] == document["reviewed_commit"] == SHA
    assert document["cost"] == {"usd": 0.25, "status": "complete", "limit_usd": 2.0}
    assert document["review"]["security_concerns"] == "No"
    assert "tool_log" not in document["exploration"]


@pytest.mark.parametrize("reason", ["policy", "nothing_to_review"])
def test_skipped_output_matches_the_schema(reason):
    assert _violations(_build("skipped", skip_reason=reason)) == []


@pytest.mark.parametrize("error_type", sorted(errors.EXIT_CODES))
def test_every_error_type_matches_the_schema(error_type):
    document = _build("error", error=errors.error_payload(error_type, ValueError("boom")))
    assert _violations(document) == []
    assert document["error"]["exit_code"] == errors.EXIT_CODES[error_type]


def test_schema_and_code_list_the_same_error_types_with_distinct_exit_codes():
    assert set(SCHEMA["properties"]["error"]["properties"]["type"]["enum"]) == set(errors.EXIT_CODES)
    assert len(set(errors.EXIT_CODES.values())) == len(errors.EXIT_CODES)
    assert 0 not in errors.EXIT_CODES.values()


@pytest.mark.parametrize("change", [
    {"reviewed_commit": None},
    {"schema_version": "2.0"},
    {"review": None},
    {"unknown": 1},
    {"status": "error"},
])
def test_schema_rejects_a_broken_document(change):
    assert _violations({**_build("ok", data=DATA, reviewed_commit=SHA), **change})


def test_findings_the_model_got_wrong_are_dropped_with_a_warning():
    review = {"key_issues_to_review": [{**ISSUE, "start_line": "3"}, {**ISSUE, "end_line": "x"}, "text", {}]}
    document = _build("ok", data={"review": review}, reviewed_commit=SHA)
    assert document["review"]["key_issues_to_review"] == [ISSUE]
    assert document["warnings"] == ["invalid_findings_dropped"]
    assert _violations(document) == []


def test_finding_text_loses_the_newline_of_yaml_block_scalars():
    issue = {key: f"{value}\n" if isinstance(value, str) else value for key, value in ISSUE.items()}
    assert output.normalize_findings({"key_issues_to_review": [issue]}) == ({"key_issues_to_review": [ISSUE]}, 0)


def test_findings_written_as_prose_are_counted_as_dropped():
    review = {"key_issues_to_review": "add() subtracts instead of adding.\n"}
    assert output.normalize_findings(review) == ({"key_issues_to_review": []}, 1)


def test_a_sentence_that_starts_with_no_can_be_a_finding():
    review = {"key_issues_to_review": "No validation causes problems."}
    assert output.normalize_findings(review)[1] == 1


@pytest.mark.parametrize("value", [None, [], "No major issues", "No\n", "none.", "N/A", "No issues found.", "",
                                   "No issues were found.", "No critical bugs.", "There are no issues."])
def test_a_review_without_findings_has_an_empty_list(value):
    assert output.normalize_findings({"key_issues_to_review": value}) == ({"key_issues_to_review": []}, 0)


@pytest.mark.parametrize(("outcome", "expected"), [
    ("failed:clone", ["exploration_failed"]), ("failed:explore", ["exploration_failed"]), ("skipped:busy", []),
    ("ok", []),
])
def test_a_failed_exploration_is_a_warning(run, outcome, expected):
    run.exploration = {"outcome": outcome}
    document = _build("ok", run, data=DATA, reviewed_commit=SHA)
    assert document["warnings"] == expected
    assert _violations(document) == []


@pytest.mark.parametrize(("limit", "expected"), [("0.1", ["cost_limit_exceeded"]), ("10", [])])
def test_ending_over_the_cost_limit_is_a_warning(run, limit, expected):
    run.max_cost_usd = Decimal(limit)
    run.details = SimpleNamespace(total_cost_usd=Decimal("0.5"), cost_status="complete")
    document = _build("ok", run, data=DATA, reviewed_commit=SHA)
    assert document["warnings"] == expected
    assert _violations(document) == []


# --- error classification ----------------------------------------------------------------------

def _caused(error, cause):
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(("error", "provider_loaded", "expected"), [
    (_caused(ValueError("Failed to get git provider"), gitlab.GitlabGetError("gone", 404)), False, "fetch_failed"),
    (ValueError("GitLab URL is not set in the config file"), False, "fetch_failed"),
    (gitlab.GitlabHttpError("bad gateway", 502), True, "fetch_failed"),
    (IncompleteGitLabDiffError("truncated"), True, "fetch_failed"),
    (_caused(AllModelsFailedError("all"), TimeoutError()), True, "model_failed"),
    (openai.OpenAIError("no key"), True, "model_failed"),
    (HeadCommitMismatchError("moved"), True, "commit_mismatch"),
    (_caused(ValueError("wrapped"), HeadCommitMismatchError("moved")), True, "commit_mismatch"),
    (_caused(AllModelsFailedError("all"), BudgetExceededError("limit")), True, "over_budget"),
    (KeyError("x"), True, "internal"),
])
def test_classify_error(error, provider_loaded, expected):
    assert errors.classify_error(error, provider_loaded=provider_loaded) == expected


def test_error_payload_names_causes_but_never_quotes_them():
    error = _caused(ValueError("https://oauth2:secret-token@gitlab.example.com"),
                    gitlab.GitlabGetError("private body", 403))
    payload = errors.error_payload("fetch_failed", error)
    assert payload["causes"] == ["ValueError", "GitlabGetError"]
    assert payload["http_status"] == 403
    assert "secret-token" not in json.dumps(payload) and "private body" not in json.dumps(payload)


def test_error_payload_keeps_the_messages_headless_mode_writes_itself():
    assert "Commit abc" in errors.error_payload("commit_mismatch", HeadCommitMismatchError("Commit abc"))["message"]


# --- cost limit --------------------------------------------------------------------------------

@pytest.mark.parametrize(("cost", "calls", "priced", "limit", "allowed"), [
    ("0", 0, 0, "1", True),
    ("0.99", 1, 1, "1", True),
    ("1", 1, 1, "1", False),
    ("0.1", 2, 1, "1", False),  # an unpriced call cannot be counted: fail closed
    ("5", 9, 2, None, True),
])
def test_cost_budget(run, cost, calls, priced, limit, allowed):
    details = init_run_details()
    details.total_cost_usd, details.num_ai_calls, details.known_cost_call_count = Decimal(cost), calls, priced
    run.max_cost_usd = None if limit is None else Decimal(limit)
    if allowed:
        check_cost_budget()
        assert run.budget_error is None
    else:
        with pytest.raises(BudgetExceededError):
            check_cost_budget()
        assert run.budget_error is not None


def test_cost_budget_is_inert_outside_headless_runs():
    init_run_details().total_cost_usd = Decimal(100)
    check_cost_budget()


# --- output file -------------------------------------------------------------------------------

def test_output_file_is_written_once_and_replaces_a_stale_one(tmp_path):
    path = tmp_path / "result.json"
    path.write_text("stale")
    out = output.OutputFile(str(path))
    out.prepare()
    assert not path.exists()

    first = out.write({"first": True}, 0)
    second = out.write({"second": True}, 12)
    assert (first, second) == (0, 0)
    assert json.loads(path.read_text()) == {"first": True}
    assert list(tmp_path.iterdir()) == [path]


def test_output_file_rejects_an_unusable_path(tmp_path):
    with pytest.raises(OSError):
        output.OutputFile(str(tmp_path / "missing" / "result.json")).prepare()
    with pytest.raises(OSError):
        output.OutputFile(str(tmp_path)).prepare()


def test_details_without_a_run_do_not_fail():
    assert _build("skipped", SimpleNamespace(head_commit="", details=None, exploration={}, max_cost_usd=None),
                  skip_reason="policy")["usage"]["ai_calls"] == 0
