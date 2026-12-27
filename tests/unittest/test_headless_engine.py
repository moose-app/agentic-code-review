"""runner.main through the real PRAgent and PRReviewer: only the GitLab HTTP layer and LiteLLM's call are faked."""

import base64
import json

import gitlab
import jsonschema
import litellm
import openai
import pytest
from litellm import ModelResponse

from pr_agent.algo.ai_handlers import litellm_ai_handler
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.git_providers import gitlab_provider
from pr_agent.headless import output, runner

URL = "https://gitlab.example.com/group/repo/-/merge_requests/7"
HEAD, BASE = "a" * 40, "c" * 40
STREAMING_MODEL = "openai/qwq-plus"
_Gitlab = gitlab.Gitlab  # the fixture replaces the module attribute
FILES = [f"m{i}.py" for i in range(3)]
REVIEW = """review:
  relevant_tests: |
    No
  key_issues_to_review:
    - relevant_file: |
        m0.py
      issue_header: |
        Bug
      issue_content: |
        Wrong.
      start_line: 1
      end_line: 1
  security_concerns: |
    No
"""
SETTINGS = {
    "config.git_provider": "gitlab", "gitlab.url": "https://gitlab.example.com",
    "gitlab.personal_access_token": "test-token", "config.model": "gpt-4o-mini", "config.fallback_models": [],
    "openai.key": "test-key", "agentic_review.enabled": False,
}


class _Response:
    def __init__(self, body):
        self.status_code, self._body = 200, body
        self.headers = {"Content-Type": "application/json"}
        self.text = json.dumps(body)
        self.content, self.links = self.text.encode(), {}

    def json(self):
        return self._body


class FakeGitLab:
    """Answers the reads of one merge request that changes ``files``, one added line per ``lines``."""

    def __init__(self, files=FILES[:1], lines=1, repo_settings=""):
        self.files, self.lines, self.repo_settings = files, lines, repo_settings
        self.writes = []
        self.version = {}

    def client(self, url=None, **kwargs):
        client = _Gitlab(url or kwargs.get("url"), private_token="test-token")
        client.http_request, client.http_list = self.request, self.list
        return client

    def _diffs(self):
        added = "".join(f"+value_{j} = {j} * 31337\n" for j in range(self.lines))
        return [{"old_path": name, "new_path": name, "diff": f"@@ -0,0 +1,{self.lines} @@\n{added}",
                 "new_file": True, "deleted_file": False, "renamed_file": False} for name in self.files]

    def request(self, verb, path, *args, **kwargs):
        path = str(path).split("/api/v4")[-1]
        if verb.lower() != "get":
            self.writes.append((verb, path))
            raise gitlab.GitlabHttpError("no writes", response_code=403)
        if path.endswith("/versions/1"):
            return _Response({"id": 1, "head_commit_sha": HEAD, "base_commit_sha": BASE, "start_commit_sha": BASE,
                              "state": "collected", "real_size": str(len(self.files)), "diffs": self._diffs(),
                              "commits": [{"message": "change"}], **self.version})
        if "/repository/files/" in path:
            if ".pr_agent.toml" in path and self.repo_settings:
                content = base64.b64encode(self.repo_settings.encode()).decode()
                return _Response({"file_path": ".pr_agent.toml", "content": content, "commit_id": BASE})
            raise gitlab.GitlabHttpError("404 File Not Found", response_code=404)
        if path.endswith("/merge_requests/7"):
            return _Response({"id": 70, "iid": 7, "project_id": 1, "title": "T", "description": "D", "sha": HEAD,
                              "source_branch": "feature", "target_branch": "main", "labels": [],
                              "source_project_id": 1, "target_project_id": 1, "changes_count": str(len(self.files)),
                              "web_url": URL, "author": {"id": 5, "username": "dev"},
                              "diff_refs": {"base_sha": BASE, "start_sha": BASE, "head_sha": HEAD}})
        if path.endswith("/languages"):
            return _Response({"Python": 100.0})
        if path.startswith("/projects/") and path.count("/") == 2:
            return _Response({"id": 1, "path_with_namespace": "group/repo", "default_branch": "main",
                              "web_url": "https://gitlab.example.com/group/repo",
                              "namespace": {"full_path": "group", "kind": "group"}})
        raise gitlab.GitlabHttpError("404", response_code=404)

    def list(self, path, *args, **kwargs):
        if str(path).endswith("/versions"):
            return [{"id": 1, "head_commit_sha": HEAD}]
        return []


def _completion(content, finish_reason="stop"):
    return ModelResponse(
        model="gpt-4o-mini", usage={"prompt_tokens": 100000, "completion_tokens": 1000, "total_tokens": 101000},
        choices=[{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}])


@pytest.fixture
def review(monkeypatch, tmp_path):
    """Run one headless review; ``answer(call_number, kwargs)`` plays the model."""
    original = {key: global_settings.get(key) for key in SETTINGS}
    sections = {name: dict(global_settings.get(name)) for name in ("headless_review", "pr_reviewer", "config")}
    for key, value in SETTINGS.items():
        global_settings.set(key, value)
    for name in ("TRACEPARENT", "TRACESTATE", "PR_AGENT_EXTRA_CONFIG_URL", "PR_AGENT_CONFIG_BRANCH"):
        monkeypatch.delenv(name, raising=False)

    def call(answer=lambda *_: _completion(REVIEW), server=None, *, settings=None, url=URL):
        server = server or FakeGitLab()
        for key, value in (settings or {}).items():
            global_settings.set(key, value)
        calls = []

        async def acompletion(*args, **kwargs):
            calls.append(kwargs)
            return answer(len(calls), kwargs)

        monkeypatch.setattr(litellm_ai_handler, "acompletion", acompletion)
        monkeypatch.setattr(gitlab_provider.gitlab, "Gitlab", server.client)
        path = tmp_path / "result.json"
        code = runner.main(["--pr_url", url, "--json-output", str(path)])
        document = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.validate(document, json.loads(output.SCHEMA_PATH.read_text()))
        assert server.writes == []
        return code, document, calls

    yield call
    for name, values in sections.items():
        global_settings.set(name, values, merge=False)
    for key, value in original.items():
        global_settings.set(key, value)


# Three files that do not fit one prompt of this budget, so the review is chunked.
CHUNKED = {"config.max_model_tokens": 8000, "pr_reviewer.enable_large_pr_chunking": True,
           "pr_reviewer.max_number_of_calls": 6}


def _big():
    return FakeGitLab(FILES, lines=250)


def _provider_error():
    return litellm.BadRequestError(message="boom", model="gpt-4o-mini", llm_provider="openai")


def test_a_review_through_the_real_engine(review):
    code, document, calls = review()
    assert (code, document["status"], document["reviewed_commit"]) == (0, "ok", HEAD)
    assert document["review"]["key_issues_to_review"][0]["relevant_file"] == "m0.py"
    assert (len(calls), document["usage"]["ai_calls"], document["warnings"]) == (1, 1, [])
    assert "review" not in get_settings().get("data", {})


def test_a_model_failure_through_the_real_engine(review):
    def fail(*_):
        raise _provider_error()

    code, document, _ = review(fail)
    assert (code, document["error"]["type"]) == (11, "model_failed")


# --- partial reviews ---------------------------------------------------------------------------

def _all_but_one_chunk(number, kwargs):
    if "m2.py" in kwargs["messages"][-1]["content"]:
        raise _provider_error()
    return _completion(REVIEW)


def test_the_successful_chunks_survive_a_failed_one(review):
    code, document, _ = review(_all_but_one_chunk, _big(), settings=CHUNKED)
    assert (code, document["status"]) == (0, "ok")
    assert document["coverage"]["total_chunks"] == 3 and document["coverage"]["failed_chunks"] == 1
    assert document["warnings"] == ["partial_review"]
    assert document["review"]["key_issues_to_review"]


def test_a_cost_limit_stops_the_chunks_one_at_a_time_and_keeps_the_reviewed_ones(review):
    # Each call costs 0.0156 USD, so the third one is refused.
    code, document, calls = review(server=_big(), settings={**CHUNKED, "headless_review.max_cost_usd": 0.02})
    assert len(calls) == 2
    assert (code, document["coverage"]["failed_chunks"]) == (0, 1)
    assert document["warnings"] == ["cost_limit_exceeded", "partial_review"]


def test_chunks_run_in_parallel_without_a_cost_limit(review):
    code, document, calls = review(server=_big(), settings=CHUNKED)
    assert (code, len(calls), document["coverage"]["failed_chunks"], document["warnings"]) == (0, 3, 0, [])


# --- calls that were billed but failed ---------------------------------------------------------

LIMIT = {"headless_review.max_cost_usd": 0.01, "config.fallback_models": ["gpt-4o"]}


def test_a_billed_empty_answer_counts_against_the_cost_limit(review):
    code, document, calls = review(lambda *_: _completion("", "length"), settings=LIMIT)
    assert len(calls) == 1
    assert (code, document["error"]["type"]) == (13, "over_budget")
    assert document["cost"]["usd"] > 0.01 and document["usage"]["ai_calls"] == 1


def test_a_timed_out_call_has_an_unknown_cost(review):
    def time_out(*_):
        raise openai.APITimeoutError(request=None)

    code, document, calls = review(time_out, settings=LIMIT)
    assert (code, document["error"]["type"], len(calls)) == (13, "over_budget", 1)
    assert document["cost"]["status"] == "unavailable"


def test_a_refused_request_is_not_billed(review):
    def answer(number, kwargs):
        if number == 1:
            raise _provider_error()
        return _completion(REVIEW)

    code, document, calls = review(answer, settings={**LIMIT, "config.fallback_models": ["gpt-4o-mini-2024-07-18"]})
    assert (code, document["usage"]["ai_calls"]) == (0, len(calls) - 1)


def test_a_failure_that_may_follow_billing_has_an_unknown_cost(review):
    def answer(number, kwargs):  # what LiteLLM raises for a 200 that it cannot parse
        raise litellm.InternalServerError(message="bad body", model="gpt-4o-mini", llm_provider="openai")

    code, document, calls = review(answer, settings=LIMIT)
    assert (code, document["error"]["type"], len(calls)) == (13, "over_budget", 1)


def test_a_broken_stream_has_an_unknown_cost(review):
    async def broken():
        raise litellm.APIConnectionError(message="reset", model="gpt-4o-mini", llm_provider="openai")
        yield

    code, document, calls = review(lambda *_: broken(), settings={**LIMIT, "config.model": STREAMING_MODEL})
    assert (code, document["error"]["type"], len(calls)) == (13, "over_budget", 1)


def test_a_guardrail_block_is_counted_as_a_billed_call(review, monkeypatch):
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (("AWS_ACCESS_KEY_ID", "test"), ("AWS_SECRET_ACCESS_KEY", "test"),
                        ("AWS_REGION_NAME", "us-east-1")):
        monkeypatch.setenv(name, value)
    bedrock = {"config.model": "bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0",
               "config.custom_model_max_tokens": 100000,
               "bedrock.guardrail_identifier": "guardrail", "bedrock.guardrail_version": "1"}
    original = dict(global_settings.get("bedrock"))
    try:
        code, document, calls = review(lambda *_: _completion("blocked", finish_reason="content_filter"),
                                       settings=bedrock)
    finally:
        global_settings.set("bedrock", original, merge=False)
    assert (code, document["status"], len(calls)) == (1, "error", 1)  # the block is not retried
    assert document["usage"]["ai_calls"] == 1


# --- the reviewed repository -------------------------------------------------------------------

def test_a_repository_cannot_reroute_the_model_calls(review):
    code, _, calls = review(server=FakeGitLab(repo_settings='[litellm]\ncustom_llm_provider = "openrouter"\n'))
    assert code == 0
    assert calls[0]["model"] == "gpt-4o-mini" and not calls[0].get("custom_llm_provider")


# --- an unfinished diff ------------------------------------------------------------------------

def test_a_version_without_diffs_and_of_unknown_size_is_not_an_empty_merge_request(review, monkeypatch):
    monkeypatch.setattr(gitlab_provider, "_diff_ready_sleep", lambda _delay: None)
    server = FakeGitLab()
    server.version = {"state": "empty", "real_size": None, "diffs": []}
    code, document, calls = review(server=server)
    assert (code, document["error"]["type"], calls) == (10, "fetch_failed", [])


# --- the merge request URL ---------------------------------------------------------------------

def test_the_url_is_checked_against_the_gitlab_url_of_the_extra_config(review, monkeypatch, tmp_path):
    extra = tmp_path / "extra.toml"
    extra.write_text('[gitlab]\nurl = "https://gitlab.internal.example.com"\n')
    monkeypatch.delenv("GITLAB__URL", raising=False)  # would win over the extra config
    monkeypatch.setenv("PR_AGENT_EXTRA_CONFIG_URL", str(extra))
    code, document, calls = review()  # URL is on the host's default, not on the extra config's
    assert (code, document["error"]["type"], calls) == (2, "invalid_config", [])

    code, document, _ = review(url=URL.replace("gitlab.example.com", "gitlab.internal.example.com"))
    assert (code, document["status"]) == (0, "ok")


def test_an_extra_config_that_cannot_be_loaded_stops_the_run(review, monkeypatch, tmp_path):
    monkeypatch.setenv("PR_AGENT_EXTRA_CONFIG_URL", str(tmp_path / "missing.toml"))
    code, document, calls = review()
    assert (code, document["error"]["type"], calls) == (10, "fetch_failed", [])
