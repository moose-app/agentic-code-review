"""Headless reviews on GitLab: no write reaches the server, and a pinned commit is reviewed after later pushes."""

import contextlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import gitlab
import pytest

from pr_agent.config_loader import get_settings
from pr_agent.git_providers import gitlab_provider
from pr_agent.git_providers.git_provider import IncrementalPR
from pr_agent.git_providers.gitlab_provider import GitLabProvider, IncompleteGitLabDiffError
from pr_agent.git_providers.gitlab_read_only import block_gitlab_writes
from pr_agent.headless.state import HeadCommitMismatchError, HeadlessRun, headless_run

PINNED = "a" * 40
LATER = "b" * 40
BASE = "c" * 40


class _Response:
    """The parts of `requests.Response` that python-gitlab reads."""

    def __init__(self, body):
        self.status_code = 200
        self._body = body
        self.headers = {"Content-Type": "application/json"}
        self.text = json.dumps(body)
        self.content = self.text.encode()
        self.links = {}

    def json(self):
        return self._body


def _client():
    """A real python-gitlab client whose requests are recorded instead of sent."""
    calls = []

    def http_request(verb, path, *args, **kwargs):
        calls.append((verb.lower(), path))
        return _Response({"id": 1, "iid": 7, "name": "x"})

    client = gitlab.Gitlab("https://gitlab.example.com", private_token="token")
    client.http_request = http_request
    return client, calls


def _provider(client):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gl = client
    provider.id_project, provider.id_mr = "group/repo", 7
    provider.mr = client.projects.get("group/repo", lazy=True).mergerequests.get(7, lazy=True)
    provider.mr.diff_refs = {"base_sha": BASE, "start_sha": BASE, "head_sha": LATER}
    provider.mr.labels = []
    provider.diff_files = provider.git_files = None
    provider.incremental = IncrementalPR(False)
    provider.temp_comments = []
    provider.max_comment_chars = 65000
    return provider


# --- no writes ---------------------------------------------------------------------------------

WRITES = {
    "publish_description": lambda p: p.publish_description("title", "body"),
    "publish_comment": lambda p: p.publish_comment("body"),
    "publish_comment_thread": lambda p: p.publish_comment("body", as_thread=True),
    "edit_comment": lambda p: p.edit_comment(SimpleNamespace(id=5), "body"),
    "remove_comment": lambda p: p.remove_comment(p.mr.notes.get(5, lazy=True)),
    "publish_labels": lambda p: p.publish_labels(["bug"]),
    "add_reaction": lambda p: p.add_reaction(5, "eyes"),
    "remove_reaction": lambda p: p.remove_reaction(5, 6),
    "revoke_auto_approval": lambda p: p.revoke_auto_approval("reason"),
    "publish_merge_recommendation_status": lambda p: p.publish_merge_recommendation_status("needs_review"),
}


def _verbs_sent(operation, *, read_only):
    client, calls = _client()
    provider = _provider(client)
    if read_only:
        block_gitlab_writes(client)
    with contextlib.suppress(gitlab.GitlabError):
        operation(provider)
    return {verb for verb, _ in calls}


@pytest.mark.parametrize("name", sorted(WRITES))
def test_no_provider_write_reaches_gitlab(name):
    # The unguarded call proves that the operation does try to write.
    assert _verbs_sent(WRITES[name], read_only=False) & {"post", "put", "delete"}
    assert _verbs_sent(WRITES[name], read_only=True) <= {"get"}


@pytest.mark.parametrize("helper", ["http_post", "http_put", "http_patch", "http_delete"])
def test_every_python_gitlab_write_helper_is_refused_like_a_read_only_token(helper):
    client, calls = _client()
    block_gitlab_writes(client)
    with pytest.raises(gitlab.GitlabHttpError) as error:
        getattr(client, helper)("/projects/1/anything")
    assert error.value.response_code == 403
    assert calls == []


@pytest.mark.parametrize(("path", "query", "allowed"), [
    ("https://gitlab.example.com/api/graphql", gitlab_provider._GRAPHQL_CONTENT_QUERY, True),
    ("https://gitlab.example.com/api/graphql", "mutation { x }", False),
    ("https://gitlab.example.com/api/graphql", "query a { x } mutation b { y }", False),
    ("https://gitlab.example.com/api/graphql", "{ x }", False),
    ("/projects/1/notes", "query { x }", False),
])
def test_only_graphql_queries_may_be_posted(path, query, allowed):
    client, calls = _client()
    block_gitlab_writes(client)
    expected = contextlib.nullcontext() if allowed else pytest.raises(gitlab.GitlabHttpError)
    with expected:
        client.http_request("post", path, post_data={"query": query})
    assert bool(calls) is allowed


@pytest.mark.parametrize("headless", [True, False])
def test_provider_is_read_only_and_pinned_only_in_a_headless_run(monkeypatch, headless):
    client, calls = _client()
    monkeypatch.setattr(gitlab_provider.gitlab, "Gitlab", lambda **_kwargs: client)
    monkeypatch.setattr(gitlab_provider, "get_settings", lambda: {
        "GITLAB.URL": "https://gitlab.example.com", "GITLAB.PERSONAL_ACCESS_TOKEN": "token"})
    token = headless_run.set(HeadlessRun(head_commit=PINNED) if headless else None)
    try:
        provider = GitLabProvider("https://gitlab.example.com/group/repo/-/merge_requests/7")
    finally:
        headless_run.reset(token)
    assert provider._pinned_head_sha == (PINNED if headless else "")
    expected = pytest.raises(gitlab.GitlabHttpError) if headless else contextlib.nullcontext()
    with expected:
        provider.gl.http_put("/projects/1")
    assert ("put", "/projects/1") not in calls if headless else ("put", "/projects/1") in calls


@pytest.mark.parametrize("headless", [True, False])
def test_a_headless_run_without_a_commit_pins_the_head_at_start(monkeypatch, headless):
    """A push during the run must not reach the commit messages or links of the reviewed diff."""
    client, _ = _client()

    def http_request(verb, path, *args, **kwargs):
        return _Response({"id": 1, "iid": 7, "sha": PINNED})

    client.http_request = http_request
    monkeypatch.setattr(gitlab_provider.gitlab, "Gitlab", lambda **_kwargs: client)
    monkeypatch.setattr(gitlab_provider, "get_settings", lambda: {
        "GITLAB.URL": "https://gitlab.example.com", "GITLAB.PERSONAL_ACCESS_TOKEN": "token"})
    token = headless_run.set(HeadlessRun() if headless else None)
    try:
        provider = GitLabProvider("https://gitlab.example.com/group/repo/-/merge_requests/7")
    finally:
        headless_run.reset(token)
    assert provider._pinned_head_sha == (PINNED if headless else "")


# --- pinned commit -----------------------------------------------------------------------------

def _change(path):
    return {"old_path": path, "new_path": path, "diff": "@@ -1 +1 @@\n-old\n+new\n", "new_file": False,
            "deleted_file": False, "renamed_file": False}


def _version(**changes):
    return {"id": 11, "head_commit_sha": PINNED, "base_commit_sha": BASE, "start_commit_sha": BASE,
            "state": "collected", "real_size": "1", "diffs": [_change("a.py")],
            "commits": [{"message": "second", "web_url": "u2"}, {"message": "first", "web_url": "u1"}], **changes}


def _pinned_provider(monkeypatch, *, versions=None, version=None, current_head=LATER):
    """A provider pinned to the version before the current one."""
    versions = versions or [{"id": 12, "head_commit_sha": LATER}, {"id": 11, "head_commit_sha": PINNED}]
    details = version or _version()
    delays = []
    monkeypatch.setattr(gitlab_provider, "_diff_ready_sleep", delays.append)

    def http_get(path, **_kwargs):
        if path.endswith("/versions/11"):
            return details
        assert path.endswith("/merge_requests/7"), path
        return {"sha": current_head}

    client, _ = _client()
    provider = _provider(client)
    provider.gl = SimpleNamespace(url="https://gitlab.example.com", http_get=http_get,
                                  http_list=Mock(return_value=versions))
    provider._pinned_head_sha = PINNED
    provider.get_pr_file_content = Mock(side_effect=lambda path, ref, **_kwargs: f"{path}@{ref}")
    return provider, delays


def test_the_pinned_commit_is_reviewed_after_a_later_push(monkeypatch):
    provider, _ = _pinned_provider(monkeypatch)
    assert provider.get_pr_head_sha() == PINNED  # before the diff is read: what the clone checks out

    files = provider.get_diff_files()

    assert [file.filename for file in files] == ["a.py"]
    assert files[0].head_file == f"a.py@{PINNED}" and files[0].base_file == f"a.py@{BASE}"
    assert provider.get_pr_head_sha() == PINNED
    assert provider.get_files() == ["a.py"]


def test_pinned_commit_messages_and_links_leave_out_later_pushes(monkeypatch):
    provider, _ = _pinned_provider(monkeypatch)
    provider.mr.web_url = "https://gitlab.example.com/group/repo/-/merge_requests/7"
    assert provider.get_commit_messages() == "1. second\n2. first"
    assert provider.get_latest_commit_url() == f"https://gitlab.example.com/group/repo/-/commit/{PINNED}"
    assert provider.get_line_link("a.py", 3) == f"https://gitlab.example.com/group/repo/-/blob/{PINNED}/a.py#L3"


def test_the_newest_version_of_the_pinned_head_wins(monkeypatch):
    """Retargeting adds a version with the same head; the order of the list must not matter."""
    provider, _ = _pinned_provider(monkeypatch, versions=[
        {"id": 9, "head_commit_sha": PINNED}, {"id": 11, "head_commit_sha": PINNED}])
    assert len(provider.get_diff_files()) == 1


@pytest.mark.parametrize("pinned", [True, False])
def test_a_pinned_review_never_reads_gitmodules_from_the_source_branch(pinned):
    client, _ = _client()
    provider = _provider(client)
    provider._pinned_head_sha = PINNED if pinned else ""
    provider.mr.source_project_id, provider.mr.source_branch = 1, "feature"
    provider.mr.target_branch = "main"
    project = SimpleNamespace(id=1, files=Mock())
    project.files.get.side_effect = gitlab.GitlabGetError("missing", response_code=404)
    provider.gl = SimpleNamespace(projects=SimpleNamespace(get=lambda _id: project))

    assert provider._get_gitmodules_map({"base_sha": BASE, "head_sha": PINNED}) == {}

    refs = [call.kwargs["ref"] for call in project.files.get.call_args_list]
    assert refs == [PINNED, *([] if pinned else ["feature"]), BASE, "main"]


def test_the_head_that_was_reviewed_is_reported_even_if_it_is_not_the_pinned_one():
    client, _ = _client()
    provider = _provider(client)
    provider._pinned_head_sha, provider.diff_files, provider._diff_head_sha = PINNED, [], LATER
    assert provider.get_pr_head_sha() == LATER


def test_a_commit_that_was_never_the_head_is_a_mismatch(monkeypatch):
    provider, delays = _pinned_provider(monkeypatch, versions=[{"id": 12, "head_commit_sha": LATER}])
    with pytest.raises(HeadCommitMismatchError):
        provider.get_diff_files()
    assert delays == []


def test_a_version_gitlab_has_not_recorded_yet_is_retried(monkeypatch):
    provider, delays = _pinned_provider(monkeypatch, current_head=PINNED)
    provider.gl.http_list.side_effect = [[], [{"id": 11, "head_commit_sha": PINNED}]]
    assert len(provider.get_diff_files()) == 1
    assert len(delays) == 1


@pytest.mark.parametrize("changes", [
    {"state": "without_files", "diffs": []},
    {"state": "overflow_diff_files_limit"},
    {"real_size": "1000+"},
    {"real_size": "2"},
    {"diffs": None},
])
def test_an_incomplete_version_is_never_reviewed(monkeypatch, changes):
    provider, _ = _pinned_provider(monkeypatch, version=_version(**changes))
    with pytest.raises(IncompleteGitLabDiffError):
        provider.get_diff_files()


def test_other_runs_do_not_read_versions():
    assert GitLabProvider._pinned_head_sha == ""
    assert get_settings().get("headless_review.head_commit") == ""
