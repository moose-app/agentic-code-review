"""Headless reviews on GitHub: no write reaches the server, and only the pinned commit is reviewed."""

import contextlib
from types import SimpleNamespace

import pytest
from github import Auth, Github, GithubException
from github.Requester import Requester

from pr_agent.config_loader import get_settings
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.github_read_only import block_github_writes
from pr_agent.headless.errors import COMMIT_MISMATCH, FETCH_FAILED, error_payload
from pr_agent.headless.runner import InvalidConfigError, _check_pr_url
from pr_agent.headless.state import HeadCommitMismatchError, HeadlessRun, headless_run

PINNED = "a" * 40
LATER = "b" * 40


@pytest.fixture
def wire(monkeypatch):
    """Requests PyGithub would have put on the wire, with no write block installed."""
    calls = []

    def send(self, cnx, verb, url, headers, input, *args, **kwargs):
        calls.append((verb, url))
        return 200, {}, "{}"

    monkeypatch.setattr(Requester, "_Requester__requestRaw", send)
    return calls


@pytest.fixture
def sent(wire):
    block_github_writes()
    return wire


@pytest.fixture
def headless():
    token = headless_run.set(HeadlessRun())
    yield
    headless_run.reset(token)


def _requester():
    client = Github(auth=Auth.Token("token"), seconds_between_requests=0, seconds_between_writes=0)
    # A copy, as the objects PyGithub returns may hold one.
    return client.requester.withLazy(True)


@pytest.mark.parametrize("verb", ["POST", "PATCH", "PUT", "DELETE"])
def test_a_write_never_leaves(sent, headless, verb):
    with pytest.raises(GithubException) as refused:
        _requester().requestJsonAndCheck(verb, "/repos/owner/repo/issues/1/comments", input={"body": "x"})
    assert refused.value.status == 403
    assert sent == []


def test_reads_and_graphql_queries_pass(sent, headless):
    requester = _requester()
    requester.requestJsonAndCheck("GET", "/repos/owner/repo")
    requester.requestJsonAndCheck("POST", "/graphql", input={"query": "query { viewer { login } }"})
    with pytest.raises(GithubException):
        requester.requestJsonAndCheck("POST", "/graphql", input={"query": "mutation { x }"})
    assert [verb for verb, _ in sent] == ["GET", "POST"]


def test_outside_a_headless_run_writes_pass(sent):
    _requester().requestJsonAndCheck("POST", "/repos/owner/repo/issues/1/comments", input={"body": "x"})
    assert [verb for verb, _ in sent] == ["POST"]


def test_only_the_pinned_commit_is_reviewed():
    provider = GithubProvider.__new__(GithubProvider)
    provider._pinned_head_sha = PINNED
    provider._check_pinned_head(SimpleNamespace(head=SimpleNamespace(sha=PINNED)))
    with pytest.raises(HeadCommitMismatchError):
        provider._check_pinned_head(SimpleNamespace(head=SimpleNamespace(sha=LATER)))
    provider.pr = SimpleNamespace(head=SimpleNamespace(sha=LATER))
    assert provider.get_pr_head_sha() == PINNED


@pytest.mark.parametrize("api_url,web_url", [
    ("https://api.github.com", "https://github.com"),
    ("https://ghe.example.com/api/v3", "https://ghe.example.com"),
])
def test_the_url_must_be_of_the_configured_github(api_url, web_url):
    original = get_settings().get("GITHUB.BASE_URL", "https://api.github.com")
    get_settings().set("GITHUB.BASE_URL", api_url)
    try:
        assert GithubProvider.headless_web_url() == web_url
        _check_pr_url(f"{web_url}/owner/repo/pull/1", web_url)
        with pytest.raises(InvalidConfigError):
            _check_pr_url("https://elsewhere.example.com/owner/repo/pull/1", web_url)
    finally:
        get_settings().set("GITHUB.BASE_URL", original)


def _pr(head, files=()):
    return SimpleNamespace(head=SimpleNamespace(sha=head), base=SimpleNamespace(sha="c" * 40, ref="main"),
                           changed_files=len(files), get_files=lambda: list(files),
                           html_url="https://github.com/owner/repo/pull/1")


@pytest.fixture
def load(monkeypatch):
    """A provider built by __init__ in a headless run, whose pull request has the given head."""
    state = {"pr": _pr(PINNED)}
    monkeypatch.setattr(GithubProvider, "_get_github_client", lambda self: None)
    monkeypatch.setattr(GithubProvider, "_get_pr", lambda self: state["pr"])
    monkeypatch.setattr(GithubProvider, "_read_pr_commits", lambda self, pr: ([], None))
    tokens = []

    def build(requested=""):
        tokens.append(headless_run.set(HeadlessRun(head_commit=requested)))
        return GithubProvider("https://github.com/owner/repo/pull/1"), state

    yield build
    for token in reversed(tokens):
        headless_run.reset(token)


def test_loading_pins_the_requested_commit_or_the_head(load):
    assert load()[0].get_pr_head_sha() == PINNED
    assert load(PINNED)[0].get_pr_head_sha() == PINNED
    with pytest.raises(HeadCommitMismatchError):
        load(LATER)


def test_building_the_provider_in_a_headless_run_blocks_writes(wire, load):
    load()
    with pytest.raises(GithubException) as refused:
        _requester().requestJsonAndCheck("POST", "/repos/owner/repo/issues/1/comments", input={"body": "x"})
    assert refused.value.status == 403
    assert wire == []


def test_a_push_before_the_files_are_listed_is_a_commit_mismatch(load):
    provider, state = load()
    state["pr"] = _pr(LATER)
    with pytest.raises(HeadCommitMismatchError):
        provider.get_files()
    assert provider.git_files is None


def test_collected_diff_files_are_returned_without_reading_the_head_again(load):
    provider, state = load()
    provider.diff_files = ["collected"]
    state["pr"] = None  # any further read would fail
    assert provider.get_diff_files() == ["collected"]


def test_a_failed_read_reports_githubs_status():
    payload = error_payload(FETCH_FAILED, GithubException(502, {"message": "secret"}, None))
    assert payload["http_status"] == 502
    assert error_payload(COMMIT_MISMATCH)["http_status"] is None


@pytest.mark.parametrize("query,passes", [
    ('query { repository(owner: "o", name: "subscription-service") { id } }', True),
    ('query { search(query: """a \\""" mutation""", type: ISSUE) { issueCount } }', True),
    ('query { viewer { login } } # mutation', True),
    ('query { a(x: "#") { id } } mutation { b }', False),
    ('query { a(x: "\\\\") { id } } mutation { b } query { c(y: "") { id } }', False),
    ('query Q { id } # "\n mutation { b } # "', False),
])
def test_only_an_operation_named_outside_strings_counts(sent, headless, query, passes):
    with contextlib.suppress(GithubException):
        _requester().requestJsonAndCheck("POST", "/graphql", input={"query": query})
    assert bool(sent) is passes
