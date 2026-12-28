"""Refuse every GitHub write of a headless review, whatever code asks for it."""

import json
import re

from github import GithubException
from github.Requester import Requester

from pr_agent.headless.state import current_headless_run
from pr_agent.log import get_logger

_READ_VERBS = frozenset({"get", "head"})
_GRAPHQL_KEYWORD = re.compile(r"\b(mutation|subscription)\b", re.IGNORECASE)
# Strings and comments, matched in one pass as GraphQL reads them: what they say is no operation.
_GRAPHQL_TEXT = re.compile(r'''"""(?:\\"""|[\s\S])*?"""|"(?:\\.|[^"\\\n\r])*"|#[^\n\r]*''')
# Every PyGithub request, REST or GraphQL, goes out through this method.
_SEND = "_Requester__requestRaw"


def _is_graphql_query(url, body) -> bool:
    """GraphQL reads are POST requests. Any document that names another operation type counts as a write."""
    if not str(url).split("?")[0].endswith("/graphql"):
        return False
    try:
        query = json.loads(body).get("query")
    except (TypeError, ValueError, AttributeError):
        return False
    return (isinstance(query, str) and query.lstrip().startswith(("query", "{"))
            and not _GRAPHQL_KEYWORD.search(_GRAPHQL_TEXT.sub(" ", query)))


def block_github_writes() -> None:
    """Make PyGithub read-only for as long as a headless run is current.

    The class is patched, not one client: PyGithub copies its requester into the objects it returns. A refused
    write raises what GitHub answers a read-only token, HTTP 403, so callers handle it the same way.
    """
    send = getattr(Requester, _SEND)
    if getattr(send, "_refuses_writes", False):
        return

    def request_raw(self, cnx, verb, url, headers, input, *args, **kwargs):
        verb_name = str(verb).lower()
        if (current_headless_run() is not None and verb_name not in _READ_VERBS
                and not (verb_name == "post" and _is_graphql_query(url, input))):
            get_logger().warning(f"Blocked a GitHub {verb_name.upper()} request: headless reviews are read-only")
            raise GithubException(403, {"message": "Writes are disabled for a headless review"}, None)
        return send(self, cnx, verb, url, headers, input, *args, **kwargs)

    request_raw._refuses_writes = True
    setattr(Requester, _SEND, request_raw)
