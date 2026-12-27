"""Refuse every GitLab write of one client, whatever code asks for it."""

import re

from gitlab import GitlabHttpError

from pr_agent.log import get_logger

_READ_VERBS = frozenset({"get", "head"})
_GRAPHQL_KEYWORD = re.compile(r"\b(mutation|subscription)\b", re.IGNORECASE)


def _is_graphql_query(path, post_data) -> bool:
    """GraphQL reads are POST requests. Any document that names another operation type counts as a write."""
    if not str(path).endswith("/api/graphql") or not isinstance(post_data, dict):
        return False
    query = post_data.get("query")
    return isinstance(query, str) and query.lstrip().startswith("query") and not _GRAPHQL_KEYWORD.search(query)


def block_gitlab_writes(gl) -> None:
    """Make ``gl`` read-only.

    Every python-gitlab call (``save``, ``create``, ``delete``, ``approve``, ...) goes through ``gl.http_request``.
    A refused write raises what GitLab answers a read-only token, HTTP 403, so callers handle it the same way.
    """
    send = gl.http_request

    def http_request(verb, path, *args, **kwargs):
        # post_data follows query_data in python-gitlab's signature.
        post_data = kwargs.get("post_data", args[1] if len(args) > 1 else None)
        verb_name = str(verb).lower()
        if verb_name not in _READ_VERBS and not (verb_name == "post" and _is_graphql_query(path, post_data)):
            get_logger().warning(f"Blocked a GitLab {verb_name.upper()} request: headless reviews are read-only")
            raise GitlabHttpError("Writes are disabled for a headless review", response_code=403)
        return send(verb, path, *args, **kwargs)

    gl.http_request = http_request
