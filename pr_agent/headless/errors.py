"""Error types of a headless review and their exit codes. Both are part of the output contract."""

from pr_agent.headless.state import (
    BudgetExceededError,
    HeadCommitMismatchError,
    HeadlessReviewError,
    UnreadableFileError,
)

INTERNAL = "internal"
INVALID_CONFIG = "invalid_config"
FETCH_FAILED = "fetch_failed"
MODEL_FAILED = "model_failed"
TIMEOUT = "timeout"
OVER_BUDGET = "over_budget"
COMMIT_MISMATCH = "commit_mismatch"
INTERRUPTED = "interrupted"

EXIT_CODES = {
    INTERNAL: 1,
    INVALID_CONFIG: 2,  # also argparse's own exit code
    FETCH_FAILED: 10,
    MODEL_FAILED: 11,
    TIMEOUT: 12,
    OVER_BUDGET: 13,
    COMMIT_MISMATCH: 14,
    INTERRUPTED: 143,  # 128 + SIGTERM
}

_MESSAGES = {
    INTERNAL: "The run failed for an unexpected reason; see the logs.",
    INVALID_CONFIG: "The headless run is not configured correctly.",
    FETCH_FAILED: "The merge request could not be read from the git provider.",
    MODEL_FAILED: "No configured model produced a result.",
    TIMEOUT: "The run did not finish within its total time limit.",
    OVER_BUDGET: "The run stopped at its cost limit.",
    COMMIT_MISMATCH: "The requested commit could not be used.",
    INTERRUPTED: "The run was stopped by a termination signal.",
}

_MODEL_PACKAGES = frozenset({"anthropic", "botocore", "httpcore", "httpx", "litellm", "openai"})
_FETCH_PACKAGES = frozenset({"github", "gitlab", "requests", "urllib3"})


def _chain(error: BaseException | None) -> list[BaseException]:
    chain = []
    while error is not None and error not in chain and len(chain) < 10:
        chain.append(error)
        error = error.__cause__ or error.__context__
    return chain


def classify_error(error: BaseException | None, *, provider_loaded: bool) -> str:
    """Map an exception, by its type and causes, to an error type."""
    from pr_agent.algo.pr_processing import AllModelsFailedError
    from pr_agent.git_providers.git_provider import IncompleteProviderPullRequestFilesError

    chain = _chain(error)
    for kinds, error_type in (
        (BudgetExceededError, OVER_BUDGET),
        (HeadCommitMismatchError, COMMIT_MISMATCH),
        (AllModelsFailedError, MODEL_FAILED),
        ((IncompleteProviderPullRequestFilesError, UnreadableFileError), FETCH_FAILED),
    ):
        if any(isinstance(item, kinds) for item in chain):
            return error_type
    for item in chain:
        package = type(item).__module__.partition(".")[0]
        if package in _MODEL_PACKAGES:
            return MODEL_FAILED
        if package in _FETCH_PACKAGES:
            return FETCH_FAILED
    # Without a provider nothing was read yet: a bad URL, a missing token or an unreachable host.
    return INTERNAL if provider_loaded else FETCH_FAILED


def error_payload(error_type: str, error: BaseException | None = None) -> dict:
    """Describe a failure without quoting it: exception messages can carry URLs, credentials or prompt content."""
    chain = _chain(error)
    message = next((str(item) for item in chain if isinstance(item, HeadlessReviewError)), "")
    status = next((code for item in chain for name in ("response_code", "status_code", "status")
                   if type(code := getattr(item, name, None)) is int), None)
    return {
        "type": error_type,
        "exit_code": EXIT_CODES[error_type],
        "message": f"{_MESSAGES[error_type]} {message}".strip(),
        "causes": [type(item).__name__ for item in chain],
        "http_status": status,
    }
