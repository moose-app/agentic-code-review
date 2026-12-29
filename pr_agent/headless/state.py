"""State of the current headless review, shared with the provider, the AI handler and the explorer.

``current_headless_run()`` is ``None`` everywhere else (webhooks, CLI, Actions), so every hook that reads it is
inert there. This module imports nothing from pr_agent: low-level modules import it.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal


class HeadlessReviewError(Exception):
    """A failure headless mode detects itself. Its message is safe to report: it never quotes external text."""


class InvalidConfigError(HeadlessReviewError):
    """A setting, argument or input file headless mode read is unusable."""


class HeadCommitMismatchError(HeadlessReviewError):
    """The commit that was asked for is not the commit that can be, or was, reviewed."""


class UnreadableFileError(HeadlessReviewError):
    """The file a line question is about could not be read."""


class ExtraConfigError(HeadlessReviewError):
    """The host's extra configuration could not be loaded."""


class BudgetExceededError(HeadlessReviewError):
    """The run's cost limit does not allow another model call."""


@dataclass
class HeadlessRun:
    head_commit: str = ""  # commit to review; empty reviews the merge request's current head
    explore_timeout_sec: int = 0  # replaces agentic_review.max_wall_clock_sec and its cap; 0 keeps them
    max_cost_usd: Decimal | None = None
    details: object | None = None  # RunDetails of the command
    exploration: dict = field(default_factory=dict)
    error: Exception | None = None  # what PRAgent caught before it returned False
    budget_error: BudgetExceededError | None = None
    config_error: bool = False  # a repository settings file could not be applied


headless_run: ContextVar[HeadlessRun | None] = ContextVar("pr_agent_headless_run", default=None)


def current_headless_run() -> HeadlessRun | None:
    return headless_run.get()


def attach_run_details(details) -> None:
    run = headless_run.get()
    if run is not None:
        run.details = details


def record_run_error(error: Exception) -> None:
    run = headless_run.get()
    if run is not None:
        run.error = error


def record_config_error() -> None:
    run = headless_run.get()
    if run is not None:
        run.config_error = True


def record_exploration(stats: dict) -> None:
    run = headless_run.get()
    if run is not None:
        run.exploration = dict(stats)


def cost_is_limited() -> bool:
    """Whether model calls must run one at a time, so that each sees what the earlier ones cost."""
    run = headless_run.get()
    return run is not None and run.max_cost_usd is not None


def run_cost() -> Decimal:
    run = headless_run.get()
    return Decimal(0) if run is None or run.details is None else run.details.total_cost_usd


def exploration_cost_spent(last_turn_cost: Decimal) -> bool:
    """Whether the exploration must stop calling tools: the other half of the cost limit is the review's.

    Leaves room for one more tool turn and the notes turn, each estimated at the last turn's cost.
    """
    run = headless_run.get()
    return (run is not None and run.max_cost_usd is not None
            and run_cost() + 2 * last_turn_cost >= run.max_cost_usd / 2)


def check_cost_budget() -> None:
    """Refuse the next model call once the cost limit is reached.

    Fails closed: a call whose cost is unknown cannot be counted, so no further call is allowed after it.
    """
    run = headless_run.get()
    if run is None or run.max_cost_usd is None or run.details is None:
        return
    details = run.details
    if details.total_cost_usd >= run.max_cost_usd:
        message = f"cost limit of {run.max_cost_usd} USD reached"
    elif details.num_ai_calls > details.known_cost_call_count:
        message = ("the cost of a model call is unknown, so the cost limit cannot be enforced; the call failed "
                   "or timed out, or its model needs a price in litellm.base_models")
    else:
        return
    run.budget_error = BudgetExceededError(message)
    raise run.budget_error
