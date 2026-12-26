"""Continue a trace started by the caller, from its W3C ``traceparent`` and ``tracestate``."""

import contextlib
from contextvars import ContextVar

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from pr_agent.log import get_logger

_remote_parent: ContextVar[otel_context.Context | None] = ContextVar("pr_agent_remote_parent", default=None)


def extract_remote_parent(traceparent: str, tracestate: str = "") -> otel_context.Context | None:
    """Return a context whose span is the caller's, or None when ``traceparent`` is missing or invalid."""
    if not traceparent:
        return None
    carrier = {"traceparent": traceparent.strip()}
    if tracestate:
        carrier["tracestate"] = tracestate.strip()
    parent = TraceContextTextMapPropagator().extract(carrier, context=otel_context.Context())
    if not trace.get_current_span(parent).get_span_context().is_valid:
        get_logger().warning("Ignoring an invalid traceparent; the review starts its own trace")
        return None
    return parent


@contextlib.contextmanager
def remote_parent(traceparent: str, tracestate: str = ""):
    """Make the caller's span the parent of every trace opened in this block; no-op without a valid one."""
    parent = extract_remote_parent(traceparent, tracestate)
    if parent is None:
        yield
        return
    reset_token = _remote_parent.set(parent)
    attach_token = otel_context.attach(parent)
    try:
        yield
    finally:
        otel_context.detach(attach_token)
        _remote_parent.reset(reset_token)


def current_remote_parent() -> otel_context.Context | None:
    return _remote_parent.get()
