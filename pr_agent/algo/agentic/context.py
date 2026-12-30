"""Extra codebase context for /review (design/agentic_code_review.md).

``build_agent_context`` returns a text block injected into the review prompt as ``agent_context``. It is
additive and fail-open: when the feature is off or anything goes wrong it returns ``""`` and the review
proceeds diff-only. A headless question gets its block from ``build_question_context``.
"""

import re

from pr_agent.algo.agentic.notes import cited_locations
from pr_agent.algo.agentic.settings import PRODUCER_CHANGED_FILES, PRODUCER_EXPLORE, load_settings
from pr_agent.algo.agentic.workspace import close_agentic_run
from pr_agent.algo.file_filter import filter_ignored
from pr_agent.algo.git_patch_processing import quote_diff_filename
from pr_agent.algo.language_handler import filter_bad_extensions
from pr_agent.algo.pr_processing import FallbackEligibleError
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.algo.token_budget import clip_tokens, get_max_tokens
from pr_agent.algo.token_handler import TokenEncoder
from pr_agent.algo.types import EDIT_TYPE
from pr_agent.config_loader import get_settings
from pr_agent.headless.state import current_headless_run, record_exploration
from pr_agent.log import get_logger

DEFAULT_CONTEXT_MAX_TOKENS = 12000
MODEL_WINDOW_SHARE = 0.25
# The block is measured with the context tokenizer and the request with the model's: shrink until it fits.
AGENT_CONTEXT_FIT_ATTEMPTS = 4
AGENT_CONTEXT_SHRINK = 0.8
_HEADER = "Full content of changed files at the PR head (line-numbered):"
_SECTION_PREFIX = "File: "
# Every content line starts with a line number, so a section boundary cannot occur inside a file.
_SECTION_SPLIT = re.compile(r"\n\n(?=File: )")
# Each file's patch in the review diff starts with this label line, followed by quote_diff_filename(path).
DIFF_FILE_LABEL = "## File: "


def _context_max_tokens() -> int:
    value = get_settings().get("agentic_review.context_max_tokens", DEFAULT_CONTEXT_MAX_TOKENS)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return DEFAULT_CONTEXT_MAX_TOKENS
    return value if value > 0 else DEFAULT_CONTEXT_MAX_TOKENS


def is_enabled() -> bool:
    return _as_bool_setting(get_settings().get("agentic_review.enabled", False), setting_name="agentic_review.enabled")


def _analyzable_files(diff_files):
    files = filter_bad_extensions(diff_files) if diff_files else []
    try:
        return filter_ignored(files, "file_patch_info") or []
    except Exception:
        get_logger().warning("agentic_review: ignore filter failed, using unfiltered files", exc_info=True)
        return files


def _count_tokens(text: str) -> int:
    return len(TokenEncoder.get_token_encoder().encode(text, disallowed_special=()))


def _render_section(file) -> str:
    lines = file.head_file.splitlines()
    width = len(str(len(lines)))
    numbered = "\n".join(f"{number:>{width}}| {line}" for number, line in enumerate(lines, 1))
    return f"{_SECTION_PREFIX}{file.filename}\n{numbered}"


def _pack_sections(sections: list[str], max_tokens: int) -> str:
    """Keep whole file sections, in order, within ``max_tokens``; never cut a file part-way."""
    if max_tokens <= 0 or not sections:
        return ""
    used = _count_tokens(_HEADER)
    kept, omitted = [], []
    for section in sections:
        cost = _count_tokens(section) + 2
        if used + cost <= max_tokens:
            kept.append(section)
            used += cost
        else:
            omitted.append(section.split("\n", 1)[0].removeprefix(_SECTION_PREFIX))
    if not kept:
        return ""
    if omitted:
        get_logger().info(f"agentic_review: omitted {len(omitted)} file(s) for size: {omitted}")
    return "\n\n".join([_HEADER, *kept])


def _render_changed_files(files, max_tokens: int) -> str:
    """Render full head content of changed files, smallest first, within ``max_tokens``."""
    candidates = [
        file for file in files
        if file.edit_type not in (EDIT_TYPE.DELETED, EDIT_TYPE.ADDED)  # an added file's patch already shows it whole
        and not getattr(file, "content_fetch_failed", False)
        and getattr(file, "head_file_is_complete", True)
        and isinstance(file.head_file, str)
        and file.head_file.strip()
    ]
    candidates.sort(key=lambda file: len(file.head_file))
    return _pack_sections([_render_section(file) for file in candidates], max_tokens)


async def build_agent_context(reviewer, diff_files) -> str:
    """Return the ``agent_context`` block for one /review run, or ``""``. Never raises."""
    try:
        if not is_enabled():
            return ""
        settings = load_settings()
        producer = settings.producer
        if producer not in (PRODUCER_CHANGED_FILES, PRODUCER_EXPLORE):
            get_logger().warning(f"agentic_review: unsupported producer '{producer}', skipping")
            return ""
        if not diff_files:
            return ""
        files = _analyzable_files(diff_files)
        if not files:
            return ""
        if producer == PRODUCER_EXPLORE:
            from pr_agent.algo.agentic.explore import build_explore_context

            text = await build_explore_context(reviewer, files, settings)
            if text is not None:
                return text
            producer = PRODUCER_CHANGED_FILES  # gated out: fall back to the no-clone producer
        text = _render_changed_files(files, _context_max_tokens())
        get_logger().info("agentic_review: context built", artifact={"producer": producer, "chars": len(text)})
        return text
    except Exception:
        get_logger().warning("agentic_review: context build failed, continuing without it", exc_info=True)
        return ""


def _record_outcome(outcome: str) -> None:
    """Restate the outcome of an exploration that gave notes; "ok" means they are in the answer's prompt."""
    run = current_headless_run()
    if run is not None and run.exploration.get("outcome") in ("ok", "skipped:no_room", "skipped:no_answer"):
        record_exploration({**run.exploration, "outcome": outcome})


async def build_question_context(command, diff_files, question: str, hunk: str = "",
                                 selected_lines: str = "") -> str:
    """Return the explorer's notes for a headless ask or ask_line, or ``""``. Never raises.

    Only the explorer answers a question: there is no changed-files fallback.
    """
    try:
        if current_headless_run() is None or not is_enabled():
            return ""
        settings = load_settings()
        if settings.producer != PRODUCER_EXPLORE:
            return ""
        files = _analyzable_files(diff_files)
        if not any(file.patch for file in files):
            return ""  # the question gets no answer call, e.g. a rename-only change
        from pr_agent.algo.agentic.explore import build_explore_context

        asked = {"question": question, "hunk": hunk, "selected_lines": selected_lines}
        notes = await build_explore_context(command, files, settings, asked=asked)
        if notes == "":
            _record_outcome("skipped:no_notes")
        elif notes:
            _record_outcome("skipped:no_answer")  # until fit_question_context puts them in a prompt
        return notes or ""
    except Exception:
        get_logger().warning("agentic_review: question context failed, answering without it", exc_info=True)
        record_exploration({"outcome": "failed:explore"})
        return ""
    finally:
        try:
            await close_agentic_run(command)  # the notes are all the answer needs
        except Exception:
            get_logger().warning("agentic_review: removing the clone failed", exc_info=True)


def fit_question_context(budget, variables: dict, notes: str, cited: set[str], model: str, **fit_kwargs):
    """Fit ``notes``, cut at line boundaries, into the room ``model``'s prompt has left.

    Returns ``(FittedPrompt, text)``, or ``None`` when no cited line fits.
    """
    text = clip_agent_context(notes, model)
    fit_kwargs["require_full_text"] = True
    try:
        limit = budget.input_token_limit(fit_kwargs["default_output_tokens"],
                                         preserve_minimum=fit_kwargs.get("preserve_minimum", False))
        # A one-character block counts the wrapper the template puts around the notes.
        room = limit - budget.fit_prompt_variable(variables, "agent_context", ".", **fit_kwargs).input_tokens
        for _ in range(AGENT_CONTEXT_FIT_ATTEMPTS):
            candidate = clip_agent_context_tokens(text, room)
            if not cited & cited_locations(candidate):
                break
            try:
                fitted = budget.fit_prompt_variable(variables, "agent_context", candidate, **fit_kwargs)
            except FallbackEligibleError:
                room = int(room * AGENT_CONTEXT_SHRINK)
                continue
            _record_outcome("ok")
            return fitted
    except FallbackEligibleError:
        pass  # not even the wrapper fits
    _record_outcome("skipped:no_room")
    return None


def _sections(text: str) -> list[str]:
    return [part for part in _SECTION_SPLIT.split(text) if part.startswith(_SECTION_PREFIX)]


def clip_agent_context(text: str, model: str) -> str:
    """Fit ``text`` to the configured cap and 25% of ``model``'s prompt budget, dropping whole files."""
    if not text:
        return ""
    limit = _context_max_tokens()
    try:
        # Same clamped limit the review prompt budget uses (honours config.max_model_tokens).
        limit = min(limit, int(get_max_tokens(model) * MODEL_WINDOW_SHARE))
    except Exception:
        get_logger().warning(f"agentic_review: no input window for {model}, using configured cap")
    return clip_agent_context_tokens(text, limit)


def clip_agent_context_tokens(text: str, limit: int) -> str:
    """Fit ``text`` to ``limit`` tokens: whole files for the changed-files block, whole lines for explorer notes."""
    if not text or limit <= 0:
        return ""
    try:
        if _count_tokens(text) <= limit:
            return text
        if not text.startswith(_HEADER):  # explorer notes: cut at a line boundary
            return clip_tokens(text, limit, delete_last_line=True)
        return _pack_sections(_sections(text), limit)
    except Exception:
        get_logger().warning("agentic_review: clipping failed, dropping context", exc_info=True)
        return ""


def select_agent_context_for_diff(text: str, diff: str) -> str:
    """Keep the changed-files sections whose patch is in ``diff`` (one prompt or one chunk).

    Explorer notes describe the PR as a whole (callers live in other files), so they are kept whole.
    """
    if not text or not text.startswith(_HEADER):
        return text
    labels = {line.removeprefix(DIFF_FILE_LABEL) for line in (diff or "").splitlines()
              if line.startswith(DIFF_FILE_LABEL)}
    kept = [section for section in _sections(text)
            if quote_diff_filename(section.split("\n", 1)[0].removeprefix(_SECTION_PREFIX)) in labels]
    return "\n\n".join([_HEADER, *kept]) if kept else ""
