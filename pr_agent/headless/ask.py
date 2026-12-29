"""``--command ask``: the input file, the engine request it becomes and the answer handed back to the runner."""

import json
import os
from dataclasses import dataclass

from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.headless.state import InvalidConfigError

MAX_INPUT_BYTES = 16 * 1024


@dataclass(frozen=True)
class Lines:
    path: str
    start: int
    end: int
    side: str


@dataclass(frozen=True)
class Question:
    text: str
    lines: Lines | None = None


def _is_text(value) -> bool:
    """Whether ``value`` is a non-blank string that UTF-8 can hold: JSON also allows lone surrogates."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _lines(value) -> Lines:
    if not (isinstance(value, dict) and set(value) == {"path", "start", "end", "side"} and _is_text(value["path"])
            and type(value["start"]) is int and type(value["end"]) is int and 1 <= value["start"] <= value["end"]
            and value["side"] in ("LEFT", "RIGHT")):
        raise InvalidConfigError("lines must be {path, start, end, side}: 1 <= start <= end, side LEFT or RIGHT.")
    return Lines(**value)


def read_input(path: str) -> Question:
    """Read ``{"question": ..., "lines"?: ...}``. No message quotes the file."""
    try:
        if not os.path.isfile(path):  # a pipe would block
            raise InvalidConfigError("--input-file is not a readable file.")
        with open(path, "rb") as fh:
            raw = fh.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise InvalidConfigError(f"--input-file is larger than {MAX_INPUT_BYTES} bytes.")
        document = json.loads(raw.decode("utf-8"))
    except OSError as error:
        raise InvalidConfigError("--input-file is not a readable file.") from error
    except (ValueError, RecursionError) as error:
        raise InvalidConfigError("--input-file is not UTF-8 JSON.") from error
    if not isinstance(document, dict) or not set(document) <= {"question", "lines"}:
        raise InvalidConfigError("--input-file must be an object with question and, optionally, lines.")
    if not _is_text(document.get("question")):
        raise InvalidConfigError("question must be a non-empty string.")
    lines = document.get("lines")
    return Question(document["question"], None if lines is None else _lines(lines))


def engine_request(question: Question, overrides: list[str]) -> list[str]:
    """The command as a list, so that the question is never split, validated or applied as a setting."""
    lines = question.lines
    # Last, so that they win over the overrides, the environment and the repository's settings.
    # Without a comment id, neither command reads a thread's earlier comments.
    forced = ["--config.publish_output=false", "--comment_id=",
              "--pr_questions.use_conversation_history=false"]  # or /ask_line logs an error without a comment id
    if lines:
        forced += [
            "--ask_diff_hunk=", "--start_side=",
            f"--file_name={lines.path}", "--file_name_encoded=false",  # FILE_NAME is taken literally
            f"--line_start={lines.start}", f"--line_end={lines.end}", f"--side={lines.side}",
        ]
    return ["ask_line" if lines else "ask", encode_user_text_arg(question.text), *overrides, *forced]


def answer_document(git_provider, answer: str, files_not_reviewed=(), *, lines_only: bool = False) -> dict:
    """What an ask command hands the runner, from the provider that built its prompt."""
    # A line question reads its own file only, and is answered only when that file was read.
    unreadable = [] if lines_only else [file.filename for file in git_provider.get_diff_files()
                                        if getattr(file, "content_fetch_failed", False)]
    return {
        "answer": answer,
        "head_sha": git_provider.get_pr_head_sha(),
        "coverage": {
            "total_chunks": 1,
            "failed_chunks": 0,
            "files_not_reviewed": list(dict.fromkeys([*files_not_reviewed, *unreadable])),
            "files_partially_reviewed": [],  # ask drops whole files; it never clips one
        },
    }
