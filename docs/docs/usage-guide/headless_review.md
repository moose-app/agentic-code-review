---
title: "Headless review"
sidebar_position: 13
---

`python -m pr_agent.headless` reviews one GitLab merge request (or [GitHub pull request](#github)), writes one JSON document and exits. It starts no
webhook server and publishes nothing: the system that starts it decides what to do with the result. The review itself
is the same as [`/review`](../commands/review.md), including
[agentic exploration](../core-abilities/agentic_review.md).

```bash
export GITLAB__URL=https://gitlab.example.com GITLAB__PERSONAL_ACCESS_TOKEN=<token>
export CONFIG__GIT_PROVIDER=gitlab

python -m pr_agent.headless \
  --pr_url=https://gitlab.example.com/group/project/-/merge_requests/7 \
  --head-commit=<full SHA> \
  --json-output=/work/result.json \
  -- --pr_reviewer.num_max_findings=5
```

| Option | Meaning |
| --- | --- |
| `--pr_url` | The merge or pull request. Required. Its scheme, host and port must be those of the provider's web URL (`gitlab.url`, or the one `github.base_url` belongs to), with no user name. |
| `--json-output` | File that receives the result, or the error. Its directory must be writable. Required. |
| `--command` | `review` (default) or [`ask`](#asking-a-question). |
| `--input-file` | The question, for `--command ask`, and only then. |
| `--head-commit` | Commit to review. Default: `headless_review.head_commit`, else the merge request's head when the run starts. |
| `--traceparent`, `--tracestate` | The caller's W3C trace context. Default: the `TRACEPARENT` and `TRACESTATE` environment variables. |
| after `--` | `--section.key=value` overrides, with the same host-only restrictions as other commands. |

## Asking a question

`--command ask` answers one question about the merge or pull request, as [`/ask`](../commands/ask.md) does: one model
call over the diff, or over the selected lines. With [exploration](#exploring-for-a-question) on, it first reads the
repository for what the question needs.

```bash
printf '%s' '{"question": "Why is the retry limit 3?", "lines": {"path": "src/a.py", "start": 10, "end": 12, "side": "RIGHT"}}' > /work/input.json
python -m pr_agent.headless --command ask --input-file /work/input.json \
  --pr_url=<MR URL> --head-commit=<full SHA> --json-output=/work/result.json
```

The input file is UTF-8 JSON of at most 16 KB, without other keys; anything else is `invalid_config`. `lines` is
optional: `path` is the file's path after the change, `start` and `end` are inclusive line numbers, and `side` is `LEFT`
(the old file) or `RIGHT` (the new one). The question reaches the prompt as text, apart from surrounding whitespace: it
is not split into arguments or applied as a setting, and no image URL in it is passed to the model. Whatever the settings
say, nothing is published, and neither earlier comments, linked tickets nor CI artifacts are read.

The output has `command: "ask"` and `answer`, and `review` is null. A review's output has neither key. The answer is the
model's text, unsanitized: neutralise it before posting. `coverage.files_not_reviewed` lists the files that did not fit
the prompt or could not be read. A question about lines looks at their file only, so its list is empty; if that file
cannot be read, the run fails with `fetch_failed`. It is skipped with `lines_not_in_diff` when the lines are not in the
diff that PR-Agent reads, which leaves out files removed by the ignore rules or the file extension filter. Ask uses
`config.model_weak` when set.

### Exploring for a question

With `agentic_review.enabled` and `producer = "explore"`, as in the [Docker image](#docker-image), the
[explorer](../core-abilities/agentic_review.md#explore) clones the head and looks up what the question (and the selected
lines) needs, and the answer call gets its cited notes. The same tools, containment, author and fork policy and limits
apply as for a review. The `changed_files` producer is not used for questions.

The policy judges the merge request's author, not who asks: the caller decides who may ask. An asker can steer the
explorer to any file of the repository at that commit that its tools allow, and the answer can quote it, so let only
people who may read the repository ask, and redact the answer before posting it.

The exploration takes at most `explore_timeout_sec`, at most half of `total_timeout_sec`; the rest is left for the
answer. `exploration.outcome` is `ok` when its notes reached the answer's prompt. Otherwise the question is answered
from the diff: `skipped:<reason>`, including `skipped:no_notes` (it found or cited nothing), `skipped:no_room` (no cited
line of the notes fit) and `skipped:no_answer` (no answer call was made to hold them), or `failed:<stage>`. A consumer
should then say that the rest of the repository was not looked at. Nothing is explored, and `exploration` is null, when
no file the question can read has a patch.
Under `max_cost_usd`, exploring stops calling tools before half the limit, but a model call of unknown cost still ends
the run with `over_budget`.

## The reviewed commit

This section is about GitLab; [GitHub](#github) reviews the current head only.

With `--head-commit`, the diff, file contents, commit messages and clone all come from that commit, even when newer
commits are pushed before or during the review. The commit must have been the head of the merge request at some point:
GitLab keeps one diff version per push, and PR-Agent reviews that version. A commit from the middle of a push is
refused with `commit_mismatch`. The title and description are always the current ones.

`reviewed_commit` in the output is the head of the diff that the model was given. If it differs from the requested
commit, the run fails with `commit_mismatch` and no review is returned.

## GitLab access

A token with the `read_api` and `read_repository` scopes is enough; the second one is for the exploration clone.
Independently of the token, PR-Agent refuses every GitLab API request that could write. A repository's
`.pr_agent.toml` cannot turn publishing on, and [push outputs](push_outputs.md) are off. It also cannot choose the
backend of the model calls: the `[litellm]`, `[openai]`, `[openrouter]`, `[bedrock]`, `[aws]`, `[vertexai]` and
`[model_routing]` sections of a repository are ignored, except `litellm.turn_off_message_logging = true`. A repository
still chooses the model with `config.model` and `config.fallback_models`, and a model name can select a provider that
the host has credentials for.

## GitHub

```bash
export CONFIG__GIT_PROVIDER=github GITHUB__DEPLOYMENT_TYPE=user GITHUB__USER_TOKEN=<token>
# Enterprise Server: GITHUB__BASE_URL=https://host/api/v3
python -m pr_agent.headless --pr_url=https://github.com/owner/repo/pull/7 --head-commit=<sha> --json-output=out.json
```

A token with **Contents** and **Pull requests** read-only is enough. Independently of the token, every request that
could write is refused. GitHub lists a pull request's files at its current head only, so the run fails with
`commit_mismatch` when the head is not the requested commit at the start, or moves before the files are listed. A
later push is not detected: before posting, compare `reviewed_commit` with the pull request's current head.

## Limits

These keys are host-only. Set them in the environment (`HEADLESS_REVIEW__TOTAL_TIMEOUT_SEC=900`) or in the host's
configuration file. A file loaded through `PR_AGENT_EXTRA_CONFIG_URL` is applied too late for this section.

| Key | Meaning |
| --- | --- |
| `total_timeout_sec` | Limit for the whole run. If the run is stuck in a request 30 seconds later, the process is ended. |
| `explore_timeout_sec` | Limit for the exploration, instead of the webhook-sized `agentic_review.max_wall_clock_sec` and `max_wall_clock_sec_cap`. At most half of `total_timeout_sec`; `0` keeps those two keys. When it passes, the review goes on without the notes. |
| `max_cost_usd` | No new model call starts once the run has cost this much; `0` means no limit. The exploration stops calling tools before its cost reaches half of it, as estimated from the last turn, and writes its notes. |

The exploration also stops at `agentic_review.max_iterations` and `agentic_review.max_total_tokens` and their caps.

The cost is LiteLLM's estimate, checked before each call. Calls that are already running can take the run over the
limit, and if the last call does, its review is still returned. If the cost of a call is unknown while a limit is
set, the next call is refused. A call that fails after an answer arrived is counted; one that times out, breaks, or
gets an answer that cannot be read has an unknown cost. One that the provider refuses (4xx, 429, 5xx, or a dropped
connection) is not counted. A call that the exploration or total time limit cancels is not counted. For a
gateway model that LiteLLM cannot price, map it in `litellm.base_models` in the host's configuration. With a limit set, the calls of a chunked review run one at a
time. A run that ends over the limit has the `cost_limit_exceeded` warning.

## Output

The document follows the JSON Schema `review_output.schema.json`,
which ships in the `pr_agent/headless` package. Every key is always present. `schema_version` is `major.minor`: a minor
version only adds fields and values, so ignore fields you do not know. 1.1 adds `--command ask`.

| `status` | Exit code | Content |
| --- | --- | --- |
| `ok` | 0 | `review` holds the result, with the findings in `review.key_issues_to_review`; for `--command ask`, `answer` holds it. With the `partial_review` warning, some chunks of a large diff failed or were refused: see `coverage.failed_chunks`. |
| `skipped` | 0 | `skip_reason` is `policy` (the repository's ignore rules), `nothing_to_review`, or, for a question about lines, `lines_not_in_diff`. |
| `error` | see below | `error` holds `type`, `exit_code`, `message`, `causes` and `http_status`. |

| `error.type` | Exit code | Meaning |
| --- | --- | --- |
| `internal` | 1 | Unexpected failure. |
| `invalid_config` | 2 | An option or a limit is unusable. |
| `fetch_failed` | 10 | The merge request or the extra configuration could not be read, or GitLab has no complete diff for the commit. |
| `model_failed` | 11 | Every configured model failed. |
| `timeout` | 12 | `total_timeout_sec` passed. |
| `over_budget` | 13 | `max_cost_usd` does not allow the next model call. |
| `commit_mismatch` | 14 | The requested commit cannot be, or was not, reviewed. |
| `interrupted` | 143 | The process received SIGTERM. |

Errors name exception classes and never quote their messages, which can hold URLs or prompt content; the logs have
them. A missing file means that the arguments could not be parsed (exit code 2) or that the process was killed, for
example for using too much memory.

A failed exploration does not by itself fail the review, except that under `max_cost_usd` a model call of unknown
cost ends the run with `over_budget`. It adds the `exploration_failed` warning, and `exploration.outcome`
names the stage. `resources` reports peak memory. The value
for child processes is that of the largest one, normally the codegraph indexer.

The exploration can clone only from a GitLab host whose name contains `gitlab.`; on any other host it ends with
`failed:clone`.

## Tracing

With an [LLM tracing](additional_configurations.md#llm-tracing-to-langfuse-openobserve-or-an-otlp-collector) backend,
the review's root span becomes a child of the span in `traceparent`. If that span is marked as not sampled, the review
is not traced. An invalid `traceparent` is ignored with a warning.

## Docker image

The `headless` target of `docker/Dockerfile` contains PR-Agent, ripgrep and codegraph, runs as UID 10001, and turns
exploration on.

```bash
docker build -f docker/Dockerfile --target headless -t pr-agent:headless .
docker run --rm -v "$PWD/out:/work" \
  -e GITLAB__URL -e GITLAB__PERSONAL_ACCESS_TOKEN -e OPENAI__KEY \
  pr-agent:headless --pr_url=<MR URL> --head-commit=<SHA> --json-output=/work/result.json
```

The output directory must be writable by UID 10001. Clones and indexes go to the system temporary directory and are
removed at the end of the run, so mount a size-limited volume there. A job runner added to the image can start the same
command as a child process, once per review.
