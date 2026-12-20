# Changelog

All notable changes to this project are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

- Dataset loading now rejects unknown field names, in a case and in an
  `expected_tool_calls` entry, naming the line, the case, and the field.
  A misspelled expectation name was previously ignored, so a case could
  pass while one of the checks its author intended never ran.
- The README install instructions now point at PyPI
  (`pip install llm-migration-diff`), where 1.0.0 is published; they
  previously said the first PyPI release was still to come. The 1.0.0
  entry below retains its original note that publication was pending
  at the time of that release.

## [1.0.0] - 2026-12-11

First stable release. No behaviour change from 0.4.0 — this release
declares the 1.x surface stable:

### Stable surface

- **Golden dataset format** — the JSON Lines case shape (`case_id`,
  `prompt` or `conversation_turns`, the deterministic expectation
  fields, `expected_tool_calls`, and the optional `judge_rubric` /
  `judge_minimum_score`) will not change incompatibly in 1.x.
- **Model invocation** — models are any command (prompt on standard
  input, plain text or the JSON usage/tool-call envelope on standard
  output) or any OpenAI-compatible HTTP endpoint; the judge follows
  the same two styles.
- **The `diff` command and its exit codes** — 0 (no regressions),
  1 (regressions, or any flip with `--fail-on-any-flip`), 2 (setup
  errors, never scored as regressions) — and the text, Markdown, and
  JSON report forms rendered from one report object.
- **Python API** — `load_dataset`, `run_migration_diff`, the command,
  callable, and HTTP model runners, and `LlmJudge`.

### Known limitations (unchanged from 0.4.x)

- Judge scoring is not deterministic; the deterministic scorers remain
  the reproducible gate and the judge stays opt-in per case.
- Stateless runners see multi-turn cases as plain-text transcripts;
  only the HTTP runner sends a real message history, and tool results
  are not fed back to the model.
- PyPI publication is still blocked on the pending trusted publisher
  for this project on pypi.org; installing from the GitHub repository
  works today.

## [0.4.0] - 2026-12-11

### Added

- Multi-turn cases: a case may declare `conversation_turns` (at least
  two user turns) instead of `prompt`. The HTTP runner sends the real
  message history on every turn; the stateless command and callable
  runners receive each later turn as a plain-text transcript
  (`User:`/`Assistant:` lines). Token counts and latency are summed
  across turns — unknown when any turn's usage is unknown, never
  estimated — text expectations and the judge see the final turn's
  answer, and the JSON report carries every turn's answer under
  `response_texts_by_turn`.
- Tool-call expectations: a case may declare `expected_tool_calls` —
  the exact calls the model must make, in order, across the whole case,
  each with a `tool_name` and optional `required_argument_substrings`
  for its arguments. A new `tool_call` check kind (one check per
  expected call, plus a failing check per unexpected extra call) groups
  in the report like any other failure kind. Tool calls are read from
  both invocation styles: a command envelope's `tool_calls` list and an
  HTTP response message's OpenAI-compatible `tool_calls`.
- A runnable tool-call demo: `examples/demo_old_model_with_tools.py`,
  `examples/demo_new_model_with_tools.py`, and
  `examples/golden_dataset_with_tool_calls.jsonl`. Verified end to end:
  the new model returns the identical sunny sentence but calls the
  weather tool with fahrenheit arguments after the user asked for
  celsius — one `tool_call` regression, every text check passing.
- 20 new tests (101 total): envelope and HTTP tool-call parsing,
  transcript conversations and usage aggregation for all three runners,
  dataset validation for both new fields, the tool-call scorer
  (wrong tool, missing call, extra call, missing argument substring),
  differ integration including a runner that only implements
  `run_prompt`, and the CLI demo in both directions.

## [0.3.0] - 2026-12-11

### Added

- Optional LLM-judge scorer (`llm_judge` module): a case may declare a
  `judge_rubric` and an optional `judge_minimum_score` (0 to 1, default
  0.7). The judge model is shown the rubric, the original prompt, and the
  candidate response, and must reply with JSON only —
  `{"score": <0 to 1>, "reason": "<short reason>"}`. The verdict becomes
  an `llm_judge` check on both models' scores, so an open-ended quality
  drop (an explanation that stops being simple, a reply that stops being
  polite) now flips and groups in the report like any deterministic
  failure, with the score, the minimum, and the judge's reason printed.
- The judge is any model runner — `--judge-label` plus `--judge-command`,
  or `--judge-url`/`--judge-model`/`--judge-api-key-env` for an
  OpenAI-compatible endpoint — under the same invocation rules as the
  models under comparison. Cases without a rubric never call the judge.
- Strict failure rules, all reported as setup errors (exit 2), never as
  scored regressions: a dataset that declares rubrics with no judge
  configured, judge options without a `--judge-label`, an unreachable
  judge, and a judge reply that is not the required JSON (including a
  non-numeric, boolean, or out-of-range score).
- A runnable judge demo: `examples/demo_judge_model.py` (a deterministic
  stand-in judge that scores plain, simple wording highly and dense
  technical wording low, so the flow runs with no key and no cost),
  `examples/golden_dataset_with_judge.jsonl` (two rubric cases), and new
  stand-in answers in both demo models. Verified end to end: the new
  model's accurate-but-dense photosynthesis explanation regresses under
  `llm_judge` (0.30 below the 0.70 minimum) while the polite-decline case
  passes on both; the original five-case demo report is unchanged.
- 26 new tests (81 total): dataset rubric validation, the judge prompt
  and verdict parser, judge pass/fail at the minimum, differ integration
  (grouping, no-judge error, judge never called without a rubric, judge
  failure naming the case), and the CLI judge demo plus its setup errors.

### Notes

- Judge scoring is not deterministic — the same response can score
  differently on a re-run — which is why it is opt-in per case, while the
  deterministic scorers remain the default gate.

## [0.2.0] - 2026-12-11

### Added

- HTTP model runner (`http_model_runner` module): an
  `HttpModelRunner` that invokes a model through an OpenAI-compatible
  endpoint — `POST <base-url>/chat/completions` with the standard
  chat-completions body — and reads the response text (including
  text-part content lists) plus `prompt_tokens` / `completion_tokens`
  usage from the response. The API key is read from an environment
  variable named by the caller, never a command-line argument; with no
  variable named, no `Authorization` header is sent, as local servers
  expect. The HTTP call goes through a substitutable transport callable
  (standard-library `urllib` by default). Non-success statuses,
  unreachable endpoints, and malformed responses raise
  `ModelRunnerError`, so the CLI reports them as setup errors (exit 2),
  never as scored regressions.
- The `diff` command accepts `--from-url`/`--from-model`/
  `--from-api-key-env` and `--to-url`/`--to-model`/`--to-api-key-env`
  as alternatives to `--from-command`/`--to-command`, independently per
  side, so a command-driven model can be diffed against a hosted
  endpoint in one run. Giving both styles, a URL without a model name,
  endpoint-only options without a URL, or neither style is a setup
  error (exit 2).
- A runnable HTTP demo in `examples/demo_http_model_server.py`: one
  stand-in endpoint serving both demo models by name (answer tables
  imported from the command demos, so they cannot drift), verified to
  produce the identical report — same flips, same token totals — as the
  command form.
- 14 new tests (55 total): the HTTP runner's request shape, API-key
  handling, error statuses, malformed responses, and a real local HTTP
  server round trip, plus CLI tests running the full demo comparison
  over HTTP and the option-combination setup errors.

## [0.1.0] - 2026-12-11

### Added

- Golden dataset loading from JSON Lines (`dataset` module): each case
  carries a `case_id`, a `prompt`, and at least one expectation —
  `expected_exact_text`, `expected_pattern`, `required_substrings`,
  `forbidden_substrings`, or `expected_json_schema`. Malformed lines,
  duplicate ids, and expectation-free cases are rejected with the line
  number named.
- Deterministic scorers (`scorers` module): exact text (trimmed),
  full-match regular expression, required and forbidden substrings, and
  JSON Schema — one named check per expectation, and a case passes only
  when every check passes.
- A built-in JSON Schema subset validator (`json_schema_validation`
  module) supporting `type`, `required`, `properties`,
  `additionalProperties`, `items`, `enum`, `minimum`, `maximum`,
  `minLength`, `maxLength`, and `pattern`. Unsupported keywords raise an
  error instead of being silently ignored.
- Model runners (`model_runner` module): a callable adapter for library
  use, and a provider-agnostic command runner — the prompt goes to the
  command's standard input, and the response is plain standard output or
  a JSON envelope (`response_text`, `input_token_count`,
  `output_token_count`). Latency is always measured by the runner;
  unknown token counts stay unknown.
- The differ (`differ` module): runs every case against both models,
  classifies flips as regressions (pass → fail) or improvements
  (fail → pass), groups regressions by the check kind that flipped, and
  totals input/output tokens, latency, and — when per-million-token
  prices are supplied — cost for each model.
- The `diff` command (`command_line_interface` module) with `--dataset`,
  `--from-label`/`--from-command`, `--to-label`/`--to-command`,
  `--prices`, `--markdown-report`, `--json-report`, `--fail-on-any-flip`,
  and `--timeout-seconds`. Exit codes: 0 no regressions, 1 regressions
  found, 2 setup errors (a model command failure is a setup error, never
  a scored regression).
- Text, Markdown, and JSON report rendering from one report object.
- A runnable demo in `examples/`: two deterministic stand-in models, a
  five-case golden dataset that produces two regressions (JSON wrapped in
  prose; a code padded with a sentence) and one improvement (label
  casing), and a prices file.
- 41 tests covering the dataset loader, the schema validator, the
  scorers, both runners, the differ, and the CLI end to end against the
  demo.
