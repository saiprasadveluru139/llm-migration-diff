# Changelog

All notable changes to this project are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/).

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
