# llm-migration-diff

**Run one golden dataset against an old and a new model, and report only what flipped.**

Model providers retire models on their schedule, not yours — and aliases
change behaviour with no deploy at all. The question a migration has to
answer is narrow: *which of the cases that work today break on the new
model, and what do the token, latency, and cost numbers do?*

`llm-migration-diff` is a single-purpose command that answers exactly
that. It is a migration report, not an eval platform: no server, no
dashboard, no dataset UI — one command in CI or in a pull request.

## Install

```bash
pip install llm-migration-diff
```

Requires Python 3.11+. No runtime dependencies.

## Quickstart

A golden dataset is a JSON Lines file — one case per line, with the prompt
and the expectations a good response must meet:

```json
{"case_id": "user-record-json", "prompt": "Return a JSON object for the user Ada Lovelace, age 36, with fields name and age. Reply with JSON only.", "expected_json_schema": {"type": "object", "required": ["name", "age"]}}
{"case_id": "ticket-code-format", "prompt": "Generate a support ticket code like ABC-1234. Reply with the code only.", "expected_pattern": "[A-Z]{3}-[0-9]{4}"}
```

A model is invoked in either of two ways, chosen independently for each
side. The first is any command that reads a prompt on standard input and
writes the response on standard output — a provider CLI, a small script
wrapping an SDK, or a local model server all work the same way:

```bash
llm-migration-diff diff \
  --dataset golden.jsonl \
  --from-label claude-old --from-command "python call_old_model.py" \
  --to-label claude-new   --to-command "python call_new_model.py" \
  --prices model_prices.json \
  --markdown-report migration-report.md
```

The second is an OpenAI-compatible HTTP endpoint, named directly — no
wrapper script, no SDK. The API key is read from the environment variable
you name (never from a command-line argument); omit `--*-api-key-env` for
local servers that need no key:

```bash
export NEW_PROVIDER_API_KEY=...
llm-migration-diff diff \
  --dataset golden.jsonl \
  --from-label claude-old --from-command "python call_old_model.py" \
  --to-label claude-new \
  --to-url https://api.example-provider.com/v1 --to-model claude-new \
  --to-api-key-env NEW_PROVIDER_API_KEY \
  --prices model_prices.json
```

Output (from the bundled demo, two stand-in models in `examples/`):

```text
Migration diff: demo-old-model -> demo-new-model

Cases: 5 (1 pass on both, 1 fail on both, 2 regressions, 1 improvements)
Token, latency, and cost totals across the dataset:
  input tokens: old 88 -> new 88
  output tokens: old 9 -> new 22
  latency: old 163 ms total, 33 ms average -> new 162 ms total, 32 ms average
  cost: old $0.0004 -> new $0.0002

REGRESSIONS (passed on demo-old-model, fail on demo-new-model):
  [json_schema]
    - user-record-json
        json_schema: response is not valid JSON (Expecting value at line 1 column 1)
  [pattern]
    - ticket-code-format
        pattern: response 'Your support ticket code is QRS-4820.' does not fully match pattern '[A-Z]{3}-[0-9]{4}'

IMPROVEMENTS (failed on demo-old-model, pass on demo-new-model):
  - sentiment-label
      was: exact_text: expected exactly 'positive', got 'Positive'
```

(Latency numbers are from a local run and will differ on your machine;
token counts and costs are exact for the demo's reported usage.)

**Exit codes:** `0` when nothing regressed, `1` when at least one case
regressed (or, with `--fail-on-any-flip`, when any case flipped at all),
`2` for setup errors — an unreadable dataset, a bad prices file, or a
model command that failed. A model outage is reported as an error, never
scored as a regression.

Run the demo yourself:

```bash
llm-migration-diff diff \
  --dataset examples/golden_dataset.jsonl \
  --from-label demo-old-model --from-command "python examples/demo_old_model.py" \
  --to-label demo-new-model   --to-command "python examples/demo_new_model.py" \
  --prices examples/model_prices.json
```

The same demo also runs over HTTP. `examples/demo_http_model_server.py`
serves both stand-in models from one endpoint, selected by model name:

```bash
python examples/demo_http_model_server.py --port 8765 &

llm-migration-diff diff \
  --dataset examples/golden_dataset.jsonl \
  --from-label demo-old-model --from-url http://127.0.0.1:8765/v1 --from-model demo-old-model \
  --to-label demo-new-model   --to-url http://127.0.0.1:8765/v1   --to-model demo-new-model \
  --prices examples/model_prices.json
```

Both forms produce the identical report — same flips, same token totals.

## The dataset format

Each line is a JSON object:

| Field | Meaning |
|---|---|
| `case_id` | Unique, human-readable identifier (required). |
| `prompt` | The exact prompt text sent to both models (required unless `conversation_turns` is given). |
| `conversation_turns` | A multi-turn case: at least two user turns, sent in order as one conversation. Mutually exclusive with `prompt`. Text expectations apply to the final turn's answer. |
| `expected_tool_calls` | The exact tool calls the model must make, in order, across the whole case: a list of `{"tool_name": ..., "required_argument_substrings": [...]}` objects. |
| `expected_exact_text` | The response, trimmed, must equal this text. |
| `expected_pattern` | A regular expression the trimmed response must match **in full**. |
| `required_substrings` | Every listed substring must appear in the response. |
| `forbidden_substrings` | No listed substring may appear in the response. |
| `expected_json_schema` | The response must parse as JSON and validate against this schema. |
| `judge_rubric` | A rubric for the optional LLM judge (see below). |
| `judge_minimum_score` | Minimum judge score, 0 to 1, for the judge check to pass (default 0.7). Only with `judge_rubric`. |

A case must declare at least one expectation — a case with none would
pass trivially on both models and hide a dataset mistake. A case passes
only when **every** declared check passes. Duplicate `case_id`s and
malformed lines are rejected with the line number named. Field names
are checked strictly, in cases and in `expected_tool_calls` entries:
an unknown field is rejected with the line, the case, and the field
named, so a misspelled expectation (say `expected_patern`) cannot be
silently dropped while the case passes on its remaining checks.

## The optional LLM judge

Deterministic checks cannot judge whether an explanation is simple, a
summary is faithful, or a reply is polite. For those cases, add a
`judge_rubric` and configure a judge model — any command or
OpenAI-compatible endpoint, invoked exactly like the models under
comparison:

```json
{"case_id": "photosynthesis-for-a-child", "prompt": "Explain photosynthesis to a ten-year-old in one or two simple sentences.", "judge_rubric": "The response explains in plain, simple language that plants use sunlight to make their own food, stays accurate, and is understandable by a ten-year-old child.", "judge_minimum_score": 0.7}
```

```bash
llm-migration-diff diff \
  --dataset golden.jsonl \
  --from-label old-model --from-command "python call_old_model.py" \
  --to-label new-model   --to-command "python call_new_model.py" \
  --judge-label judge-model --judge-command "python call_judge_model.py"
```

The judge is shown the rubric, the original prompt, and the candidate
response, and must reply with JSON only —
`{"score": <0 to 1>, "reason": "<short reason>"}`. A score at or above
the case's minimum passes; below it, the case fails its `llm_judge`
check and the report prints the score, the minimum, and the judge's
reason. Cases without a rubric never call the judge, so a mixed dataset
pays judge cost only where a rubric exists.

The judge demo runs with no key and no cost — the stand-in judge in
`examples/demo_judge_model.py` scores plain, simple wording highly and
dense technical wording low:

```bash
llm-migration-diff diff \
  --dataset examples/golden_dataset_with_judge.jsonl \
  --from-label demo-old-model --from-command "python examples/demo_old_model.py" \
  --to-label demo-new-model   --to-command "python examples/demo_new_model.py" \
  --judge-label demo-judge-model --judge-command "python examples/demo_judge_model.py"
```

It reports one `llm_judge` regression: the new model's photosynthesis
answer is accurate but written for an adult, not a ten-year-old.

Two cautions, stated plainly:

- **Judge scoring is not deterministic.** The same response can score
  differently on a re-run. Use the judge for open-ended quality cases the
  deterministic checks cannot reach, not as a replacement for them.
- **A broken judge is a setup error, never a regression.** A dataset
  with rubrics but no judge configured, an unreachable judge, or a judge
  reply that is not the required JSON all abort the run with exit
  code `2`.

## Multi-turn conversations and tool calls

A migration can break behaviour that only appears over several turns,
or in the actions a model takes rather than the words it returns. Two
dataset fields model that:

- **`conversation_turns`** runs the case as one conversation. The HTTP
  runner sends the real message history on every turn; the command and
  callable runners are stateless, so each later turn is sent as a
  plain-text transcript (`User:`/`Assistant:` lines) ending with the
  new user turn. Token counts and latency are summed across turns
  (unknown if any turn's usage is unknown), and the JSON report carries
  every turn's answer under `response_texts_by_turn`.
- **`expected_tool_calls`** declares the calls the model must make, in
  order, across the whole case. Each entry names a `tool_name` and,
  optionally, `required_argument_substrings` that must appear in that
  call's arguments (structured arguments are serialized to JSON text
  first, so one substring form works for every provider shape). A wrong
  tool, a missing call, an unexpected extra call, or a missing argument
  substring each fail a `tool_call` check, and regressions group under
  `tool_call` in the report like any other failure kind.

Tool calls reach the tool in both invocation styles: a command's JSON
envelope may carry a `tool_calls` list (`{"tool_name": ...,
"arguments": {...}}`), and an HTTP endpoint's response message
`tool_calls` (the OpenAI-compatible `function` shape) are read the same
way.

The runnable demo shows the shape of failure this catches — the new
model returns the same sunny sentence as the old one, but calls the
weather tool with fahrenheit arguments after the user asked for celsius:

```bash
llm-migration-diff diff \
  --dataset examples/golden_dataset_with_tool_calls.jsonl \
  --from-label demo-old-model --from-command "python examples/demo_old_model_with_tools.py" \
  --to-label demo-new-model   --to-command "python examples/demo_new_model_with_tools.py"
```

It exits `1` with one regression grouped under `[tool_call]`; every text
check passes on both models.

### The JSON Schema subset

The schema check uses a small built-in validator, so there is no schema
engine to install. Supported keywords: `type` (`object`, `array`,
`string`, `integer`, `number`, `boolean`, `null` — with JSON semantics,
so booleans are not integers), `required`, `properties`,
`additionalProperties` (`false`, or a schema for undeclared properties),
`items`, `enum`, `minimum`, `maximum`, `minLength`, `maxLength`, and
`pattern` (full match). Any other keyword is an error, not silently
ignored — a dataset never claims a check it did not perform.

## The model command protocol

The command runs once per case. The prompt is written to its standard
input. Two response shapes are understood:

1. **Plain text** — the whole standard output, trimmed, is the response.
   Token counts are then unknown and reported as `unknown`, never
   estimated.
2. **JSON envelope** — if the output parses as a JSON object with a
   `response_text` string, that is the response, and the optional integer
   fields `input_token_count` and `output_token_count` are taken as the
   usage:

   ```json
   {"response_text": "Paris", "input_token_count": 12, "output_token_count": 1}
   ```

   The envelope may also carry a `tool_calls` list — objects with a
   `tool_name` string and an `arguments` value (an object, serialized
   to JSON text, or a string, kept as-is) — which the `tool_call`
   checks compare against a case's `expected_tool_calls`.

Latency is always measured by the tool itself, per case. A non-zero exit
code, a missing command, or a timeout (`--timeout-seconds`, default 120)
aborts the run with exit code `2` and the case named.

## The HTTP endpoint protocol

With `--from-url` / `--to-url`, each prompt is sent as
`POST <base-url>/chat/completions` with the standard chat-completions
body — `{"model": <name>, "messages": [{"role": "user", "content":
<prompt>}]}` — the shape OpenAI, compatible hosted providers, and local
model servers (Ollama, llama.cpp, vLLM, and similar) all expose. The
response text is the first choice's message content (a list of text parts
is joined in order), and the `usage` object's `prompt_tokens` /
`completion_tokens` become the token counts; when the endpoint reports no
usage, the counts stay `unknown`, never estimated. A non-success status,
an unreachable endpoint, or a malformed response aborts the run with exit
code `2`, like a failed model command. When the response message
carries `tool_calls`, they are read as the model's tool calls for the
`tool_call` checks.

## Prices and cost deltas

`--prices` takes a JSON file keyed by the exact `--from-label` /
`--to-label` values:

```json
{
  "claude-old": {"input_price_per_million_tokens": 3.0, "output_price_per_million_tokens": 15.0},
  "claude-new": {"input_price_per_million_tokens": 1.0, "output_price_per_million_tokens": 5.0}
}
```

Costs are computed only when both prices and reported usage exist for a
model; otherwise the report says `unknown`. The tool ships no price
table of its own, so prices can never go stale inside it.

## Reports

The text report prints to standard output. Two more forms render from the
same report object, so they cannot disagree:

- `--markdown-report <path>` — headings and flip lists formatted to paste
  into a pull request or issue.
- `--json-report <path>` — every case, both responses and scores, and all
  totals, for downstream tooling.

## Library use

The differ is also a small Python library:

```python
from llm_migration_diff.dataset import load_dataset
from llm_migration_diff.differ import run_migration_diff
from llm_migration_diff.model_runner import CallableModelRunner

report = run_migration_diff(
    load_dataset("golden.jsonl"),
    CallableModelRunner("old-model", call_old_model),
    CallableModelRunner("new-model", call_new_model),
)
for comparison in report.regressions:
    print(comparison.case.case_id)
```

A callable may return a plain string or a `ModelResponse` when it can
report token usage. `CommandModelRunner` (in `model_runner`) and
`HttpModelRunner` (in `http_model_runner`, for OpenAI-compatible
endpoints) implement the same runner interface the CLI uses. For judged
cases, pass a judge built from any runner:

```python
from llm_migration_diff.llm_judge import LlmJudge

report = run_migration_diff(
    load_dataset("golden.jsonl"),
    CallableModelRunner("old-model", call_old_model),
    CallableModelRunner("new-model", call_new_model),
    judge=LlmJudge(CallableModelRunner("judge-model", call_judge_model)),
)
```

## Stability (1.0)

Version 1.0 declares the stable surface: the golden dataset format,
the command and OpenAI-compatible HTTP model invocation styles (and
the judge's matching styles), the `diff` command with its 0/1/2 exit
codes, the text/Markdown/JSON report forms, and the Python library
API (`load_dataset`, `run_migration_diff`, the three model runners,
and `LlmJudge`). None of these will change incompatibly in 1.x.
There is no behaviour change from 0.4.0 in this release.

## Honest limitations

- **The LLM judge is optional and non-deterministic.** The deterministic
  scorers are the reproducible gate; the judge covers only the cases
  that declare a rubric, and its scores can vary between runs. Pin the
  judge model (and, where the provider allows it, its settings) when you
  need judge results to be as stable as they can be.
- **Stateless runners see transcripts, not native history.** Only the
  HTTP runner sends a real message history; command and callable models
  receive multi-turn cases as plain-text transcripts, which is a
  faithful test of the words but not of a provider's native
  conversation state. Tool results are not fed back to the model —
  a conversation case models the user turns and the calls the model
  makes, not a full agent loop.
- **Cost is only as real as the usage the model reports.** Plain-text
  command responses and endpoints without a `usage` object carry no
  usage, and the tool never guesses token counts.
- The bundled demo models are deterministic stand-ins that exist to show
  the report shape; they are not evidence about any real model.

## Development

```bash
pip install -e ".[dev]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
