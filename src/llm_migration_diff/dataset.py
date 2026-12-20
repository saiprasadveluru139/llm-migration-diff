"""Loading golden datasets from JSON Lines files.

Each line of a dataset file is one case, a JSON object with these fields:

- ``case_id`` (string, required): a unique, human-readable identifier.
- ``prompt`` (string, required unless ``conversation_turns`` is given):
  the exact prompt text sent to both models.
- ``conversation_turns`` (list of strings, optional): a multi-turn case —
  at least two user turns, sent in order as one conversation (see the
  runners' conversation support). Mutually exclusive with ``prompt``;
  the case's ``prompt`` field then holds the first turn. Text
  expectations apply to the final turn's answer.
- ``expected_tool_calls`` (list of objects, optional): the exact tool
  calls the model must make, in order, across the whole case (all turns
  combined). Each object has ``tool_name`` (string, required) and
  ``required_argument_substrings`` (list of strings, optional): every
  substring must appear in that call's arguments text.
- ``expected_exact_text`` (string, optional): the response must equal this
  text (after surrounding whitespace is trimmed) to pass.
- ``expected_pattern`` (string, optional): a regular expression the response
  must match in full.
- ``required_substrings`` (list of strings, optional): every substring must
  appear in the response.
- ``forbidden_substrings`` (list of strings, optional): no substring may
  appear in the response.
- ``expected_json_schema`` (object, optional): the response must parse as
  JSON and validate against this schema (the supported subset is documented
  in ``json_schema_validation``).
- ``judge_rubric`` (string, optional): a rubric for the optional LLM judge
  (see ``llm_judge``). When a case declares a rubric, a judge must be
  configured for the run — a rubric with no judge is an error, never a
  silently skipped check.
- ``judge_minimum_score`` (number, optional): the minimum judge score,
  between 0 and 1 inclusive, for the case to pass its judge check.
  Defaults to 0.7. Only meaningful together with ``judge_rubric``.

A case must declare at least one expectation; a case with none would pass
trivially on both models and hide a dataset mistake.

Field names are checked strictly: an unknown field in a case (or in an
``expected_tool_calls`` entry) is rejected, naming the line, the case, and
the field. A misspelled expectation name — ``expected_patern`` for
``expected_pattern`` — would otherwise be silently dropped, so a case
could pass a check its author believed was running.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_JUDGE_MINIMUM_SCORE = 0.7

SUPPORTED_CASE_FIELD_NAMES = frozenset(
    {
        "case_id",
        "prompt",
        "conversation_turns",
        "expected_tool_calls",
        "expected_exact_text",
        "expected_pattern",
        "required_substrings",
        "forbidden_substrings",
        "expected_json_schema",
        "judge_rubric",
        "judge_minimum_score",
    }
)

SUPPORTED_EXPECTED_TOOL_CALL_FIELD_NAMES = frozenset(
    {"tool_name", "required_argument_substrings"}
)


class DatasetError(ValueError):
    """Raised when a dataset file cannot be read as a valid golden dataset."""


@dataclass(frozen=True)
class ExpectedToolCall:
    """One tool call a case expects, with substrings its arguments must carry."""

    tool_name: str
    required_argument_substrings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetCase:
    """One golden case: a prompt plus the expectations its response must meet."""

    case_id: str
    prompt: str
    conversation_turns: tuple[str, ...] = ()
    expected_tool_calls: tuple[ExpectedToolCall, ...] = ()
    expected_exact_text: str | None = None
    expected_pattern: str | None = None
    required_substrings: tuple[str, ...] = ()
    forbidden_substrings: tuple[str, ...] = ()
    expected_json_schema: dict | None = field(default=None)
    judge_rubric: str | None = None
    judge_minimum_score: float = DEFAULT_JUDGE_MINIMUM_SCORE

    @property
    def user_turns(self) -> tuple[str, ...]:
        """Every user turn of the case, in order (one for a plain prompt case)."""
        return self.conversation_turns if self.conversation_turns else (self.prompt,)

    def has_any_expectation(self) -> bool:
        return (
            self.expected_exact_text is not None
            or self.expected_pattern is not None
            or bool(self.required_substrings)
            or bool(self.forbidden_substrings)
            or self.expected_json_schema is not None
            or self.judge_rubric is not None
            or bool(self.expected_tool_calls)
        )


def _parse_case(raw_object: object, line_number: int) -> DatasetCase:
    if not isinstance(raw_object, dict):
        raise DatasetError(f"line {line_number}: each case must be a JSON object")
    case_id = raw_object.get("case_id")
    prompt = raw_object.get("prompt")
    if not isinstance(case_id, str) or not case_id.strip():
        raise DatasetError(f"line {line_number}: 'case_id' must be a non-empty string")
    unknown_field_names = sorted(set(raw_object) - SUPPORTED_CASE_FIELD_NAMES)
    if unknown_field_names:
        raise DatasetError(
            f"line {line_number} ({case_id}): unknown field(s) "
            f"{', '.join(repr(field_name) for field_name in unknown_field_names)} — "
            "check for a misspelled field name; supported fields are "
            f"{', '.join(sorted(SUPPORTED_CASE_FIELD_NAMES))}"
        )
    conversation_turns = _parse_conversation_turns(raw_object, line_number, case_id)
    if conversation_turns:
        if prompt is not None:
            raise DatasetError(
                f"line {line_number} ({case_id}): declare either 'prompt' or "
                "'conversation_turns', not both"
            )
        prompt = conversation_turns[0]
    if not isinstance(prompt, str) or not prompt:
        raise DatasetError(f"line {line_number} ({case_id}): 'prompt' must be a non-empty string")

    def optional_string(field_name: str) -> str | None:
        value = raw_object.get(field_name)
        if value is not None and not isinstance(value, str):
            raise DatasetError(f"line {line_number} ({case_id}): '{field_name}' must be a string")
        return value

    def string_list(field_name: str) -> tuple[str, ...]:
        value = raw_object.get(field_name, [])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise DatasetError(
                f"line {line_number} ({case_id}): '{field_name}' must be a list of strings"
            )
        return tuple(value)

    expected_json_schema = raw_object.get("expected_json_schema")
    if expected_json_schema is not None and not isinstance(expected_json_schema, dict):
        raise DatasetError(
            f"line {line_number} ({case_id}): 'expected_json_schema' must be a JSON object"
        )

    judge_rubric = optional_string("judge_rubric")
    if judge_rubric is not None and not judge_rubric.strip():
        raise DatasetError(f"line {line_number} ({case_id}): 'judge_rubric' must not be empty")
    judge_minimum_score = raw_object.get("judge_minimum_score", DEFAULT_JUDGE_MINIMUM_SCORE)
    if isinstance(judge_minimum_score, bool) or not isinstance(
        judge_minimum_score, (int, float)
    ):
        raise DatasetError(
            f"line {line_number} ({case_id}): 'judge_minimum_score' must be a number"
        )
    if not 0.0 <= float(judge_minimum_score) <= 1.0:
        raise DatasetError(
            f"line {line_number} ({case_id}): 'judge_minimum_score' must be between 0 and 1"
        )
    if judge_rubric is None and "judge_minimum_score" in raw_object:
        raise DatasetError(
            f"line {line_number} ({case_id}): 'judge_minimum_score' needs a 'judge_rubric'"
        )

    case = DatasetCase(
        case_id=case_id,
        prompt=prompt,
        conversation_turns=conversation_turns,
        expected_tool_calls=_parse_expected_tool_calls(raw_object, line_number, case_id),
        expected_exact_text=optional_string("expected_exact_text"),
        expected_pattern=optional_string("expected_pattern"),
        required_substrings=string_list("required_substrings"),
        forbidden_substrings=string_list("forbidden_substrings"),
        expected_json_schema=expected_json_schema,
        judge_rubric=judge_rubric,
        judge_minimum_score=float(judge_minimum_score),
    )
    if not case.has_any_expectation():
        raise DatasetError(
            f"line {line_number} ({case_id}): a case must declare at least one expectation "
            "(expected_exact_text, expected_pattern, required_substrings, "
            "forbidden_substrings, expected_json_schema, judge_rubric, "
            "or expected_tool_calls)"
        )
    return case


def load_dataset(dataset_file_path: str | Path) -> list[DatasetCase]:
    """Load and validate every case in a JSON Lines dataset file."""
    path = Path(dataset_file_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise DatasetError(f"cannot read dataset file {path}: {error}") from error
    cases: list[DatasetCase] = []
    seen_case_ids: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw_object = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"line {line_number}: invalid JSON ({error})") from error
        case = _parse_case(raw_object, line_number)
        if case.case_id in seen_case_ids:
            raise DatasetError(f"line {line_number}: duplicate case_id '{case.case_id}'")
        seen_case_ids.add(case.case_id)
        cases.append(case)
    if not cases:
        raise DatasetError(f"dataset file {path} contains no cases")
    return cases


def _parse_conversation_turns(
    raw_object: dict, line_number: int, case_id: object
) -> tuple[str, ...]:
    raw_turns = raw_object.get("conversation_turns")
    if raw_turns is None:
        return ()
    if (
        not isinstance(raw_turns, list)
        or len(raw_turns) < 2
        or not all(isinstance(turn, str) and turn for turn in raw_turns)
    ):
        raise DatasetError(
            f"line {line_number} ({case_id}): 'conversation_turns' must be a list of "
            "at least two non-empty strings"
        )
    return tuple(raw_turns)


def _parse_expected_tool_calls(
    raw_object: dict, line_number: int, case_id: object
) -> tuple[ExpectedToolCall, ...]:
    raw_tool_calls = raw_object.get("expected_tool_calls")
    if raw_tool_calls is None:
        return ()
    if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
        raise DatasetError(
            f"line {line_number} ({case_id}): 'expected_tool_calls' must be a "
            "non-empty list of objects"
        )
    expected_tool_calls: list[ExpectedToolCall] = []
    for raw_tool_call in raw_tool_calls:
        if not isinstance(raw_tool_call, dict):
            raise DatasetError(
                f"line {line_number} ({case_id}): each 'expected_tool_calls' entry "
                "must be a JSON object"
            )
        unknown_tool_call_field_names = sorted(
            set(raw_tool_call) - SUPPORTED_EXPECTED_TOOL_CALL_FIELD_NAMES
        )
        if unknown_tool_call_field_names:
            raise DatasetError(
                f"line {line_number} ({case_id}): an 'expected_tool_calls' entry "
                f"carries unknown field(s) "
                f"{', '.join(repr(field_name) for field_name in unknown_tool_call_field_names)} — "
                "check for a misspelled field name; supported fields are "
                f"{', '.join(sorted(SUPPORTED_EXPECTED_TOOL_CALL_FIELD_NAMES))}"
            )
        tool_name = raw_tool_call.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name.strip():

            raise DatasetError(
                f"line {line_number} ({case_id}): each 'expected_tool_calls' entry "
                "needs a non-empty 'tool_name' string"
            )
        required_argument_substrings = raw_tool_call.get("required_argument_substrings", [])
        if not isinstance(required_argument_substrings, list) or not all(
            isinstance(item, str) for item in required_argument_substrings
        ):
            raise DatasetError(
                f"line {line_number} ({case_id}): 'required_argument_substrings' "
                "must be a list of strings"
            )
        expected_tool_calls.append(
            ExpectedToolCall(
                tool_name=tool_name,
                required_argument_substrings=tuple(required_argument_substrings),
            )
        )
    return tuple(expected_tool_calls)
