"""Loading golden datasets from JSON Lines files.

Each line of a dataset file is one case, a JSON object with these fields:

- ``case_id`` (string, required): a unique, human-readable identifier.
- ``prompt`` (string, required): the exact prompt text sent to both models.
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
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_JUDGE_MINIMUM_SCORE = 0.7


class DatasetError(ValueError):
    """Raised when a dataset file cannot be read as a valid golden dataset."""


@dataclass(frozen=True)
class DatasetCase:
    """One golden case: a prompt plus the expectations its response must meet."""

    case_id: str
    prompt: str
    expected_exact_text: str | None = None
    expected_pattern: str | None = None
    required_substrings: tuple[str, ...] = ()
    forbidden_substrings: tuple[str, ...] = ()
    expected_json_schema: dict | None = field(default=None)
    judge_rubric: str | None = None
    judge_minimum_score: float = DEFAULT_JUDGE_MINIMUM_SCORE

    def has_any_expectation(self) -> bool:
        return (
            self.expected_exact_text is not None
            or self.expected_pattern is not None
            or bool(self.required_substrings)
            or bool(self.forbidden_substrings)
            or self.expected_json_schema is not None
            or self.judge_rubric is not None
        )


def _parse_case(raw_object: object, line_number: int) -> DatasetCase:
    if not isinstance(raw_object, dict):
        raise DatasetError(f"line {line_number}: each case must be a JSON object")
    case_id = raw_object.get("case_id")
    prompt = raw_object.get("prompt")
    if not isinstance(case_id, str) or not case_id.strip():
        raise DatasetError(f"line {line_number}: 'case_id' must be a non-empty string")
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
            "forbidden_substrings, expected_json_schema, or judge_rubric)"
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
