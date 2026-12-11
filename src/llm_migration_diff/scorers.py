"""Deterministic scorers: judge one response against one case's expectations.

Every expectation a case declares becomes one named check. A case passes
only when every check passes. Check kinds double as the failure groups in
the migration report: ``exact_text``, ``pattern``, ``required_substring``,
``forbidden_substring``, and ``json_schema``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .dataset import DatasetCase
from .json_schema_validation import JsonSchemaError, validate_value_against_schema

CHECK_KIND_EXACT_TEXT = "exact_text"
CHECK_KIND_PATTERN = "pattern"
CHECK_KIND_REQUIRED_SUBSTRING = "required_substring"
CHECK_KIND_FORBIDDEN_SUBSTRING = "forbidden_substring"
CHECK_KIND_JSON_SCHEMA = "json_schema"
CHECK_KIND_LLM_JUDGE = "llm_judge"


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one named check against one response."""

    check_kind: str
    passed: bool
    failure_detail: str = ""


@dataclass(frozen=True)
class CaseScore:
    """All check outcomes for one case under one model."""

    case_id: str
    check_results: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(check_result.passed for check_result in self.check_results)

    @property
    def failed_check_kinds(self) -> tuple[str, ...]:
        return tuple(
            check_result.check_kind for check_result in self.check_results if not check_result.passed
        )


def score_response(case: DatasetCase, response_text: str) -> CaseScore:
    """Score one model's response text against every expectation of a case."""
    check_results: list[CheckResult] = []

    if case.expected_exact_text is not None:
        actual_text = response_text.strip()
        expected_text = case.expected_exact_text.strip()
        if actual_text == expected_text:
            check_results.append(CheckResult(CHECK_KIND_EXACT_TEXT, True))
        else:
            check_results.append(
                CheckResult(
                    CHECK_KIND_EXACT_TEXT,
                    False,
                    f"expected exactly {expected_text!r}, got {actual_text!r}",
                )
            )

    if case.expected_pattern is not None:
        if re.fullmatch(case.expected_pattern, response_text.strip()) is not None:
            check_results.append(CheckResult(CHECK_KIND_PATTERN, True))
        else:
            check_results.append(
                CheckResult(
                    CHECK_KIND_PATTERN,
                    False,
                    f"response {response_text.strip()!r} does not fully match "
                    f"pattern {case.expected_pattern!r}",
                )
            )

    for required_substring in case.required_substrings:
        if required_substring in response_text:
            check_results.append(CheckResult(CHECK_KIND_REQUIRED_SUBSTRING, True))
        else:
            check_results.append(
                CheckResult(
                    CHECK_KIND_REQUIRED_SUBSTRING,
                    False,
                    f"required substring {required_substring!r} is missing from the response",
                )
            )

    for forbidden_substring in case.forbidden_substrings:
        if forbidden_substring not in response_text:
            check_results.append(CheckResult(CHECK_KIND_FORBIDDEN_SUBSTRING, True))
        else:
            check_results.append(
                CheckResult(
                    CHECK_KIND_FORBIDDEN_SUBSTRING,
                    False,
                    f"forbidden substring {forbidden_substring!r} appears in the response",
                )
            )

    if case.expected_json_schema is not None:
        check_results.append(_score_json_schema_check(case, response_text))

    return CaseScore(case_id=case.case_id, check_results=tuple(check_results))


def _score_json_schema_check(case: DatasetCase, response_text: str) -> CheckResult:
    try:
        parsed_response = json.loads(response_text)
    except json.JSONDecodeError as error:
        return CheckResult(
            CHECK_KIND_JSON_SCHEMA,
            False,
            f"response is not valid JSON ({error.msg} at line {error.lineno} column {error.colno})",
        )
    try:
        problems = validate_value_against_schema(parsed_response, case.expected_json_schema)
    except JsonSchemaError as error:
        return CheckResult(CHECK_KIND_JSON_SCHEMA, False, f"invalid schema in dataset: {error}")
    if problems:
        return CheckResult(CHECK_KIND_JSON_SCHEMA, False, "; ".join(problems))
    return CheckResult(CHECK_KIND_JSON_SCHEMA, True)
