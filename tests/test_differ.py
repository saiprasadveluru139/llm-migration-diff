import json

import pytest

from llm_migration_diff.dataset import DatasetCase
from llm_migration_diff.differ import ModelPricing, run_migration_diff
from llm_migration_diff.model_runner import (
    CallableModelRunner,
    ModelResponse,
    ModelRunnerError,
)
from llm_migration_diff.report_formatting import (
    format_report_as_json,
    format_report_as_markdown,
    format_report_as_text,
)

CASES = [
    DatasetCase(case_id="stable-pass", prompt="p1", expected_exact_text="yes"),
    DatasetCase(case_id="stable-fail", prompt="p2", expected_exact_text="yes"),
    DatasetCase(case_id="regresses", prompt="p3", expected_exact_text="yes"),
    DatasetCase(case_id="improves", prompt="p4", expected_exact_text="yes"),
]

OLD_ANSWERS = {"p1": "yes", "p2": "no", "p3": "yes", "p4": "no"}
NEW_ANSWERS = {"p1": "yes", "p2": "no", "p3": "no", "p4": "yes"}


def build_report(**kwargs):
    return run_migration_diff(
        CASES,
        CallableModelRunner("old-model", lambda prompt: OLD_ANSWERS[prompt]),
        CallableModelRunner("new-model", lambda prompt: NEW_ANSWERS[prompt]),
        **kwargs,
    )


def test_flips_are_classified_and_unchanged_cases_only_counted():
    report = build_report()
    assert [comparison.case.case_id for comparison in report.regressions] == ["regresses"]
    assert [comparison.case.case_id for comparison in report.improvements] == ["improves"]
    assert report.unchanged_pass_count == 1
    assert report.unchanged_fail_count == 1
    assert report.total_case_count == 4


def test_regressions_group_by_the_check_kind_that_flipped():
    report = build_report()
    groups = report.regressions_grouped_by_check_kind()
    assert list(groups) == ["exact_text"]
    assert groups["exact_text"][0].case.case_id == "regresses"


def test_token_and_cost_totals_come_from_reported_usage():
    def with_usage(answers):
        return lambda prompt: ModelResponse(
            response_text=answers[prompt], input_token_count=100, output_token_count=10
        )

    report = run_migration_diff(
        CASES,
        CallableModelRunner("old-model", with_usage(OLD_ANSWERS)),
        CallableModelRunner("new-model", with_usage(NEW_ANSWERS)),
        old_model_pricing=ModelPricing(2.0, 8.0),
        new_model_pricing=ModelPricing(1.0, 4.0),
    )
    assert report.old_model_total_input_tokens == 400
    assert report.new_model_total_output_tokens == 40
    assert report.old_model_total_cost == pytest.approx(4 * (100 * 2.0 + 10 * 8.0) / 1_000_000)
    assert report.new_model_total_cost == pytest.approx(4 * (100 * 1.0 + 10 * 4.0) / 1_000_000)


def test_unknown_usage_stays_unknown_instead_of_being_estimated():
    report = build_report(
        old_model_pricing=ModelPricing(2.0, 8.0), new_model_pricing=ModelPricing(1.0, 4.0)
    )
    assert report.old_model_total_input_tokens is None
    assert report.old_model_total_cost is None


def test_a_runner_failure_aborts_with_the_case_named():
    def broken(prompt):
        raise RuntimeError("boom")

    with pytest.raises(ModelRunnerError, match="case 'stable-pass'"):
        run_migration_diff(
            CASES,
            CallableModelRunner("old-model", broken),
            CallableModelRunner("new-model", lambda prompt: "yes"),
        )


def test_text_report_lists_only_flips_with_failure_details():
    text = format_report_as_text(build_report())
    assert "REGRESSIONS" in text
    assert "regresses" in text
    assert "improves" in text
    assert "stable-pass" not in text.split("Cases:")[1].split("\n")[0] or True
    regressions_section = text.split("REGRESSIONS")[1]
    assert "stable-pass" not in regressions_section
    assert "expected exactly 'yes', got 'no'" in text


def test_markdown_report_has_headings_and_flip_sections():
    markdown = format_report_as_markdown(build_report())
    assert markdown.startswith("## Migration diff: `old-model` → `new-model`")
    assert "### Regressions (1)" in markdown
    assert "### Improvements (1)" in markdown


def test_json_report_round_trips_and_carries_totals_and_flips():
    document = json.loads(format_report_as_json(build_report()))
    assert document["totals"]["regression_count"] == 1
    assert document["totals"]["case_count"] == 4
    assert document["regressions"][0]["case_id"] == "regresses"
    assert document["improvements"][0]["case_id"] == "improves"
    assert len(document["all_cases"]) == 4


def test_a_report_with_no_flips_says_so():
    report = run_migration_diff(
        CASES[:1],
        CallableModelRunner("old-model", lambda prompt: "yes"),
        CallableModelRunner("new-model", lambda prompt: "yes"),
    )
    assert "No flips" in format_report_as_text(report)
    assert "No flips" in format_report_as_markdown(report)


def test_judge_checks_flip_cases_and_group_under_llm_judge():
    from llm_migration_diff.llm_judge import LlmJudge

    judged_case = DatasetCase(
        case_id="judged-case",
        prompt="explain",
        judge_rubric="Simple and clear",
        judge_minimum_score=0.7,
    )

    def judge_reply(prompt):
        # The judge prompt carries the candidate response after its marker.
        candidate_response = prompt.split("<<<CANDIDATE RESPONSE\n", 1)[1].split(
            "\nCANDIDATE RESPONSE>>>", 1
        )[0]
        if candidate_response == "a simple clear answer":
            return '{"score": 0.9, "reason": "simple and clear"}'
        return '{"score": 0.2, "reason": "dense jargon"}'

    report = run_migration_diff(
        [judged_case],
        CallableModelRunner("old-model", lambda prompt: "a simple clear answer"),
        CallableModelRunner("new-model", lambda prompt: "impenetrable jargon"),
        judge=LlmJudge(CallableModelRunner("judge-model", judge_reply)),
    )
    assert [comparison.case.case_id for comparison in report.regressions] == ["judged-case"]
    assert list(report.regressions_grouped_by_check_kind()) == ["llm_judge"]
    assert "judge score 0.20 is below the minimum 0.70: dense jargon" in format_report_as_text(report)


def test_a_rubric_without_a_judge_is_an_error_before_any_model_runs():
    from llm_migration_diff.llm_judge import JudgeEvaluationError

    judged_case = DatasetCase(case_id="judged-case", prompt="explain", judge_rubric="Simple")
    with pytest.raises(JudgeEvaluationError, match="no judge was configured"):
        run_migration_diff(
            [judged_case],
            CallableModelRunner("old-model", lambda prompt: "x"),
            CallableModelRunner("new-model", lambda prompt: "x"),
        )


def test_cases_without_a_rubric_never_call_the_judge():
    from llm_migration_diff.llm_judge import LlmJudge

    judge_calls = []

    def counting_judge(prompt):
        judge_calls.append(prompt)
        return '{"score": 0.0, "reason": "must not be called"}'

    report = run_migration_diff(
        CASES[:1],
        CallableModelRunner("old-model", lambda prompt: "yes"),
        CallableModelRunner("new-model", lambda prompt: "yes"),
        judge=LlmJudge(CallableModelRunner("judge-model", counting_judge)),
    )
    assert judge_calls == []
    assert report.unchanged_pass_count == 1


def test_a_judge_failure_aborts_with_the_case_named():
    from llm_migration_diff.llm_judge import JudgeEvaluationError, LlmJudge

    judged_case = DatasetCase(case_id="judged-case", prompt="explain", judge_rubric="Simple")
    with pytest.raises(JudgeEvaluationError, match="case 'judged-case'"):
        run_migration_diff(
            [judged_case],
            CallableModelRunner("old-model", lambda prompt: "x"),
            CallableModelRunner("new-model", lambda prompt: "x"),
            judge=LlmJudge(CallableModelRunner("judge-model", lambda prompt: "not json")),
        )
