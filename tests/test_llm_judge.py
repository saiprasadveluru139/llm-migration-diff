import pytest

from llm_migration_diff.dataset import DatasetCase
from llm_migration_diff.llm_judge import (
    JudgeEvaluationError,
    LlmJudge,
    build_judge_prompt,
    parse_judge_response_text,
)
from llm_migration_diff.model_runner import CallableModelRunner

JUDGED_CASE = DatasetCase(
    case_id="explained-simply",
    prompt="Explain photosynthesis to a ten-year-old.",
    judge_rubric="Simple, accurate, understandable by a child",
    judge_minimum_score=0.7,
)


def judge_returning(reply_text):
    return LlmJudge(CallableModelRunner("judge-model", lambda prompt: reply_text))


def test_the_judge_prompt_carries_the_rubric_prompt_and_response():
    judge_prompt = build_judge_prompt(JUDGED_CASE, "Plants use sunlight to make food.")
    assert "Simple, accurate, understandable by a child" in judge_prompt
    assert "Explain photosynthesis to a ten-year-old." in judge_prompt
    assert "Plants use sunlight to make food." in judge_prompt
    assert "JSON only" in judge_prompt


def test_a_score_at_or_above_the_minimum_passes():
    check_result = judge_returning('{"score": 0.9, "reason": "clear and simple"}').evaluate_response(
        JUDGED_CASE, "Plants use sunlight to make food."
    )
    assert check_result.passed
    assert check_result.check_kind == "llm_judge"
    exactly_at_minimum = judge_returning('{"score": 0.7, "reason": "just enough"}').evaluate_response(
        JUDGED_CASE, "some response"
    )
    assert exactly_at_minimum.passed


def test_a_score_below_the_minimum_fails_with_score_minimum_and_reason():
    check_result = judge_returning('{"score": 0.3, "reason": "too technical for a child"}').evaluate_response(
        JUDGED_CASE, "Photoautotrophic organisms fix carbon."
    )
    assert not check_result.passed
    assert check_result.failure_detail == (
        "judge score 0.30 is below the minimum 0.70: too technical for a child"
    )


def test_parse_accepts_an_integer_score_and_a_missing_reason():
    verdict = parse_judge_response_text('{"score": 1}')
    assert verdict.score == 1.0
    assert verdict.reason == ""


@pytest.mark.parametrize(
    "bad_reply",
    [
        "The response looks good to me.",
        '["score", 0.9]',
        '{"reason": "no score here"}',
        '{"score": "high", "reason": "not numeric"}',
        '{"score": true, "reason": "a boolean is not a score"}',
        '{"score": 1.4, "reason": "out of range"}',
        '{"score": 0.9, "reason": 42}',
    ],
)
def test_unusable_judge_replies_are_judge_errors_not_failed_checks(bad_reply):
    with pytest.raises(JudgeEvaluationError):
        judge_returning(bad_reply).evaluate_response(JUDGED_CASE, "some response")


def test_a_judge_runner_failure_is_a_judge_error():
    def broken_judge(prompt):
        raise RuntimeError("judge is down")

    judge = LlmJudge(CallableModelRunner("judge-model", broken_judge))
    with pytest.raises(JudgeEvaluationError, match="judge is down"):
        judge.evaluate_response(JUDGED_CASE, "some response")


def test_calling_the_judge_for_a_case_without_a_rubric_is_an_error():
    case_without_rubric = DatasetCase(case_id="plain", prompt="p", expected_exact_text="x")
    with pytest.raises(JudgeEvaluationError, match="no judge rubric"):
        judge_returning('{"score": 1, "reason": "unused"}').evaluate_response(
            case_without_rubric, "x"
        )
