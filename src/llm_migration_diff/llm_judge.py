"""The optional LLM judge: score open-ended responses against a rubric.

Deterministic scorers cannot judge whether an explanation is simple,
helpful, or polite. A case may therefore declare a ``judge_rubric`` (and
an optional ``judge_minimum_score``, default 0.7): the judge model is
shown the original prompt, the candidate response, and the rubric, and
must reply with JSON only — ``{"score": <number from 0 to 1>, "reason":
"<short reason>"}``. The case passes its judge check when the score
reaches the minimum.

The judge is any model runner — a command, a callable, or an HTTP
endpoint — so it follows exactly the same invocation rules as the models
under comparison, and its cost and latency are the caller's to control by
choosing the judge model. Judge scoring is NOT deterministic: the same
response can score differently on a re-run. That is why the judge is
opt-in per case, and why a judge failure (an unreachable judge, or a
reply that is not the required JSON) aborts the run as a setup error
instead of being scored as a regression — a broken judge is not evidence
about the model under comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .dataset import DatasetCase
from .model_runner import ModelRunnerError
from .scorers import CHECK_KIND_LLM_JUDGE, CheckResult

CANDIDATE_RESPONSE_START_MARKER = "<<<CANDIDATE RESPONSE"
CANDIDATE_RESPONSE_END_MARKER = "CANDIDATE RESPONSE>>>"


class JudgeEvaluationError(RuntimeError):
    """Raised when the judge cannot produce a usable verdict."""


@dataclass(frozen=True)
class JudgeVerdict:
    """One judge verdict: a score from 0 to 1 and the judge's reason."""

    score: float
    reason: str = ""


def build_judge_prompt(case: DatasetCase, candidate_response_text: str) -> str:
    """Build the exact prompt sent to the judge for one case and response."""
    return (
        "You are evaluating a language model's response against a rubric.\n"
        "\n"
        f"Rubric: {case.judge_rubric}\n"
        "\n"
        f"Original prompt: {case.prompt}\n"
        "\n"
        f"{CANDIDATE_RESPONSE_START_MARKER}\n"
        f"{candidate_response_text}\n"
        f"{CANDIDATE_RESPONSE_END_MARKER}\n"
        "\n"
        "Score the candidate response from 0 to 1 against the rubric only: "
        "1 means it fully meets the rubric, 0 means it does not meet it at all.\n"
        'Reply with JSON only, in exactly this shape: '
        '{"score": <number from 0 to 1>, "reason": "<short reason>"}\n'
        "Do not include any text outside the JSON object."
    )


def parse_judge_response_text(response_text: str) -> JudgeVerdict:
    """Parse a judge reply, which must be the required JSON object only."""
    stripped_response_text = response_text.strip()
    try:
        parsed_response = json.loads(stripped_response_text)
    except json.JSONDecodeError as error:
        raise JudgeEvaluationError(
            f"the judge reply is not valid JSON ({error.msg} at line {error.lineno} "
            f"column {error.colno}): {stripped_response_text[:200]!r}"
        ) from error
    if not isinstance(parsed_response, dict):
        raise JudgeEvaluationError("the judge reply must be a JSON object")
    score = parsed_response.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise JudgeEvaluationError("the judge reply must carry a numeric 'score'")
    if not 0.0 <= float(score) <= 1.0:
        raise JudgeEvaluationError(
            f"the judge score {score} is outside the range 0 to 1"
        )
    reason = parsed_response.get("reason", "")
    if not isinstance(reason, str):
        raise JudgeEvaluationError("the judge reply's 'reason' must be a string")
    return JudgeVerdict(score=float(score), reason=reason)


class LlmJudge:
    """Score responses with one judge model runner."""

    def __init__(self, judge_model_runner):
        self.judge_model_runner = judge_model_runner

    @property
    def judge_model_label(self) -> str:
        return self.judge_model_runner.model_label

    def evaluate_response(self, case: DatasetCase, candidate_response_text: str) -> CheckResult:
        """Run the judge for one response and turn its verdict into a check."""
        if case.judge_rubric is None:
            raise JudgeEvaluationError(
                f"case '{case.case_id}': the judge was called for a case with no judge rubric"
            )
        judge_prompt = build_judge_prompt(case, candidate_response_text)
        try:
            judge_response = self.judge_model_runner.run_prompt(judge_prompt)
        except ModelRunnerError as error:
            raise JudgeEvaluationError(str(error)) from error
        verdict = parse_judge_response_text(judge_response.response_text)
        if verdict.score >= case.judge_minimum_score:
            return CheckResult(CHECK_KIND_LLM_JUDGE, True)
        reason_suffix = f": {verdict.reason}" if verdict.reason else ""
        return CheckResult(
            CHECK_KIND_LLM_JUDGE,
            False,
            f"judge score {verdict.score:.2f} is below the minimum "
            f"{case.judge_minimum_score:.2f}{reason_suffix}",
        )
