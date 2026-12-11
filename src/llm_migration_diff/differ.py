"""The differ: run one dataset against two models and keep only the flips.

A case *flips* when its verdict changes between the old and the new model:

- a **regression** passed on the old model and fails on the new one;
- an **improvement** failed on the old model and passes on the new one.

Cases that pass on both, or fail on both, are counted but not listed —
the report is the list of flips, grouped by the check kind that flipped,
plus the token, latency, and cost deltas across the whole dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

from .dataset import DatasetCase
from .llm_judge import JudgeEvaluationError
from .model_runner import ModelResponse, ModelRunnerError
from .scorers import CaseScore, score_response


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token prices for one model, in US dollars."""

    input_price_per_million_tokens: float
    output_price_per_million_tokens: float

    def cost_of(self, response: ModelResponse) -> float | None:
        """The cost of one response, or None when its usage is unknown."""
        if response.input_token_count is None or response.output_token_count is None:
            return None
        return (
            response.input_token_count * self.input_price_per_million_tokens
            + response.output_token_count * self.output_price_per_million_tokens
        ) / 1_000_000.0


@dataclass(frozen=True)
class CaseComparison:
    """One case scored under both models, with both raw responses."""

    case: DatasetCase
    old_model_response: ModelResponse
    new_model_response: ModelResponse
    old_model_score: CaseScore
    new_model_score: CaseScore

    @property
    def is_regression(self) -> bool:
        return self.old_model_score.passed and not self.new_model_score.passed

    @property
    def is_improvement(self) -> bool:
        return not self.old_model_score.passed and self.new_model_score.passed

    @property
    def is_flip(self) -> bool:
        return self.is_regression or self.is_improvement


@dataclass(frozen=True)
class MigrationDiffReport:
    """The full comparison: every case, the flips, and the run totals."""

    old_model_label: str
    new_model_label: str
    case_comparisons: tuple[CaseComparison, ...]
    old_model_pricing: ModelPricing | None = None
    new_model_pricing: ModelPricing | None = None

    @property
    def regressions(self) -> tuple[CaseComparison, ...]:
        return tuple(comparison for comparison in self.case_comparisons if comparison.is_regression)

    @property
    def improvements(self) -> tuple[CaseComparison, ...]:
        return tuple(comparison for comparison in self.case_comparisons if comparison.is_improvement)

    @property
    def unchanged_pass_count(self) -> int:
        return sum(
            1
            for comparison in self.case_comparisons
            if comparison.old_model_score.passed and comparison.new_model_score.passed
        )

    @property
    def unchanged_fail_count(self) -> int:
        return sum(
            1
            for comparison in self.case_comparisons
            if not comparison.old_model_score.passed and not comparison.new_model_score.passed
        )

    @property
    def total_case_count(self) -> int:
        return len(self.case_comparisons)

    def regressions_grouped_by_check_kind(self) -> dict[str, list[CaseComparison]]:
        """Group regressions by the check kinds that failed only on the new model."""
        groups: dict[str, list[CaseComparison]] = {}
        for comparison in self.regressions:
            for check_kind in comparison.new_model_score.failed_check_kinds:
                groups.setdefault(check_kind, []).append(comparison)
        return groups

    def _sum_optional(self, values: list[int | None]) -> int | None:
        if any(value is None for value in values):
            return None
        return sum(value for value in values if value is not None)

    @property
    def old_model_total_input_tokens(self) -> int | None:
        return self._sum_optional(
            [comparison.old_model_response.input_token_count for comparison in self.case_comparisons]
        )

    @property
    def new_model_total_input_tokens(self) -> int | None:
        return self._sum_optional(
            [comparison.new_model_response.input_token_count for comparison in self.case_comparisons]
        )

    @property
    def old_model_total_output_tokens(self) -> int | None:
        return self._sum_optional(
            [comparison.old_model_response.output_token_count for comparison in self.case_comparisons]
        )

    @property
    def new_model_total_output_tokens(self) -> int | None:
        return self._sum_optional(
            [comparison.new_model_response.output_token_count for comparison in self.case_comparisons]
        )

    @property
    def old_model_total_latency_milliseconds(self) -> float:
        return sum(
            comparison.old_model_response.latency_milliseconds
            for comparison in self.case_comparisons
        )

    @property
    def new_model_total_latency_milliseconds(self) -> float:
        return sum(
            comparison.new_model_response.latency_milliseconds
            for comparison in self.case_comparisons
        )

    def _total_cost(self, pricing: ModelPricing | None, side: str) -> float | None:
        if pricing is None:
            return None
        total = 0.0
        for comparison in self.case_comparisons:
            response = (
                comparison.old_model_response if side == "old" else comparison.new_model_response
            )
            response_cost = pricing.cost_of(response)
            if response_cost is None:
                return None
            total += response_cost
        return total

    @property
    def old_model_total_cost(self) -> float | None:
        return self._total_cost(self.old_model_pricing, "old")

    @property
    def new_model_total_cost(self) -> float | None:
        return self._total_cost(self.new_model_pricing, "new")


def run_migration_diff(
    cases: list[DatasetCase],
    old_model_runner,
    new_model_runner,
    old_model_pricing: ModelPricing | None = None,
    new_model_pricing: ModelPricing | None = None,
    judge=None,
) -> MigrationDiffReport:
    """Run every case against both runners and build the comparison report.

    A runner failure aborts the run with a :class:`ModelRunnerError` naming
    the model and the case, rather than scoring a missing response as a
    failure — an outage is not a regression.

    A case with ``conversation_turns`` is run as one conversation (the
    runner's ``run_conversation`` when it provides one; otherwise the
    turns are sent as transcript prompts through ``run_prompt``, the
    same fallback the built-in stateless runners use). Text expectations
    and the judge see the final turn's answer; tool-call expectations
    see every turn's calls combined.

    When a case declares a judge rubric, ``judge`` (an
    :class:`~llm_migration_diff.llm_judge.LlmJudge`) must be given: its
    verdict becomes one more check on both models' scores. A rubric with
    no judge is an error before any model runs, and a judge failure aborts
    the run the same way a runner failure does. Cases without a rubric
    never call the judge.
    """
    if judge is None and any(case.judge_rubric is not None for case in cases):
        raise JudgeEvaluationError(
            "the dataset declares judge rubrics but no judge was configured: "
            "pass a judge to run_migration_diff or the --judge-* options to the CLI"
        )
    case_comparisons: list[CaseComparison] = []
    for case in cases:
        try:
            old_model_response = _run_case_against_model(old_model_runner, case)
        except ModelRunnerError as error:
            raise ModelRunnerError(f"case '{case.case_id}': {error}") from error
        try:
            new_model_response = _run_case_against_model(new_model_runner, case)
        except ModelRunnerError as error:
            raise ModelRunnerError(f"case '{case.case_id}': {error}") from error
        old_model_score = score_response(
            case, old_model_response.response_text, old_model_response.tool_calls
        )
        new_model_score = score_response(
            case, new_model_response.response_text, new_model_response.tool_calls
        )
        if case.judge_rubric is not None:
            try:
                old_model_score = CaseScore(
                    case_id=case.case_id,
                    check_results=old_model_score.check_results
                    + (judge.evaluate_response(case, old_model_response.response_text),),
                )
                new_model_score = CaseScore(
                    case_id=case.case_id,
                    check_results=new_model_score.check_results
                    + (judge.evaluate_response(case, new_model_response.response_text),),
                )
            except JudgeEvaluationError as error:
                raise JudgeEvaluationError(f"case '{case.case_id}': {error}") from error
        case_comparisons.append(
            CaseComparison(
                case=case,
                old_model_response=old_model_response,
                new_model_response=new_model_response,
                old_model_score=old_model_score,
                new_model_score=new_model_score,
            )
        )
    return MigrationDiffReport(
        old_model_label=old_model_runner.model_label,
        new_model_label=new_model_runner.model_label,
        case_comparisons=tuple(case_comparisons),
        old_model_pricing=old_model_pricing,
        new_model_pricing=new_model_pricing,
    )


def _run_case_against_model(model_runner, case: DatasetCase) -> ModelResponse:
    """Run one case: a conversation for multi-turn cases, else one prompt."""
    if len(case.user_turns) == 1:
        return model_runner.run_prompt(case.prompt)
    run_conversation = getattr(model_runner, "run_conversation", None)
    if run_conversation is not None:
        return run_conversation(case.user_turns)
    from .model_runner import run_conversation_through_single_prompts

    return run_conversation_through_single_prompts(model_runner.run_prompt, case.user_turns)
