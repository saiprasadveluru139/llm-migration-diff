"""Render a migration diff report as text, Markdown, or JSON.

The text form is for the terminal and CI logs; the Markdown form is made
to be pasted into a pull request or issue; the JSON form carries every
field for downstream tooling. All three render the same report object, so
they cannot disagree.
"""

from __future__ import annotations

import json

from .differ import CaseComparison, MigrationDiffReport


def _format_token_total(total: int | None) -> str:
    return "unknown" if total is None else f"{total:,}"


def _format_cost_total(total: float | None) -> str:
    return "unknown" if total is None else f"${total:.4f}"


def _format_latency_total(total_milliseconds: float, case_count: int) -> str:
    average = total_milliseconds / case_count if case_count else 0.0
    return f"{total_milliseconds:,.0f} ms total, {average:,.0f} ms average"


def _delta_line(label: str, old_value: str, new_value: str) -> str:
    return f"  {label}: old {old_value} -> new {new_value}"


def _summary_lines(report: MigrationDiffReport) -> list[str]:
    return [
        f"Cases: {report.total_case_count} "
        f"({report.unchanged_pass_count} pass on both, "
        f"{report.unchanged_fail_count} fail on both, "
        f"{len(report.regressions)} regressions, "
        f"{len(report.improvements)} improvements)",
        "Token, latency, and cost totals across the dataset:",
        _delta_line(
            "input tokens",
            _format_token_total(report.old_model_total_input_tokens),
            _format_token_total(report.new_model_total_input_tokens),
        ),
        _delta_line(
            "output tokens",
            _format_token_total(report.old_model_total_output_tokens),
            _format_token_total(report.new_model_total_output_tokens),
        ),
        _delta_line(
            "latency",
            _format_latency_total(report.old_model_total_latency_milliseconds, report.total_case_count),
            _format_latency_total(report.new_model_total_latency_milliseconds, report.total_case_count),
        ),
        _delta_line(
            "cost",
            _format_cost_total(report.old_model_total_cost),
            _format_cost_total(report.new_model_total_cost),
        ),
    ]


def _failed_check_details(comparison: CaseComparison, side: str) -> list[str]:
    score = comparison.new_model_score if side == "new" else comparison.old_model_score
    return [
        f"{check_result.check_kind}: {check_result.failure_detail}"
        for check_result in score.check_results
        if not check_result.passed
    ]


def format_report_as_text(report: MigrationDiffReport) -> str:
    lines = [
        f"Migration diff: {report.old_model_label} -> {report.new_model_label}",
        "",
        *_summary_lines(report),
    ]
    if report.regressions:
        lines.append("")
        lines.append(f"REGRESSIONS (passed on {report.old_model_label}, fail on {report.new_model_label}):")
        for check_kind, comparisons in sorted(report.regressions_grouped_by_check_kind().items()):
            lines.append(f"  [{check_kind}]")
            for comparison in comparisons:
                lines.append(f"    - {comparison.case.case_id}")
                for detail in _failed_check_details(comparison, "new"):
                    if detail.startswith(check_kind + ":"):
                        lines.append(f"        {detail}")
    if report.improvements:
        lines.append("")
        lines.append(f"IMPROVEMENTS (failed on {report.old_model_label}, pass on {report.new_model_label}):")
        for comparison in report.improvements:
            lines.append(f"  - {comparison.case.case_id}")
            for detail in _failed_check_details(comparison, "old"):
                lines.append(f"      was: {detail}")
    if not report.regressions and not report.improvements:
        lines.append("")
        lines.append("No flips: every case kept its verdict.")
    return "\n".join(lines) + "\n"


def format_report_as_markdown(report: MigrationDiffReport) -> str:
    lines = [
        f"## Migration diff: `{report.old_model_label}` → `{report.new_model_label}`",
        "",
        *_summary_lines(report),
        "",
    ]
    if report.regressions:
        lines.append(f"### Regressions ({len(report.regressions)})")
        lines.append("")
        for check_kind, comparisons in sorted(report.regressions_grouped_by_check_kind().items()):
            lines.append(f"**{check_kind}**")
            lines.append("")
            for comparison in comparisons:
                lines.append(f"- `{comparison.case.case_id}`")
                for detail in _failed_check_details(comparison, "new"):
                    if detail.startswith(check_kind + ":"):
                        lines.append(f"  - {detail}")
            lines.append("")
    if report.improvements:
        lines.append(f"### Improvements ({len(report.improvements)})")
        lines.append("")
        for comparison in report.improvements:
            lines.append(f"- `{comparison.case.case_id}`")
            for detail in _failed_check_details(comparison, "old"):
                lines.append(f"  - was: {detail}")
        lines.append("")
    if not report.regressions and not report.improvements:
        lines.append("No flips: every case kept its verdict.")
        lines.append("")
    return "\n".join(lines)


def _comparison_as_dictionary(comparison: CaseComparison) -> dict:
    def score_as_dictionary(score) -> dict:
        return {
            "passed": score.passed,
            "checks": [
                {
                    "check_kind": check_result.check_kind,
                    "passed": check_result.passed,
                    "failure_detail": check_result.failure_detail,
                }
                for check_result in score.check_results
            ],
        }

    def response_as_dictionary(response) -> dict:
        return {
            "response_text": response.response_text,
            "input_token_count": response.input_token_count,
            "output_token_count": response.output_token_count,
            "latency_milliseconds": response.latency_milliseconds,
            "tool_calls": [
                {
                    "tool_name": tool_call.tool_name,
                    "arguments_text": tool_call.arguments_text,
                }
                for tool_call in response.tool_calls
            ],
            "response_texts_by_turn": list(response.response_texts_by_turn),
        }

    return {
        "case_id": comparison.case.case_id,
        "prompt": comparison.case.prompt,
        "conversation_turns": list(comparison.case.conversation_turns),
        "is_regression": comparison.is_regression,
        "is_improvement": comparison.is_improvement,
        "old_model": {
            "response": response_as_dictionary(comparison.old_model_response),
            "score": score_as_dictionary(comparison.old_model_score),
        },
        "new_model": {
            "response": response_as_dictionary(comparison.new_model_response),
            "score": score_as_dictionary(comparison.new_model_score),
        },
    }


def format_report_as_json(report: MigrationDiffReport) -> str:
    document = {
        "old_model_label": report.old_model_label,
        "new_model_label": report.new_model_label,
        "totals": {
            "case_count": report.total_case_count,
            "unchanged_pass_count": report.unchanged_pass_count,
            "unchanged_fail_count": report.unchanged_fail_count,
            "regression_count": len(report.regressions),
            "improvement_count": len(report.improvements),
            "old_model_total_input_tokens": report.old_model_total_input_tokens,
            "new_model_total_input_tokens": report.new_model_total_input_tokens,
            "old_model_total_output_tokens": report.old_model_total_output_tokens,
            "new_model_total_output_tokens": report.new_model_total_output_tokens,
            "old_model_total_latency_milliseconds": report.old_model_total_latency_milliseconds,
            "new_model_total_latency_milliseconds": report.new_model_total_latency_milliseconds,
            "old_model_total_cost_usd": report.old_model_total_cost,
            "new_model_total_cost_usd": report.new_model_total_cost,
        },
        "regressions": [_comparison_as_dictionary(comparison) for comparison in report.regressions],
        "improvements": [_comparison_as_dictionary(comparison) for comparison in report.improvements],
        "all_cases": [_comparison_as_dictionary(comparison) for comparison in report.case_comparisons],
    }
    return json.dumps(document, indent=2) + "\n"
