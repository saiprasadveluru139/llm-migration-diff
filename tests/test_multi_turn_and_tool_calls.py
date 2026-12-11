import json

import pytest

from llm_migration_diff.dataset import DatasetError, load_dataset
from llm_migration_diff.differ import run_migration_diff
from llm_migration_diff.model_runner import CallableModelRunner, ModelResponse, ToolCall
from llm_migration_diff.report_formatting import format_report_as_json, format_report_as_text
from llm_migration_diff.scorers import score_response
from llm_migration_diff.dataset import DatasetCase, ExpectedToolCall


def _write_dataset(tmp_path, lines):
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dataset_path


def test_dataset_loads_conversation_turns_and_expected_tool_calls(tmp_path):
    dataset_path = _write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "weather-conversation",
                    "conversation_turns": ["Weather in Paris?", "And in celsius, please."],
                    "expected_tool_calls": [
                        {
                            "tool_name": "get_weather",
                            "required_argument_substrings": ['"city": "Paris"', "celsius"],
                        }
                    ],
                    "required_substrings": ["sunny"],
                }
            )
        ],
    )
    (case,) = load_dataset(dataset_path)
    assert case.prompt == "Weather in Paris?"
    assert case.user_turns == ("Weather in Paris?", "And in celsius, please.")
    assert case.expected_tool_calls[0].tool_name == "get_weather"
    assert case.expected_tool_calls[0].required_argument_substrings == (
        '"city": "Paris"',
        "celsius",
    )


def test_dataset_rejects_prompt_and_conversation_turns_together(tmp_path):
    dataset_path = _write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "both",
                    "prompt": "one",
                    "conversation_turns": ["one", "two"],
                    "expected_exact_text": "x",
                }
            )
        ],
    )
    with pytest.raises(DatasetError, match="not both"):
        load_dataset(dataset_path)


def test_dataset_rejects_a_single_conversation_turn(tmp_path):
    dataset_path = _write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "one-turn",
                    "conversation_turns": ["only"],
                    "expected_exact_text": "x",
                }
            )
        ],
    )
    with pytest.raises(DatasetError, match="at least two"):
        load_dataset(dataset_path)


def test_dataset_rejects_an_expected_tool_call_without_a_name(tmp_path):
    dataset_path = _write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "nameless",
                    "prompt": "go",
                    "expected_tool_calls": [{"required_argument_substrings": []}],
                }
            )
        ],
    )
    with pytest.raises(DatasetError, match="tool_name"):
        load_dataset(dataset_path)


def test_a_tool_call_expectation_alone_counts_as_an_expectation(tmp_path):
    dataset_path = _write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "tools-only",
                    "prompt": "go",
                    "expected_tool_calls": [{"tool_name": "search"}],
                }
            )
        ],
    )
    (case,) = load_dataset(dataset_path)
    assert case.has_any_expectation()


def _tool_case():
    return DatasetCase(
        case_id="weather",
        prompt="Weather in Paris, in celsius?",
        expected_tool_calls=(
            ExpectedToolCall(
                tool_name="get_weather",
                required_argument_substrings=('"city": "Paris"', "celsius"),
            ),
        ),
    )


def test_tool_call_check_passes_on_the_right_call_with_the_right_arguments():
    score = score_response(
        _tool_case(),
        "It is sunny.",
        (ToolCall("get_weather", '{"city": "Paris", "units": "celsius"}'),),
    )
    assert score.passed


def test_tool_call_check_fails_on_the_wrong_tool():
    score = score_response(_tool_case(), "It is sunny.", (ToolCall("get_time", "{}"),))
    assert not score.passed
    assert score.failed_check_kinds == ("tool_call",)
    assert "get_weather" in score.check_results[0].failure_detail


def test_tool_call_check_fails_when_arguments_miss_a_required_substring():
    score = score_response(
        _tool_case(),
        "It is sunny.",
        (ToolCall("get_weather", '{"city": "Paris", "units": "fahrenheit"}'),),
    )
    assert not score.passed
    assert "celsius" in score.check_results[0].failure_detail


def test_tool_call_check_fails_on_a_missing_call_and_on_an_extra_call():
    missing = score_response(_tool_case(), "It is sunny.", ())
    assert not missing.passed
    assert "only 0 tool call" in missing.check_results[0].failure_detail
    extra = score_response(
        _tool_case(),
        "It is sunny.",
        (
            ToolCall("get_weather", '{"city": "Paris", "units": "celsius"}'),
            ToolCall("get_time", "{}"),
        ),
    )
    assert not extra.passed
    assert "unexpected extra call" in extra.check_results[-1].failure_detail


def test_multi_turn_tool_call_regression_flows_through_the_differ():
    case = DatasetCase(
        case_id="weather-conversation",
        prompt="Weather in Paris?",
        conversation_turns=("Weather in Paris?", "And in celsius, please."),
        required_substrings=("sunny",),
        expected_tool_calls=(
            ExpectedToolCall(
                tool_name="get_weather",
                required_argument_substrings=('"city": "Paris"', "celsius"),
            ),
        ),
    )

    def old_model(prompt):
        if "celsius" in prompt:
            return ModelResponse(
                response_text="It is sunny and 24 degrees.",
                tool_calls=(
                    ToolCall("get_weather", '{"city": "Paris", "units": "celsius"}'),
                ),
            )
        return "Which city?"

    def new_model(prompt):
        if "celsius" in prompt:
            return ModelResponse(
                response_text="It is sunny and 75 degrees.",
                tool_calls=(
                    ToolCall("get_weather", '{"city": "Paris", "units": "fahrenheit"}'),
                ),
            )
        return "Which city?"

    report = run_migration_diff(
        [case],
        CallableModelRunner("old-model", old_model),
        CallableModelRunner("new-model", new_model),
    )
    assert [comparison.case.case_id for comparison in report.regressions] == [
        "weather-conversation"
    ]
    groups = report.regressions_grouped_by_check_kind()
    assert list(groups) == ["tool_call"]
    text = format_report_as_text(report)
    assert "[tool_call]" in text
    document = json.loads(format_report_as_json(report))
    (comparison_document,) = document["all_cases"]
    assert comparison_document["conversation_turns"] == [
        "Weather in Paris?",
        "And in celsius, please.",
    ]
    assert comparison_document["old_model"]["response"]["tool_calls"] == [
        {
            "tool_name": "get_weather",
            "arguments_text": '{"city": "Paris", "units": "celsius"}',
        }
    ]
    assert comparison_document["old_model"]["response"]["response_texts_by_turn"] == [
        "Which city?",
        "It is sunny and 24 degrees.",
    ]


def test_multi_turn_case_works_with_a_runner_that_only_has_run_prompt():
    case = DatasetCase(
        case_id="two-turn",
        prompt="My name is Ada.",
        conversation_turns=("My name is Ada.", "What is my name?"),
        expected_exact_text="Ada",
    )

    class PromptOnlyRunner:
        model_label = "prompt-only"

        def run_prompt(self, prompt):
            return ModelResponse(response_text="Ada" if "What is my name" in prompt else "Nice to meet you.")

    report = run_migration_diff([case], PromptOnlyRunner(), PromptOnlyRunner())
    assert report.unchanged_pass_count == 1
    comparison = report.case_comparisons[0]
    assert comparison.old_model_response.response_texts_by_turn == ("Nice to meet you.", "Ada")
