import json

import pytest

from llm_migration_diff.dataset import DatasetError, load_dataset


def write_dataset(tmp_path, lines):
    dataset_path = tmp_path / "golden.jsonl"
    dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dataset_path


def test_loads_a_case_with_every_expectation_kind(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "full-case",
                    "prompt": "Say hello",
                    "expected_exact_text": "hello",
                    "expected_pattern": "h.*o",
                    "required_substrings": ["ell"],
                    "forbidden_substrings": ["bye"],
                    "expected_json_schema": {"type": "object"},
                }
            )
        ],
    )
    cases = load_dataset(dataset_path)
    assert len(cases) == 1
    case = cases[0]
    assert case.case_id == "full-case"
    assert case.required_substrings == ("ell",)
    assert case.expected_json_schema == {"type": "object"}


def test_blank_lines_are_skipped(tmp_path):
    dataset_path = write_dataset(
        tmp_path, ["", json.dumps({"case_id": "a", "prompt": "p", "expected_exact_text": "x"}), "  "]
    )
    assert [case.case_id for case in load_dataset(dataset_path)] == ["a"]


def test_a_case_without_any_expectation_is_rejected(tmp_path):
    dataset_path = write_dataset(tmp_path, [json.dumps({"case_id": "a", "prompt": "p"})])
    with pytest.raises(DatasetError, match="at least one expectation"):
        load_dataset(dataset_path)


def test_duplicate_case_ids_are_rejected(tmp_path):
    line = json.dumps({"case_id": "a", "prompt": "p", "expected_exact_text": "x"})
    dataset_path = write_dataset(tmp_path, [line, line])
    with pytest.raises(DatasetError, match="duplicate case_id"):
        load_dataset(dataset_path)


def test_invalid_json_line_is_rejected_with_its_line_number(tmp_path):
    dataset_path = write_dataset(tmp_path, ["{not json"])
    with pytest.raises(DatasetError, match="line 1: invalid JSON"):
        load_dataset(dataset_path)


def test_missing_file_is_a_dataset_error(tmp_path):
    with pytest.raises(DatasetError, match="cannot read dataset file"):
        load_dataset(tmp_path / "does-not-exist.jsonl")


def test_an_empty_file_is_rejected(tmp_path):
    dataset_path = write_dataset(tmp_path, [])
    with pytest.raises(DatasetError, match="contains no cases"):
        load_dataset(dataset_path)


def test_a_judge_rubric_alone_counts_as_an_expectation(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [json.dumps({"case_id": "judged", "prompt": "Explain it simply", "judge_rubric": "Simple and accurate"})],
    )
    case = load_dataset(dataset_path)[0]
    assert case.judge_rubric == "Simple and accurate"
    assert case.judge_minimum_score == 0.7


def test_judge_minimum_score_is_loaded(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [json.dumps({"case_id": "judged", "prompt": "p", "judge_rubric": "Good", "judge_minimum_score": 0.5})],
    )
    assert load_dataset(dataset_path)[0].judge_minimum_score == 0.5


def test_judge_minimum_score_out_of_range_is_rejected(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [json.dumps({"case_id": "judged", "prompt": "p", "judge_rubric": "Good", "judge_minimum_score": 1.5})],
    )
    with pytest.raises(DatasetError, match="between 0 and 1"):
        load_dataset(dataset_path)


def test_judge_minimum_score_without_a_rubric_is_rejected(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [json.dumps({"case_id": "a", "prompt": "p", "expected_exact_text": "x", "judge_minimum_score": 0.5})],
    )
    with pytest.raises(DatasetError, match="needs a 'judge_rubric'"):
        load_dataset(dataset_path)


def test_a_misspelled_expectation_field_is_rejected_instead_of_silently_dropped(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "a",
                    "prompt": "p",
                    "expected_exact_text": "x",
                    "expected_patern": "[A-Z]+",
                }
            )
        ],
    )
    with pytest.raises(DatasetError, match="unknown field.*'expected_patern'"):
        load_dataset(dataset_path)


def test_an_unknown_field_is_rejected_even_when_it_is_the_only_extra(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [json.dumps({"case_id": "a", "prompt": "p", "expected_exact_text": "x", "notes": "hi"})],
    )
    with pytest.raises(DatasetError, match="unknown field.*'notes'"):
        load_dataset(dataset_path)


def test_an_unknown_field_in_an_expected_tool_call_entry_is_rejected(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [
            json.dumps(
                {
                    "case_id": "a",
                    "prompt": "p",
                    "expected_tool_calls": [
                        {"tool_name": "get_weather", "required_argument_substring": ["celsius"]}
                    ],
                }
            )
        ],
    )
    with pytest.raises(DatasetError, match="unknown field.*'required_argument_substring'"):
        load_dataset(dataset_path)


def test_an_empty_judge_rubric_is_rejected(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [json.dumps({"case_id": "a", "prompt": "p", "judge_rubric": "  "})],
    )
    with pytest.raises(DatasetError, match="'judge_rubric' must not be empty"):
        load_dataset(dataset_path)
