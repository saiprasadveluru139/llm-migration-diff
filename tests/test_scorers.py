from llm_migration_diff.dataset import DatasetCase
from llm_migration_diff.scorers import score_response


def test_exact_text_passes_after_trimming_surrounding_whitespace():
    case = DatasetCase(case_id="c", prompt="p", expected_exact_text="Paris")
    assert score_response(case, "  Paris\n").passed


def test_exact_text_failure_names_both_texts():
    case = DatasetCase(case_id="c", prompt="p", expected_exact_text="Paris")
    score = score_response(case, "The capital is Paris")
    assert not score.passed
    assert score.check_results[0].failure_detail.startswith("expected exactly 'Paris'")


def test_pattern_must_match_the_whole_response():
    case = DatasetCase(case_id="c", prompt="p", expected_pattern=r"[A-Z]{3}-\d{4}")
    assert score_response(case, "XYZ-1234").passed
    assert not score_response(case, "Your code is XYZ-1234.").passed


def test_required_and_forbidden_substrings():
    case = DatasetCase(
        case_id="c",
        prompt="p",
        required_substrings=("order", "confirmed"),
        forbidden_substrings=("sorry",),
    )
    assert score_response(case, "Your order is confirmed").passed
    missing = score_response(case, "Your order is ready")
    assert not missing.passed
    failed_details = [check.failure_detail for check in missing.check_results if not check.passed]
    assert failed_details == ["required substring 'confirmed' is missing from the response"]
    forbidden = score_response(case, "sorry, your order is confirmed")
    assert not forbidden.passed
    assert forbidden.failed_check_kinds == ("forbidden_substring",)


def test_json_schema_check_fails_on_non_json_response():
    case = DatasetCase(
        case_id="c",
        prompt="p",
        expected_json_schema={"type": "object", "required": ["name"]},
    )
    score = score_response(case, "Here is the object you asked for")
    assert not score.passed
    assert "not valid JSON" in score.check_results[0].failure_detail


def test_json_schema_check_validates_the_parsed_response():
    case = DatasetCase(
        case_id="c",
        prompt="p",
        expected_json_schema={
            "type": "object",
            "required": ["name", "age"],
            "properties": {"age": {"type": "integer", "minimum": 0}},
        },
    )
    assert score_response(case, '{"name": "Ada", "age": 36}').passed
    missing_age = score_response(case, '{"name": "Ada"}')
    assert not missing_age.passed
    assert "missing required property 'age'" in missing_age.check_results[0].failure_detail


def test_a_case_passes_only_when_every_check_passes():
    case = DatasetCase(
        case_id="c",
        prompt="p",
        expected_exact_text="done",
        required_substrings=("done",),
    )
    assert score_response(case, "done").passed
    assert not score_response(case, "done!").passed
