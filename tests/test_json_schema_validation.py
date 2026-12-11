import pytest

from llm_migration_diff.json_schema_validation import (
    JsonSchemaError,
    validate_value_against_schema,
)


def test_type_checks_follow_json_semantics():
    assert validate_value_against_schema(True, {"type": "boolean"}) == []
    assert validate_value_against_schema(True, {"type": "integer"}) != []
    assert validate_value_against_schema(3, {"type": "number"}) == []
    assert validate_value_against_schema(3.5, {"type": "integer"}) != []
    assert validate_value_against_schema(None, {"type": "null"}) == []


def test_nested_properties_and_items_report_full_paths():
    schema = {
        "type": "object",
        "properties": {
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    }
    problems = validate_value_against_schema({"tags": ["ok", 7]}, schema)
    assert problems == ["response.tags[1]: expected type string, got integer"]


def test_additional_properties_false_rejects_undeclared_properties():
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "additionalProperties": False}
    problems = validate_value_against_schema({"name": "Ada", "extra": 1}, schema)
    assert problems == ["response: unexpected property 'extra'"]


def test_enum_and_numeric_and_length_bounds():
    assert validate_value_against_schema("red", {"enum": ["red", "blue"]}) == []
    assert validate_value_against_schema("green", {"enum": ["red", "blue"]}) != []
    assert validate_value_against_schema(11, {"maximum": 10}) != []
    assert validate_value_against_schema("ab", {"minLength": 3}) != []
    assert validate_value_against_schema("abc", {"pattern": "a.c"}) == []
    assert validate_value_against_schema("abc", {"pattern": "b"}) != []


def test_unsupported_keywords_raise_instead_of_being_ignored():
    with pytest.raises(JsonSchemaError, match="unsupported keyword"):
        validate_value_against_schema({}, {"format": "email"})
