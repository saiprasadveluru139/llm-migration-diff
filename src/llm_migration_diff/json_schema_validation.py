"""A small, deterministic validator for a documented subset of JSON Schema.

Migration datasets need to answer one question — "is this response still
valid output?" — without pulling in a full schema engine. The supported
keywords are:

- ``type``: one of ``object``, ``array``, ``string``, ``integer``,
  ``number``, ``boolean``, ``null`` (JSON Schema semantics: booleans are
  not integers).
- ``required``: property names an object must carry.
- ``properties``: per-property schemas, applied when the property is present.
- ``additionalProperties``: ``false`` rejects undeclared properties; a
  schema object validates every undeclared property against it.
- ``items``: a schema applied to every array element.
- ``enum``: the value must equal one of the listed values.
- ``minimum`` / ``maximum``: inclusive numeric bounds.
- ``minLength`` / ``maxLength``: inclusive string length bounds.
- ``pattern``: a regular expression the string must match in full.

Any other keyword raises :class:`JsonSchemaError` rather than being
silently ignored, so a dataset never claims a check it did not perform.
"""

from __future__ import annotations

import re


class JsonSchemaError(ValueError):
    """Raised when a schema uses a keyword outside the supported subset."""


_SUPPORTED_KEYWORDS = {
    "type",
    "required",
    "properties",
    "additionalProperties",
    "items",
    "enum",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "pattern",
}


def _type_name_of(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: object, expected_type: str) -> bool:
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return _type_name_of(value) == expected_type


def validate_value_against_schema(value: object, schema: dict, value_path: str = "response") -> list[str]:
    """Return a list of human-readable validation problems (empty when valid)."""
    unsupported_keywords = set(schema) - _SUPPORTED_KEYWORDS
    if unsupported_keywords:
        raise JsonSchemaError(
            f"schema at {value_path} uses unsupported keyword(s): "
            + ", ".join(sorted(unsupported_keywords))
        )
    problems: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        if not isinstance(expected_type, str):
            raise JsonSchemaError(f"schema at {value_path}: 'type' must be a string")
        if not _matches_type(value, expected_type):
            problems.append(
                f"{value_path}: expected type {expected_type}, got {_type_name_of(value)}"
            )
            return problems

    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{value_path}: {value!r} is not one of {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{value_path}: {value} is below the minimum of {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{value_path}: {value} exceeds the maximum of {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            problems.append(
                f"{value_path}: length {len(value)} is below minLength {schema['minLength']}"
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append(
                f"{value_path}: length {len(value)} exceeds maxLength {schema['maxLength']}"
            )
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            problems.append(f"{value_path}: {value!r} does not match pattern {schema['pattern']!r}")

    if isinstance(value, dict):
        for required_property in schema.get("required", []):
            if required_property not in value:
                problems.append(f"{value_path}: missing required property '{required_property}'")
        property_schemas = schema.get("properties", {})
        for property_name, property_value in value.items():
            if property_name in property_schemas:
                problems.extend(
                    validate_value_against_schema(
                        property_value,
                        property_schemas[property_name],
                        f"{value_path}.{property_name}",
                    )
                )
            elif "additionalProperties" in schema:
                additional_rule = schema["additionalProperties"]
                if additional_rule is False:
                    problems.append(f"{value_path}: unexpected property '{property_name}'")
                elif isinstance(additional_rule, dict):
                    problems.extend(
                        validate_value_against_schema(
                            property_value, additional_rule, f"{value_path}.{property_name}"
                        )
                    )

    if isinstance(value, list) and "items" in schema:
        for index, element in enumerate(value):
            problems.extend(
                validate_value_against_schema(element, schema["items"], f"{value_path}[{index}]")
            )

    return problems
