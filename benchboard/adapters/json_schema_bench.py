"""JSONSchemaBench lightweight adapter (free generation only, constrained decoding OFF)."""

from __future__ import annotations

import json
import re
from typing import Any

from benchboard.adapters.base import BaseAdapter


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return True


def validate_json_schema_stdlib(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-stdlib JSON Schema Draft-7 subset validator."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    if "type" in schema:
        expected = schema["type"]
        if isinstance(expected, list):
            if not any(_matches_type(instance, str(t)) for t in expected):
                errors.append(f"{path}: value does not match any of types {expected}")
                return errors
        else:
            if not _matches_type(instance, str(expected)):
                errors.append(f"{path}: expected type {expected}, got {type(instance).__name__}")
                return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: value {instance!r} != const {schema['const']!r}")

    if isinstance(instance, dict):
        for req in schema.get("required") or []:
            if req not in instance:
                errors.append(f"{path}: missing required key '{req}'")
        props = schema.get("properties") or {}
        for key, val in instance.items():
            if key in props:
                errors.extend(validate_json_schema_stdlib(val, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected additional key '{key}'")

    if isinstance(instance, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if min_items is not None and len(instance) < int(min_items):
            errors.append(f"{path}: length {len(instance)} < minItems {min_items}")
        if max_items is not None and len(instance) > int(max_items):
            errors.append(f"{path}: length {len(instance)} > maxItems {max_items}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(instance):
                errors.extend(validate_json_schema_stdlib(elem, item_schema, f"{path}[{idx}]"))

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: len < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}: len > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            errors.append(f"{path}: string does not match pattern {schema['pattern']!r}")

    return errors


class JsonSchemaBenchAdapter(BaseAdapter):
    benchmark = "json_schema_bench"
    hf_repo = "epfl-dlab/JSONSchemaBench"
    pillar = "instruction_following"

    def normalize_records(
        self,
        records: list[dict[str, Any]],
        *,
        constrained_decoding: bool = False,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        if constrained_decoding:
            raise ValueError(
                "JSONSchemaBench forbids constrained decoding (guided_json / response_format: json_schema). "
                "Set constrained_decoding=False."
            )
        out: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            sid = str(rec.get("sample_id") or rec.get("id") or idx)
            schema = rec.get("json_schema") or rec.get("schema") or {}
            if isinstance(schema, str):
                schema = json.loads(schema)
            out.append(
                {
                    "sample_id": sid,
                    "group_id": str(rec.get("group_id") or sid),
                    "prompt": str(rec.get("prompt") or rec.get("question") or ""),
                    "schema": schema,
                    "constrained_decoding": False,
                }
            )
        return out

    def score_record(
        self,
        record: dict[str, Any],
        final_answer: str,
        *,
        constrained_decoding: bool = False,
    ) -> dict[str, Any]:
        if constrained_decoding:
            raise ValueError("JSONSchemaBench forbids constrained decoding (constrained_decoding=False required).")

        candidate = _extract_json_text(final_answer)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return {
                "sample_id": record.get("sample_id"),
                "valid_json": False,
                "schema_valid": False,
                "correct": False,
                "errors": [f"JSONDecodeError: {exc}"],
                "label": "INCORRECT",
                "constrained_decoding": False,
            }

        schema = record.get("schema") or {}
        errors = validate_json_schema_stdlib(parsed, schema)
        ok = len(errors) == 0
        return {
            "sample_id": record.get("sample_id"),
            "valid_json": True,
            "schema_valid": ok,
            "correct": ok,
            "errors": errors,
            "label": "CORRECT" if ok else "INCORRECT",
            "constrained_decoding": False,
        }
