"""Bonus S3: Strict JSON verifier for `net_quantity` outputs."""

from __future__ import annotations

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def verify_json_net_quantity(text: str, answer: int, truncated: bool = False) -> float:
    """Verify JSON output containing an integer `net_quantity` field.

    Rejects duplicate keys, bool values, floats/strings, wrong values,
    extra unexpected types, invalid JSON, and truncated completions.
    """
    if not isinstance(text, str) or isinstance(answer, bool) or not isinstance(answer, int):
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0

    try:
        parsed = json.loads(text.strip(), object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return 0.0

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return 0.0

    value = parsed["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return 0.0

    return 1.0 if value == answer else 0.0
