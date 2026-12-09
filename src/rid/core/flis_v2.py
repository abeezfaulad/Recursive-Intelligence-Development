"""Strict Python adapter for the language-neutral RID FLIS v2.0 wire contract."""
from __future__ import annotations

from collections.abc import Mapping
import json
from math import isfinite
from typing import Any

import rfc8785

from .flis import compute_flis


class FLISV2Error(ValueError):
    """Validation error with a stable v2 error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


_UNICODE_WHITE_SPACE = frozenset(
    [chr(codepoint) for codepoint in range(0x0009, 0x000E)]
    + [chr(codepoint) for codepoint in (0x0020, 0x0085, 0x00A0, 0x1680)]
    + [chr(codepoint) for codepoint in range(0x2000, 0x200B)]
    + [chr(codepoint) for codepoint in (0x2028, 0x2029, 0x202F, 0x205F, 0x3000)]
)


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or all(char in _UNICODE_WHITE_SPACE for char in value):
        raise FLISV2Error("EMPTY_OR_INVALID_IDENTIFIER", f"{label} must be a non-empty string")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise FLISV2Error(
            "EMPTY_OR_INVALID_IDENTIFIER", f"{label} must contain only Unicode scalar values"
        ) from exc
    return value


def _finite_loss(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FLISV2Error("INVALID_ARGUMENT", f"{label} must be a JSON number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise FLISV2Error("NONFINITE_INPUT", f"{label} must be a finite JSON number") from exc
    if not isfinite(number):
        raise FLISV2Error("NONFINITE_INPUT", f"{label} must be a finite JSON number")
    return number


def _finite_result(value: float, label: str) -> float:
    if not isfinite(value):
        raise FLISV2Error("NONFINITE_RESULT", f"FLIS arithmetic produced non-finite {label}")
    return value


def compute_flis_v2(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a v2 request and return the canonical in-memory result envelope.

    This adapter validates list-form coalition rows before constructing a Mapping,
    so duplicate set-valued rows cannot be silently collapsed. It also checks all
    post-transform and Shapley values for finite binary64 results.
    """
    if not isinstance(request, Mapping):
        raise FLISV2Error("INVALID_ARGUMENT", "request must be an object")
    required = {"spec_version", "operation", "interventions", "coalition_losses"}
    if set(request) != required:
        raise FLISV2Error("INVALID_ARGUMENT", "request fields do not match the v2 schema")
    if request["spec_version"] != "2.0" or request["operation"] != "compute_flis":
        raise FLISV2Error("INVALID_ARGUMENT", "unsupported FLIS spec version or operation")

    raw_items = request["interventions"]
    if not isinstance(raw_items, list):
        raise FLISV2Error("INVALID_ARGUMENT", "interventions must be a list")
    if len(raw_items) > 20:
        raise FLISV2Error("LIMIT_EXCEEDED", "interventions must contain at most 20 identifiers")
    items = [_identifier(item, "intervention identifier") for item in raw_items]
    if len(set(items)) != len(items):
        raise FLISV2Error("DUPLICATE_INTERVENTION", "intervention identifiers must be unique")

    rows = request["coalition_losses"]
    if not isinstance(rows, list):
        raise FLISV2Error("INVALID_ARGUMENT", "coalition_losses must be a list")

    known = set(items)
    losses: dict[frozenset[str], float] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) != {"coalition", "loss"}:
            raise FLISV2Error("INVALID_ARGUMENT", f"coalition row {index} has invalid fields")
        raw_coalition = row["coalition"]
        if not isinstance(raw_coalition, list):
            raise FLISV2Error("INVALID_ARGUMENT", f"coalition row {index} must contain a list")
        members = [_identifier(item, "coalition member") for item in raw_coalition]
        if len(set(members)) != len(members):
            raise FLISV2Error("DUPLICATE_COALITION", f"coalition row {index} contains duplicate members")
        coalition = frozenset(members)
        if not coalition <= known:
            raise FLISV2Error("UNKNOWN_INTERVENTION", f"coalition row {index} contains an unknown intervention")
        if coalition in losses:
            raise FLISV2Error("DUPLICATE_COALITION", "coalition loss table contains duplicate set-valued rows")
        losses[coalition] = _finite_loss(row["loss"], f"coalition row {index} loss")

    expected_count = 1 << len(items)
    if len(losses) != expected_count:
        raise FLISV2Error(
            "INCOMPLETE_COALITION_TABLE",
            f"coalition loss table is incomplete; expected {expected_count}, received {len(losses)}",
        )

    try:
        result = compute_flis(losses, items)
    except (OverflowError, ValueError) as exc:
        # Request structure and finite losses were validated above. A numeric
        # failure in the core operation is therefore a non-finite result.
        raise FLISV2Error("NONFINITE_RESULT", str(exc)) from exc

    baseline = _finite_result(result.baseline_loss, "baseline loss")
    total = 1 << len(items)
    coalitions: list[tuple[str, ...]] = []
    improvements: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    dividends: dict[frozenset[str], float] = {}

    for mask in range(total):
        coalition = tuple(items[bit] for bit in range(len(items)) if mask & (1 << bit))
        key = frozenset(coalition)
        members = sorted(coalition)  # Python string order is Unicode scalar order.
        coalitions.append(coalition)
        improvements.append({
            "coalition": members,
            "value": _finite_result(result.improvements[key], "improvement"),
        })
        if mask:
            dividend = _finite_result(result.interactions[key], "interaction dividend")
            dividends[key] = dividend
            interactions.append({"coalition": members, "value": dividend})

    shapley_values = []
    for item in items:
        allocation = 0.0
        for mask in range(1, total):
            coalition = frozenset(coalitions[mask])
            if item in coalition:
                allocation += dividends[coalition] / len(coalition)
        shapley_values.append({
            "intervention": item,
            "value": _finite_result(allocation, "Shapley allocation"),
        })

    return {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "result": {
            "interventions": items,
            "baseline_loss": baseline,
            "improvements": improvements,
            "interactions": interactions,
            "shapley_values": shapley_values,
        },
    }


_ERROR_CODES = frozenset({
    "INVALID_ARGUMENT",
    "EMPTY_OR_INVALID_IDENTIFIER",
    "DUPLICATE_INTERVENTION",
    "UNKNOWN_INTERVENTION",
    "DUPLICATE_COALITION",
    "INCOMPLETE_COALITION_TABLE",
    "NONFINITE_INPUT",
    "NONFINITE_RESULT",
    "LIMIT_EXCEEDED",
})


def flis_v2_error_envelope(error: FLISV2Error) -> dict[str, Any]:
    """Return the language-neutral error envelope for a FLIS v2 failure."""
    if not isinstance(error, FLISV2Error):
        raise TypeError("error must be FLISV2Error")
    if error.code not in _ERROR_CODES:
        raise ValueError(f"unsupported FLIS v2 error code: {error.code}")
    return {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "error": {"code": error.code, "message": str(error)},
    }


def serialize_flis_v2_error(error: FLISV2Error) -> bytes:
    """Serialize an error envelope as RFC 8785 canonical UTF-8 JSON bytes."""
    try:
        return rfc8785.dumps(flis_v2_error_envelope(error))
    except (rfc8785.CanonicalizationError, ValueError, TypeError) as exc:
        raise ValueError("FLIS v2 error envelope cannot be canonicalized") from exc


def compute_flis_v2_json(raw_request: str | bytes | bytearray) -> bytes:
    """Parse a JSON request strictly and return its result as RFC 8785 bytes.

    Duplicate object member names are rejected before constructing mappings.
    The returned bytes are the exact canonical wire representation, not a
    pretty-printed diagnostic representation.
    """
    if isinstance(raw_request, (bytes, bytearray)):
        try:
            raw_text = bytes(raw_request).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise FLISV2Error("INVALID_ARGUMENT", "request must be UTF-8 JSON") from exc
    elif isinstance(raw_request, str):
        raw_text = raw_request
    else:
        raise FLISV2Error("INVALID_ARGUMENT", "request must be UTF-8 JSON text")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise FLISV2Error(
                    "INVALID_ARGUMENT", f"duplicate JSON object member: {key}"
                )
            result[key] = value
        return result

    def reject_constant(value):
        raise FLISV2Error("NONFINITE_INPUT", f"non-finite JSON number is invalid: {value}")

    try:
        request = json.loads(
            raw_text,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except FLISV2Error:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise FLISV2Error("INVALID_ARGUMENT", "request is not valid JSON") from exc

    result = compute_flis_v2(request)
    try:
        return rfc8785.dumps(result)
    except (rfc8785.CanonicalizationError, ValueError, TypeError) as exc:
        raise FLISV2Error("NONFINITE_RESULT", "result cannot be represented as JCS") from exc


def __all__():
    return [
        "FLISV2Error",
        "compute_flis_v2",
        "compute_flis_v2_json",
        "flis_v2_error_envelope",
        "serialize_flis_v2_error",
    ]


__all__ = __all__()
