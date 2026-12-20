"""Strict worker JSON shared by read-only DSH inspection and runtime configuration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class PatchWorkerConfigurationError(ValueError):
    """Reject a selected configuration or its local factory with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _error(code: str, message: str) -> PatchWorkerConfigurationError:
    return PatchWorkerConfigurationError(code, message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate JSON object key.")
        result[name] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON number.")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _parse_object(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        # Also reject finite JSON syntax whose exponent overflows Python float.
        _canonical_bytes(value)
    except (UnicodeError, ValueError, TypeError) as exc:
        raise _error("PATCH_WORKER_CONFIGURATION_JSON_INVALID", "Expected strict UTF-8 JSON.") from exc
    if type(value) is not dict:
        raise _error("PATCH_WORKER_CONFIGURATION_SHAPE_INVALID", "Expected one JSON object.")
    return value


def _read_bytes(path: Path, code: str) -> bytes:
    try:
        return path.read_bytes()
    except (OSError, ValueError) as exc:
        raise _error(code, "The selected local file could not be read.") from exc


def read_json_object(path: str | Path) -> dict[str, Any]:
    """Read a JSON object, rejecting duplicate keys and non-finite numbers."""
    try:
        selected = Path(path)
    except (TypeError, ValueError) as exc:
        raise _error("PATCH_WORKER_CONFIGURATION_READ_FAILED", "Invalid local JSON path.") from exc
    return _parse_object(_read_bytes(selected, "PATCH_WORKER_CONFIGURATION_READ_FAILED"))
