"""Small strict JSONL interfaces shared by the public commands."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO


def canonical_method(method: str) -> str:
    """Keep archived GMOT commands and records compatible with TIDEmark."""
    return "tidemark" if method == "gmot" else method


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            yield value


def write_record(stream: TextIO, record: dict[str, Any]) -> None:
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
    stream.write(encoded + "\n")
    stream.flush()


def integer_tokens(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or any(
        type(token) is not int or token < 0 for token in value
    ):
        raise ValueError(f"{name} must be a list of nonnegative integer IDs")
    return value


def validate_record(record: dict[str, Any]) -> None:
    if record.get("schema_version") != 1:
        raise ValueError("unsupported or missing schema_version")
    integer_tokens(record.get("token_ids"), "token_ids")
    integer_tokens(record.get("prompt_token_ids"), "prompt_token_ids")
    if not isinstance(record.get("recipe"), dict):
        raise ValueError("missing public generation recipe")
    if not isinstance(record.get("id"), (str, int)):
        raise ValueError("each record needs a string or integer id")
