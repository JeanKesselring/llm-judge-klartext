from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from klartext_judge.models import InputRecord, TargetLevel


def read_input_records(path: Path) -> list[InputRecord]:
    records: list[InputRecord] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {path}") from exc
            records.append(validate_input_record(raw, line_number=line_number))
    return records


def validate_input_record(raw: Any, *, line_number: int | None = None) -> InputRecord:
    where = f" on line {line_number}" if line_number is not None else ""
    if not isinstance(raw, dict):
        raise ValueError(f"Input record must be an object{where}")
    for field in ("id", "target_level", "source_text", "simplified_text"):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ValueError(f"Input record field '{field}' must be a non-empty string{where}")
    try:
        TargetLevel(raw["target_level"])
    except ValueError as exc:
        raise ValueError(f"Unknown target_level{where}: {raw['target_level']}") from exc
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"Input record field 'metadata' must be an object{where}")
    return {
        "id": raw["id"],
        "target_level": raw["target_level"],
        "source_text": raw["source_text"],
        "simplified_text": raw["simplified_text"],
        "metadata": metadata,
    }


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            file.write("\n")
