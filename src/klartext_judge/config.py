from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProviderConfig:
    endpoint: str
    model: str
    temperature: float
    timeout_seconds: float
    max_retries: int
    prompt_version: str


@dataclass(frozen=True)
class RulesConfig:
    workbook_path: Path
    include_omitted_in_prompt: bool


@dataclass(frozen=True)
class AppConfig:
    provider: ProviderConfig
    rules: RulesConfig


def load_config(path: Path) -> AppConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise ValueError(f"Config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML config: {path}") from exc

    provider = _as_mapping(raw.get("provider"), "provider")
    rules = _as_mapping(raw.get("rules"), "rules")

    config_dir = path.parent
    workbook_path = Path(str(rules.get("workbook_path", "rules_overview.xlsx")))
    if not workbook_path.is_absolute():
        workbook_path = config_dir / workbook_path

    return AppConfig(
        provider=ProviderConfig(
            endpoint=str(provider.get("endpoint", "")),
            model=str(provider.get("model", "")),
            temperature=float(provider.get("temperature", 0)),
            timeout_seconds=float(provider.get("timeout_seconds", 60)),
            max_retries=int(provider.get("max_retries", 2)),
            prompt_version=str(provider.get("prompt_version", "v1")),
        ),
        rules=RulesConfig(
            workbook_path=workbook_path,
            include_omitted_in_prompt=bool(rules.get("include_omitted_in_prompt", False)),
        ),
    )


def _as_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Config section must be a mapping: {name}")
    return value
