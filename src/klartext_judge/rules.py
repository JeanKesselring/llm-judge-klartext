from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from klartext_judge.models import JudgeType, ResolvedRules, Rule, TargetLevel

REQUIRED_COLUMNS = {
    "rule_id",
    "applies_to",
    "category",
    "sub_category",
    "rule_type",
    "override_of",
    "omit_in_prompt",
    "instruction_de",
    "source_doc",
    "notes_editor",
    "penalty_weight",
}

FAITHFULNESS_RULE_IDS = frozenset({"1", "2", "3", "4", "6", "7", "17", "42"})


def load_rules(workbook_path: Path) -> tuple[Rule, ...]:
    if not workbook_path.exists():
        raise ValueError(f"Rule workbook not found: {workbook_path}")

    workbook = load_workbook(workbook_path, data_only=True, read_only=True)
    try:
        worksheet = workbook["Rules System"]
    except KeyError as exc:
        raise ValueError("Rule workbook must contain a 'Rules System' sheet") from exc

    rows = worksheet.iter_rows(values_only=True)
    header = next(rows, None)
    if header is None:
        raise ValueError("Rule workbook is empty")

    columns = {str(value).strip(): index for index, value in enumerate(header) if value}
    missing = REQUIRED_COLUMNS - columns.keys()
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Rule workbook is missing required columns: {missing_text}")

    rules: list[Rule] = []
    for row in rows:
        rule_id = _cell(row, columns, "rule_id")
        instruction = _cell(row, columns, "instruction_de")
        applies_to = _cell(row, columns, "applies_to")
        if not rule_id or not instruction or not applies_to:
            continue

        rules.append(
            Rule(
                rule_id=str(rule_id).strip(),
                applies_to=_parse_levels(applies_to),
                category=_cell(row, columns, "category"),
                sub_category=_cell(row, columns, "sub_category"),
                rule_type=_cell(row, columns, "rule_type"),
                override_of=_parse_rule_ids(_cell(row, columns, "override_of")),
                omit_in_prompt=_parse_bool(_cell(row, columns, "omit_in_prompt")),
                instruction_de=instruction.strip(),
                source_doc=_cell(row, columns, "source_doc"),
                notes_editor=_cell(row, columns, "notes_editor"),
                penalty_weight=_parse_float(_cell(row, columns, "penalty_weight")),
            )
        )

    if not rules:
        raise ValueError("Rule workbook did not contain any usable rules")
    return tuple(rules)


def resolve_rules(
    rules: tuple[Rule, ...],
    target_level: TargetLevel,
    judge_type: JudgeType,
    *,
    include_omitted_in_prompt: bool = False,
) -> ResolvedRules:
    applicable = [rule for rule in rules if target_level in rule.applies_to]
    overruled_rule_ids = {
        rule_id
        for rule in applicable
        if rule.rule_type.lower() == "overrule"
        for rule_id in rule.override_of
    }

    active = [rule for rule in applicable if rule.rule_id not in overruled_rule_ids]
    if judge_type is JudgeType.FAITHFULNESS:
        active = [rule for rule in active if rule.rule_id in FAITHFULNESS_RULE_IDS]

    omitted = [rule for rule in active if rule.omit_in_prompt]
    prompt_rules = (
        active
        if include_omitted_in_prompt
        else [rule for rule in active if not rule.omit_in_prompt]
    )

    return ResolvedRules(
        target_level=target_level,
        active_rules=tuple(active),
        prompt_rules=tuple(prompt_rules),
        omitted_rules=tuple(omitted),
        overruled_rule_ids=frozenset(overruled_rule_ids),
    )


def _cell(row: tuple[Any, ...], columns: dict[str, int], name: str) -> str:
    value = row[columns[name]]
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _parse_levels(value: str) -> frozenset[TargetLevel]:
    levels = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            continue
        try:
            levels.append(TargetLevel(text))
        except ValueError as exc:
            raise ValueError(f"Unknown target level in workbook: {text}") from exc
    return frozenset(levels)


def _parse_rule_ids(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "ja"}


def _parse_float(value: str) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid penalty weight in workbook: {value}") from exc
