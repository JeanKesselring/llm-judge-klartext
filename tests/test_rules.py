from pathlib import Path

from klartext_judge.models import JudgeType, TargetLevel
from klartext_judge.rules import load_rules, resolve_rules

WORKBOOK = Path("rules_overview.xlsx")


def test_load_rules_from_workbook() -> None:
    rules = load_rules(WORKBOOK)

    assert len(rules) == 72
    assert rules[0].rule_id == "1"
    assert rules[0].instruction_de.startswith("Übernimm alle Fakten")


def test_resolve_rules_filters_omitted_and_applies_overrides() -> None:
    rules = load_rules(WORKBOOK)
    resolved = resolve_rules(rules, TargetLevel.LS, JudgeType.FULL)
    active_ids = {rule.rule_id for rule in resolved.active_rules}
    prompt_ids = {rule.rule_id for rule in resolved.prompt_rules}
    omitted_ids = {rule.rule_id for rule in resolved.omitted_rules}

    assert "62" in active_ids
    assert "28" not in active_ids
    assert "73" in active_ids
    assert "35" not in active_ids
    assert "42" not in active_ids
    assert "13" in active_ids
    assert "13" not in prompt_ids
    assert "13" in omitted_ids


def test_faithfulness_uses_meaning_preservation_subset() -> None:
    rules = load_rules(WORKBOOK)
    resolved = resolve_rules(rules, TargetLevel.ES, JudgeType.FAITHFULNESS)
    prompt_ids = {rule.rule_id for rule in resolved.prompt_rules}

    assert {"1", "2", "3", "4", "6", "7", "17", "42"}.issubset(prompt_ids)
    assert "5" not in prompt_ids
    assert "29" not in prompt_ids
    assert "57" not in prompt_ids
