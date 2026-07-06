from pathlib import Path

from klartext_judge.models import InputRecord, JudgeType, TargetLevel
from klartext_judge.prompting import build_messages
from klartext_judge.rules import load_rules, resolve_rules

WORKBOOK = Path("rules_overview.xlsx")


def _record(level: str) -> InputRecord:
    return {
        "id": f"record-{level}",
        "target_level": level,
        "source_text": "Bitte senden Sie das Formular bis 1. Juli 2026.",
        "simplified_text": "Senden Sie uns das Formular bis 1. Juli 2026.",
        "metadata": {"text_type": "brief"},
    }


def test_prompt_construction_for_both_judge_modes_and_all_levels() -> None:
    rules = load_rules(WORKBOOK)

    for level in TargetLevel:
        for judge_type in JudgeType:
            record = _record(level.value)
            resolved = resolve_rules(rules, level, judge_type)
            messages = build_messages(record, judge_type, resolved)

            assert messages[0]["role"] == "system"
            assert messages[1]["role"] == "user"
            assert '"verdict": "pass oder fail"' in messages[1]["content"]
            assert record["source_text"] in messages[1]["content"]
            assert record["simplified_text"] in messages[1]["content"]
