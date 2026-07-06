from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from klartext_judge.models import InputRecord, JudgeType, ResolvedRules, Rule


def build_messages(
    record: InputRecord,
    judge_type: JudgeType,
    resolved_rules: ResolvedRules,
) -> list[dict[str, str]]:
    system = (
        "Du bist ein sorgfältiger Evaluator für deutsche Texte in vereinfachter Sprache. "
        "Du bewertest nicht, ob dir der Stil persönlich gefällt. "
        "Du prüfst nur die angegebenen Regeln und gibst ausschliesslich gültiges JSON zurück."
    )

    user_payload = {
        "aufgabe": _task_description(judge_type),
        "zielniveau": resolved_rules.target_level.value,
        "regeln": _rules_by_category(resolved_rules.prompt_rules),
        "ausgabeformat": {
            "verdict": "pass oder fail",
            "critique": "Ausführliche Begründung auf Deutsch. Nenne konkrete Regelverletzungen.",
            "failed_rules": ["Liste der verletzten rule_id-Werte, leer wenn verdict pass ist"],
        },
        "bewertungsvorgaben": [
            "Gib pass nur, wenn der vereinfachte Text die geprüften Regeln ausreichend erfüllt.",
            (
                "Gib fail, wenn eine wesentliche Regel verletzt ist oder der Sinn des Originals "
                "verändert wurde."
            ),
            (
                "Erfinde keine externen Fakten. Verwende nur Originaltext, vereinfachten Text, "
                "Metadaten und Regeln."
            ),
        ],
        "datensatz": {
            "id": record.get("id", ""),
            "metadata": record.get("metadata", {}),
            "originaltext": record.get("source_text", ""),
            "vereinfachter_text": record.get("simplified_text", ""),
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def _task_description(judge_type: JudgeType) -> str:
    if judge_type is JudgeType.FAITHFULNESS:
        return (
            "Prüfe ausschliesslich Wahrheit, Zuverlässigkeit und Bedeutungstreue der "
            "Übertragung vom Original in den vereinfachten Text."
        )
    return (
        "Prüfe alle aktiven Regeln für vereinfachte Sprache, einschliesslich Inhaltstreue, "
        "Stil, Struktur, Wortwahl, formale Vorgaben und zielniveauspezifische Regeln."
    )


def _rules_by_category(rules: tuple[Rule, ...]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rule in rules:
        key = f"{rule.category} / {rule.sub_category}"
        grouped[key].append(
            {
                "rule_id": rule.rule_id,
                "rule_type": rule.rule_type,
                "instruction_de": rule.instruction_de,
            }
        )
    return dict(grouped)
