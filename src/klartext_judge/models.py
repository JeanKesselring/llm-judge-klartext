from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, TypedDict


class TargetLevel(StrEnum):
    VS = "VS"
    ES = "ES"
    LS = "LS"


class JudgeType(StrEnum):
    FAITHFULNESS = "faithfulness"
    FULL = "full"


Verdict = Literal["pass", "fail"]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    applies_to: frozenset[TargetLevel]
    category: str
    sub_category: str
    rule_type: str
    override_of: tuple[str, ...]
    omit_in_prompt: bool
    instruction_de: str
    source_doc: str
    notes_editor: str
    penalty_weight: float | None


@dataclass(frozen=True)
class ResolvedRules:
    target_level: TargetLevel
    active_rules: tuple[Rule, ...]
    prompt_rules: tuple[Rule, ...]
    omitted_rules: tuple[Rule, ...]
    overruled_rule_ids: frozenset[str]


class InputRecord(TypedDict, total=False):
    id: str
    target_level: str
    source_text: str
    simplified_text: str
    metadata: dict[str, Any]


class JudgeResult(TypedDict):
    id: str
    judge_type: str
    target_level: str
    verdict: Verdict
    critique: str
    failed_rules: list[str]
    checked_rule_ids: list[str]
    omitted_rule_ids: list[str]
    model: str
    prompt_version: str


@dataclass(frozen=True)
class JudgeDecision:
    verdict: Verdict
    critique: str
    failed_rules: tuple[str, ...]
