from __future__ import annotations

from typing import Protocol

from klartext_judge.config import ProviderConfig
from klartext_judge.models import (
    InputRecord,
    JudgeDecision,
    JudgeResult,
    JudgeType,
    Rule,
    TargetLevel,
)
from klartext_judge.prompting import build_messages
from klartext_judge.rules import resolve_rules


class JudgeClient(Protocol):
    def judge(self, messages: list[dict[str, str]]) -> JudgeDecision:
        pass


class Evaluator:
    def __init__(
        self,
        rules: tuple[Rule, ...],
        provider_config: ProviderConfig,
        client: JudgeClient,
        *,
        include_omitted_in_prompt: bool = False,
    ) -> None:
        self.rules = rules
        self.provider_config = provider_config
        self.client = client
        self.include_omitted_in_prompt = include_omitted_in_prompt

    def judge_record(self, record: InputRecord, judge_type: JudgeType) -> JudgeResult:
        target_level = TargetLevel(record["target_level"])
        resolved = resolve_rules(
            self.rules,
            target_level,
            judge_type,
            include_omitted_in_prompt=self.include_omitted_in_prompt,
        )
        messages = build_messages(record, judge_type, resolved)
        decision = self.client.judge(messages)

        return {
            "id": record["id"],
            "judge_type": judge_type.value,
            "target_level": target_level.value,
            "verdict": decision.verdict,
            "critique": decision.critique,
            "failed_rules": list(decision.failed_rules),
            "checked_rule_ids": [rule.rule_id for rule in resolved.prompt_rules],
            "omitted_rule_ids": [rule.rule_id for rule in resolved.omitted_rules],
            "model": self.provider_config.model,
            "prompt_version": self.provider_config.prompt_version,
        }
