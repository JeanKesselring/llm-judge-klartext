from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from klartext_judge.config import ProviderConfig
from klartext_judge.models import JudgeDecision


class ProviderError(RuntimeError):
    pass


class OpenRouterJudgeClient:
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        load_dotenv()
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ProviderError("OPENROUTER_API_KEY is missing. Put it in .env before judging.")

    def judge(self, messages: list[dict[str, str]]) -> JudgeDecision:
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                with httpx.Client(timeout=self.config.timeout_seconds) as client:
                    response = client.post(self.config.endpoint, headers=headers, json=payload)
                    response.raise_for_status()
                return parse_judge_response(response.json())
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                time.sleep(2**attempt)
        raise ProviderError(f"Judge provider failed: {last_error}") from last_error


def parse_judge_response(raw_response: dict[str, Any]) -> JudgeDecision:
    try:
        content = raw_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Provider response does not contain choices[0].message.content") from exc
    return parse_judge_content(content)


def parse_judge_content(content: str) -> JudgeDecision:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Judge response content is not valid JSON") from exc

    verdict = parsed.get("verdict")
    if verdict not in {"pass", "fail"}:
        raise ValueError("Judge response verdict must be 'pass' or 'fail'")
    critique = parsed.get("critique")
    if not isinstance(critique, str) or not critique.strip():
        raise ValueError("Judge response critique must be a non-empty string")
    failed_rules = parsed.get("failed_rules", [])
    if not isinstance(failed_rules, list) or not all(
        isinstance(item, str) for item in failed_rules
    ):
        raise ValueError("Judge response failed_rules must be a list of strings")

    return JudgeDecision(
        verdict=verdict,  # type: ignore[arg-type]
        critique=critique.strip(),
        failed_rules=tuple(failed_rules),
    )
