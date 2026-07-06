from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from klartext_judge.config import ProviderConfig
from klartext_judge.io import write_jsonl
from klartext_judge.models import TargetLevel
from klartext_judge.provider import ProviderError

TARGET_LEVELS = (TargetLevel.VS, TargetLevel.ES, TargetLevel.LS)


@dataclass(frozen=True)
class GeneratedSample:
    source_id: str
    domain: str
    source_text: str
    simplifications: dict[TargetLevel, str]


class OpenRouterSampleGenerator:
    def __init__(self, config: ProviderConfig, *, temperature: float = 0.7) -> None:
        self.config = config
        self.temperature = temperature
        load_dotenv()
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ProviderError(
                "OPENROUTER_API_KEY is missing. Put it in .env before generating samples."
            )

    def generate_batch(
        self,
        *,
        id_prefix: str,
        start_index: int,
        count: int,
        used_domains: tuple[str, ...],
    ) -> list[GeneratedSample]:
        messages = build_generation_messages(
            id_prefix=id_prefix,
            start_index=start_index,
            count=count,
            used_domains=used_domains,
        )
        payload = {
            "model": self.config.model,
            "temperature": self.temperature,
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
                return parse_generated_samples(
                    response.json(),
                    expected_count=count,
                    expected_start_index=start_index,
                    id_prefix=id_prefix,
                )
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                time.sleep(2**attempt)
        raise ProviderError(f"Sample generation provider failed: {last_error}") from last_error


def generate_samples(
    *,
    output_jsonl: Path,
    config: ProviderConfig,
    count: int = 20,
    batch_size: int = 5,
    id_prefix: str = "generated",
    temperature: float = 0.7,
) -> None:
    if count <= 0:
        raise ValueError("count must be greater than 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    generator = OpenRouterSampleGenerator(config, temperature=temperature)
    samples: list[GeneratedSample] = []
    while len(samples) < count:
        start_index = len(samples) + 1
        current_batch_size = min(batch_size, count - len(samples))
        batch = generator.generate_batch(
            id_prefix=id_prefix,
            start_index=start_index,
            count=current_batch_size,
            used_domains=tuple(sample.domain for sample in samples),
        )
        samples.extend(batch)

    write_jsonl(
        output_jsonl,
        generated_samples_to_judge_records(
            samples,
            generation_model=config.model,
            prompt_version=config.prompt_version,
        ),
    )


def build_generation_messages(
    *,
    id_prefix: str,
    start_index: int,
    count: int,
    used_domains: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    end_index = start_index + count - 1
    used_domains_text = ", ".join(used_domains) if used_domains else "none"
    user_payload = {
        "task": (
            "Generate synthetic German bureaucratic source texts and simplifications for "
            "testing a Klartext LLM judge."
        ),
        "sample_ids": f"{id_prefix}-{start_index:03d} through {id_prefix}-{end_index:03d}",
        "count": count,
        "already_used_domains": used_domains_text,
        "requirements": [
            "Each source_text must be original Behördendeutsch, not copied from real notices.",
            "Use diverse Swiss or German public-administration domains.",
            "Each source_text must be 90 to 160 words and contain concrete dates, amounts, "
            "conditions, exceptions, or deadlines.",
            "For every source_text, provide simplifications for VS, ES, and LS.",
            "Keep all important facts, numbers, deadlines, duties, permissions, and exceptions.",
            "Make VS the closest to the original, ES simpler, and LS the simplest.",
            "Do not include expert labels, judge verdicts, markdown, comments, or explanations.",
        ],
        "output_schema": {
            "samples": [
                {
                    "id": "generated-001",
                    "domain": "short domain label",
                    "source_text": "Behördendeutsch source text",
                    "simplifications": {
                        "VS": "Vereinfachte Sprache version",
                        "ES": "Einfache Sprache version",
                        "LS": "Leichte Sprache version",
                    },
                }
            ]
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "You generate high-quality synthetic German test data. Return only valid JSON "
                "that matches the requested schema."
            ),
        },
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def parse_generated_samples(
    raw_response: dict[str, Any],
    *,
    expected_count: int,
    expected_start_index: int,
    id_prefix: str,
) -> list[GeneratedSample]:
    try:
        content = raw_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Provider response does not contain choices[0].message.content") from exc
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Sample generation response content is not valid JSON") from exc

    raw_samples = parsed.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError("Sample generation response must contain a samples list")
    if len(raw_samples) != expected_count:
        raise ValueError(
            f"Expected {expected_count} generated sample(s), got {len(raw_samples)}"
        )

    samples: list[GeneratedSample] = []
    for offset, raw_sample in enumerate(raw_samples):
        sample_index = expected_start_index + offset
        expected_id = f"{id_prefix}-{sample_index:03d}"
        samples.append(_parse_generated_sample(raw_sample, expected_id=expected_id))
    return samples


def generated_samples_to_judge_records(
    samples: list[GeneratedSample],
    *,
    generation_model: str,
    prompt_version: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sample in samples:
        for target_level in TARGET_LEVELS:
            records.append(
                {
                    "id": f"{sample.source_id}-{target_level.value}",
                    "target_level": target_level.value,
                    "source_text": sample.source_text,
                    "simplified_text": sample.simplifications[target_level],
                    "metadata": {
                        "source_sample_id": sample.source_id,
                        "domain": sample.domain,
                        "generated_by": "openrouter",
                        "generation_model": generation_model,
                        "generation_prompt_version": prompt_version,
                    },
                }
            )
    return records


def _parse_generated_sample(raw_sample: Any, *, expected_id: str) -> GeneratedSample:
    if not isinstance(raw_sample, dict):
        raise ValueError(f"Generated sample must be an object: {expected_id}")
    source_id = _required_string(raw_sample, "id", expected_id=expected_id)
    if source_id != expected_id:
        raise ValueError(f"Expected generated sample id {expected_id}, got {source_id}")
    domain = _required_string(raw_sample, "domain", expected_id=expected_id)
    source_text = _required_string(raw_sample, "source_text", expected_id=expected_id)
    raw_simplifications = raw_sample.get("simplifications")
    if not isinstance(raw_simplifications, dict):
        raise ValueError(f"Generated sample simplifications must be an object: {expected_id}")

    simplifications: dict[TargetLevel, str] = {}
    for target_level in TARGET_LEVELS:
        simplifications[target_level] = _required_string(
            raw_simplifications,
            target_level.value,
            expected_id=expected_id,
        )

    return GeneratedSample(
        source_id=source_id,
        domain=domain,
        source_text=source_text,
        simplifications=simplifications,
    )


def _required_string(raw: dict[str, Any], field: str, *, expected_id: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Generated sample field '{field}' must be a non-empty string: {expected_id}"
        )
    return value.strip()
