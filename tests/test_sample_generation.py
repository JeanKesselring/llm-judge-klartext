from __future__ import annotations

import json

import pytest

from klartext_judge.models import TargetLevel
from klartext_judge.sample_generation import (
    GeneratedSample,
    generated_samples_to_judge_records,
    parse_generated_samples,
)


def test_parse_generated_samples_validates_expected_ids_and_levels() -> None:
    samples = parse_generated_samples(
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "samples": [
                                    {
                                        "id": "generated-001",
                                        "domain": "Wohnsitzbestätigung",
                                        "source_text": "Die gesuchstellende Person reicht ein.",
                                        "simplifications": {
                                            "VS": "Die Person reicht ein.",
                                            "ES": "Die Person gibt das Formular ab.",
                                            "LS": "Geben Sie das Formular ab.",
                                        },
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        },
        expected_count=1,
        expected_start_index=1,
        id_prefix="generated",
    )

    assert samples[0].source_id == "generated-001"
    assert samples[0].simplifications


def test_parse_generated_samples_rejects_missing_level() -> None:
    with pytest.raises(ValueError, match="LS"):
        parse_generated_samples(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "samples": [
                                        {
                                            "id": "generated-001",
                                            "domain": "Steuern",
                                            "source_text": "Der Bescheid gilt.",
                                            "simplifications": {
                                                "VS": "Der Bescheid gilt.",
                                                "ES": "Der Brief gilt.",
                                            },
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
            expected_count=1,
            expected_start_index=1,
            id_prefix="generated",
        )


def test_generated_samples_to_judge_records_expands_each_level() -> None:
    records = generated_samples_to_judge_records(
        [
            GeneratedSample(
                source_id="generated-001",
                domain="Steuern",
                source_text="Der Bescheid gilt.",
                simplifications={
                    TargetLevel.VS: "Der Bescheid gilt.",
                    TargetLevel.ES: "Der Brief gilt.",
                    TargetLevel.LS: "Dieser Brief gilt.",
                },
            )
        ],
        generation_model="test-model",
        prompt_version="test-v1",
    )

    assert [record["target_level"] for record in records] == ["VS", "ES", "LS"]
    assert records[0]["id"] == "generated-001-VS"
    assert records[0]["metadata"]["generation_model"] == "test-model"
