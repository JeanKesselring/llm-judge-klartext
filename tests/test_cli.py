from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from klartext_judge.cli import app
from klartext_judge.models import JudgeDecision


class FakeOpenRouterJudgeClient:
    def __init__(self, config: object) -> None:
        self.config = config

    def judge(self, messages: list[dict[str, str]]) -> JudgeDecision:
        assert messages
        return JudgeDecision(
            verdict="pass",
            critique="Der Text ist bedeutungstreu.",
            failed_rules=(),
        )


def test_judge_command_with_mocked_provider(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("klartext_judge.cli.OpenRouterJudgeClient", FakeOpenRouterJudgeClient)
    config_path = tmp_path / "config.yaml"
    original_path = tmp_path / "original.txt"
    simplified_path = tmp_path / "simplified.txt"
    output_path = tmp_path / "output.jsonl"
    config_path.write_text(
        f"""
provider:
  endpoint: "https://example.invalid"
  model: "test-model"
  temperature: 0
  timeout_seconds: 1
  max_retries: 0
  prompt_version: "test-v1"
rules:
  workbook_path: "{Path.cwd() / "rules_overview.xlsx"}"
  include_omitted_in_prompt: false
""".strip(),
        encoding="utf-8",
    )
    original_path.write_text("Senden Sie das Formular.", encoding="utf-8")
    simplified_path.write_text("Senden Sie das Formular.", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "judge",
            str(original_path),
            str(simplified_path),
            str(output_path),
            "--target-level",
            "VS",
            "--id",
            "1",
            "--judge-type",
            "faithfulness",
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["id"] == "1"
    assert output["verdict"] == "pass"
    assert output["model"] == "test-model"


def test_judge_jsonl_command_with_mocked_provider(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("klartext_judge.cli.OpenRouterJudgeClient", FakeOpenRouterJudgeClient)
    config_path = tmp_path / "config.yaml"
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    config_path.write_text(
        f"""
provider:
  endpoint: "https://example.invalid"
  model: "test-model"
  temperature: 0
  timeout_seconds: 1
  max_retries: 0
  prompt_version: "test-v1"
rules:
  workbook_path: "{Path.cwd() / "rules_overview.xlsx"}"
  include_omitted_in_prompt: false
""".strip(),
        encoding="utf-8",
    )
    input_path.write_text(
        json.dumps(
            {
                "id": "1",
                "target_level": "VS",
                "source_text": "Senden Sie das Formular.",
                "simplified_text": "Senden Sie das Formular.",
                "metadata": {},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        app,
        [
            "judge-jsonl",
            str(input_path),
            str(output_path),
            "--judge-type",
            "faithfulness",
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["id"] == "1"
    assert output["verdict"] == "pass"
    assert output["model"] == "test-model"
