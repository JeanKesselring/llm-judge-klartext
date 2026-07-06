from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from klartext_judge.config import load_config
from klartext_judge.evaluator import Evaluator
from klartext_judge.io import read_input_records, write_jsonl
from klartext_judge.logging_config import configure_logging
from klartext_judge.models import JudgeType, TargetLevel
from klartext_judge.provider import OpenRouterJudgeClient
from klartext_judge.rules import load_rules, resolve_rules

app = typer.Typer(help="Evaluate German simplified-language outputs with LLM judges.")
logger = logging.getLogger(__name__)


@app.command()
def rules(
    target_level: Annotated[TargetLevel, typer.Argument(help="Target level: VS, ES, or LS.")],
    judge_type: Annotated[
        JudgeType, typer.Option("--judge-type", help="Rule subset to inspect.")
    ] = JudgeType.FULL,
    config: Annotated[
        Path, typer.Option("--config", exists=True, dir_okay=False, help="Path to config.yaml.")
    ] = Path("config.yaml"),
    include_omitted: Annotated[
        bool, typer.Option("--include-omitted", help="Show rules omitted from the LLM prompt.")
    ] = False,
) -> None:
    configure_logging()
    app_config = load_config(config)
    all_rules = load_rules(app_config.rules.workbook_path)
    resolved = resolve_rules(
        all_rules,
        target_level,
        judge_type,
        include_omitted_in_prompt=app_config.rules.include_omitted_in_prompt,
    )
    selected_rules = resolved.active_rules if include_omitted else resolved.prompt_rules
    for rule in selected_rules:
        typer.echo(
            json.dumps(
                {
                    "rule_id": rule.rule_id,
                    "category": rule.category,
                    "sub_category": rule.sub_category,
                    "rule_type": rule.rule_type,
                    "omit_in_prompt": rule.omit_in_prompt,
                    "instruction_de": rule.instruction_de,
                },
                ensure_ascii=False,
            )
        )


@app.command()
def judge(
    original_text_file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Original text file.")
    ],
    simplified_text_file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Simplified text file.")
    ],
    output_jsonl: Annotated[Path, typer.Argument(dir_okay=False)],
    target_level: Annotated[
        TargetLevel, typer.Option("--target-level", "-t", help="Target level: VS, ES, or LS.")
    ],
    record_id: Annotated[
        str | None, typer.Option("--id", help="Record id written to the result JSONL.")
    ] = None,
    judge_type: Annotated[
        JudgeType, typer.Option("--judge-type", help="Judge mode: faithfulness or full.")
    ] = JudgeType.FAITHFULNESS,
    config: Annotated[
        Path, typer.Option("--config", exists=True, dir_okay=False, help="Path to config.yaml.")
    ] = Path("config.yaml"),
) -> None:
    configure_logging()
    app_config = load_config(config)
    all_rules = load_rules(app_config.rules.workbook_path)
    record = {
        "id": record_id or simplified_text_file.stem,
        "target_level": target_level.value,
        "source_text": _read_text_file(original_text_file),
        "simplified_text": _read_text_file(simplified_text_file),
        "metadata": {
            "source_file": str(original_text_file),
            "simplified_file": str(simplified_text_file),
        },
    }
    client = OpenRouterJudgeClient(app_config.provider)
    evaluator = Evaluator(
        all_rules,
        app_config.provider,
        client,
        include_omitted_in_prompt=app_config.rules.include_omitted_in_prompt,
    )

    logger.info("judging record id=%s judge_type=%s", record["id"], judge_type.value)
    result = evaluator.judge_record(record, judge_type)
    write_jsonl(output_jsonl, [result])
    typer.echo(f"Wrote 1 result to {output_jsonl}")


@app.command("judge-jsonl")
def judge_jsonl(
    input_jsonl: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_jsonl: Annotated[Path, typer.Argument(dir_okay=False)],
    judge_type: Annotated[
        JudgeType, typer.Option("--judge-type", help="Judge mode: faithfulness or full.")
    ] = JudgeType.FAITHFULNESS,
    config: Annotated[
        Path, typer.Option("--config", exists=True, dir_okay=False, help="Path to config.yaml.")
    ] = Path("config.yaml"),
) -> None:
    configure_logging()
    app_config = load_config(config)
    all_rules = load_rules(app_config.rules.workbook_path)
    records = read_input_records(input_jsonl)
    client = OpenRouterJudgeClient(app_config.provider)
    evaluator = Evaluator(
        all_rules,
        app_config.provider,
        client,
        include_omitted_in_prompt=app_config.rules.include_omitted_in_prompt,
    )

    results = []
    for record in records:
        logger.info("judging record id=%s judge_type=%s", record["id"], judge_type.value)
        results.append(evaluator.judge_record(record, judge_type))
    write_jsonl(output_jsonl, results)
    typer.echo(f"Wrote {len(results)} result(s) to {output_jsonl}")


def _read_text_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise typer.BadParameter(f"Text file is empty: {path}")
    return text


if __name__ == "__main__":
    app()
