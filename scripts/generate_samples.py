from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from klartext_judge.config import load_config
from klartext_judge.sample_generation import generate_samples


def main(
    output_jsonl: Annotated[Path, typer.Argument(dir_okay=False)],
    count: Annotated[int, typer.Option("--count", "-n", help="Number of source samples.")] = 20,
    batch_size: Annotated[
        int, typer.Option("--batch-size", help="Number of source samples per OpenRouter call.")
    ] = 5,
    id_prefix: Annotated[
        str, typer.Option("--id-prefix", help="Prefix for generated source sample ids.")
    ] = "generated",
    temperature: Annotated[
        float, typer.Option("--temperature", help="Generation temperature.")
    ] = 0.7,
    config: Annotated[
        Path, typer.Option("--config", exists=True, dir_okay=False, help="Path to config.yaml.")
    ] = Path("config.yaml"),
) -> None:
    app_config = load_config(config)
    generate_samples(
        output_jsonl=output_jsonl,
        config=app_config.provider,
        count=count,
        batch_size=batch_size,
        id_prefix=id_prefix,
        temperature=temperature,
    )
    typer.echo(f"Wrote {count * 3} judge-ready sample record(s) to {output_jsonl}")


if __name__ == "__main__":
    typer.run(main)
