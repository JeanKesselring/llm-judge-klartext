# Klartext LLM Judge

CLI for evaluating German simplified-language outputs against `rules_overview.xlsx`.

## Usage

Create a `.env` file with `OPENROUTER_API_KEY`, then adjust `config.yaml` as needed.

```bash
uv sync
uv run klartext-judge rules LS
uv run klartext-judge judge data/example_difficult_language.txt data/example_ls.txt results.jsonl --target-level LS --judge-type faithfulness
uv run klartext-judge judge-jsonl examples.jsonl results.jsonl --judge-type faithfulness
```

The `judge` command reads the original text and simplified text from separate UTF-8 text
files. Use `--target-level VS`, `--target-level ES`, or `--target-level LS` to select the
rules for the simplified text. Example text files are in `data/`:

- `example_difficult_language.txt`
- `example_vs.txt`
- `example_es.txt`
- `example_ls.txt`

Batch input for `judge-jsonl` uses JSONL records:

```json
{"id":"example-001","target_level":"VS","source_text":"Original","simplified_text":"Vereinfacht","metadata":{}}
```

Results are written as JSONL with one verdict object per judged sample.

## Generate Test Samples

Generate 20 synthetic Behördendeutsch samples with VS, ES, and LS simplifications through
OpenRouter:

```bash
uv run python scripts/generate_samples.py data/generated_samples.jsonl
```

This writes 60 judge-ready JSONL records: one VS, ES, and LS record for each generated
source text. You can judge all generated records with:

```bash
uv run klartext-judge judge-jsonl data/generated_samples.jsonl generated_results.jsonl --judge-type full
```
