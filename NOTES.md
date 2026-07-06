# Notes

- 2026-07-02: Removed the deterministic checking layer from the judge path. For initial
  calibration, the rule workbook and LLM prompt should be the only sources of judgment so
  regex-based checks do not create a second hidden rule system.
- 2026-07-02: `uv run ...` currently fails on this machine before executing tools. The
  default cache path is denied by sandboxing, and a repo-local `UV_CACHE_DIR` avoids that
  permission issue but hits a `uv` runtime panic in `system-configuration`.
- 2026-07-06: The judge is now intended as a direct model-verdict CLI. Expert-label
  comparison is no longer part of the public workflow; inputs should contain the original
  text, simplified text, target level, and optional metadata only.
- 2026-07-06: Synthetic OpenRouter sample generation writes judge-ready JSONL by expanding
  each Behördendeutsch source sample into three records, one each for VS, ES, and LS.
