# MM-Eval Examples

This folder contains minimal sample data for smoke-testing the evaluation pipeline.

## Files

| File | Purpose |
|------|---------|
| `sample_input.csv` | Two-row CSV matching the column mapping in `configurations.json` |
| `my_source_documents.jsonl` | Demo source documents for OpenFactScore-only testing |

## CSV format

Required columns (names can be remapped in `configurations.json` under `evaluation.columns`):

- `id` — unique instance identifier
- `text` — source document (mapped to `source_text`)
- `generated_summary` — system summary to evaluate
- `reference_summary` — optional reference summary
- `selected_images` — optional; pipe- or comma-separated image paths for relevance/diversity

## Full benchmark data

The MM-Eval benchmark dataset is **not bundled** in this repository. Place your CSV and LMDB files under `data/` (see `data/README.md`) and update `evaluation.input_file` in `configurations.json`.

## Quick smoke test (text-only)

1. Set `evaluation.input_file` to `examples/sample_input.csv`
2. Set `evaluation.max_instances` to `1` for a fast run
3. Run: `bash scripts/run_local.sh --component geval`

For multimodal evaluation you must also create an image LMDB with `src/create_mm_eval_lmdb.py`.
