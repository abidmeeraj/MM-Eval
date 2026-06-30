# Data Directory

This directory is **gitignored**. Place your evaluation data here:

```
data/
  my_dataset.csv          # Input CSV (update configurations.json)
  images.lmdb             # LMDB for relevance/diversity (create with src/create_mm_eval_lmdb.py)
  meta_eval_data/         # Optional folder-based layout for src/prepare_mm_eval_data.py
```

See `examples/sample_input.csv` for the expected CSV schema and `docs/MMEval_Guide.md` for the full data preparation workflow.

The MM-Eval benchmark dataset is not included in this repository.
