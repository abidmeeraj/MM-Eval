# MM-Eval Metrics Guide

This guide documents all evaluation metric components used in the MM-Eval framework.

## Overview

MMEval evaluates multimodal summaries across multiple dimensions:

| Component | Script | Dimensions Evaluated |
|-----------|--------|---------------------|
| **G-Eval** | `deepeval_local_llm_runner.py` | Coherence, Fluency, Relevance (text) |
| **OpenFactScore** | `evaluate_my_summaries.py` | Factual Consistency |
| **Image-Text Relevance** | `evaluate_relevance.py` | Image-Text Alignment (MLLM-as-Judge) |
| **Image Diversity** | `evaluate_diversity.py` | Visual Diversity (TCE - Truncated CLIP Entropy) |

### Results folder per input file

All scripts read `evaluation.input_file` and `evaluation.output_directory` from `configurations.json`. Outputs are written under a **dedicated subfolder** so you can run evaluations for multiple input files and keep results separate:

- **Subfolder name**: By default it is the **input file basename without extension** (e.g. `data/my_dataset.csv` → `results/my_dataset/`).
- **Override**: Set `evaluation.results_subdir` in `configurations.json` to a string (e.g. `"my_experiment"`) to use that name instead.

Example layout after running all components for two different inputs:

```
results/
  my_dataset/
    evaluation_results_<timestamp>.csv
    openfactscore_results_<timestamp>.csv
    relevance_results_<timestamp>.csv
    diversity_results_<timestamp>.csv
    mmeval_combined_results_<timestamp>.csv
  another_dataset/
    ...
```

Change `evaluation.input_file` (and optionally `evaluation.results_subdir`) before each run to switch datasets; the combine script uses the same logic and reads from the corresponding subfolder.

---

## 1. G-Eval Component

G-Eval evaluates text quality using the framework from Liu et al. (2023): "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment" ([paper](https://arxiv.org/abs/2303.16634)).

### Dimensions Evaluated

| Dimension | Scale | Description |
|-----------|-------|-------------|
| **Relevance** | 1-5 | Selection of important content from the source. Penalizes redundancies and excess information. |
| **Coherence** | 1-5 | Collective quality of all sentences. Well-structured, well-organized, builds a coherent body of information. |
| **Fluency** | 1-3 | Grammar, spelling, punctuation, word choice, and sentence structure quality. |

### Methodology Notes

**Deviation from Original Paper:**

Our implementation differs from the original G-Eval paper in these intentional ways:

| Aspect | Original Paper | Our Implementation | Rationale |
|--------|---------------|-------------------|-----------|
| Model | GPT-4 | Mistral-7B (configurable) | Open-source, no API costs |
| Temperature | 2.0 | 0 (greedy decoding) | Reproducible results |
| Sampling | 20 samples per eval | Single generation | Faster evaluation |
| Scoring | Probability-weighted | Direct extraction | Compatible with open-source models |
| Dimensions | 4 (incl. Consistency) | 3 | Consistency handled by OpenFactScore |

**Prompts:** We use the exact criteria text from the original paper's prompts:
- [coh_detailed.txt](https://github.com/nlpyang/geval/blob/main/prompts/summeval/coh_detailed.txt)
- [flu_detailed.txt](https://github.com/nlpyang/geval/blob/main/prompts/summeval/flu_detailed.txt)
- [rel_detailed.txt](https://github.com/nlpyang/geval/blob/main/prompts/summeval/rel_detailed.txt)

**Library:** Uses official [DeepEval](https://github.com/confident-ai/deepeval) library's `GEval` class with a custom LLM wrapper.

### Running G-Eval

```bash
bash scripts/run_local.sh --component geval
```

**Configuration** (in `configurations.json`):
- `models.g_eval`: HuggingFace model ID (default: `mistralai/Mistral-7B-Instruct-v0.3`)
- `evaluation.input_file`: Input CSV path
- `evaluation.output_directory`: Results output directory
- `evaluation.columns`: Column name mappings

**Output:** `results/evaluation_results_<timestamp>.csv` with columns:
- `relevance_score`, `relevance_reason`
- `coherence_score`, `coherence_reason`
- `fluency_score`, `fluency_reason`
- `overall_score` (average of the three)

---

## 2. OpenFactScore Component

OpenFactScore evaluates factual consistency between generated summaries and source documents.

### Prerequisites

1. You are in project root:
   ```bash
   cd /path/to/MM-Eval
   ```

2. `configurations.json` has valid values for:
   - `hpc.cache_directory`
   - `hpc.venv_directory`
   - `models.openfactscorer`
   - `evaluation.input_file`, `evaluation.mode`, `evaluation.chunk_size`, etc.

3. Your virtual environment exists at `hpc.venv_directory`.

### Download Required Models

Models must be downloaded before running with offline mode enabled (`TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`).

```bash
source scripts/activate_env.sh

# Download all models
bash scripts/download_model.sh --all

# Or download a specific model
bash scripts/download_model.sh --config-key openfactscorer
```

### Download FactScore Demo Files

Run once (required for AFG):

```bash
bash scripts/download_factscore_demos.sh
```

This populates: `<cache_directory>/factscore/demos/demons.json`

### Running OpenFactScore

```bash
bash scripts/run_local.sh --component openfactscore
```

**What the script does:**
- Reads settings from `configurations.json`
- Activates your configured venv
- Runs `evaluate_my_summaries.py evaluate-batch`
- Enables `--fresh-cache` to clear runtime artifacts each run
- Writes logs to `logs/openfactscore_<timestamp>.log`
- Writes results to `results/openfactscore_results_<timestamp>.csv`

---

## 3. Image-Text Relevance Component

Image-Text Relevance evaluates how well selected images align with the generated summary using LLaVA as an MLLM-as-Judge.

### How It Works

The component uses a multimodal LLM (LLaVA) to assess whether selected images are relevant to and support the text content. This is an "MLLM-as-Judge" approach where the model scores image-text pairs.

### Scoring

| Score | Meaning |
|-------|---------|
| 1 | Images are not relevant to the text |
| 2 | Images are somewhat relevant but don't strongly support the text |
| 3 | Images are relevant and support the text well |
| 4 | Images are highly relevant and enhance understanding |
| 5 | Images are perfectly aligned and essential to the content |

### Running Image-Text Relevance

```bash
bash scripts/run_local.sh --component relevance
```

**Configuration** (in `configurations.json`):

```json
{
  "models": {
    "relevance_model": "llava-hf/llava-v1.6-mistral-7b-hf"
  },
  "relevance": {
    "multi_image_mode": "together",
    "include_reasoning": true,
    "max_new_tokens": 512,
    "use_flash_attention": true,
    "use_4bit": false,
    "images_lmdb_path": "data/images.lmdb"
  }
}
```

| Setting | Description |
|---------|-------------|
| `multi_image_mode` | `"together"` (evaluate all images at once) or `"individual"` (average scores) |
| `include_reasoning` | Include model's reasoning in output |
| `use_flash_attention` | Use Flash Attention 2 for faster inference |
| `use_4bit` | Use 4-bit quantization to reduce memory |
| `images_lmdb_path` | Path to LMDB database containing images |

**Download Model First:**

```bash
bash scripts/download_model.sh --config-key relevance_model
```

**Output:** `results/relevance_results_<timestamp>.csv` with columns:
- `relevance_score` (1-5)
- `relevance_reasoning` (if `include_reasoning: true`)

---

## 4. Image Diversity Component

Image Diversity measures the visual variety in the selected image set using TCE (Truncated CLIP Entropy).

### How It Works

The component uses CLIP embeddings to compute visual diversity:
1. Images are encoded into CLIP embedding space
2. Eigenvalues of the embedding covariance matrix are computed
3. TCE (Truncated CLIP Entropy) is calculated using the top-k eigenvalues
4. Higher scores indicate more diverse image selections

### Metric: TCE (Truncated CLIP Entropy)

TCE measures the "spread" of images in the CLIP embedding space:
- **Higher TCE** = More visually diverse images (different subjects, scenes, perspectives)
- **Lower TCE** = More similar/redundant images

The `n_eigs` parameter controls how many eigenvalues to use (automatically reduced if fewer images are available).

### Running Image Diversity

```bash
bash scripts/run_local.sh --component diversity
```

**Configuration** (in `configurations.json`):

```json
{
  "models": {
    "clip_diversity": "ViT-B/32"
  },
  "diversity": {
    "div_type": "TCE",
    "n_eigs": 20,
    "batch_size": 16,
    "images_lmdb_path": "data/images.lmdb"
  }
}
```

| Setting | Description |
|---------|-------------|
| `div_type` | Diversity metric type: `"TCE"` (Truncated CLIP Entropy) or `"TIE"` (Truncated Inception Entropy) |
| `n_eigs` | Number of eigenvalues for truncation (default: 20, reduced if fewer images) |
| `batch_size` | Batch size for image processing |
| `images_lmdb_path` | Path to LMDB database containing images |
| `clip_diversity` | CLIP model variant: `ViT-B/32`, `ViT-B/16`, `ViT-L/14`, `ViT-L/14@336px` |

**Prerequisites:**

1. Install the `image-diversity` library:
   ```bash
   pip install image-diversity
   ```

2. CLIP models are cached in `~/.cache/clip/` (downloaded automatically on first use)

**Output:** `results/diversity_results_<timestamp>.csv` with columns:
- `diversity_score` (TCE value)
- `num_images` (number of images evaluated)

---

## 5. Combining Scores: MM-Eval Final Score

After all four component evaluations have completed, combine their results and compute the overall MM-Eval score using the script below. The combination step merges results by sample ID, normalizes each metric to a common [0, 1] scale, and applies learned weights from the MM-Eval benchmark (see [docs/MMEval_Methodology.md](MMEval_Methodology.md) for formulas and weights).

### Prerequisites

- All four component scripts must have been run and produced result files in the **same results subfolder** (see "Results folder per input file" above), e.g.:
  - `results/<subdir>/evaluation_results_<timestamp>.csv` (G-Eval)
  - `results/<subdir>/openfactscore_results_<timestamp>.csv`
  - `results/<subdir>/relevance_results_<timestamp>.csv`
  - `results/<subdir>/diversity_results_<timestamp>.csv`

### Running the combination

```bash
bash scripts/run_local.sh --component combine
```

The runner reads `configurations.json`, auto-detects the latest result file from each component in the results subfolder, and writes combined output to `results/<subdir>/mmeval_combined_results_<timestamp>.csv`.

**Or run the Python script directly:**

```bash
# Auto-detect latest result files in results/
python3 src/compute_mmeval_combined.py --auto --results_dir results --output results/mmeval_combined_results.csv

# Or specify result files explicitly
python3 src/compute_mmeval_combined.py \
  --geval results/evaluation_results_20260213_110458.csv \
  --openfactscore results/openfactscore_results_20260213_110436.csv \
  --relevance results/relevance_results_20260213_110523.csv \
  --diversity results/diversity_results_20260213_110520.csv \
  --output results/mmeval_combined_results.csv
```

### Output file format

The file `results/mmeval_combined_results_<timestamp>.csv` contains:

| Column group | Columns | Description |
|--------------|---------|-------------|
| ID | `id` | Sample identifier |
| Raw scores | `geval_coherence`, `geval_fluency`, `geval_relevance`, `openfactscore`, `relevance_llava`, `diversity_tce` | Original component scores (various scales) |
| Normalized | `*_norm` for each raw metric | All metrics scaled to [0, 1] |
| Pillars | `S_text`, `S_relevance`, `S_diversity` | Text quality pillar and direct use of relevance/diversity normalized scores |
| Final | `MM_Eval_Score` | Combined MM-Eval score (weighted sum of pillars, in [0, 1]) |

Samples missing one or more component scores will have NaN for those components; the final score is still computed from available pillars. For full details on normalization and weights, see [docs/MMEval_Methodology.md](MMEval_Methodology.md).

---

## 6. Monitoring Jobs and Outputs

### Check Job Status

```bash
qstat -u $USER
```

### View Logs

```bash
# G-Eval logs
ls -t logs/evaluation_*.log | head -1
tail -f logs/evaluation_<timestamp>.log

# OpenFactScore logs
ls -t logs/openfactscore_*.log | head -1
tail -f logs/openfactscore_<timestamp>.log

# Relevance logs
ls -t logs/relevance_*.log | head -1
tail -f logs/relevance_<timestamp>.log

# Diversity logs
ls -t logs/diversity_*.log | head -1
tail -f logs/diversity_<timestamp>.log

# MM-Eval combine logs
ls -t logs/mmeval_combine_*.log | head -1
tail -f logs/mmeval_combine_<timestamp>.log
```

### Inspect Results

```bash
# G-Eval results (under results/<subdir>/)
ls -t results/*/evaluation_results_*.csv | head -1

# OpenFactScore results
ls -t results/*/openfactscore_results_*.csv | head -1

# Relevance results
ls -t results/*/relevance_results_*.csv | head -1

# Diversity results
ls -t results/*/diversity_results_*.csv | head -1

# MM-Eval combined results (replace <subdir> with your input-based folder, e.g. my_dataset)
ls -t results/<subdir>/mmeval_combined_results_*.csv | head -1
# Or list all combined results across subfolders
find results -name 'mmeval_combined_results_*.csv' -type f | head -5
```

---

## 7. Reproducibility and Determinism

### Understanding LLM Non-Determinism

Even with `temperature=0` (greedy decoding), LLM inference can produce different results across runs due to several factors:

| Source | Cause | Impact |
|--------|-------|--------|
| **Batch Invariance** | GPU kernel output depends on batch size; different system loads cause different batching | Primary source of variance |
| **Floating-Point Non-Associativity** | Parallel GPU operations may sum values in different orders | Small numerical differences cascade |
| **Random Seeds** | Unset RNG seeds in PyTorch, NumPy, or Python | Affects dropout, initialization |
| **cuDNN Benchmarking** | Selects different algorithms based on runtime conditions | Varies per run |

### Determinism Settings in MMEval

Both the G-Eval script (`deepeval_local_llm_runner.py`) and OpenFactScore script (`evaluate_my_summaries.py`) include comprehensive determinism settings:

```python
# Called automatically before model loading:
set_deterministic_mode(seed=42)  # Default seed
```

This function:
1. Sets random seeds for Python, NumPy, PyTorch (CPU & CUDA)
2. Disables cuDNN benchmarking and enables deterministic mode
3. Configures `CUBLAS_WORKSPACE_CONFIG` for deterministic matrix multiplications
4. Enables PyTorch's deterministic algorithms mode

### OpenFactScore Patching Details

The `factscore` library (used by OpenFactScore) has a specific source of non-determinism that required a monkey-patch fix. The issue is in the `HFmodel._generate` method located at:

```
./.cache/huggingface/.evaluation_metric/lib/python3.10/site-packages/factscore/HFmodel.py
```

**Original problematic code (line 108):**
```python
do_sample=False if force_id else True,
```

This means:
- **AFV (Atomic Fact Verification)** with logits enabled: `do_sample=False` (deterministic)
- **AFG (Atomic Fact Generation)**: `do_sample=True` (**non-deterministic!**)

Since AFG is used to extract atomic facts from summaries, every run produced different facts, leading to different verification scores.

**MMEval's fix in `evaluate_my_summaries.py`:**

The script includes a monkey-patch that overrides `HFmodel._generate` to always use deterministic generation:

```python
def patched_generate(self, prompts, ...):
    # ... setup code ...
    gen_outputs = self.model.generate(
        curr_input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_output_length,
        return_dict_in_generate=True,
        force_words_ids=force_id,
        output_scores=True,
        num_beams=2 if force_id else 1,
        do_sample=False,  # ALWAYS use greedy decoding for determinism
        temperature=1.0,
    )
    # ... processing code ...

hf_module.HFmodel._generate = patched_generate
```

This patch is applied automatically when the script loads, before any models are initialized. The patch ensures that both AFG and AFV use greedy decoding (`do_sample=False`), eliminating the primary source of non-determinism.

### Controlling Reproducibility

**Command-line seed override (G-Eval):**
```bash
python deepeval_local_llm_runner.py evaluate-batch \
  --input data.csv --output results.csv --seed 123
```

**Command-line seed override (OpenFactScore):**
```bash
python evaluate_my_summaries.py evaluate-batch \
  --input data.csv --output results.csv --seed 123
```

**Environment (set in `scripts/run_local.sh` and `scripts/activate_env.sh`):**
```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

### Important Caveats

- **100% determinism is not guaranteed** on GPUs due to batch-size-dependent kernel behavior
- **Cross-hardware reproducibility** is not guaranteed (different GPUs may produce different results)
- **Cross-library-version reproducibility** may vary with PyTorch/CUDA updates
- For **strict reproducibility**, run on CPU (significantly slower but more deterministic)

### References

- [PyTorch Reproducibility Documentation](https://pytorch.org/docs/stable/notes/randomness.html)
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference) (Thinking Machines Lab)
- [The Temperature=0 Myth](https://mikulskibartosz.name/why-temperature-0-isnt-deterministic)

---

## 8. Common Issues

### G-Eval Issues

- **JSON parsing errors**: The custom LLM includes JSON repair logic for malformed outputs. If persistent, check model is generating valid JSON.
- **CUDA out of memory**: Reduce `evaluation.max_length` in config or use a smaller model.

### OpenFactScore Issues

- **Offline model not found**: Re-run model download step for `openfactscorer`.
- **Missing demo files**: Re-run `bash scripts/download_factscore_demos.sh`.
- **Missing `roberta_stopwords.txt`**: The script attempts to download it automatically.
- **Wrong input columns**: Verify `evaluation.columns` mapping in `configurations.json`.

### Image-Text Relevance Issues

- **Model not found**: Run `bash scripts/download_model.sh --config-key relevance_model`.
- **CUDA out of memory**: Enable `use_4bit: true` in config or reduce batch processing.
- **Flash Attention errors**: The script automatically falls back to standard attention if Flash Attention fails.
- **LMDB not found**: Verify `relevance.images_lmdb_path` points to a valid LMDB database.
- **Missing images**: Ensure all image paths in your CSV exist in the LMDB database.

### Image Diversity Issues

- **Library not found**: Install with `pip install image-diversity` in your virtual environment.
- **Timeout during check**: The script uses lightweight checks that don't load models. If you see "image-diversity library not available", verify installation with `pip show image-diversity`.
- **CLIP model download failed**: CLIP models are cached in `~/.cache/clip/`. Ensure network access on first run or pre-download models.
- **LMDB not found**: Verify `diversity.images_lmdb_path` points to a valid LMDB database.
- **Few images warning**: If fewer images than `n_eigs`, the eigenvalue count is automatically reduced.
- **CUDA out of memory**: Reduce `diversity.batch_size` in config.

---

## 9. Configuration Reference

Key settings in `configurations.json`:

```json
{
  "hpc": {
    "cache_directory": "./.cache/huggingface/",
    "venv_directory": "./venv"
  },
  "models": {
    "g_eval": "mistralai/Mistral-7B-Instruct-v0.3",
    "openfactscorer": "mistralai/Mistral-7B-Instruct-v0.1",
    "relevance_model": "llava-hf/llava-v1.6-mistral-7b-hf",
    "clip_diversity": "ViT-B/32"
  },
  "evaluation": {
    "input_file": "path/to/input.csv",
    "output_directory": "results",
    "mode": "batch",
    "max_length": 1024,
    "columns": {
      "id": "id",
      "source_text": "original_text",
      "system_summary": "system_summary",
      "reference_summary": "reference_summary",
      "selected_images": "image_paths"
    }
  },
  "relevance": {
    "multi_image_mode": "together",
    "include_reasoning": true,
    "max_new_tokens": 512,
    "use_flash_attention": true,
    "use_4bit": false,
    "images_lmdb_path": "data/images.lmdb"
  },
  "diversity": {
    "div_type": "TCE",
    "n_eigs": 20,
    "batch_size": 16,
    "images_lmdb_path": "data/images.lmdb"
  }
}
```

---

## References

- MM-Eval methodology (normalization, weights, formula): [docs/MMEval_Methodology.md](MMEval_Methodology.md)
- G-Eval Paper: Liu et al. (2023) "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment" - [arXiv:2303.16634](https://arxiv.org/abs/2303.16634)
- G-Eval Official Code: [github.com/nlpyang/geval](https://github.com/nlpyang/geval)
- DeepEval Library: [github.com/confident-ai/deepeval](https://github.com/confident-ai/deepeval)
- DeepEval G-Eval Docs: [docs.confident-ai.com/docs/metrics-llm-evals](https://docs.confident-ai.com/docs/metrics-llm-evals)
- Image Diversity Library: [pypi.org/project/image-diversity](https://pypi.org/project/image-diversity/)
- CLIP Paper: Radford et al. (2021) "Learning Transferable Visual Models From Natural Language Supervision" - [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
