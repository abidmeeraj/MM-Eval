# MM-Eval: Measuring Multimodal Summary Quality, Alignment, and Diversity

Official implementation of **MM-Eval**, a composite metric for evaluating multimodal summaries across text quality, factual consistency, image-text alignment, and visual diversity.

> **If you use MM-Eval in your research, please cite our ACL 2026 paper** (see [Citation](#citation) below).

## Overview

MM-Eval combines four component metrics:

| Component | Script | What it measures |
|-----------|--------|------------------|
| **G-Eval** | `deepeval_local_llm_runner.py` | Text quality (coherence, fluency, relevance) |
| **OpenFactScore** | `evaluate_my_summaries.py` | Factual consistency against source documents |
| **Image-Text Relevance** | `evaluate_relevance.py` | LLaVA-based alignment of images to summary |
| **Image Diversity** | `evaluate_diversity.py` | TCE (Truncated CLIP Entropy) over selected images |
| **MM-Eval Score** | `src/compute_mmeval_combined.py` | Weighted combination of all components |

See [docs/MMEval_Methodology.md](docs/MMEval_Methodology.md) for the scoring formula and learned weights.

## Requirements

- Python 3.10+
- CUDA-capable GPU (~16 GB VRAM recommended for Mistral-7B / LLaVA)
- Hugging Face account for gated models (if using Llama variants)
- Git (for OpenFactScore and CLIP dependencies)

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/abidmeeraj/MM-Eval
cd MM-Eval
cp configurations.example.json configurations.json   # optional; default config is included
# Edit configurations.json: set input_file, model choices, and paths
```

### 2. Set up the environment

**Linux / macOS:**

```bash
bash scripts/setup_environment.sh
source scripts/activate_env.sh
```

**Windows (PowerShell):**

```powershell
.\setup.ps1
```

Pre-download models (recommended before offline runs):

```bash
bash scripts/download_model.sh --all
```

### 3. Prepare your data

- Place your CSV under `data/` (see [data/README.md](data/README.md))
- For multimodal evaluation, create an image LMDB: `python src/create_mm_eval_lmdb.py --output data/images.lmdb`
- A minimal text-only sample is in [examples/sample_input.csv](examples/sample_input.csv)

Update `evaluation.input_file` and column mappings in `configurations.json`.

### 4. Run evaluation

**Local (recommended for first run):**

```bash
# All components + combine
bash scripts/run_local.sh

# Single component
bash scripts/run_local.sh --component geval
bash scripts/run_local.sh --component openfactscore
bash scripts/run_local.sh --component relevance
bash scripts/run_local.sh --component diversity
bash scripts/run_local.sh --component combine
```

Results are written to `results/<dataset_name>/`.

## Project Structure

```
MM-Eval/
├── configurations.json          # Main config (paths, models, columns)
├── deepeval_local_llm_runner.py # G-Eval component
├── evaluate_my_summaries.py     # OpenFactScore component
├── evaluate_relevance.py        # Image-text to summary relevance (LLaVA)
├── evaluate_diversity.py        # Image diversity (TCE)
├── src/compute_mmeval_combined.py
├── scripts/run_local.sh         # Local pipeline runner
├── examples/                    # Sample data
├── docs/                        # Pipeline guide, methodology, offline setup
```

## Documentation

| Topic | Document |
|-------|----------|
| Full pipeline | [docs/MMEval_Guide.md](docs/MMEval_Guide.md) |
| Scoring formula | [docs/MMEval_Methodology.md](docs/MMEval_Methodology.md) |
| Offline / air-gapped | [docs/OFFLINE_MODE.md](docs/OFFLINE_MODE.md) |

## Citation

If you use MM-Eval, please cite:

```bibtex
@inproceedings{ali2026measuring,
  title={Measuring What Matters Beyond Text: Evaluating Multimodal Summaries by Quality, Alignment, and Diversity},
  author={Ali, Abid and Molla, Diego and Naseem, Usman},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={28983--28996},
  year={2026}
}
```

See also [CITATION.bib](CITATION.bib) and [CITATION.cff](CITATION.cff).

### Related work

If you use individual components, please also cite the upstream methods:

- **OpenFactScore**: [Lage & Ostermann (2025)](https://arxiv.org/abs/2507.05965)
- **G-Eval**: [Liu et al. (2023)](https://arxiv.org/abs/2303.16634)
- **CLIP / TCE diversity**: [Radford et al. (2021)](https://arxiv.org/abs/2103.00020)

## License

This project is licensed under the [Apache License 2.0](LICENSE).

Academic use: please cite Ali et al. (ACL 2026 Findings) when using MM-Eval in published work. See [NOTICE](NOTICE) for details.
