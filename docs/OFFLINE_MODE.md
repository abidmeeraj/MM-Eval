# Offline Mode

Run MM-Eval without internet access after models and dependencies are installed locally.

## When you need this

- Your machine has no network during evaluation
- You want to avoid Hugging Face re-downloads or update checks
- You want to disable DeepEval telemetry

## What may try to reach the internet

| Component | Behavior | Fix |
|-----------|----------|-----|
| **Hugging Face Transformers** | Downloads models/tokenizers if missing from cache | Pre-download models; set offline env vars |
| **DeepEval** | Sends anonymous telemetry to PostHog | Disable via env vars (done automatically in our scripts) |

## One-time setup (with internet)

```bash
bash scripts/setup_environment.sh
source scripts/activate_env.sh

# Download all models referenced in configurations.json
bash scripts/download_model.sh --all

# Or download individually
bash scripts/download_model.sh --config-key g_eval
bash scripts/download_model.sh --config-key openfactscorer
bash scripts/download_model.sh --config-key relevance_model
```

Verify models are cached:

```bash
ls ./.cache/huggingface/hub/
# Expect folders like: models--mistralai--Mistral-7B-Instruct-v0.3
```

Also ensure OpenFactScore assets exist (handled by `setup_environment.sh` / `setup.ps1`):

- `roberta_stopwords.txt` in the project root
- `.cache/factscore/demos/demons.json`

## Environment variables

These are set automatically by `scripts/activate_env.sh` and `scripts/run_local.sh`:

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export DEEPEVAL_TELEMETRY_OPT_OUT=YES
export POSTHOG_DISABLED=1

export HF_HOME="./.cache/huggingface"
export XDG_CACHE_HOME="./.cache/huggingface"
```

Cache paths come from `configurations.json` → `hpc.cache_directory`.

## Run offline

```bash
source scripts/activate_env.sh
bash scripts/run_local.sh
```

Or a single component:

```bash
bash scripts/run_local.sh --component geval
```

## Quick verification

**Check env vars:**

```bash
source scripts/activate_env.sh
env | grep -E "(TRANSFORMERS_OFFLINE|HF_HUB_OFFLINE|DEEPEVAL|POSTHOG|HF_HOME)"
```

**Test model load from cache:**

```python
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import AutoTokenizer
AutoTokenizer.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3",
    local_files_only=True,
)
print("OK: loaded from local cache")
```

## Common errors

### `HTTPSConnectionPool... Max retries exceeded`

DeepEval telemetry is trying to reach the network. Ensure:

```bash
export DEEPEVAL_TELEMETRY_OPT_OUT=YES
export POSTHOG_DISABLED=1
```

(`run_local.sh` and `activate_env.sh` already set these.)

### `Cannot download model` / `OSError: Can't load tokenizer`

The model is not in your local cache. On a machine with internet:

```bash
bash scripts/download_model.sh --config-key g_eval
```

Then copy `./.cache/huggingface/` to the offline machine if needed.

### `FileNotFoundError: roberta_stopwords.txt`

Re-run setup:

```bash
bash scripts/setup_environment.sh
# or on Windows: .\setup.ps1
```

## Checklist before going offline

- [ ] Virtual environment created (`scripts/setup_environment.sh` or `setup.ps1`)
- [ ] All required models downloaded (`bash scripts/download_model.sh --all`)
- [ ] `roberta_stopwords.txt` and FactScore demos present
- [ ] `configurations.json` points to your local cache and input CSV
- [ ] Smoke test passed: `bash scripts/run_local.sh --component geval` with `evaluation.max_instances: 1`

## Related documentation

- [docs/MMEval_Guide.md](docs/MMEval_Guide.md) — full pipeline
- [README.md](README.md) — setup and quick start
