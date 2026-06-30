#!/bin/bash
# Run MM-Eval components locally (no PBS).
# Usage:
#   bash scripts/run_local.sh                  # all components + combine
#   bash scripts/run_local.sh --component geval  # single component

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${CONFIG:-configurations.json}"
COMPONENT="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --component) COMPONENT="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

if [ -f "scripts/activate_env.sh" ]; then
  # shellcheck disable=SC1091
  source scripts/activate_env.sh
elif [ -d "venv" ]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
  export HF_HOME="${HF_HOME:-./.cache/huggingface}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-./.cache/huggingface}"
fi

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}${ROOT_DIR}"
export DEEPEVAL_TELEMETRY_OPT_OUT=YES
export POSTHOG_DISABLED=1

read_config() {
  python3 - "$CONFIG" "$1" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
key = sys.argv[2]
if key == "input_file":
    print(cfg["evaluation"]["input_file"])
elif key == "output_dir":
    print(cfg["evaluation"]["output_directory"])
elif key == "max_instances":
    v = cfg["evaluation"].get("max_instances")
    print("" if v is None else v)
elif key == "skip_instances":
    print(cfg["evaluation"].get("skip_instances", 0))
elif key == "max_length":
    print(cfg["evaluation"].get("max_length", 2048))
elif key == "results_subdir":
    v = cfg["evaluation"].get("results_subdir")
    if v:
        print(v)
    else:
        import os
        p = cfg["evaluation"]["input_file"]
        print(os.path.splitext(os.path.basename(p))[0])
PY
}

INPUT_FILE="$(read_config input_file)"
OUTPUT_BASE="$(read_config output_dir)"
RESULTS_SUBDIR="$(read_config results_subdir)"
RESULTS_DIR="${OUTPUT_BASE}/${RESULTS_SUBDIR}"
MAX_INSTANCES="$(read_config max_instances)"
SKIP_INSTANCES="$(read_config skip_instances)"
MAX_LENGTH="$(read_config max_length)"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S)"

mkdir -p "$RESULTS_DIR" logs

run_geval() {
  local out="${RESULTS_DIR}/evaluation_results_${TIMESTAMP}.csv"
  local cmd=(python3 deepeval_local_llm_runner.py evaluate-batch
    --input "$INPUT_FILE" --output "$out" --config "$CONFIG"
    --max_length "$MAX_LENGTH" --skip_rows "$SKIP_INSTANCES")
  if [ -n "$MAX_INSTANCES" ]; then
    cmd+=(--max_rows "$MAX_INSTANCES")
  fi
  echo "Running G-Eval -> $out"
  "${cmd[@]}"
}

run_openfactscore() {
  local out="${RESULTS_DIR}/openfactscore_results_${TIMESTAMP}.csv"
  local cmd=(python3 evaluate_my_summaries.py evaluate-batch
    --input "$INPUT_FILE" --output "$out" --config "$CONFIG"
    --skip_rows "$SKIP_INSTANCES")
  if [ -n "$MAX_INSTANCES" ]; then
    cmd+=(--max_rows "$MAX_INSTANCES")
  fi
  echo "Running OpenFactScore -> $out"
  "${cmd[@]}"
}

run_relevance() {
  local out="${RESULTS_DIR}/relevance_results_${TIMESTAMP}.csv"
  echo "Running Relevance -> $out"
  python3 evaluate_relevance.py evaluate-batch \
    --input "$INPUT_FILE" --output "$out" --config "$CONFIG"
}

run_diversity() {
  local out="${RESULTS_DIR}/diversity_results_${TIMESTAMP}.csv"
  echo "Running Diversity -> $out"
  python3 evaluate_diversity.py evaluate-batch \
    --input "$INPUT_FILE" --output "$out" --config "$CONFIG"
}

run_combine() {
  local out="${RESULTS_DIR}/mmeval_combined_results_${TIMESTAMP}.csv"
  echo "Combining results -> $out"
  python3 src/compute_mmeval_combined.py --auto --results_dir "$RESULTS_DIR" --output "$out"
}

case "$COMPONENT" in
  geval) run_geval ;;
  openfactscore) run_openfactscore ;;
  relevance) run_relevance ;;
  diversity) run_diversity ;;
  combine) run_combine ;;
  all)
    run_geval
    run_openfactscore
    run_relevance
    run_diversity
    run_combine
    ;;
  *)
    echo "Unknown component: $COMPONENT"
    echo "Valid: geval, openfactscore, relevance, diversity, combine, all"
    exit 1
    ;;
esac

echo "Done."
