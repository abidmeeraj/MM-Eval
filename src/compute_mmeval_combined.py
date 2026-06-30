#!/usr/bin/env python3
"""
Compute MM-Eval Combined Score

Combines results from all four evaluation pipelines (G-Eval, OpenFactScore,
Relevance, Diversity), applies fixed-bound normalization, and computes the
final MM-Eval score using learned weights (hardcoded from weight learning
on the MM-Eval benchmark).

Usage:
    python src/compute_mmeval_combined.py --results_dir results --output results/mmeval_combined_results.csv
    python src/compute_mmeval_combined.py --auto --output results/mmeval_combined_results.csv
    python src/compute_mmeval_combined.py --geval results/evaluation_results_20260213.csv --openfactscore ... --relevance ... --diversity ... --output results/out.csv
"""

import os
import sys
import glob
import argparse
from datetime import datetime
import pandas as pd
import numpy as np
from typing import Optional

# Default paths
DEFAULT_RESULTS_DIR = "results"
DEFAULT_OUTPUT = "results/mmeval_combined_results.csv"

# Learned weights from MM-Eval benchmark (see docs/MMEval_Methodology.md)
# Pillar weights (Stage 2): combine S_text, S_relevance, S_diversity
PILLAR_WEIGHTS = {
    "S_text": 0.7927,
    "S_relevance": 0.0646,
    "S_diversity": 0.1427,
}

# Intra-text weights (Stage 1): build S_text from normalized text metrics
TEXT_SUBWEIGHTS = {
    "openfactscore_norm": 0.5502,
    "geval_coherence_norm": 0.2866,
    "geval_fluency_norm": 0.1465,
    "geval_relevance_norm": 0.0168,
}


def find_latest_file(pattern: str) -> Optional[str]:
    """Find the most recently modified file matching a pattern."""
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def load_geval_results(file_path: str) -> pd.DataFrame:
    """Load G-Eval results. Expected: id, relevance_score, coherence_score, fluency_score."""
    print(f"Loading G-Eval results from: {file_path}")
    df = pd.read_csv(file_path)
    id_col = "id" if "id" in df.columns else "ID"
    rename_map = {id_col: "id"}
    for col in df.columns:
        if col.endswith("_score") and "overall" not in col.lower():
            if "coherence" in col.lower():
                rename_map[col] = "geval_coherence"
            elif "fluency" in col.lower():
                rename_map[col] = "geval_fluency"
            elif "relevance" in col.lower():
                rename_map[col] = "geval_relevance"
    df = df.rename(columns=rename_map)
    keep = ["id"] + [c for c in df.columns if c.startswith("geval_")]
    df = df[[c for c in keep if c in df.columns]]
    print(f"  Loaded {len(df)} records")
    return df


def load_openfactscore_results(file_path: str) -> pd.DataFrame:
    """Load OpenFactScore results. Expected: id, openfactscore (0-100)."""
    print(f"Loading OpenFactScore results from: {file_path}")
    df = pd.read_csv(file_path)
    id_col = "id" if "id" in df.columns else "ID"
    factscore_col = None
    for col in df.columns:
        if "factscore" in col.lower() and "open" in col.lower():
            factscore_col = col
            break
    if factscore_col is None:
        for col in df.columns:
            if col == "openfactscore":
                factscore_col = col
                break
    if factscore_col is None:
        factscore_col = "openfactscore" if "openfactscore" in df.columns else df.columns[1]
    rename_map = {id_col: "id", factscore_col: "openfactscore"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    keep = ["id", "openfactscore"]
    df = df[[c for c in keep if c in df.columns]]
    print(f"  Loaded {len(df)} records")
    return df


def load_relevance_results(file_path: str) -> pd.DataFrame:
    """Load Relevance (LLaVA) results. Expected: id, relevance_score (1-5)."""
    print(f"Loading Relevance results from: {file_path}")
    df = pd.read_csv(file_path)
    id_col = None
    for c in ["id", "ID", "Article_ID"]:
        if c in df.columns:
            id_col = c
            break
    if id_col is None:
        print("  Error: No ID column found")
        return pd.DataFrame()
    rel_col = None
    for c in df.columns:
        if "relevance_score" in c.lower() and "normalized" not in c.lower():
            rel_col = c
            break
    rename_map = {id_col: "id"}
    if rel_col:
        rename_map[rel_col] = "relevance_llava"
    df = df.rename(columns=rename_map)
    keep = ["id", "relevance_llava"]
    df = df[[c for c in keep if c in df.columns]]
    print(f"  Loaded {len(df)} records")
    return df


def load_diversity_results(file_path: str) -> pd.DataFrame:
    """Load Diversity (TCE) results. Expected: id, diversity_score."""
    print(f"Loading Diversity results from: {file_path}")
    df = pd.read_csv(file_path)
    id_col = None
    for c in ["id", "ID", "Article_ID"]:
        if c in df.columns:
            id_col = c
            break
    if id_col is None:
        print("  Error: No ID column found")
        return pd.DataFrame()
    div_col = None
    for c in df.columns:
        if "diversity_score" in c.lower():
            div_col = c
            break
    rename_map = {id_col: "id"}
    if div_col:
        rename_map[div_col] = "diversity_tce"
    df = df.rename(columns=rename_map)
    keep = ["id", "diversity_tce"]
    df = df[[c for c in keep if c in df.columns]]
    print(f"  Loaded {len(df)} records")
    return df


def normalize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply fixed-bound normalization so all metrics are in [0, 1].
    Matches normalization used during weight learning.
    """
    out = df.copy()
    # G-Eval: already [0, 1]
    for col in ["geval_relevance", "geval_coherence", "geval_fluency"]:
        if col in out.columns:
            out[f"{col}_norm"] = out[col].clip(0, 1)
    # OpenFactScore: [0, 100] -> [0, 1]
    if "openfactscore" in out.columns:
        out["openfactscore_norm"] = out["openfactscore"].clip(0, 100) / 100
    # LLaVA relevance: [1, 5] -> [0, 1]
    if "relevance_llava" in out.columns:
        out["relevance_llava_norm"] = (out["relevance_llava"].clip(1, 5) - 1) / 4
    # TCE diversity: [0, 15] -> [0, 1], clip above 15
    if "diversity_tce" in out.columns:
        out["diversity_tce_norm"] = out["diversity_tce"].clip(0, 15) / 15
    return out


def compute_s_text(row: pd.Series) -> float:
    """S_text = weighted sum of normalized text metrics."""
    total_weight = 0.0
    score = 0.0
    for col, w in TEXT_SUBWEIGHTS.items():
        if col in row.index and pd.notna(row[col]):
            score += w * row[col]
            total_weight += w
    if total_weight > 0:
        return score / total_weight
    return np.nan


def compute_mm_eval_score(row: pd.Series) -> float:
    """MM_Eval_Score = weighted sum of S_text, S_relevance, S_diversity (normalized)."""
    score = 0.0
    total_weight = 0.0
    if "S_text" in row.index and pd.notna(row["S_text"]):
        score += PILLAR_WEIGHTS["S_text"] * np.clip(row["S_text"], 0, 1)
        total_weight += PILLAR_WEIGHTS["S_text"]
    if "S_relevance" in row.index and pd.notna(row["S_relevance"]):
        score += PILLAR_WEIGHTS["S_relevance"] * np.clip(row["S_relevance"], 0, 1)
        total_weight += PILLAR_WEIGHTS["S_relevance"]
    if "S_diversity" in row.index and pd.notna(row["S_diversity"]):
        score += PILLAR_WEIGHTS["S_diversity"] * np.clip(row["S_diversity"], 0, 1)
        total_weight += PILLAR_WEIGHTS["S_diversity"]
    if total_weight > 0:
        return score  # weights sum to 1, so no need to renormalize
    return np.nan


def merge_all(
    geval_df: pd.DataFrame,
    ofs_df: pd.DataFrame,
    rel_df: pd.DataFrame,
    div_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all result DataFrames on id (outer join to keep all samples)."""
    merged = pd.DataFrame()
    all_ids = set()
    for df in [geval_df, ofs_df, rel_df, div_df]:
        if not df.empty and "id" in df.columns:
            all_ids.update(df["id"].dropna().astype(str).tolist())
    if not all_ids:
        return merged
    # Start from first non-empty frame and merge others
    for df in [geval_df, ofs_df, rel_df, div_df]:
        if not df.empty and "id" in df.columns:
            if merged.empty:
                merged = df.copy()
            else:
                merged = merged.merge(df, on="id", how="outer", suffixes=("", "_dup"))
                merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Combine MM-Eval component results and compute final MM-Eval score",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results_dir", default=DEFAULT_RESULTS_DIR, help="Directory containing result CSVs")
    parser.add_argument("--geval", help="Path to G-Eval/evaluation results CSV")
    parser.add_argument("--openfactscore", help="Path to OpenFactScore results CSV")
    parser.add_argument("--relevance", help="Path to Relevance results CSV")
    parser.add_argument("--diversity", help="Path to Diversity results CSV")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output CSV path")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect latest result files in results_dir",
    )
    args = parser.parse_args()

    if args.auto:
        rdir = args.results_dir.rstrip("/")
        geval_path = find_latest_file(f"{rdir}/evaluation_results_*.csv")
        if not geval_path:
            geval_path = find_latest_file(f"{rdir}/geval_results_*.csv")
        ofs_path = find_latest_file(f"{rdir}/openfactscore_results_*.csv")
        rel_path = find_latest_file(f"{rdir}/relevance_results_*.csv")
        div_path = find_latest_file(f"{rdir}/diversity_results_*.csv")
    else:
        geval_path = args.geval
        ofs_path = args.openfactscore
        rel_path = args.relevance
        div_path = args.diversity

    print("Result files:")
    for name, path in [
        ("G-Eval", geval_path),
        ("OpenFactScore", ofs_path),
        ("Relevance", rel_path),
        ("Diversity", div_path),
    ]:
        print(f"  {name}: {path or 'Not specified'}")
    if not any([geval_path, ofs_path, rel_path, div_path]):
        print("Error: At least one result file must be provided or use --auto")
        sys.exit(1)

    geval_df = load_geval_results(geval_path) if geval_path and os.path.isfile(geval_path) else pd.DataFrame()
    ofs_df = load_openfactscore_results(ofs_path) if ofs_path and os.path.isfile(ofs_path) else pd.DataFrame()
    rel_df = load_relevance_results(rel_path) if rel_path and os.path.isfile(rel_path) else pd.DataFrame()
    div_df = load_diversity_results(div_path) if div_path and os.path.isfile(div_path) else pd.DataFrame()

    merged = merge_all(geval_df, ofs_df, rel_df, div_df)
    if merged.empty:
        print("Error: No records after merge")
        sys.exit(1)
    print(f"\nMerged {len(merged)} records")

    merged = normalize_metrics(merged)
    merged["S_text"] = merged.apply(compute_s_text, axis=1)
    merged["S_relevance"] = merged.get("relevance_llava_norm", pd.Series(dtype=float)).fillna(np.nan)
    merged["S_diversity"] = merged.get("diversity_tce_norm", pd.Series(dtype=float)).fillna(np.nan)
    merged["MM_Eval_Score"] = merged.apply(compute_mm_eval_score, axis=1)

    # Ensure column order: id, raw scores, normalized, pillars, final
    raw_cols = [c for c in ["geval_coherence", "geval_fluency", "geval_relevance", "openfactscore", "relevance_llava", "diversity_tce"] if c in merged.columns]
    norm_cols = [c for c in merged.columns if c.endswith("_norm")]
    pillar_cols = ["S_text", "S_relevance", "S_diversity", "MM_Eval_Score"]
    other_cols = [c for c in merged.columns if c not in ["id"] + raw_cols + norm_cols + pillar_cols]
    col_order = ["id"] + raw_cols + norm_cols + pillar_cols + other_cols
    merged = merged[[c for c in col_order if c in merged.columns]]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"\nSaved to {args.output} ({len(merged)} rows)")

    # --- Report individual normalized component scores ---
    print("\n======================================================")
    print("  Individual Normalized Component Scores")
    print("======================================================")

    # Text sub-components: G-Eval metrics (normalized)
    print("\n--- Text Component: G-Eval (normalized) ---")
    for col, label in [
        ("geval_coherence_norm", "G-Eval Coherence"),
        ("geval_fluency_norm", "G-Eval Fluency"),
        ("geval_relevance_norm", "G-Eval Relevance"),
    ]:
        if col in merged.columns:
            valid = merged[col].dropna()
            if len(valid) > 0:
                print(f"  {label:30s}: mean={valid.mean():.4f}, std={valid.std():.4f}, min={valid.min():.4f}, max={valid.max():.4f}")

    # Text sub-components: Factual Consistency (OpenFactScore normalized)
    print("\n--- Text Component: Factual Consistency (normalized) ---")
    if "openfactscore_norm" in merged.columns:
        valid = merged["openfactscore_norm"].dropna()
        if len(valid) > 0:
            print(f"  {'OpenFactScore':30s}: mean={valid.mean():.4f}, std={valid.std():.4f}, min={valid.min():.4f}, max={valid.max():.4f}")

    # Pillar: S_text (weighted combination of the above)
    print("\n--- Pillar Scores (normalized) ---")
    if "S_text" in merged.columns:
        valid = merged["S_text"].dropna()
        if len(valid) > 0:
            print(f"  {'S_text (Text)':30s}: mean={valid.mean():.4f}, std={valid.std():.4f}, min={valid.min():.4f}, max={valid.max():.4f}")

    # Pillar: S_relevance (Alignment)
    if "S_relevance" in merged.columns:
        valid = merged["S_relevance"].dropna()
        if len(valid) > 0:
            print(f"  {'S_relevance (Alignment)':30s}: mean={valid.mean():.4f}, std={valid.std():.4f}, min={valid.min():.4f}, max={valid.max():.4f}")

    # Pillar: S_diversity (Diversity)
    if "S_diversity" in merged.columns:
        valid = merged["S_diversity"].dropna()
        if len(valid) > 0:
            print(f"  {'S_diversity (Diversity)':30s}: mean={valid.mean():.4f}, std={valid.std():.4f}, min={valid.min():.4f}, max={valid.max():.4f}")

    # Final MM-Eval Score
    print("\n--- Final MM-Eval Score ---")
    if "MM_Eval_Score" in merged.columns:
        valid = merged["MM_Eval_Score"].dropna()
        if len(valid) > 0:
            print(f"  {'MM_Eval_Score':30s}: mean={valid.mean():.4f}, std={valid.std():.4f}, min={valid.min():.4f}, max={valid.max():.4f}")

    print("======================================================")


if __name__ == "__main__":
    main()
