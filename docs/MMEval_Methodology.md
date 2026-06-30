# MM-Eval Methodology: Combining Weights, Normalization, and Overall Score

This document describes how the MM-Eval composite score is computed from the four component metrics: text quality (G-Eval + OpenFactScore), image-text relevance (LLaVA), and image diversity (TCE). It covers the normalization strategy, the learned weights from the MM-Eval benchmark, and the two-stage aggregation formula.

For running the combination script and inspecting results, see [MMEval_Guide.md](MMEval_Guide.md). Learned weights are hardcoded in `src/compute_mmeval_combined.py`.

---

## 1. MM-Eval Formula and Definition

MM-Eval is a single scalar score that aggregates:

1. **Text quality** — G-Eval (relevance, coherence, fluency) and OpenFactScore (factual consistency)
2. **Image-text alignment** — LLaVA-based relevance of selected images to the summary
3. **Image set diversity** — TCE (Truncated CLIP Entropy) over the selected images

The final score is a **weighted sum of three pillar scores**, all on a [0, 1] scale:

```
MM_Eval_Score = w_text × S_text + w_relevance × S_relevance + w_diversity × S_diversity
```

Here:

- **S_text** — Text quality pillar (weighted combination of four normalized text metrics)
- **S_relevance** — Image-text relevance pillar (normalized LLaVA score)
- **S_diversity** — Image diversity pillar (normalized TCE score)

The weights were learned on the MM-Eval benchmark (human annotations) via two-stage ridge regression and are fixed for deployment on new datasets.

---

## 2. Normalization Strategy

Component metrics use different scales. To combine them fairly, **fixed-bound normalization** is applied so every metric lies in [0, 1]. The bounds are **fixed** (not data-driven) so that the same transformation is used on any dataset.

| Metric | Original range | Normalization formula | Normalized range |
|--------|----------------|------------------------|------------------|
| G-Eval (relevance, coherence, fluency) | [0, 1] | \( x \) (no change; clip to [0, 1] if needed) | [0, 1] |
| OpenFactScore | [0, 100] | \( x / 100 \) | [0, 1] |
| LLaVA relevance | [1, 5] | \( (x - 1) / 4 \) | [0, 1] |
| TCE diversity | [0, 15+] | \( \min(x, 15) / 15 \) | [0, 1] |

**Rationale:**

- **Fixed bounds** — Avoids dataset-specific min/max, so the metric behaves consistently across corpora.
- **G-Eval** — Already in [0, 1]; only clipping is applied for safety.
- **OpenFactScore** — Defined as a percentage; dividing by 100 maps to [0, 1].
- **LLaVA relevance** — Integer 1–5 scale; linear map to [0, 1] preserves order.
- **TCE** — Values can exceed 15; clipping at 15 then dividing by 15 keeps the scale stable (very high diversity is still capped at 1).

These formulas are implemented in `src/compute_mmeval_combined.py`.

---

## 3. Learned Weights

Weights were learned on the MM-Eval benchmark using two-stage ridge regression to predict human Overall Quality. The values below are hardcoded in `src/compute_mmeval_combined.py`.

### 3.1 Pillar weights (Stage 2)

| Pillar | Weight | Interpretation |
|--------|--------|----------------|
| S_text | 0.7927 | Text quality dominates (~79% of the final score) |
| S_relevance | 0.0646 | Image-text alignment has a small but non-zero contribution |
| S_diversity | 0.1427 | Image diversity contributes ~14% |

Human overall judgments are strongly **text-dominant**; the two multimodal pillars together account for ~21%. Ablations show that removing either S_relevance or S_diversity reduces correlation with human ratings.

### 3.2 Intra-text weights (Stage 1: building S_text)

| Text sub-metric | Weight | Interpretation |
|-----------------|--------|----------------|
| OpenFactScore (normalized) | 0.5502 | Factuality is the main driver of text quality (~55%) |
| G-Eval Coherence | 0.2866 | Coherence is the second-largest contributor |
| G-Eval Fluency | 0.1465 | Fluency has a moderate weight |
| G-Eval Relevance | 0.0168 | Text relevance to source has a small weight |

Within text quality, **factual consistency (OpenFactScore)** has the largest weight, consistent with a “factuality as gatekeeper” view.

---

## 4. Two-Stage Aggregation

### Stage 1: Text quality pillar (S_text)

S_text is a weighted average of the four normalized text metrics:

```
S_text = 0.5502 × openfactscore_norm
       + 0.2866 × geval_coherence_norm
       + 0.1465 × geval_fluency_norm
       + 0.0168 × geval_relevance_norm
```

If some of these are missing for a sample, the script uses only the available metrics and renormalizes the weights over the present terms so S_text remains in a comparable range.

### Stage 2: Final MM-Eval score

S_relevance and S_diversity are taken directly as the normalized LLaVA and TCE scores (no extra sub-weights). The final score is:

```
MM_Eval_Score = 0.7927 × S_text
             + 0.0646 × relevance_llava_norm
             + 0.1427 × diversity_tce_norm
```

All pillar inputs are in [0, 1], and the weights sum to 1, so **MM_Eval_Score is in [0, 1]**.

---

## 5. Score Interpretation

- **MM_Eval_Score** in [0, 1]: higher means better overall quality as predicted by the learned combination.
- The score is **not** on the same scale as human Overall Quality (e.g. 1–5); it is a linear combination of normalized automatic metrics. For correlation with human ratings on the benchmark, see the report (e.g. Kendall’s τ ≈ 0.37, Spearman’s ρ ≈ 0.51).
- **Missing components**: If one or more of G-Eval, OpenFactScore, relevance, or diversity is missing for a sample, the script still computes MM_Eval_Score from available pillars; missing values are left as NaN in the output CSV.

---

## 6. Implementation and References

- **Combination script**: `src/compute_mmeval_combined.py` — merges component CSVs, normalizes, and computes S_text and MM_Eval_Score. Run via `bash scripts/run_local.sh --component combine`.
- **Pipeline guide**: [docs/MMEval_Guide.md](MMEval_Guide.md)
