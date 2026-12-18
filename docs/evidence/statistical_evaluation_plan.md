# EvidenceTrust — Single-Seed Limitation Review & Reproducible Statistical Evaluation Plan

## 1. Honest Diagnosis of the Current Single-Seed Limitation

All current development baseline metrics for the two neural detectors—`CodeBERT` (`pilot_assess` `PR-AUC = 0.2573`, `ROC-AUC = 0.8207`, Platt `Brier = 0.04730`) and `MultiRelationalRGCN` (`pilot_assess` `PR-AUC = 0.1716`, `ROC-AUC = 0.7773`, Platt `Brier = 0.04988`)—derive from **a single training seed (`seed = 42`)**.

From a peer-review and statistical validity perspective, this introduces two distinct sources of variance that must never be conflated:

1. **Optimization / Training-Seed Variance:** Random parameter initialization, mini-batch shuffling, and dropout masks can shift validation `PR-AUC` and calibration parameters across runs—especially on imbalanced vulnerability datasets (`5.71%` positive prevalence) and compact development folds (`85` vulnerable functions in `pilot_assess`, `89` in `select`).
2. **Data / Cluster-Sampling Uncertainty:** Even for a fixed trained model, functions belonging to the same CVE or repository are statistically correlated. Treating functions as i.i.d. produces artificially narrow confidence intervals. Furthermore, `pilot_assess` contains only `85` vulnerable functions across `30` CVEs, and the locked `test` set contains `347` vulnerable functions across ~`110` CVEs, meaning small numerical deltas (`ΔPR-AUC < 0.015`) may fall inside sampling noise.

**Epistemic Rule:** Until multi-seed runs complete, single-seed branch numbers must be reported explicitly as *single-seed (`seed = 42`) development baselines with CVE-cluster bootstrap CIs*, never as variance-free population estimates.

---

## 2. Reproducible Multi-Seed Training Protocol

CLI support (`--seed` and `--run-tag`) is now implemented in `scripts/train_semantic.py` and `scripts/train_structural.py`, saving secondary runs into isolated `artifacts/experiments/runs/<run-tag>/` folders with full Git SHA and checkpoint SHA-256 provenance without overwriting the primary run.

| Component | GPU Cost / Seed (T4) | Reproducibility Protocol | Reporting Format |
|---|---:|---|---|
| **Multi-Relational R-GCN** | ~2.2 min | **Mandatory 3 seeds:** `seeds = [42, 137, 2025]` (~6.6 min total) | `mean ± SD` across 3 seeds + CVE-cluster 95% CI |
| **CodeBERT Semantic Branch** | ~37.8 min | **Target 3 seeds:** `seeds = [42, 137, 2025]` (~113 min total). If compute-budget-limited to 1 seed on fine-tuning, declare explicitly as a limitation and report CVE-cluster bootstrap CIs | `mean ± SD` across 3 seeds (or single-seed + cluster CI with explicit caveat) |
| **Stage 6 Risk Models (`E1–E8`)** | CPU (<60s) | Deterministic 5-fold CVE-grouped `StratifiedGroupKFold` + matched regularization grids + shuffled-diagnostic placebo (`E6`, `50` permutations) | Out-of-fold point estimate + 2,000-iter CVE-cluster paired bootstrap 95% CI |
| **Stage 7 Fusion Models (Controls & EvidenceTrust)** | ~1–2 min / seed | **Mandatory 5 seeds:** `seeds = [42, 137, 2025, 3141, 9001]` matched identically between capacity-matched control fusion and diagnostic-conditioned fusion | Paired per-seed delta (`mean ± SD`) + CVE-cluster paired bootstrap 95% CI |
| **Stage 8 Controlled Degradation** | CPU/GPU (~5 min) | Deterministic paired same-function equal-volume perturbations (`seed = 42`) + held-out unseen degradation family | Paired within-function differences + cluster 95% CI |
| **Stage 9 Fixed-Budget Selective Review** | CPU (<30s) | Exact matched review counts at `5%`, `10%` (primary), and `20%` budgets across all methods, evaluated on calibrated outputs | Unsafe-clearance reduction + paired CVE-cluster bootstrap 95% CI |

---

## 3. Statistical Inference & Multiple-Comparison Safeguards

1. **Cluster-Aware Resampling (`CVE` unit):** Every paired comparison between a baseline system $A$ and proposed system $B$ uses **2,000-iteration CVE-cluster paired bootstrap** (resampling CVE clusters with replacement, retaining all functions inside each sampled cluster) to compute percentile 95% confidence intervals and one-sided / two-sided empirical $p$-values.
2. **Multiple-Testing Control:** Across the primary confirmatory hypotheses (RQ1 `E5 vs. E3` and `E5 vs. E4`; RQ3 diagnostic fusion vs. matched ordinary fusion at the primary `10%` review budget), apply **Holm–Bonferroni** family-wise error correction. Report unadjusted and Holm-adjusted $p$-values transparently; treat secondary budgets (`5%`, `20%`) and individual ablations (`E7`) as exploratory.
3. **Explicit Practical Equivalence & Falsification Thresholds:**
   - **RQ1 (`E1–E8`):** `D1–D4` demonstrate incremental reliability information only if `E5` achieves a strictly positive CVE-cluster bootstrap 95% CI lower bound (`ΔError-AUPRC > 0`) over `E3` (confidence + disagreement + complexity + applicability masks) **and** outperforms the capacity-matched shuffled-diagnostic placebo `E6`.
   - **RQ2 (Diagnostic Validity):** Independent reference audit requires `0` state mismatches and `MAE < 0.05` (already achieved on 20 functions: `MAE ≤ 0.0035`, `0` mismatches); controlled equal-volume degradation requires monotonic diagnostic drop when security-critical spans/edges are removed vs. equal-volume non-critical removals, replicated on a held-out unseen degradation family.
   - **RQ3 (Fusion & Selective Review):** Diagnostic-aware fusion must reduce unsafe clearances at the primary `10%` budget vs. capacity-matched ordinary fusion while maintaining non-inferior ranking accuracy, explicitly defined as `ΔPR-AUC ≥ -0.010` (and `ΔROC-AUC ≥ -0.010`) on the paired comparison.
4. **Locked-Test Single-Shot Protocol:** All model selection, calibration, threshold freezing, hyperparameter tuning, and hypothesis prototyping remain confined to the development roles (`base_train`, `select`, `fusion_fit`, `calibrate_tune`, `pilot_assess`). The locked `test` split (`6,125` functions, `347` vulnerable) is evaluated **exactly once** after all code, weights, calibrators, thresholds, and provenance digests are frozen.
5. **Sample-Size & Statistical Power Awareness:** On `pilot_assess` (`85` vulnerable functions, `30` CVEs), the 95% bootstrap CI width for `PR-AUC` is inherently wide (~`±0.05–0.08`). Development-stage comparisons are therefore used for directional validation and defect discovery; confirmatory statistical claims wait for the larger locked `test` cohort (`347` vulnerable functions) and multi-seed variance estimates.
