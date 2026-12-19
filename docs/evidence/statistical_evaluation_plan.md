# EvidenceTrust — Single-Seed Limitation Review & Pre-Registered Statistical Evaluation Plan

## 1. Honest Diagnosis of the Current Single-Seed & Small-Fold Limitations

All current development baseline metrics for the two neural detectors—`CodeBERT` (`pilot_assess` `PR-AUC = 0.2573`, `ROC-AUC = 0.8207`, Platt `Brier = 0.04730`) and `MultiRelationalRGCN` (`pilot_assess` `PR-AUC = 0.1716`, `ROC-AUC = 0.7773`, Platt `Brier = 0.04988`)—derive from **a single training seed (`seed = 42`)**. In addition, both models peaked at **Epoch 1** on `select` before monotonically overfitting (`train_history.json`, `training_history.json`), and the same frozen R-GCN checkpoint shows wide fold-to-fold swings across equally sized `23–30`-CVE validation roles (`select` `PR-AUC = 0.2203` / `ROC-AUC = 0.8393`, `calibrate_tune` `0.1382` / `0.6958`, `pilot_assess` `0.1716` / `0.7773`).

From a peer-review and statistical validity perspective, three sources of uncertainty must never be conflated:

1. **Optimization / Training-Seed Variance:** Random parameter initialization, mini-batch shuffling, and dropout masks can shift validation `PR-AUC` and calibration parameters across runs—especially on imbalanced vulnerability datasets (`5.71%` positive prevalence) and compact development folds (`85` vulnerable functions in `pilot_assess`, `89` in `select`).
2. **Cluster-Sampling Uncertainty (CVE & Repository):** Even for a fixed trained model, functions sharing a CVE or repository (`30/31/13` overlapping repositories across splits) are statistically correlated. Treating functions as i.i.d. produces artificially narrow confidence intervals. Furthermore, `pilot_assess` contains only `85` vulnerable functions across `30` CVEs, and the locked `test` set contains `347` vulnerable functions across ~`110` CVEs, meaning small numerical deltas (`ΔPR-AUC < 0.015`) may fall inside sampling noise.
3. **Operating-Threshold Instability on Small Folds:** On `calibrate_tune` (`88` positives), CodeBERT `best_f1` selection shifted from `thr = 0.37` (`F1 = 0.3221` in `semantic_report.json`) to `thr = 0.705` (`F1 = 0.3230` in `calibration_report.csv`, a `+0.0009` noise bump), halving `pilot_assess` recall from `49.41%` to `25.88%`. Binary error labels `y_err = (y_hat != y)` tied solely to `best_f1` are therefore brittle unless paired with threshold-free proper-scoring error targets.

**Epistemic Rule:** Until multi-seed runs complete, single-seed branch numbers must be reported explicitly as *single-seed (`seed = 42`) development baselines with cluster bootstrap CIs*. If CodeBERT remains single-seed (`seed = 42`), multi-seed fusion variance must be explicitly scoped as *fusion-head initialization variance conditioned on one frozen CodeBERT checkpoint*.

---

## 2. Reproducible Multi-Seed Training Protocol

CLI support (`--seed` and `--run-tag`) is implemented in `scripts/train_semantic.py` and `scripts/train_structural.py`, saving secondary runs into isolated `artifacts/experiments/runs/<run-tag>/` folders with Git SHA and checkpoint SHA-256 provenance without overwriting the primary run.

| Component | Verified Wall-Clock Cost / Seed (T4) | Reproducibility Protocol | Reporting Format |
|---|---:|---|---|
| **Multi-Relational R-GCN** | ~`2.1 min` (`125.31s` in `structural_report.json`) | **Target 5 seeds** (`[42, 137, 2025, 3141, 9001]`, ~`10.5 min` total; minimum `3` seeds `[42, 137, 2025]`). Propagate multi-seed R-GCN logits into incremental reliability and fusion sensitivity checks | `mean ± SD` across seeds + CVE-cluster 95% CI |
| **CodeBERT Semantic Branch** | ~`54.4 min` end-to-end (`3264.01s` in `semantic_report.json`) | **Target 3 seeds** (`[42, 137, 2025]`, ~`163 min` total). If compute-budget-limited to `seed = 42`, declare explicitly as conditional on one frozen semantic checkpoint + cluster CIs | `mean ± SD` across 3 seeds (or single-seed conditional caveat + cluster CI) |
| **Incremental Reliability Risk Models (`E1–E8`)** | CPU (<`120s`) | Pre-registered `fusion_fit` 5-fold CVE-grouped OOF + single-shot transfer to untouched `pilot_assess`; matched linear & nonlinear models; `200`-permutation `E6` placebo | OOF + `pilot_assess` point estimates + 2,000-iter CVE-cluster & repo-cluster 95% CIs |
| **Multimodal Fusion Models (Controls & EvidenceTrust)** | ~`1–2 min` / seed | **Mandatory 5 seeds:** `seeds = [42, 137, 2025, 3141, 9001]` matched identically between capacity-matched control fusion and diagnostic-conditioned fusion | Paired per-seed delta (`mean ± SD`) + CVE-cluster paired bootstrap 95% CI |
| **Controlled Degradation Evaluation** | CPU/GPU (~`5 min`) | Deterministic paired same-function equal-volume perturbations (`seed = 42`) + held-out unseen degradation family | Paired within-function differences + cluster 95% CI |
| **Fixed-Budget Selective Review** | CPU (<`30s`) | Exact matched review counts at `5%`, `10%` (primary), and `20%` budgets across all methods, evaluated on calibrated outputs | Unsafe-clearance reduction + paired CVE-cluster bootstrap 95% CI |

---

## 3. Pre-Registered Incremental Reliability Protocol (`E1–E8`, Locked Before Execution)

To eliminate post-hoc analytic flexibility on **RQ1**, the incremental reliability experimental design is fixed prior to execution:

1. **Data-Role Isolation (`0` leakage):**
   - **Fitting & Cross-Validation Role:** Untouched **`fusion_fit`** (`1,521` functions, `87` vulnerable, `29` CVEs — never used by base training, early stopping, or Platt calibration). All hyperparameters and OOF risk predictions are estimated strictly via **5-fold CVE-grouped `StratifiedGroupKFold`** inside `fusion_fit`.
   - **Held-Out Development Transfer Role:** Untouched **`pilot_assess`** (`1,523` functions, `85` vulnerable, `30` CVEs). Models refit on full `fusion_fit` using the CV-selected regularization are evaluated once on `pilot_assess` with zero further tuning.
   - **Excluded Roles:** `base_train` (in-sample base-model errors), `select` (early-stopped), `calibrate_tune` (Platt-fitted), and locked `test` (`6,125` functions) are strictly excluded from incremental reliability fitting and evaluation.
2. **Error Targets (Primary Threshold-Free + Secondary Thresholded):**
   - **Primary (Threshold-Free Proper Scoring Errors):** Per-function squared probability error `brier_err = (p_cal - y)^2` and log-loss error `nll_err = -(y * log(p_cal) + (1 - y) * log(1 - p_cal))` computed from calibrated branch probabilities (`prob_sem_cal`, `prob_str_cal`), evaluated by `RMSE`, `R^2`, and high-error tail ranking (`Spearman rho` and top-10%-error `AUPRC`).
   - **Secondary (Thresholded Binary Errors):** Binary misclassification `y_err = (y_hat != y)` and silent-miss indicator `y_fn = (y == 1) & (y_hat == 0)` evaluated at frozen operating thresholds from `docs/evidence/thresholds.json` (`best_f1` and `high_recall_80`), scored by `Error-AUPRC`, `Error-AUROC`, and `Brier`.
3. **Matched-Capacity Model Families:**
   - Every feature tier `E1–E7` is evaluated under two fixed, capacity-matched families with identical inner CVE-grouped CV regularization grids:
     - **Linear family:** Standardized `L2`-regularized `Ridge` (continuous proper-error targets) and `LogisticRegression` (binary error targets).
     - **Nonlinear family:** Regularized depth-capped tree model (`HistGradientBoostingRegressor` / `HistGradientBoostingClassifier` with fixed search budget) to detect non-additive interactions (e.g., confidence × truncation × omitted sinks).
4. **Feature Tiers (`E1–E7`):**
   - `E1`: Calibrated branch confidence (`p_cal`, margin `|p_cal - 0.5|`, binary entropy `H(p_cal)`).
   - `E2`: `E1` + cross-branch disagreement (`|p_sem_cal - p_str_cal|`, logit difference, Jensen–Shannon divergence).
   - `E3` *(Complexity & Applicability Control)*: `E2` + source/graph complexity (`n_tokens`, `truncated`, `n_nodes_ref`, `n_nodes_kept`, `node_truncated`, `n_edges_ref`, `n_edges_kept`, `graph_valid`) + **all diagnostic applicability masks** (`d1_call_state == ok`, `d1_sink_state == ok`, `d2_defuse_state == ok`, `d2_sink_defuse_state == ok`, `d3_stmt_state == ok`, `d4_state == ok`, `d4_critical_state == ok`) to prevent API-presence shortcuts (`4.23×` sink-applicability enrichment on vulnerable functions).
   - `E4`: `E3` + **legacy `D1–D4`** (`d1_raw`, `d1_legacy_regex`, `d2_legacy_identifier`, `d3_raw`, `d4`).
   - `E5`: `E3` + **revised Java-AST `D1–D4`** (`d1_call_complete`, `d1_sink_complete`, `n_omitted_sinks`, `d2_defuse`, `d2_sink_defuse`, `d3_extract`, `d3_convert`, `d4`, `d4_critical`).
   - `E6` *(Capacity-Matched Placebo)*: Identical feature matrix and model capacity as `E5`, with revised `D1–D4` values randomly permuted across applicable rows (`200` deterministic permutations) while holding `E3` complexity and applicability masks fixed.
   - `E7` *(Diagnostic Ablation)*: Single-diagnostic additions (`E3 + D1`, `E3 + D2`, `E3 + D3`, `E3 + D4`) and leave-one-diagnostic-out (`E5 - Dk`) ablations.

---

## 4. Statistical Inference & Multiple-Comparison Safeguards

1. **Cluster-Aware Resampling (`CVE` Primary + `Repository` Sensitivity):**
   - Every paired comparison between baseline system $A$ and proposed system $B$ uses **2,000-iteration CVE-cluster paired bootstrap** (resampling CVE clusters with replacement, retaining all functions inside each sampled cluster) to compute percentile 95% confidence intervals and **two-sided** empirical $p$-values (locked prior to execution; no post-hoc switching to one-sided tests).
   - Because `30/31/13` repositories overlap across splits and development roles contain `23–30` CVE clusters, every primary comparison also reports a **2,000-iteration repository-cluster paired bootstrap sensitivity 95% CI** to verify conclusions are not driven by intra-repository correlation.
2. **Multiple-Testing Control:**
   - Across the primary confirmatory hypotheses (RQ1: `E5 vs. E3`, `E5 vs. E4`, `E5 vs. E6`; RQ3: diagnostic fusion vs. capacity-matched ordinary fusion at the primary `10%` review budget), apply **Holm–Bonferroni** family-wise error correction to the two-sided empirical $p$-values. Report both unadjusted and Holm-adjusted $p$-values transparently; treat secondary budgets (`5%`, `20%`), secondary thresholds, and individual ablations (`E7`) as exploratory.
3. **Explicit Practical Equivalence & Falsification Thresholds:**
   - **RQ1 (`E1–E8`):** `D1–D4` demonstrate incremental reliability information only if `E5` achieves a strictly positive CVE-cluster bootstrap 95% CI lower bound (`Δ > 0` for `Error-AUPRC` / proper-error `R^2` or `Δ < 0` for proper-error `RMSE`) over `E3` **and** exceeds the `200`-permutation shuffled-diagnostic placebo `E6` (Holm-adjusted two-sided $p < 0.05$). If `E5` does not beat `E3` or `E6`, report the null result honestly.
   - **RQ2 (Diagnostic Validity):** Independent reference audit requires `0` state mismatches and `MAE < 0.05` (already achieved on 20 functions: `MAE ≤ 0.0035`, `0` mismatches); controlled equal-volume degradation requires strictly larger within-function diagnostic drop when security-critical spans/edges are removed vs. equal-volume non-critical removals (95% cluster CI excluding `0`), replicated on a held-out unseen degradation family (exact numeric pass margins frozen in `degradation_plan.json` prior to execution).
   - **RQ3 (Fusion & Selective Review):** Diagnostic-aware fusion must reduce unsafe clearances at the primary `10%` budget vs. capacity-matched ordinary fusion while maintaining practical ranking non-inferiority, defined as a paired **point-estimate guardrail `ΔPR-AUC ≥ -0.010` (and `ΔROC-AUC ≥ -0.010`)** reported alongside full 2,000-iter CVE-cluster 95% CIs (noting that strict CI lower-bound non-inferiority at `-0.010` is underpowered on `pilot_assess`'s `85` vulnerable functions).
4. **Locked-Test Single-Shot Protocol:**
   - All model selection, calibration, threshold freezing, hyperparameter tuning, and hypothesis prototyping remain confined to the development roles (`base_train`, `select`, `fusion_fit`, `calibrate_tune`, `pilot_assess`). The locked `test` split (`6,125` functions, `347` vulnerable) is evaluated **exactly once** after all code, weights, calibrators, thresholds, and provenance digests are frozen.
5. **Sample-Size & Statistical Power Awareness:**
   - On `pilot_assess` (`85` vulnerable functions, `30` CVEs), the 95% bootstrap CI width for `PR-AUC` is inherently wide (~`±0.05–0.08`). Development-stage comparisons are therefore used for directional validation and defect discovery; confirmatory statistical claims wait for multi-seed variance estimates and the larger locked `test` cohort (`347` vulnerable functions).
