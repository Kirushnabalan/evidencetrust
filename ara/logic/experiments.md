# Experiments

## E01: Independent 20-Function Diagnostic Reference Audit & Natural Dev Distributions
- **Verifies**: [C02]
- **Setup**: Stratified 20-function validation sample (`5` per truncation stratum) drawn exclusively from `{select, fusion_fit, calibrate_tune}` (`0` `pilot_assess`, `0` locked `test`), plus all `34,406` development rows for natural distributions.
- **Procedure**: Run `scripts/audit_diagnostics.py` using zero imports from `evidencetrust.diagnostics`, `evidencetrust.structural.cpg`, `evidencetrust.semantic.tokenize`, or `tree_sitter`.
- **Metrics**: State mismatch count, applicable MAE, max absolute error, Spearman rho, logged discrepancy root causes, subgroup quantiles.
- **Expected outcome**: `0` state mismatches, `MAE < 0.05`. **Observed:** `0` mismatches, `MAE = 0.0000` (D1, D3_extract, D4), `0.0035` (D2_defuse), `0.0006` (D3_convert), `Spearman = 1.0`.
- **Baselines**: Legacy regex `d1_legacy_regex` and repeated-identifier `d2_legacy_identifier` logged side-by-side.
- **Dependencies**: []

## E02: Post-Hoc Branch Probability Calibration (Temperature vs. Monotonic Platt)
- **Verifies**: [C01]
- **Setup**: Frozen `v2.0` aligned branch outputs (`paired_predictions.parquet`, `34,406` dev rows, `0` test rows; single-seed `seed = 42` base models).
- **Procedure**: Fit 1-parameter `TemperatureScaler` and strictly monotonic `PlattScaler` (`a > 0`) on `calibrate_tune` (`1,508` rows) using 5-fold CVE-grouped OOF NLL selection; evaluate on held-out `pilot_assess` (`1,523` rows, `85` vul) overall and by truncation subgroup.
- **Metrics**: Brier, Log-Loss (NLL), uniform ECE, adaptive ECE, PR-AUC, ROC-AUC, frozen operating thresholds.
- **Expected outcome**: Platt recovers `pos_weight = 15` prior shift while preserving rank order; truncated inputs retain elevated residual ECE. **Observed:** Confirmed (`CodeBERT ECE 0.1161 -> 0.0120`, `R-GCN ECE 0.3149 -> 0.0149`, learned R-GCN bias `-2.7136`, truncated ECE `4.75x–10.7x` higher).
- **Baselines**: Uncalibrated raw probabilities and 1-parameter temperature scaling.
- **Dependencies**: [E01]

## E03: Controlled Incremental Reliability Study (E1–E8, Stage 6 — PENDING)
- **Verifies**: [C03]
- **Setup**: Calibrated development branch outputs (`calibrated_branches.parquet`) joined with `D1–D4` diagnostics, code/graph complexity features, and all applicability masks.
- **Procedure**: 5-fold CVE-grouped `StratifiedGroupKFold` comparing matched-capacity models across `E1` (confidence), `E2` (+ disagreement), `E3` (+ complexity + applicability masks), `E4` (`E3` + legacy `D1–D4`), `E5` (`E3` + revised AST `D1–D4`), `E6` (`E5` shuffled placebo, `50` permutations), and `E7` (leave-one-diagnostic-out ablation).
- **Metrics**: Error-AUPRC, Error-AUROC, Brier, 2,000-iter CVE-cluster paired bootstrap 95% CIs, Holm-Bonferroni adjusted p-values.
- **Expected outcome**: `E5 > E3`, `E5 > E4`, `E5 > E6` with CI lower bound `> 0` (or honest null finding reported).
- **Baselines**: `E1`, `E2`, `E3`, `E4`, `E6` (placebo).
- **Dependencies**: [E01, E02]

## E04: Conventional vs. Diagnostic-Conditioned Multimodal Fusion (Stage 7 — PENDING)
- **Verifies**: [C05]
- **Setup**: Frozen CodeBERT (`768`-dim) and R-GCN (`128`-dim) embeddings + calibrated branch logits + `D1–D4` diagnostics; fit on `fusion_fit`, calibrate on `calibrate_tune`, evaluate on `pilot_assess`; `5` random seeds (`42, 137, 2025, 3141, 9001`).
- **Procedure**: Compare simple calibrated average, deep concatenation, complexity-gated control fusion (matched parameter budget, no `D1–D4`), and EvidenceTrust diagnostic-conditioned fusion with explicit missing/N/A masks.
- **Metrics**: PR-AUC, ROC-AUC, Brier, ECE, paired per-seed delta (`mean ± SD`), CVE-cluster bootstrap 95% CIs.
- **Expected outcome**: Matched or improved ranking (`Delta PR-AUC >= -0.010`) with superior reliability/calibration on truncated functions.
- **Baselines**: Single calibrated branches, simple average, deep concat, capacity-matched complexity-gated control.
- **Dependencies**: [E02, E03]

## E05: Controlled Equal-Volume Degradation & Held-Out Family (Stage 8 — PENDING)
- **Verifies**: [C04]
- **Setup**: Paired same-function perturbations holding token count and node count constant while removing critical vs. non-critical spans/edges, plus a held-out unseen degradation family.
- **Procedure**: Apply deterministic perturbations, recompute `D1–D4` and frozen detector/fusion outputs, and measure within-function diagnostic and reliability response.
- **Metrics**: Paired diagnostic drop, calibration/error correlation, held-out degradation responsiveness.
- **Expected outcome**: Strictly larger diagnostic drop and risk increase when security-critical evidence is omitted at equal volume.
- **Baselines**: Equal-volume non-critical perturbations.
- **Dependencies**: [E01, E04]

## E06: Fixed-Budget Selective Review & Multi-Seed Branch Variance (Stage 9 & Colab — PENDING)
- **Verifies**: [C05]
- **Setup**: Exact matched human-review budgets (`5%`, `10%` primary, `20%`) on `pilot_assess` (and single-shot locked `test` after full freeze), plus 3-seed R-GCN (`42, 137, 2025`) variance validation.
- **Procedure**: Rank functions for human review by calibrated confidence, cross-branch disagreement, complexity-controlled risk, and EvidenceTrust diagnostic risk; measure unsafe clearances among auto-cleared predictions.
- **Metrics**: Unsafe-clearance count/rate at `5%/10%/20%`, abstention feasibility, multi-seed `mean ± SD`, 2,000-iter CVE-cluster bootstrap 95% CIs.
- **Expected outcome**: Fewer unsafe clearances at `10%` budget vs. confidence, disagreement, and complexity-only selectors.
- **Baselines**: Calibrated confidence, branch disagreement, complexity-controlled risk ranker.
- **Dependencies**: [E02, E04]
