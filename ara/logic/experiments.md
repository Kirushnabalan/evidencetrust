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

## E03: Controlled Incremental Reliability Study (E1–E7 & E6 Placebo, Stage 6 — COMPLETED)
- **Verifies**: [C03]
- **Setup**: Calibrated development branch outputs (`calibrated_branches.parquet`) joined with `D1–D4` diagnostics, complexity features, and all 7 applicability masks; strictly isolated to `fusion_fit` (`1,521` rows, `29` CVEs, `20` repos) 5-fold CVE-grouped OOF and single-shot transfer to untouched `pilot_assess` (`1,523` rows, `30` CVEs, `24` repos); `0` locked `test` rows.
- **Procedure**: Matched-capacity `linear` (`Ridge`/`LogisticRegression`) and `nonlinear` (`HistGradientBoosting`) models across `E1–E5`, `E6` (`200` within-applicable permutations), and `E7` single-diagnostic / leave-one-out ablations, with `2,000`-iter CVE-cluster and repository-cluster paired bootstraps and locked two-sided Holm-Bonferroni correction.
- **Metrics**: Primary threshold-free `brier_err` and `nll_err` (`RMSE`, `R2`, `Spearman rho`, `top10_auprc`); secondary thresholded `y_err_best_f1`, `y_fn_best_f1`, `y_err_high_recall_80` (`AUPRC`, `AUROC`, `Brier`).
- **Expected outcome**: `E5` outperforms `E3`, `E4`, and `E6` (or honest null result reported). **Observed (Honest Null Finding on RQ1):** `0 / 16` primary confirmatory cells passed pre-registered criteria (`E5` matched `E3`/`E4`/`E6` on R-GCN and modestly worsened linear CodeBERT `nll_err` `ΔRMSE = +0.00276`, `p_H = 0.048`); exploratory `E2 vs. E1` revealed strong cross-branch disagreement value for R-GCN (`brier_err ΔRMSE = -0.00368`, `p = 0.002`; `y_fn` AUPRC `0.1242 -> 0.2726`, `p = 0.001`), while `E3` complexity + applicability masks absorbed remaining truncation signal.
- **Baselines**: `E1`, `E2`, `E3`, `E4`, `E6` (`200`-perm placebo).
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

## E07: Post-Hoc Exploratory RQ1 Effect-Size Audit, Complexity Redundancy, and Matched-Recall Branch Complementarity (COMPLETED)
- **Verifies**: [C03]
- **Setup**: Strictly post-hoc exploratory follow-up on commit `9ff5f0b` preserving all frozen RQ1 confirmatory outputs (`0/16`) and accessing `0` locked `test` rows. Uses frozen `reliability_study_*.{csv,json}`, `calibrated_branches.parquet`, `thresholds.json`, `pilot_cohort.csv`, and `d1_pilot..d4_pilot.parquet` (`calibrate_tune = 1,508`, `fusion_fit = 1,521`, `pilot_assess = 1,523`, `85` vul).
- **Procedure**: Run `scripts/run_reliability_followup.py --seed 42` to compute (1) relative ΔRMSE, 80%-power MDE, maximum plausible gain, and exploratory TOST sensitivity (`±0.5%`, `±1.0%`, `±2.0%`, `±5.0%`) across all 16 primary cells and 12 secondary binary cells; (2) CVE-grouped 5-fold OOF `Ridge` and `HistGradientBoosting` `R^2` predicting each legacy and revised `D1–D4` metric from `E3` complexity + applicability masks (`fusion_fit -> pilot_assess`); (3) structured summary of exploratory `E2_vs_E1` / `E3_vs_E2` / `E7` contrasts; and (4) `calibrate_tune`-frozen matched-recall thresholds (`30%`, `50%`, `70%`, `80%`, `best_f1`, `base_rate`) and threshold-free Top-K complementarity on `pilot_assess`.
- **Metrics**: Relative `ΔRMSE (%)`, `MDE_80 (%)`, `max_plausible_gain (%)`, exploratory TOST bounds, complexity `R^2` (all applicable & truncated-only), ceiling share, matched-recall precision/recall/F1, unique branch TP counts, Spearman rank correlation.
- **Expected outcome**: Mechanistic explanation of the `0/16` RQ1 null and R-GCN operating-point behavior without altering pre-registered hypotheses. **Observed (Post-Hoc Exploratory):** (1) Confirmatory TOST is NOT justified (no pre-registered SESOI), yet post-hoc precision bounding shows primary RMSE `MDE_80 = 0.36%–0.69%` (median `0.47%`), ruling out any favorable `E5 vs. E3` RMSE gain `>= 0.50%` across `8/8` cells (max plausible gain `0.41%`; `8/8` inside `±1.0%`), whereas secondary `y_fn_best_f1` AUPRC has `41x` wider relative uncertainty (`MDE_80 = 19.09%`). (2) Broad diagnostics (`d1_raw` `99.7%`, `d4` `99.3%`, `d3_convert` `92.9%`, `d1_call_complete` `92.9%`, `d2_defuse` `92.1%`) are heavily redundant with complexity + masks (`84.6%` median ceiling), while security-specific revised metrics retain large unexplained variance (`n_omitted_sinks` `R^2 = 34.0%`, `d4_critical` `54.7%`, `d1_sink_complete` `56.9%`, `d2_sink_defuse` `59.5%`; `18.7%–39.4%` on truncated-only) but are active and truncated on only `3.9%–4.9%` (`59–74`) of natural `pilot_assess`. (3) R-GCN's `8/85` (`9.4%`) recall at `frozen_best_f1` is a threshold artifact (`25` flags); at `calibrate_tune`-frozen matched-recall operating points R-GCN reaches `37.6%–85.9%` recall and catches `6–16` unique vulnerabilities missed by CodeBERT (`8` unique at equal Top-10% `152` flags each; Spearman `rho = 0.6792` on positives).
- **Baselines**: Legacy `D1–D4`, `E3` complexity + masks, CodeBERT single branch at matched recall / Top-K.
- **Dependencies**: [E02, E03]
