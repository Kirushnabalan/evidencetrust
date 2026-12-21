# Claims

## C01: Post-hoc Platt calibration corrects class-weighted prior shift while preserving ranking, yet leaves severe residual miscalibration on truncated functions
- **Statement**: On MegaVul-Java (`v2.0`, `pilot_assess`, `N = 1,523`), strictly monotonic Platt scaling (`a > 0`) fit on `calibrate_tune` reduces overall ECE by `89.7%` on CodeBERT (`0.1161 -> 0.0120`) and `95.3%` on R-GCN (`0.3149 -> 0.0149`) without changing ROC-AUC or PR-AUC, while truncated inputs retain `4.75x` (CodeBERT) to `10.7x` (R-GCN) higher ECE than non-truncated inputs.
- **Status**: supported
- **Provenance**: ai-executed
- **Falsification criteria**: Re-running `scripts/calibrate_branches.py` on frozen `v2.0` fails to reduce Platt ECE below raw ECE on `pilot_assess`, alters ROC-AUC by `> 1e-4`, or yields truncated ECE `<= 1.5x` non-truncated ECE on both branches.
- **Proof**: [E02, "docs/evidence/calibration_report.csv", "docs/evidence/semantic_calibrator.json", "docs/evidence/structural_calibrator.json"]
- **Dependencies**: []
- **Tags**: calibration, truncation, empirical-motivation

## C02: Java-AST D1–D4 diagnostics accurately measure natural representation coverage on MegaVul-Java
- **Statement**: Across a stratified 20-function validation sample (`0` `pilot_assess`, `0` `test`), automated Java-AST `D1–D4` calculations agree with an independent zero-import reference verifier with `0` state mismatches, `Spearman rho = 1.0`, and `MAE <= 0.0035` across all 12 metrics.
- **Status**: supported
- **Provenance**: ai-executed
- **Falsification criteria**: Independent verification yields `> 0` applicability-state mismatches or `MAE >= 0.05` on any applicable diagnostic metric.
- **Proof**: [E01, "docs/evidence/audit_metrics.csv", "docs/evidence/diagnostic_defects.csv", "docs/evidence/diagnostic_audit_manifest.json"]
- **Dependencies**: []
- **Tags**: diagnostics, validity, RQ2

## C03: D1–D4 provide incremental prediction-error information beyond calibrated confidence, disagreement, complexity, and applicability masks (RQ1)
- **Statement**: Under CVE-grouped cross-validation on development data (`fusion_fit` OOF & single-shot `pilot_assess` transfer), adding revised AST `D1–D4` (`E5`) improves branch error prediction (`brier_err` / `nll_err` RMSE; secondary `Error-AUPRC`) over a complexity- and applicability-mask-controlled baseline (`E3`), legacy `D1–D4` (`E4`), and a `200`-permutation shuffled-diagnostic placebo (`E6`).
- **Status**: refuted_on_dev_pilot
- **Provenance**: ai-executed
- **Falsification criteria**: On `E1–E8` evaluation, the 2,000-iteration CVE-cluster paired bootstrap 95% CI fails to exclude `0` favorably for `E5 vs. E3` or `E5` fails to outperform shuffled placebo `E6` after Holm-Bonferroni correction. **Observed (Stage 6):** `0 / 16` primary confirmatory cells passed (`E5` was statistically indistinguishable from `E3`, `E4`, and `E6` on R-GCN, and slightly worse than `E3` on linear CodeBERT `nll_err`: `ΔRMSE = +0.00276`, `p_H = 0.048`); exploratory `E2 vs. E1` showed large, significant cross-branch disagreement gains for R-GCN (`ΔRMSE = -0.00368`, `p = 0.002`; `y_fn` AUPRC `0.1242 -> 0.2726`, `p = 0.001`).
- **Proof**: [E03, E07, "docs/evidence/reliability_study_metrics.csv", "docs/evidence/reliability_study_comparisons.csv", "docs/evidence/reliability_study_placebo.csv", "docs/evidence/reliability_study_summary.json", "docs/evidence/reliability_followup_effect_sizes.csv", "docs/evidence/diagnostic_complexity_redundancy.csv", "docs/evidence/reliability_followup_summary.json"]
- **Dependencies**: [C01, C02]
- **Tags**: RQ1, incremental-reliability, falsified-on-dev, negative-result

## C04: D1–D4 respond monotonically to controlled equal-volume degradation and generalize to held-out degradation families on MegaVul-Java development cohorts (RQ2)
- **Statement**: On MegaVul-Java development cohorts (`docs/evidence/degradation_plan.json`, `0` locked test rows), `D1–D4` drop strictly more when security-relevant spans/edges are removed than under equal-volume benign removals (`Delta >= 0.10`, CVE-cluster 95% CI `> 0`, `p_Holm < 0.05` at verified volume parity), decrease monotonically (`L0 > L1 > L2 > L3`, total drop `>= 0.15`, `Spearman rho <= -0.70`) under held-out unseen degradation families (`U1` header prepending, `U2` BFS-depth CPG pruning), and agree with blinded human annotation (`0` state mismatches, `MAE < 0.05`, `Spearman rho >= 0.90` where `n >= 6`). Passing criteria provides empirical support for diagnostic measurement validity rather than causal or universal proof.
- **Status**: untested
- **Provenance**: user-revised
- **Falsification criteria**: Evaluated via the pre-registered MECE precedence order (`UNSUPPORTED > INCONCLUSIVE > FULL_SUPPORT > PARTIAL_SUPPORT`) in `docs/evidence/degradation_plan.json`: `UNSUPPORTED` triggers if blinded human annotation (Pillar 2B) fails (`>0` state mismatches, `MAE >= 0.05`, or `rho < 0.90` on `n >= 6`) or `>= 3/4` sufficiently powered contrasts fail in Family 1 or Family 2; `INCONCLUSIVE` triggers next on sufficiency/power failure, pilot-replication conflict, or `< 3/4` passes while Pillar 2B is pending.
- **Proof**: ["pre_registered: docs/evidence/degradation_plan.json", "pending: E05"]
- **Dependencies**: [C02]
- **Tags**: RQ2, degradation, robustness, pre-registered

## C05: Diagnostic-conditioned semantic–structural fusion reduces unsafe clearances under fixed review budgets without degrading ranking accuracy (RQ3)
- **Statement**: Conditioned on `D1–D4` and explicit branch availability/applicability masks, EvidenceTrust fusion reduces missed vulnerabilities (*unsafe clearances*) at the primary `10%` fixed review budget compared to capacity-matched ordinary fusion while maintaining `Delta PR-AUC >= -0.010`.
- **Status**: untested
- **Provenance**: user
- **Falsification criteria**: Across 5 fusion seeds and CVE-cluster paired bootstrap evaluation at the matched `10%` budget, EvidenceTrust fails to reduce unsafe clearances relative to capacity-matched control fusion or lowers `PR-AUC` by more than `0.010`.
- **Proof**: ["pending: E04", "pending: E06"]
- **Dependencies**: [C01, C03]
- **Tags**: RQ3, fusion, selective-review
