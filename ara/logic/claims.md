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
- **Statement**: Under CVE-grouped cross-validation on development data, adding revised AST `D1–D4` (`E5`) improves branch error prediction (`Error-AUPRC`) over a complexity- and applicability-mask-controlled baseline (`E3`), legacy `D1–D4` (`E4`), and a shuffled-diagnostic placebo (`E6`).
- **Status**: untested
- **Provenance**: user
- **Falsification criteria**: On `E1–E8` evaluation, the 2,000-iteration CVE-cluster paired bootstrap 95% CI lower bound for `Delta Error-AUPRC (E5 - E3)` is `<= 0` or `E5` fails to outperform shuffled placebo `E6` after Holm-Bonferroni correction.
- **Proof**: ["pending: E03"]
- **Dependencies**: [C01, C02]
- **Tags**: RQ1, incremental-reliability, falsifiable

## C04: D1–D4 respond monotonically to controlled equal-volume degradation and generalize to a held-out degradation family (RQ2)
- **Statement**: Under equal-volume code-span and typed-edge perturbations on identical functions, `D1–D4` drop strictly more when security-relevant spans/edges are removed than under equal-volume benign removals, and retain monotonic responsiveness under a held-out unseen degradation family.
- **Status**: untested
- **Provenance**: user
- **Falsification criteria**: Paired within-function diagnostic drops do not distinguish critical vs. non-critical equal-volume removals (95% CI includes `0`) or fail monotonic drop under the held-out unseen degradation family.
- **Proof**: ["pending: E05"]
- **Dependencies**: [C02]
- **Tags**: RQ2, degradation, robustness

## C05: Diagnostic-conditioned semantic–structural fusion reduces unsafe clearances under fixed review budgets without degrading ranking accuracy (RQ3)
- **Statement**: Conditioned on `D1–D4` and explicit branch availability/applicability masks, EvidenceTrust fusion reduces missed vulnerabilities (*unsafe clearances*) at the primary `10%` fixed review budget compared to capacity-matched ordinary fusion while maintaining `Delta PR-AUC >= -0.010`.
- **Status**: untested
- **Provenance**: user
- **Falsification criteria**: Across 5 fusion seeds and CVE-cluster paired bootstrap evaluation at the matched `10%` budget, EvidenceTrust fails to reduce unsafe clearances relative to capacity-matched control fusion or lowers `PR-AUC` by more than `0.010`.
- **Proof**: ["pending: E04", "pending: E06"]
- **Dependencies**: [C01, C03]
- **Tags**: RQ3, fusion, selective-review
