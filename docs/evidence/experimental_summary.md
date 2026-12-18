# EvidenceTrust — Experimental Protocol & Verification Summary

- **Frozen Dataset Manifest:** `v2.0` (`docs/evidence/split_manifest.json`)
- **Dataset Revision Log:** `docs/evidence/dataset_revision_log.md`
- **Locked Test Policy:** `test_ids.csv` (`6,125` functions) is strictly excluded from all development roles, diagnostic audits, calibration, fusion training, and model selection (`0` test rows in every development artifact).

---

## 1. Data Integrity & Split Verification

1. **Literal-Preserving Deduplication:** Reconciled `41,949` raw MegaVul-Java records (`SHA-256: 32bfb057...`) to `40,570` clean rows (`2,318` vulnerable `5.71%`, `38,252` non-vulnerable) via single-pass Java lexical normalisation (`src/evidencetrust/data/dedup.py`). Impact audit (`docs/evidence/dedup_impact_audit.json`) confirms `0` duplicates and `0` cross-split leakage across the frozen `v2.0` cohort.
2. **Linked Vulnerable/Fixed Family & Commit Grouping:** `assert_no_linked_family_leakage()` caught **18 cross-CVE vulnerable/fixed pairs** where a vulnerable function's patched `code_after` later appeared as an unchanged non-vulnerable function under another CVE. Union-Find grouping in `src/evidencetrust/data/split.py` unifies shared commits and `code_after` ↔ `code` links, guaranteeing **`0 / 0 / 0 / 0`** cross-split overlap across normalised code hashes, CVEs, commits, and linked families (`28,363` train / `6,082` val / `6,125` locked test).
3. **Repository-Overlap Disclosure:** The primary split is CVE-grouped and linked-family-controlled (not repository-disjoint). Exact repository overlap (`train_val = 30`, `train_test = 31`, `val_test = 13`) is documented in `docs/evidence/overlap_repo.csv` and `docs/evidence/split_policy.md`.
4. **4-Way CVE-Disjoint Development Roles & Visible-Input Quarantine:** Partitioned validation into `select` (`1,491`), `fusion_fit` (`1,521`), `calibrate_tune` (`1,508`), and `pilot_assess` (`1,523`) alongside `base_train` (`28,363`). Quarantining cross-role collisions on 510-token sequences and full-feature 128-node CPGs (`visible_hash_audit.csv`) yields `34,406` clean development rows with **`0` cross-role visible-input overlap** and **`0` test rows**.
5. **Checkpoint Provenance Audit:** Audited an earlier `v1` CodeBERT checkpoint against frozen `v2.0` `train_ids.csv`, detecting `4,171` prior training UIDs in `val` and `3,567` in locked `test` (`docs/evidence/checkpoint_audit.json`). Reuse was rejected and both detectors were trained fresh on frozen `v2.0`.

---

## 2. Base Detector Performance (`v2.0`, Tesla T4 GPU)

Both detectors were trained strictly on `base_train`, early-stopped on `select`, threshold-selected on `calibrate_tune`, and evaluated on held-out `pilot_assess` (`N = 1,523`, `85` vulnerable):

- **CodeBERT Semantic Detector (`54.4 min` end-to-end on T4; `3264.01s` in `semantic_report.json`):** Best epoch `1` (`select` PR-AUC = `0.2840`, `F1 = 0.3484`).
  - `pilot_assess` All (`thr = 0.37`): `PR-AUC = 0.2573`, `ROC-AUC = 0.8207`, `MCC = 0.2674`, `F1 = 0.3011`, `Precision = 0.2165`, `Recall = 0.4941`, `Brier = 0.0735` (`TP=42, FP=152, TN=1286, FN=43`).
  - Non-truncated (`1,317`): `Brier = 0.0577` vs. Truncated (`206`): **`Brier = 0.1744`** (`3.02×` worse error under token truncation).
- **Multi-Relational R-GCN Structural Detector (`2.1 min` end-to-end on T4; `125.31s` in `structural_report.json`):** Best epoch `1` (`select` PR-AUC = `0.2203`, `select` ROC-AUC = `0.8393`, `F1 = 0.3213`).
  - `pilot_assess` All (raw `thr = 0.86`): `PR-AUC = 0.1716`, `ROC-AUC = 0.7773`, `MCC = 0.1106`, `F1 = 0.1111`, `Precision = 0.2609`, `Recall = 0.0706`, `Brier = 0.1838` (`TP=6, FP=17, TN=1421, FN=79`).
  - Non-truncated (`1,363`): `Brier = 0.1585` vs. Truncated (`160`): **`Brier = 0.3989`** (`2.52×` worse under graph bounding).
  - *Calibration finding:* R-GCN achieves strong discrimination (`ROC-AUC = 0.7773` on `pilot_assess`, `0.8393` on `select`), while `pos_weight = 15` shifts raw probabilities upward (`Brier = 0.1838`), motivating temperature calibration prior to fusion and selective review.
- **Canonical-UID Branch Alignment:** `artifacts/experiments/paired_predictions.parquet` aligns **`34,406 / 34,406`** development UIDs (`both_available = 34,406`, `uid.is_unique = True`, `0` test rows) with strict `uid`/`split`/`label`/`dev_role` verification.
- **Post-Hoc Probability Calibration (`scripts/calibrate_branches.py`, `docs/evidence/calibration_report.csv`):** Comparing 1-parameter temperature scaling ($\sigma(z/T)$) vs. strictly monotonic Platt scaling ($\sigma(a z + b), a > 0$) via 5-fold CVE-grouped CV inside `calibrate_tune` (`0` `pilot_assess` or `test` rows used) selects Platt scaling for both branches, recovering the exact `pos_weight = 15` prior offset (R-GCN learned bias `-2.7136` vs. $-\ln 15 = -2.7081$) while preserving `ROC-AUC` and `PR-AUC` identically:
  - **CodeBERT (`pilot_assess`):** `Brier` `0.07352` → **`0.04730`** (`−35.7%`), `Log-Loss` `0.26141` → **`0.17816`**, `ECE` `0.11611` → **`0.01200`** (`−89.7%`).
  - **R-GCN (`pilot_assess`):** `Brier` `0.18376` → **`0.04988`** (`−72.9%`), `Log-Loss` `0.54204` → **`0.19167`**, `ECE` `0.31489` → **`0.01490`** (`−95.3%`).
  - **Truncation Residual Miscalibration:** After global Platt calibration, truncated inputs still suffer `4.75×` worse ECE on CodeBERT (`0.04591` vs. `0.00966`) and `10.7×` worse ECE on R-GCN (`0.07908` vs. `0.00737`), systematically under-estimating vulnerability probability under truncation (`0.1004` predicted vs. `0.1563` actual on truncated R-GCN).

---

## 3. Representation Adequacy Diagnostics (D1–D4) & Independent Reference Audit

- **Java-AST Implementation:** `D1–D4` use `tree-sitter-java` AST parsing (`src/evidencetrust/diagnostics/java_ast.py`), column-span Joern statement matching (`src/evidencetrust/diagnostics/structural.py`), and explicit `ok` / `not_applicable` / `invalid_graph` / `unknown_location` states (`docs/evidence/diagnostic_schema.json`). Legacy regex `d1_legacy_regex` and repeated-identifier `d2_legacy_identifier` are preserved separately for fair ablation studies.
- **Independent 20-Function Reference Audit (`scripts/audit_diagnostics.py`):** Verified on 20 stratified functions drawn exclusively from `{select, fusion_fit, calibrate_tune}` (`0` `pilot_assess`, `0` `test`) using a standalone verifier with zero imports from `evidencetrust.diagnostics`, `evidencetrust.structural.cpg`, `evidencetrust.semantic.tokenize`, or `tree_sitter`:
  - **Agreement (`docs/evidence/audit_metrics.csv`):** `0` state mismatches across all 12 diagnostics; `MAE = 0.0000` on `d1_raw`, `d1_call_complete`, `d1_sink_complete`, `d3_extract`, `d4`, and all 5 `D4` relation families; `d2_defuse MAE = 0.0035` (`max = 0.0303`, `Spearman = 1.0`); `d3_convert MAE = 0.0006` (`max = 0.0087`, `Spearman = 1.0`).
  - **Construct Limitations Logged (`docs/evidence/diagnostic_defects.csv`):** `3` name-based sensitive-API false positives on non-crypto `.getInstance()` calls, `2` minor lexical def–use boundary diffs (`0.0208` / `0.0303`), and `15` raw-Joern parallel-edge deduplication notes documented in `docs/evidence/relation_policy.json`.
  - **Natural Distributions (`docs/evidence/natural_diagnostics.csv`, `N = 34,406` dev rows):** `d1_sink_complete` is applicable on `38.71%` of vulnerable functions vs. `9.15%` of non-vulnerable (`4.23×` enrichment), confirming that incremental reliability controls must include diagnostic applicability masks.

---

## 4. Artifact Index (`docs/evidence/`)

| Artifact | Purpose |
|---|---|
| `raw_manifest.json`, `dedup_report.json`, `dedup_impact_audit.json`, `data_lineage.csv` | Raw checksums, single-pass lexer deduplication audit, and dataset version lineage |
| `split_manifest.json`, `split_policy.md`, `overlap_{code,groups,repo}.csv` | Frozen `v2.0` split SHA-256 manifest, grouping policy, and cross-split overlap audits |
| `dev_roles_summary.json`, `visible_hash_audit_summary.json`, `checkpoint_audit.json` | 4-way development role distribution, visible-input quarantine, and checkpoint provenance |
| `semantic_config.json`, `graph_schema.json`, `relation_schema.json`, `relation_policy.json`, `wrapper_audit.csv`, `graph_sizes.csv` | Branch tokenization/CPG schemas, wrapper-offset checks, and pre-cap graph-size statistics |
| `diagnostic_schema.json`, `pilot_diagnostics_summary.json`, `statement_reference.json` | Formal D1–D4 schema, development summary, and AST statement-mapping references |
| `audit_sample.csv`, `reference_d1..d4.csv`, `audit_metrics.csv`, `diagnostic_defects.csv`, `natural_diagnostics.csv` | Independent 20-function diagnostic audit tables, MAE metrics, defect log, and dev quantiles |
| `semantic_calibrator.json`, `structural_calibrator.json`, `thresholds.json`, `calibration_report.csv` | Fitted Temperature/Platt branch calibrators, frozen `calibrate_tune` thresholds, and before/after calibration metrics |
| `provenance_ledger.json`, `diagnostic_audit_manifest.json`, `statistical_evaluation_plan.md`, `research_integrity_audit.md` | Verified end-to-end Git/SHA-256 lineage ledger, multi-seed statistical protocol, and academic rigor audit |
| `pytest_report.txt` | Full automated unit, regression, protocol, calibration, provenance, and audit test suite verification log |
