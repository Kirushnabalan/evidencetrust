# EvidenceTrust — Reproducibility, Provenance & Academic Rigor Audit

## 1. Audit of the Existing Experiment Tracking Architecture (Without MLflow)

Prior to adding any external tracking server (such as MLflow), we audited EvidenceTrust's native file-based tracking system against standard ML lifecycle requirements (`parameters`, `metrics`, `code version`, `data lineage`, `artifact integrity`, `multi-run variance`).

| Lifecycle Dimension | Pre-Audit Implementation | Audit Verdict | Action Taken Now |
|---|---|---|---|
| **Dataset & Split Freeze** | `split_manifest.json` stores SHA-256 digests for `11` raw/clean/split/input/cohort artifacts; training scripts hard-fail via `verify_frozen_manifest()`. | **Strong** (exceeds default MLflow, which does not hash dataset files automatically) | Preserved untouched (`11 / 11` frozen hashes verified). |
| **Feature Cache Provenance** | `*.parquet.manifest.json` fingerprints data hash, config, tokenizer/schema, source-code SHA-256, package versions, and artifact SHA-256. | **Strong** | Preserved untouched. |
| **Git Commit & Dirty-Tree Capture** | `0 / 17` repo evidence JSONs and `0 / 8` experiment JSONs recorded Git commit SHA or working-tree dirty state. | **Deficient** | Added `capture_git_state()` in `src/evidencetrust/utils/provenance.py` and wired into all pipeline scripts. |
| **End-to-End SHA-256 Lineage** | Downstream reports (`paired_predictions_summary.json`, `semantic_calibrator.json`, `structural_calibrator.json`, `thresholds.json`, audit CSVs) did not record input/output SHA-256 digests. | **Deficient** | Added `build_provenance_record()`, `verify_provenance_block()`, and `scripts/audit_provenance.py` producing `docs/evidence/provenance_ledger.json`. |
| **Checkpoint-to-Report Binding** | `codebert.pt` and `rgcn.pt` reside on Google Drive without a local SHA-256 recorded in historical reports. | **Gap (Historical)** | Wired automatic checkpoint SHA-256 recording into `train_semantic.py` & `train_structural.py` for all future runs; recorded `sha256: null` honestly for historical Drive checkpoints (zero fabrication). |
| **Multi-Seed Variance Support** | `train_semantic.py` and `train_structural.py` accepted no `--seed` or `--run-tag` CLI override; all current branch metrics are `seed = 42` single runs. | **Major Methodological Gap** | Added `--seed` and `--run-tag` flags + isolated `runs/<tag>/` outputs + multi-seed Colab cell + `statistical_evaluation_plan.md`. Execution remains pending GPU run. |
| **Interactive Run Comparison UI** | JSON/CSV reports only (no UI). | **Deferred Appropriately** | MLflow intentionally **not** introduced yet; native provenance schema maps 1:1 to MLflow tags/params/artifacts if added later for multi-run sweeps. |

---

## 2. Before-and-After Research Integrity Audit

| Audit Check | Before This Audit | After This Audit | Verification Evidence |
|---|---|---|---|
| Frozen `split_manifest.json` preserved byte-for-byte | `11 / 11` targets hashed (`v2.0`) | **`11 / 11` targets verified intact** (zero edits to frozen splits or clean dataset) | `docs/evidence/provenance_ledger.json` |
| Downstream reports recording Git commit SHA & dirty status | `0 / 5` (`0%`) | **`5 / 5` (`100%`)** (`paired_predictions_summary`, `semantic_calibrator`, `structural_calibrator`, `thresholds`, `diagnostic_audit_manifest`) | `scripts/audit_provenance.py`, `tests/test_provenance.py` |
| Downstream reports with verified input→output SHA-256 chain | `0 / 5` (`0%`) | **`5 / 5` (`100%`)** (every input parquet/CSV and output report/parquet hash-verified on disk) | `docs/evidence/provenance_ledger.json` (`n_errors: 0`) |
| Historical GPU reports modified or fabricated | Unmodified (`seed = 42`) | **Preserved unmodified; missing Git SHA & Drive checkpoint hashes explicitly recorded as `null`** | `provenance_ledger.json::historical_branch_artifacts` |
| Backward compatibility with legacy JSON reports | N/A | **100% preserved** (`provenance` is strictly additive; `read_json_provenance()` returns `None` on legacy JSONs) | `tests/test_provenance.py::test_backward_compatibility_with_legacy_json_reports` |
| Tamper detection & anti-fabrication tests | `0` provenance tests | **5 automated provenance tests** (1-byte input/output tamper detection, fabricated-hash rejection, non-git fallback, no premature MLflow import) | `tests/test_provenance.py` |
| Multi-seed training CLI & statistical protocol | Hardcoded single seed (`42`) | `--seed` + `--run-tag` in both trainers + formal `statistical_evaluation_plan.md` + multi-seed Colab cell | `scripts/train_{semantic,structural}.py`, `notebooks/02_rgcn_structural.ipynb` |
| MLflow introduced prematurely | No | **No** (verified via AST test across `src/` and `scripts/`) | `tests/test_provenance.py::test_no_premature_mlflow_imports_in_src_or_scripts` |

---

## 3. Academic Examiner & 6-Dimension Epistemic Review

Applying a structured 6-dimension semantic epistemic review (1–5 scale per dimension) to the current pre-evaluation EvidenceTrust repository yields an **honest, calibrated readiness assessment**.

### Overall Pre-Evaluation Readiness Assessment
- **Current Mean Score:** **3.50 / 5.00** (*Solid engineering and diagnostic foundation; NOT yet ready for paper submission until RQ1, RQ2 degradation, RQ3 fusion/selective review, and multi-seed variance experiments are executed.*)
- **Key Strengths:**
  1. Exceptional anti-leakage data engineering (`single-pass Java lexer`, `18` cross-CVE `code_after` families unified, `0` CVE/commit/code overlap, 4-way CVE-disjoint development roles, visible-input duplicate quarantine, and formal rejection of contaminated `v1` checkpoint).
  2. Independently verified `D1–D4` diagnostics (`0` state mismatches, `MAE ≤ 0.0035`, `Spearman = 1.0` across 20 stratified functions using a zero-import reference parser) with transparent construct-limitation logging (`3` `.getInstance()` sink false positives).
  3. Strong empirical problem proof from post-hoc probability calibration: Platt scaling cuts global ECE by `89.7%` (CodeBERT) and `95.3%` (R-GCN), recovering $-\ln(15)$ prior bias, yet truncated functions still suffer **`4.75×` to `10.7×` higher ECE** and systematically under-predicted risk.

### Dimension-by-Dimension Examiner Scoring

| Dimension | Score | Substantive Assessment |
|---|---:|---|
| **1. Evidence Relevance** | **3 / 5** | Strong empirical evidence supports problem existence (calibration truncation ECE gap) and diagnostic measurement accuracy (independent reference audit). However, the central causal/incremental claims (**RQ1** incremental error signal and **RQ3** fusion/selective-review gains) had no confirmatory experimental evidence prior to running the reliability, fusion, degradation, and selective-review studies. |
| **2. Falsifiability Quality** | **4 / 5** | Hypotheses are explicitly falsifiable with concrete numeric pass/fail thresholds now formalized in `statistical_evaluation_plan.md` (`ΔError-AUPRC > 0` over `E3` and placebo `E6`, `ΔPR-AUC ≥ -0.010` non-inferiority, `MAE < 0.05`, and null-result acceptance). |
| **3. Scope Calibration** | **4 / 5** | Over-claiming is well controlled: CVE-grouped (not repository-disjoint) scope is explicitly disclosed (`overlap_repo.csv`), `D2` is scoped as lexical def–use (not CFG-sensitive reaching definitions), `D4` is scoped to Joern conversion retention, and sink matching limitations are logged. One remaining scope risk: historical `v1` dataset exposure to records now in locked `test` must be disclosed explicitly in the final paper's threats to validity. |
| **4. Argument Coherence** | **4 / 5** | Logical arc (`truncation/graph bounding` $\rightarrow$ `residual miscalibration under truncation` $\rightarrow$ `label-free D1–D4 diagnostics` $\rightarrow$ `diagnostic-aware fusion & selective review`) is cohesive and directly motivated by the post-hoc calibration finding. |
| **5. Exploration Integrity** | **4 / 5** | Genuine engineering dead-ends and negative discoveries are documented transparently (`v1` CodeBERT contamination rejected; 1-parameter temperature scaling failing on `pos_weight = 15` R-GCN; `.getInstance()` name-heuristic false positives; `4.23×` vulnerable sink-applicability enrichment requiring mask controls in `E3`). |
| **6. Methodological Rigor** | **2 / 5** *(pre-evaluation)* | Data protocol and calibration rigor are strong, **but** (a) both base detectors currently have single-seed (`seed = 42`) runs only, (b) controlled incremental reliability (`E1–E8`) and placebo studies were pending, (c) fusion/degradation/selective-review baselines were pending, and (d) CodeBERT uses prefix truncation without a chunked/sliding-window comparator. |

### Severity-Ranked Examiner Findings

| ID | Severity | Dimension | Target | Observation & Required Action |
|---|---|---|---|---|
| **F01** | **Critical** | Evidence Relevance / Rigor | RQ1 & RQ3 Experiments | Core research contribution (`D1–D4` incremental value in `E1–E8`, diagnostic-aware fusion vs. capacity-matched ordinary fusion, and fixed-budget selective review) must be executed under the frozen protocol. |
| **F02** | **Major** | Methodological Rigor | Base Detectors (`seed = 42`) | CodeBERT and R-GCN baseline metrics come from a single random seed (`42`), leaving seed variance unquantified. **Action:** Run multi-seed R-GCN in the next Colab session and `5`-seed fusion comparisons; run 3-seed CodeBERT if GPU budget allows, or report explicit single-seed caveat + cluster bootstrap CIs. |
| **F03** | **Major** | Methodological Rigor | Historical Checkpoint Provenance | Historical Colab runs for `codebert.pt` and `rgcn.pt` preceded embedded Git SHA and checkpoint SHA-256 recording; `.pt` weights are currently on Drive, not verified locally. **Action:** Preserved honestly as `null`; run `scripts/audit_provenance.py` inside Colab (with Drive mounted) to record exact `codebert.pt` and `rgcn.pt` SHA-256 digests without retraining, and use updated provenance-aware trainers for all new runs. |
| **F04** | **Major** | Evidence Relevance | RQ2 Degradation | Independent audit verified measurement accuracy on 20 natural functions, but controlled equal-volume degradation (`E8`) and a non-circular held-out unseen degradation family remain unexecuted. **Action:** Execute controlled + held-out degradation experiments. |
| **F05** | **Minor** | Scope Calibration | Semantic Encoder Policy | CodeBERT uses fixed 510-token prefix truncation without a sliding-window / chunked-CodeBERT comparator. **Action:** Frame explicitly as a scope boundary (prefix-truncated encoder) in the paper and defend via `D3`/`D4` graph loss + runtime monitoring value, or add a chunked-CodeBERT ablation if compute permits. |
| **F06** | **Minor** | Scope Calibration | Historical `v1` Test Exposure | The rejected `v1` CodeBERT checkpoint was historically trained on `3,567` UIDs now assigned to `v2.0` locked `test`. Although `v2.0` models were trained fresh with zero test access, prior exploratory visibility of `v1` metrics should be disclosed transparently in Threats to Validity. |
| **F07** | **Suggestion** | Methodological Rigor | `pilot_assess` Statistical Power | `pilot_assess` has only `85` vulnerable functions across `30` CVEs; avoid over-interpreting small development deltas (`< 0.02`) and reserve formal significance claims for multi-seed + locked `test` (`347` vulnerable functions). |

### Tough Examiner / Viva Questions Prepared For
1. *"If Platt calibration lowered global ECE to 0.012–0.015, why do you still need D1–D4?"* → Point directly to `docs/evidence/calibration_report.csv`: even after global Platt calibration, truncated functions exhibit `4.75×` (CodeBERT) to `10.7×` (R-GCN) higher ECE and systematically under-estimate risk (`10.0%` vs `15.6%`).
2. *"Your sink diagnostics are 4.23× more often applicable on vulnerable functions. How do you prove D1–D4 aren't just acting as an API-presence detector?"* → Every `E3` baseline in the incremental reliability study includes all diagnostic applicability masks (`d1_sink_state == ok`, `d4_critical_state == ok`, etc.) plus code/graph size controls, and `E6` shuffles diagnostic values while holding masks/complexity fixed.
3. *"Why wasn't your split repository-disjoint, and why didn't you retrain after fixing the comment-quote lexer edge case?"* → Point to `split_policy.md` (repo-grouping skewed train/val to `78.2%/9.3%` and leaked 2 multi-repo CVEs) and `dedup_impact_audit.json` (`0` duplicates and `0` cross-split leakage across `v2.0`; only `8` non-vul rows = `0.02%` affected).

---

## 4. Clear Separation of Project Status

### A. Completed & Verified Fixes (Done Now)
- Built zero-dependency Git + SHA-256 provenance engine (`src/evidencetrust/utils/provenance.py`).
- Built end-to-end provenance auditor & ledger exporter (`scripts/audit_provenance.py` → `docs/evidence/provenance_ledger.json`).
- Wired additive, backward-compatible `"provenance"` blocks into `join_branch_outputs.py`, `calibrate_branches.py`, `audit_diagnostics.py`, `train_semantic.py`, `train_structural.py`, `analyse_semantic.py`, and `analyse_structural.py`.
- Added `--seed` and `--run-tag` CLI flags to both branch trainers and added a multi-seed R-GCN + provenance cell to `notebooks/02_rgcn_structural.ipynb`.
- Preserved frozen `v2.0` `split_manifest.json` (`11 / 11` digests verified) and historical Colab reports completely intact without fabricating missing metadata.
- Added automated provenance integrity, tamper-detection, anti-fabrication, backward-compatibility, and no-premature-MLflow tests (`tests/test_provenance.py`).
- Produced formal `statistical_evaluation_plan.md` and this `research_integrity_audit.md`.

### B. Pending Experiments (Next Research Modules)
- **Incremental Reliability Study (Local CPU):** Controlled `E1–E7` & `E6` placebo evaluation (RQ1) with applicability masks, legacy vs. AST comparators, `200`-permutation shuffled placebo, and leave-one-out ablation.
- **Colab GPU Provenance & Multi-Seed Run:** Run `audit_provenance.py` on Colab (to hash Drive-hosted `codebert.pt` and `rgcn.pt`) and execute multi-seed R-GCN (`~10.5 min` for 5 seeds on T4) + optional CodeBERT multi-seed.
- **Multimodal Fusion Evaluation:** Conventional fusion baselines (average, deep concat, complexity-gated control) vs. EvidenceTrust diagnostic-conditioned fusion (`5` seeds).
- **Controlled Degradation Evaluation:** Controlled equal-volume span/edge degradation (`E8`) + held-out unseen degradation family (RQ2).
- **Fixed-Budget Selective Review:** Matched review budgets (`5%`, `10%`, `20%`) and unsafe-clearance analysis (RQ3).
- **End-to-End Integration & Locked-Test Evaluation:** Single-shot locked `test` evaluation (`6,125` functions) after full development freeze.

### C. Remaining Fundamental Research Limitations (Permanent Scope Boundaries to Disclose Honestly)
1. **CVE-Grouped, Not Repository-Disjoint Split:** Evaluates generalization to unseen vulnerabilities/commits, not unseen software ecosystems (`overlap_repo.csv` disclosed).
2. **Name-Based Security Sink Heuristic:** `SENSITIVE_APIS` lacks classpath type resolution (`3 / 5` applicable sink cases in the 20-function audit were benign `.getInstance()` calls).
3. **Lexical vs. Control-Flow-Sensitive `D2`:** AST lexical def–use approximates data dependencies without full CFG reaching-definitions or alias analysis.
4. **Joern-Relative `D4`:** Measures retention of Joern-emitted edges across graph bounding, not static-analysis soundness of Joern itself.
5. **Fix-Commit Dataset Noise & Prefix Truncation:** MegaVul labels derive from CVE fix commits (motivating strictly relative with-vs-without `D1–D4` claims), and CodeBERT uses fixed 510-token prefix truncation.
6. **Historical Unrecorded Metadata:** The initial `seed = 42` GPU training logs preceded Git-SHA embedding (`recorded_git_commit_sha = null`), and `v1` exploratory work touched records later placed in `v2.0` locked `test`.
