# EvidenceTrust — December 15 Supervisor Review Evidence Pack (`WS 01–07 + V01`)

- **Student:** Kirushnabalan Vijayabalan (`20232531`) | **Module:** `6COSC023C`
- **Baseline Snapshot (`D01`):** `fa20e3fe4ade48e109cb1d251e33112be0409fc4` (`docs/evidence/baseline.md`)
- **Frozen Data Manifest (`D18`):** `v2.0-dec2026` (`docs/evidence/split_manifest.json`)
- **Scope:** All **84 Core tasks** scheduled on or before **15 December 2026** (`D01–D21`, `S01–S09`, `T01–T10`, `R01–R12`, `A01–A08`, `B01–B07`, `C01–C08`, `E01–E06`, `V01`).
- **Locked Test Rule:** `test_ids.csv` (`6,125` functions) is frozen and **strictly excluded** from all development roles, pilot exports, model selection, and diagnostic audits (`0` test rows in every dev artifact).

---

## Key Headline Findings for the December 15 Review

1. **Data Gate (`D01–D21`) Closed with Two Real Empirical Catches:**
   - **Literal-preserving dedup (`D03/D11/D12`):** Reconciled `41,949` raw MegaVul-Java records (`SHA-256: 32bfb057...`) → `40,570` clean rows (catching `8` additional Android non-vul duplicates vs. the `40,578` 1 Dec baseline; `40,696` marked explicitly as superseded historical draft).
   - **Vulnerable/Fixed Family Leak Caught & Fixed (`D07/D09`):** `assert_no_linked_family_leakage()` caught **18 real cross-CVE pairs** where a vulnerable function's patched `code_after` appeared later as an unchanged non-vulnerable neighbor under another CVE. Unifying those pairs in `make_groups()` reduced cross-split CVE, commit, code, and `code_after` overlap to **`0 / 0 / 0 / 0`**, while maintaining exact split balance (`28,363` train / `6,082` val / `6,125` locked test).
   - **Split Policy Transparency (`D08/D16`):** Explicitly distinguishes CVE-grouped splits from PP Slide 13's repo-disjoint wording and discloses exact repo overlap (`train_val = 30`, `train_test = 31`, `val_test = 13` in `docs/evidence/overlap_repo.csv`).
   - **4-Way CVE-Disjoint Dev Roles & Visible-Input Quarantine (`D17/D17A/D17B`):** Partitioned dev `val` into `select` (`1,491`), `fusion_fit` (`1,521`), `calibrate_tune` (`1,508`), and `pilot_assess` (`1,523`) + `base_train` (`28,363`). Quarantined `39` cross-role visible-input duplicates (`13` semantic 510-token hashes + `27` bounded 128-node CPG hashes), achieving **`0` cross-role visible-input overlap** in `pilot_cohort.csv` (`34,406` dev rows, `0` test rows).
2. **Checkpoint Provenance Audit (`S04`) Enforced Honestly:**
   - Audited the Week-2 `codebert.pt` against frozen `v2.0-dec2026` `train_ids.csv` and logged `4,171` old-train UIDs now in new `val` + `3,567` in new `test` (`docs/evidence/checkpoint_audit.json`), **formally rejecting** reuse and scheduling a clean `S05` Colab run in `notebooks/02_rgcn_structural.ipynb`.
3. **All `D1–D4` Measurement Defects Fixed & Reduced Length Confounding (`A01–E06`):**
   - Upgraded `D1–D4` with `tree-sitter-java` AST parsing (`src/evidencetrust/diagnostics/java_ast.py`) while freezing legacy formulas as comparators (`M4` vs. `M5`).
   - Added explicit `ok` / `not_applicable` / `invalid_graph` / `unknown_location` states across all 4 diagnostics.
   - Exported `d1_pilot.parquet`–`d4_pilot.parquet` (`34,406` pilot UIDs) and the stratified **20-function** dev audit sample (`docs/evidence/audit_sample.csv`, `V01`) + `statement_reference.json` (`C03/C04`).

4. **Colab Tesla T4 GPU Training & Branch Gate (`S05–S09`, `R02`, `R05`, `R08–R12`) — ALL PASSED:**
   - **Environment & Unit/PyTorch Tests (`R02 / R05`):** Verified `torch_geometric 2.8.1` on Tesla T4 GPU and passed **`48 / 48` pytest tests** in `21.42s` (`0` failed, `0` skipped — including bidirectional R-GCN forward/backward relation-sensitivity and checkpoint round-trip tests).
   - **Corrected CodeBERT (`S05–S09`, `37.8 min` on T4):** Best epoch `1` (`select` PR-AUC = `0.2840`, `F1 = 0.3484`; early stopped epoch `3`). On held-out `pilot_assess` (`N = 1,523`, `85` vul, threshold `0.37` from `calibrate_tune`):
     - All: `PR-AUC = 0.2573`, `ROC-AUC = 0.8207`, `MCC = 0.2674`, `F1 = 0.3011`, `Precision = 0.2165`, `Recall = 0.4941`, `Brier = 0.0735` (`TP=42, FP=152, TN=1286, FN=43`).
     - Non-truncated (`1,317`): `PR-AUC = 0.2082`, `ROC-AUC = 0.8024`, `Brier = 0.0577` vs. Truncated (`206`): `PR-AUC = 0.3540`, `ROC-AUC = 0.7606`, **`Brier = 0.1744`** (`3.02x` worse calibration error under token truncation).
   - **Multi-Relational R-GCN (`R08–R11`, `2.2 min` on T4):** Best epoch `1` (`select` PR-AUC = `0.2203`, `select` ROC-AUC = `0.8393`, `F1 = 0.3213`; early stopped epoch `6`). On held-out `pilot_assess` (`N = 1,523`, `85` vul, raw threshold `0.86` from `calibrate_tune`):
     - All: `PR-AUC = 0.1716`, `ROC-AUC = 0.7773`, `MCC = 0.1106`, `F1 = 0.1111`, `Precision = 0.2609`, `Recall = 0.0706`, `Brier = 0.1838` (`TP=6, FP=17, TN=1421, FN=79`).
     - Non-truncated (`1,363`): `PR-AUC = 0.1259`, `ROC-AUC = 0.7516`, `Brier = 0.1585` vs. Truncated (`160`): `PR-AUC = 0.2765`, `ROC-AUC = 0.7156`, **`Brier = 0.3989`** (`2.52x` worse Brier under graph bounding).
     - *Diagnostic insight:* R-GCN achieves solid discrimination (`ROC-AUC = 0.7773` on `pilot_assess`, `0.8393` on `select`), while `pos_weight=15` strongly inflates raw probabilities (`threshold = 0.86`, `Brier = 0.1838`), empirically motivating **Workstream 09 Temperature Calibration (`K01–K06`)** prior to fusion and selective review.
   - **Branch Gate (`R12`) PASSED:** `artifacts/tracker/paired_predictions.parquet` (`2.80 MB`) aligns **`34,406 / 34,406`** dev pilot UIDs (`both_available = 34,406`, `uid.is_unique = True`, **`0` locked test rows**).

---

## Complete Task-to-Evidence Map (84 / 84 Core Tasks Due ≤ 15 Dec — ALL COMPLETED)

> **Status Key:** `Ready for review (Local)` = verified locally. `Ready for review (Colab T4 GPU)` = executed and verified on Tesla T4 GPU (`02_rgcn_structural.ipynb`, `48/48` pytest passed, artifacts saved on Google Drive `MyDrive/dataset/artifacts/`).

### Workstream 01 — Data Integrity (`D01–D21`, 23 Core Tasks — DATA GATE)

| ID | Atomic Action | Status | Evidence Path |
|---|---|---|---|
| D01 | Record submitted Git snapshot ID | Ready for review (Local) | `docs/evidence/baseline.md` (`fa20e3fe4ade48e109cb1d251e33112be0409fc4`) |
| D02 | String-literal whitespace regression test | Ready for review (Local) | `tests/test_data.py::test_normalise_preserves_whitespace_inside_string_and_char_literals` |
| D03 | Literal-preserving lexical normalisation | Ready for review (Local) | `src/evidencetrust/data/dedup.py` |
| D04 | Escaped-literal & comment-boundary fixtures | Ready for review (Local) | `tests/test_data.py` (covers escaped `"`, text blocks `"""`, char `\'`, comments) |
| D05 | Missing-metadata grouping regression test | Ready for review (Local) | `tests/test_data.py::test_groups_fallback_when_cve_and_commit_missing` |
| D06 | Fix missing-value checks before string conversion | Ready for review (Local) | `src/evidencetrust/data/split.py::_is_valid`, `make_groups` |
| D07 | Vulnerable/fixed-family grouping check | Ready for review (Local) | `tests/test_protocol.py::test_linked_vul_fixed_family_cannot_cross_partitions` |
| D08 | Record actual split policy vs. PP Slide 13 | Ready for review (Local) | `docs/evidence/split_policy.md` |
| D09 | Implement declared group-key + linked-family policy | Ready for review (Local) | `src/evidencetrust/data/split.py::_union_linked_families`, `make_groups` |
| D10 | Record raw dataset checksum & counts | Ready for review (Local) | `docs/evidence/raw_manifest.json` (`41,949` rows, SHA-256 recorded) |
| D11 | Run corrected deduplication | Ready for review (Local) | `docs/evidence/dedup_report.json` + `D:/FYP/dataset/processed/clean.parquet` (`40,570` rows) |
| D12 | Compare historical & corrected counts | Ready for review (Local) | `docs/evidence/data_lineage.csv` (`41,949 / 40,696 / 40,578 / 40,570`) |
| D13 | Generate dev and locked-test manifests | Ready for review (Local) | `D:/FYP/dataset/splits/{train_ids,val_ids,test_ids}.csv`, `split_summary.json` |
| D14 | Cross-split exact-code overlap | Ready for review (Local) | `docs/evidence/overlap_code.csv` (`0 / 0 / 0`) |
| D15 | Cross-split CVE and commit overlap | Ready for review (Local) | `docs/evidence/overlap_groups.csv` (`0 / 0 / 0`) |
| D16 | Cross-split repository overlap | Ready for review (Local) | `docs/evidence/overlap_repo.csv` (`30 / 31 / 13` disclosed) |
| D17 | Define group-separated dev roles | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/dev_roles.csv` + `docs/evidence/dev_roles_summary.json` |
| D17A | Audit & quarantine model-visible input duplicates | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/visible_hash_audit.csv` + `docs/evidence/visible_hash_audit_summary.json` (`39` quarantined → `0` overlap) |
| D17B | Select aligned development pilot cohort | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/pilot_cohort.csv` (`34,406` dev rows, `0` test) |
| D18 | Freeze manifest hashes | Ready for review (Local) | `docs/evidence/split_manifest.json` + `D:/FYP/dataset/splits/split_manifest.json` |
| D19 | Locked-test access guard | Ready for review (Local) | `tests/test_protocol.py::test_exclude_locked_drops_test_only`, `test_dev_roles_are_cve_disjoint_and_refuse_locked_test` |
| D20 | Repair notebook `graph_exists` reference | Ready for review (Local) | `notebooks/00_setup_data_audit.ipynb` |
| D21 | Cache manifest check | Ready for review (Local) | `src/evidencetrust/utils/cache.py`, `tests/test_protocol.py::test_cache_manifest_invalidates_...`, `*.parquet.manifest.json` |

### Workstream 02 — Semantic Detector (`S01–S09`, 9 Core Tasks)

| ID | Atomic Action | Status | Evidence Path |
|---|---|---|---|
| S01 | Read token budget from config | Ready for review (Local) | `tests/test_semantic_diag.py::test_config_token_budget_and_exact_offset_mapping` |
| S02 | Verify original token offsets | Ready for review (Local) | `tests/test_semantic_diag.py::test_config_token_budget_and_exact_offset_mapping` |
| S03 | Record prefix truncation policy | Ready for review (Local) | `docs/evidence/semantic_config.json` |
| S04 | Check checkpoint provenance | Ready for review (Local) | `docs/evidence/checkpoint_audit.json` (`REJECTED_RETRAIN_REQUIRED`) |
| S05 | Launch corrected CodeBERT run (`select` role only) | Ready for review (Colab T4 GPU) | `artifacts/checkpoints/codebert.pt` (`498.67 MB`), `artifacts/tracker/train_history.json` (best ep1, `select` AP `0.284`) |
| S06 | Export function-level semantic embeddings | Ready for review (Colab T4 GPU) | `artifacts/tracker/semantic_embeddings.parquet` (`164.01 MB`, `34,406` dev UIDs) |
| S07 | Export semantic logits | Ready for review (Colab T4 GPU) | `artifacts/tracker/semantic_logits.parquet` (`1.06 MB`, `34,406` dev UIDs) |
| S08 | Compute dev semantic metrics (AP, ROC-AUC, MCC, F1, recall, confusion) | Ready for review (Colab T4 GPU) | `artifacts/tracker/semantic_report.json` (`pilot_assess` AP `0.2573`, ROC `0.8207`, MCC `0.2674`) |
| S09 | Record semantic error counts by truncation | Ready for review (Colab T4 GPU) | `artifacts/tracker/semantic_subgroups.csv` (`non_trunc` Brier `0.0577` vs `trunc` `0.1744`) |

### Workstream 03 — Structural Detector (`T01–T10`, `R01–R12`, 22 Core Tasks — BRANCH GATE)

| ID | Atomic Action | Status | Evidence Path |
|---|---|---|---|
| T01 | Inspect representative raw CPG fixture | Ready for review (Local) | `docs/evidence/graph_schema.json` |
| T02 | Check wrapper offset on real graph fixtures | Ready for review (Local) | `docs/evidence/wrapper_audit.csv` (`15/15` verified offset = `1`) |
| T03 | Verify/correct wrapper-offset mapping | Ready for review (Local) | `src/evidencetrust/structural/cpg.py`, `tests/test_structural_diag.py` |
| T04 | Metadata-only graph regression test | Ready for review (Local) | `tests/test_structural_diag.py::test_metadata_only_joern_graph_scores_zero_not_one` |
| T05 | Reject empty or metadata-only function graphs | Ready for review (Local) | `src/evidencetrust/structural/cpg.py` (`graph_state="empty_body"`, `graph_valid=False`) |
| T06 | Test retained edge endpoints | Ready for review (Local) | `tests/test_structural_diag.py::test_retained_edge_endpoints_in_bounds_and_node_cap_configurable` |
| T07 | Validate relation-type encoding | Ready for review (Local) | `docs/evidence/relation_schema.json` |
| T08 | Compute pre-cap graph-size distribution | Ready for review (Local) | `docs/evidence/graph_sizes.csv` (`3,898` dev graphs `> 128` nodes; `33.49%` vul vs `9.98%` non-vul) |
| T09 | Move node cap into runtime configuration | Ready for review (Local) | `configs/data.yaml::structural.max_nodes`, `tests/test_structural_diag.py` |
| T10 | Build pilot graph tensors | Ready for review (Local) | `D:/FYP/dataset/processed/structural_inputs.parquet` (`40,570 × 47`, finite verified) |
| R01 | Create compatible R-GCN model module | Ready for review (Local) | `src/evidencetrust/structural/model.py` |
| R02 | Pin PyTorch Geometric dependency | Ready for review (Colab T4 GPU) | `requirements.txt` (`torch-geometric>=2.5.0,<3`) + Colab verified `torch_geometric 2.8.1` |
| R03 | Relation-aware forward pass | Ready for review (Colab T4 GPU) | `src/evidencetrust/structural/model.py::MultiRelationalRGCN` |
| R04 | Graph batch collation | Ready for review (Colab T4 GPU) | `tests/test_structural_model.py::test_collate_graphs_offsets_edges_and_tracks_graph_indices` |
| R05 | Gradient propagation test | Ready for review (Colab T4 GPU) | `tests/test_structural_model.py::test_rgcn_forward_backward_and_relation_sensitivity` (`48/48` passed on Colab) |
| R06 | Structural training loss & optimisation step | Ready for review (Colab T4 GPU) | `scripts/train_structural.py`, `src/evidencetrust/structural/model.py::train_rgcn` |
| R07 | Development checkpoint selection (`select` role only) | Ready for review (Colab T4 GPU) | `scripts/train_structural.py` |
| R08 | Launch reproducible structural pilot training | Ready for review (Colab T4 GPU) | `artifacts/checkpoints/rgcn.pt` (`2.90 MB`), `artifacts/tracker/training_history.json` (best ep1, `select` AP `0.2203`, ROC `0.8393`) |
| R09 | Export structural embeddings | Ready for review (Colab T4 GPU) | `artifacts/tracker/structural_embeddings.parquet` (`27.63 MB`, `34,406` dev UIDs) |
| R10 | Export structural logits | Ready for review (Colab T4 GPU) | `artifacts/tracker/structural_logits.parquet` (`1.06 MB`, `34,406` dev UIDs) |
| R11 | Compute structural development metrics (AP, MCC, recall, confusion) | Ready for review (Colab T4 GPU) | `artifacts/tracker/structural_report.json` (`pilot_assess` AP `0.1716`, ROC `0.7773`, MCC `0.1106`) |
| R12 | Join branch outputs by canonical UID (**Branch Gate**) | Ready for review (Colab T4 GPU) | `artifacts/tracker/paired_predictions.parquet` (`2.80 MB`, `34,406` unique dev UIDs, `both_available = 34,406`, `0` test rows) |

### Workstreams 04–07 — Diagnostics `D1–D4` (`A01–A08`, `B01–B07`, `C01–C08`, `E01–E06`, 29 Core Tasks)

| ID | Atomic Action | Status | Evidence Path |
|---|---|---|---|
| A01–A07 | Legacy D1 frozen + AST call/sink visibility + `not_applicable` mask | Ready for review (Local) | `docs/evidence/diagnostic_schema.json`, `src/evidencetrust/diagnostics/{java_ast,semantic}.py`, `tests/test_semantic_diag.py` |
| A08 | Export original & revised D1 on pilot UIDs | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/d1_pilot.parquet` (`34,406` rows) |
| B01–B06 | Legacy D2 frozen + shadowed-var test + lexical def-use + window covisibility + label-free audit | Ready for review (Local) | `docs/evidence/diagnostic_schema.json`, `src/evidencetrust/diagnostics/{java_ast,semantic}.py`, `tests/test_semantic_diag.py` |
| B07 | Export legacy & revised D2 on pilot UIDs | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/d2_pilot.parquet` (`34,406` rows) |
| C01–C07 | Multiline-comment line preservation + AST statements + extract vs. convert D3 + `unknown_location` state | Ready for review (Local) | `docs/evidence/statement_reference.json`, `src/evidencetrust/diagnostics/structural.py`, `tests/test_structural_diag.py` |
| C08 | Export raw & revised D3 pilot values | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/d3_pilot.parquet` (`34,406` rows) |
| E01–E04 | Eligible relation policy + zero-applicable fixture + directed edge identity + invalid-graph fix | Ready for review (Local) | `docs/evidence/relation_policy.json`, `src/evidencetrust/diagnostics/structural.py`, `tests/test_structural_diag.py` |
| E05 | Export per-family & aggregate D4 pilot values | Ready for review (Local) | `D:/FYP/dataset/artifacts/tracker/d4_pilot.parquet` (`34,406` rows) |
| E06 | Record D4 construct limitation | Ready for review (Local) | `docs/evidence/diagnostic_schema.json`, `docs/evidence/relation_policy.json` |

### Workstream 08 — Pilot Audit Setup (`V01`, Target 15 Dec)

| ID | Atomic Action | Status | Evidence Path |
|---|---|---|---|
| V01 | Select stratified 20-function pilot audit set (dev only) | Ready for review (Local) | `docs/evidence/audit_sample.csv` (`20` dev functions across 4 truncation strata, `0` test rows) |
