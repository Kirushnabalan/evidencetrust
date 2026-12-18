# EvidenceTrust

**Representation-Adequacy-Aware Semantic–Structural Fusion for Reliable Java Vulnerability Detection**

---

## 1. Overview & Motivation

Automated vulnerability detectors compute confidence solely from **what enters the model**, without tracking **what source-code evidence was lost before inference**:

1. **Semantic Truncation:** Sequence encoders (`CodeBERT`) truncate inputs at $512$ subword tokens (`510` source tokens + `[CLS]`/`[SEP]`), omitting tail statements and severing long-range definition–use context.
2. **Structural Bounding:** Code Property Graph (CPG) pipelines (`Joern javasrc2cpg` $\rightarrow$ bounded multi-relational graph $\rightarrow$ `R-GCN`, capped at `max_nodes = 128`) drop tail AST statements and control/data-flow/call edges on larger methods.
3. **Silent False Negatives:** A detector can issue a high-confidence *"Non-vulnerable"* verdict even when the security-relevant operation fell outside its visible representation.

**EvidenceTrust** introduces four label-free, source-grounded representation adequacy diagnostics (**D1–D4**) and evaluates whether they:
- (**RQ1**) provide incremental prediction-error signal beyond model confidence, cross-branch disagreement, and code/graph complexity;
- (**RQ2**) accurately measure natural and controlled representation loss under independent verification; and
- (**RQ3**) reduce missed vulnerabilities (*unsafe clearances*) under fixed human code-review budgets through diagnostic-aware multimodal fusion.

### Representation Adequacy Diagnostics (D1–D4)

| Diagnostic | Branch | Legacy Comparator | Java-AST Construct | Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | Semantic (`CodeBERT`) | `d1_raw` (token share), `d1_legacy_regex` (start-char regex call weighting) | `d1_call_complete`, `d1_sink_complete` (Tree-sitter complete call expressions with explicit `not_applicable` state) | [`java_ast.py`](src/evidencetrust/diagnostics/java_ast.py), [`semantic.py`](src/evidencetrust/diagnostics/semantic.py) |
| **D2** | Semantic (`CodeBERT`) | `d2_legacy_identifier` (repeated non-keyword identifier pairs) | `d2_defuse`, `d2_sink_defuse` (lexically scoped definition–use co-visibility; *not* full CFG-sensitive reaching definitions) | [`java_ast.py`](src/evidencetrust/diagnostics/java_ast.py), [`semantic.py`](src/evidencetrust/diagnostics/semantic.py) |
| **D3** | Structural (`CPG + R-GCN`) | `d3_raw`, `d3` (newline-safe line coverage) | `d3_extract` vs. `d3_convert` (AST statement-span coverage using 1-indexed Joern `(lineNumber, columnNumber)` bounds with line fallback + `unknown_location` state) | [`cpg.py`](src/evidencetrust/structural/cpg.py), [`structural.py`](src/evidencetrust/diagnostics/structural.py) |
| **D4** | Structural (`CPG + R-GCN`) | `d4` (macro retention over applicable `AST/CFG/CDG/REACHING_DEF/CALL` edges) | `d4_critical` (retention of security-critical `CDG`/`REACHING_DEF`/`CALL` edges), explicit `invalid_graph` / `not_applicable` states | [`cpg.py`](src/evidencetrust/structural/cpg.py), [`structural.py`](src/evidencetrust/diagnostics/structural.py) |

*Note:* The AST-based diagnostics are designed to capture finer representation loss than raw code length or graph size; their incremental reliability value beyond complexity controls is evaluated under group-aware protocols.

---

## 2. Dataset Governance & Frozen Split Protocol (`v2.0`)

We evaluate on the Java subset of **MegaVul** (Ni et al., 2024): **41,949 raw functions** (`2,433` vulnerable, `39,516` non-vulnerable, `362` repositories, `775` CVEs, `902` commits; SHA-256 recorded in [`docs/evidence/raw_manifest.json`](docs/evidence/raw_manifest.json)).

### Data-Integrity Controls ([`docs/evidence/split_policy.md`](docs/evidence/split_policy.md))
- **Labels:** `label = 1` $\rightarrow$ pre-fix vulnerable function (`func_before`); `label = 0` $\rightarrow$ unchanged non-vulnerable function. Post-fix versions (`func_after`) are stored in `code_after` metadata only and are never inserted as negative examples.
- **Deduplication & Lineage ([`docs/evidence/data_lineage.csv`](docs/evidence/data_lineage.csv)):** The frozen **`v2.0`** dataset contains **40,570 clean functions** (`2,318` vulnerable `5.71%`, `38,252` non-vulnerable). A single-pass Java lexical scanner in [`dedup.py`](src/evidencetrust/data/dedup.py) preserves string/character literal whitespace and prevents quotes inside comments from consuming code; its dataset-wide impact audit ([`docs/evidence/dedup_impact_audit.json`](docs/evidence/dedup_impact_audit.json)) confirms `0` duplicates and `0` cross-split leakage across the frozen `v2.0` cohort.
- **CVE-Grouped + Linked-Family Split (`group_by: cve_id`, `seed = 42`):**
  - **Train:** `28,363` (`69.91%`, `1,622` vulnerable `5.72%`)
  - **Validation:** `6,082` (`14.99%`, `349` vulnerable `5.74%`)
  - **Locked Test:** `6,125` (`15.10%`, `347` vulnerable `5.67%`) — **strictly locked until final evaluation**
  - **Zero Leakage Verified:** `0` exact-code overlap ([`overlap_code.csv`](docs/evidence/overlap_code.csv)), `0` CVE overlap, `0` commit overlap ([`overlap_groups.csv`](docs/evidence/overlap_groups.csv)), and `0` cross-split `code_after` ↔ `code` vulnerable/fixed pairs (`18` cross-CVE pairs detected and unified in `split.py`).
  - **Repository Disclosure:** The primary split is **CVE-grouped and linked-family-controlled (not repository-disjoint)**; repository overlap counts (`train_val = 30`, `train_test = 31`, `val_test = 13`) are reported in [`docs/evidence/overlap_repo.csv`](docs/evidence/overlap_repo.csv).
- **4-Way CVE-Disjoint Development Roles & Visible-Input Quarantine (`34,406` development rows, `0` test rows):**
  - `base_train` (`28,363`, `1,622` vul) $\rightarrow$ trains base `CodeBERT` and `R-GCN`.
  - `select` (`1,491`, `89` vul) $\rightarrow$ base-detector early-stopping checkpoint selection only.
  - `fusion_fit` (`1,521`, `87` vul) $\rightarrow$ fits fusion baselines, diagnostic-aware fusion, and error-risk models.
  - `calibrate_tune` (`1,508`, `88` vul) $\rightarrow$ fits probability calibrators and freezes operating thresholds.
  - `pilot_assess` (`1,523`, `85` vul) $\rightarrow$ held-out development assessment fold (untouched by fitting, tuning, or diagnostic-audit sampling).
  - Cross-role model-visible duplicate rows (`visible_hash_audit.csv`) are quarantined prior to freeze (`split_manifest.json`), ensuring `0` cross-role collisions on 510-token sequences and bounded 128-node CPGs.

---

## 3. Verified Development Baseline Results (`v2.0`, Tesla T4 GPU)

> *Provenance note:* An earlier `v1` CodeBERT checkpoint was formally rejected in [`docs/evidence/checkpoint_audit.json`](docs/evidence/checkpoint_audit.json) after deduplication and linked-family split updates shifted `4,171` training functions into validation and `3,567` into test. Both branches below were trained fresh on frozen `v2.0` `base_train` with early stopping strictly on `select` and thresholds frozen on `calibrate_tune`.

### 3.1 Held-Out `pilot_assess` Comparison (`N = 1,523`, `85` vulnerable; `test` locked)

| Branch | Subset (`pilot_assess`) | $N$ | PR-AUC | ROC-AUC | MCC | F1 | Recall | Brier $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CodeBERT** | All (`thr = 0.37`) | 1,523 | `0.2573` | `0.8207` | `0.2674` | `0.3011` | `0.4941` | `0.0735` |
| CodeBERT | Non-truncated ($\le 510$ tok) | 1,317 | `0.2082` | `0.8024` | `0.2060` | `0.2353` | `0.3704` | `0.0577` |
| CodeBERT | Truncated ($> 510$ tok) | 206 | `0.3540` | `0.7606` | `0.2872` | `0.4037` | `0.7097` | **`0.1744`** (`3.02×` worse) |
| **R-GCN** | All (raw `thr = 0.86`) | 1,523 | `0.1716` | `0.7773` | `0.1106` | `0.1111` | `0.0706` | **`0.1838`** |
| R-GCN | Non-truncated ($\le 128$ nodes) | 1,363 | `0.1259` | `0.7516` | `0.0235` | `0.0286` | `0.0167` | `0.1585` |
| R-GCN | Truncated ($> 128$ nodes) | 160 | `0.2765` | `0.7156` | `0.1870` | `0.2632` | `0.2000` | **`0.3989`** (`2.52×` worse) |

- **R-GCN Architecture (`src/evidencetrust/structural/model.py`):** 3-layer bidirectional 5-relation (`AST`, `CFG`, `CDG`, `REACHING_DEF`, `CALL` → 10 directed relations + self-loop) Schlichtkrull R-GCN with LayerNorm, residual connections, and mean + attention graph pooling implemented directly in PyTorch.
- **Aligned Branch Outputs:** `paired_predictions.parquet` aligns `34,406 / 34,406` development UIDs (`both_available = 34,406`, `0` test rows) with strict `uid`/`split`/`label`/`dev_role` verification.
- **Post-Hoc Probability Calibration ([`calibration_report.csv`](docs/evidence/calibration_report.csv)):** Fit strictly on `calibrate_tune` (`5`-fold CVE-grouped CV), strictly monotonic Platt scaling (`a > 0`) outperforms 1-parameter temperature scaling by correcting the `pos_weight = 15` class-prior shift (learned R-GCN bias `-2.7136` $\approx -\ln 15 = -2.7081$) while keeping `ROC-AUC` and `PR-AUC` identical:
  - **CodeBERT (`pilot_assess`):** `Brier` `0.0735` $\rightarrow$ **`0.0473`** (`−35.7%`), `Log-Loss` `0.2614` $\rightarrow$ **`0.1782`**, `ECE` `0.1161` $\rightarrow$ **`0.0120`** (`−89.7%`).
  - **R-GCN (`pilot_assess`):** `Brier` `0.1838` $\rightarrow$ **`0.0499`** (`−72.9%`), `Log-Loss` `0.5420` $\rightarrow$ **`0.1917`**, `ECE` `0.3149` $\rightarrow$ **`0.0149`** (`−95.3%`).
  - **Residual Truncation Calibration Gap:** Even after global Platt calibration, truncated functions exhibit **`4.75×` higher ECE** on CodeBERT (`0.0459` vs. `0.0097`) and **`10.7×` higher ECE** on R-GCN (`0.0791` vs. `0.0074`), systematically under-predicting vulnerability probability when evidence is truncated.
- **Independent Diagnostic Reference Audit ([`audit_metrics.csv`](docs/evidence/audit_metrics.csv)):** Across a stratified 20-function validation sample (`0` `pilot_assess`, `0` `test`), a standalone verifier with zero imports from `evidencetrust.diagnostics` achieved **0 state mismatches** across all 12 metrics (`MAE = 0.0000` on `d1_raw`, `d1_call_complete`, `d1_sink_complete`, `d3_extract`, `d4`, and all 5 `D4` edge families; `d2_defuse MAE = 0.0035`; `d3_convert MAE = 0.0006`). Construct limitations are logged in [`diagnostic_defects.csv`](docs/evidence/diagnostic_defects.csv).

---

## 4. Repository Structure

```text
evidencetrust/
├── configs/
│   └── data.yaml                     # Dataset paths, split & CodeBERT / R-GCN hyper-parameters
├── docs/evidence/                    # Versioned schemas, split manifests, baseline & audit CSV/JSON reports
├── notebooks/
│   ├── 00_setup_data_audit.ipynb     # Data preparation & exploratory audit notebook
│   ├── 01_codebert_semantic.ipynb    # Semantic tokenization & CodeBERT notebook
│   └── 02_rgcn_structural.ipynb      # GPU training notebook: CodeBERT + R-GCN + branch alignment
├── scripts/
│   ├── prepare_data.py               # Raw megavul.json -> clean.parquet + frozen split
│   ├── freeze_dataset_manifest.py    # Freeze split manifests, dev roles, visible-hash quarantine & D1-D4 exports
│   ├── build_semantic_inputs.py      # Tokenization + legacy & AST D1/D2 + source-hashed cache manifest
│   ├── build_structural_inputs.py    # Parallel Joern CPG conversion + column-span D3/D4 + source-hashed cache manifest
│   ├── audit_diagnostics.py          # Standalone independent D1-D4 reference verifier & natural dev distributions
│   ├── train_semantic.py             # CodeBERT trainer with frozen-manifest verification & artifact export
│   ├── train_structural.py           # Multi-Relational R-GCN trainer with frozen-manifest verification
│   ├── join_branch_outputs.py        # Strict canonical-UID & metadata-validated semantic-structural join
│   ├── calibrate_branches.py         # Post-hoc Temperature & Platt calibration + frozen operating thresholds
│   ├── audit_provenance.py           # End-to-end SHA-256 artifact lineage & Git provenance verifier
│   ├── analyse_semantic.py           # CVE-grouped semantic error & diagnostic reliability analysis
│   └── analyse_structural.py         # CVE-grouped structural analysis & cross-branch complementarity
├── src/evidencetrust/
│   ├── data/                         # load_megavul.py, dedup.py (single-pass Java lexer), split.py, audit.py
│   ├── diagnostics/                  # java_ast.py (Tree-sitter), semantic.py (D1/D2), structural.py (D3/D4)
│   ├── fusion/                       # calibration.py (Temperature & monotonic Platt scalers, ECE/Brier/NLL)
│   ├── semantic/                     # tokenize.py, model.py (CodeBERT + evaluation metrics)
│   ├── structural/                   # cpg.py (Joern 5-relation converter), model.py (bidirectional R-GCN)
│   └── utils/                        # config.py, cache.py, provenance.py (Git + SHA-256 artifact lineage)
└── tests/                            # Automated unit, regression, protocol & diagnostic-audit test suite
```

---

## 5. Quick Start

```bash
pip install -r requirements.txt && pip install -e .
pytest -v
```

```bash
# Build verified diagnostic caches, freeze dataset manifest, and run independent D1-D4 audit
python scripts/build_semantic_inputs.py /path/to/dataset
python scripts/build_structural_inputs.py /path/to/dataset
python scripts/freeze_dataset_manifest.py --drive-root /path/to/dataset --refresh-diagnostics-only
python scripts/audit_diagnostics.py --drive-root /path/to/dataset
```
