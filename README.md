# EvidenceTrust

**Representation-Adequacy-Aware Semantic–Structural Fusion for Reliable Java Vulnerability Detection**

**Final Year Project (`6COSC023C` / `6COSC023W`)**  
- **Student:** Kirushnabalan Vijayabalan (`20232531`)  
- **Programme:** BSc (Hons) Computer Science — Informatics Institute of Technology (IIT) / University of Westminster  
- **Supervisor:** Mr. Guhanathan Poravi  

---

## 1. Overview & Problem Statement

Modern AI vulnerability detectors calculate prediction confidence solely from **what enters the model**, with no awareness of **what source-code evidence was lost before inference**:
1. **Semantic Limitation:** Sequence encoders (`CodeBERT`) truncate inputs at $512$ subword tokens (`510` source tokens + `[CLS]`/`[SEP]`), omitting tail statements and breaking long-range identifier context.
2. **Structural Limitation:** Program-graph pipelines (`Joern javasrc2cpg` $\rightarrow$ bounded multi-relational CPG $\rightarrow$ `R-GCN`, capped at `max_nodes = 128`) lose tail AST statements and control/data-flow/call edges on larger functions.
3. **Decision Limitation:** A detector can output a high-confidence *"Non-vulnerable"* verdict even when the security-relevant operation fell outside its visible representation.

**EvidenceTrust** defines four label-free, source-grounded representation adequacy diagnostics (**$\text{D1–D4}$**) and evaluates whether they add incremental error-detection signal beyond confidence, disagreement, and code/graph complexity (**G1 / RQ1**), accurately measure seen and unseen evidence loss (**G2 / RQ2**), and reduce missed vulnerabilities (*unsafe clearances*) under a fixed human review budget (**G3 / RQ3**).

### Coverage Diagnostics ($\text{D1–D4}$ — Legacy & Revised Java-AST Versions)

| Diagnostic | Branch | Legacy Comparator (for `E4`/`M4`) | Revised Java-AST Construct (for `E5`/`M5`) | Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **$\text{D1}$** | Semantic (`CodeBERT`) | `d1_raw` (token share), `d1_legacy_regex` (start-char regex call weighting) | `d1_call_complete`, `d1_sink_complete` (Tree-sitter complete call expressions, explicit `not_applicable` mask) | [`java_ast.py`](src/evidencetrust/diagnostics/java_ast.py), [`semantic.py`](src/evidencetrust/diagnostics/semantic.py) |
| **$\text{D2}$** | Semantic (`CodeBERT`) | `d2_legacy_identifier` (repeated non-keyword identifier pairs) | `d2_defuse`, `d2_sink_defuse` (lexically scoped def–use co-visibility; *not* full CFG-sensitive reaching definitions) | [`java_ast.py`](src/evidencetrust/diagnostics/java_ast.py), [`semantic.py`](src/evidencetrust/diagnostics/semantic.py) |
| **$\text{D3}$** | Structural (`CPG + R-GCN`) | `d3_raw`, `d3` (newline-safe line coverage) | `d3_extract` vs. `d3_convert` (AST statement-span coverage using 1-indexed Joern `(lineNumber, columnNumber)` bounds with line fallback + `unknown_location` state) | [`cpg.py`](src/evidencetrust/structural/cpg.py), [`structural.py`](src/evidencetrust/diagnostics/structural.py) |
| **$\text{D4}$** | Structural (`CPG + R-GCN`) | `d4` (macro retention over applicable `AST/CFG/CDG/REACHING_DEF/CALL` edges) | `d4_critical` (retention of security-critical `CDG`/`REACHING_DEF`/`CALL` edges), explicit `invalid_graph` / `not_applicable` states | [`cpg.py`](src/evidencetrust/structural/cpg.py), [`structural.py`](src/evidencetrust/diagnostics/structural.py) |

*Note:* The revised diagnostics are designed to measure more specific representation properties than ordinary code length and graph size; their incremental reliability value beyond complexity controls remains under active evaluation in `WS 10` (`E1–E8`).

---

## 2. Dataset Governance & Frozen Protocol (`v2.0-dec2026`)

We use the Java subset of **MegaVul** (Ni et al., 2024): **41,949 raw functions** (`2,433` vulnerable, `39,516` non-vulnerable, `362` repositories, `775` CVEs, `902` commits; SHA-256 recorded in [`docs/evidence/raw_manifest.json`](docs/evidence/raw_manifest.json)).

### Enforced Data-Integrity Controls (`docs/evidence/split_policy.md`)
- **Labels:** `label = 1` $\rightarrow$ pre-fix vulnerable function (`func_before`); `label = 0` $\rightarrow$ unchanged non-vulnerable function. Post-fix versions (`func_after`) are stored in `code_after` metadata only and are never inserted as negative examples.
- **Deduplication & Lineage ([`docs/evidence/data_lineage.csv`](docs/evidence/data_lineage.csv)):** The active frozen dataset **`v2.0-dec2026`** contains **40,570 clean functions** (`2,318` vulnerable `5.71%`, `38,252` non-vulnerable). A subsequent single-pass Java lexical scanner fix in [`dedup.py`](src/evidencetrust/data/dedup.py) (preventing a quote inside `// "` comments from consuming code) was audited across all `41,949` raw records ([`docs/evidence/dedup_impact_audit.json`](docs/evidence/dedup_impact_audit.json)): the frozen `v2.0-dec2026` cohort has **`0` duplicates, `0` CVE overlap, `0` commit overlap, and `0` `code_after` cross-split leakage** under the fixed rules (only `8` non-vulnerable Android rows = `0.02%` were over-dropped; `0` vulnerable rows affected).
- **CVE-Grouped + Linked-Family Split (`group_by: cve_id`, `seed = 42`):**
  - **Train:** `28,363` (`69.91%`, `1,622` vul `5.72%`)
  - **Validation:** `6,082` (`14.99%`, `349` vul `5.74%`)
  - **Locked Test:** `6,125` (`15.10%`, `347` vul `5.67%`) — **strictly locked until final dissertation freeze**
  - **Zero Leakage Verified:** `0` exact-code overlap (`overlap_code.csv`), `0` CVE overlap, `0` commit overlap (`overlap_groups.csv`), and `0` cross-split `code_after ↔ code` vulnerable/fixed pairs (`18` cross-CVE pairs detected and unified in `split.py`).
  - **Explicit Disclosure:** The primary split is **CVE-grouped and linked-family-controlled (not repository-disjoint)**; repository overlap counts (`train_val = 30`, `train_test = 31`, `val_test = 13`) are reported transparently in [`docs/evidence/overlap_repo.csv`](docs/evidence/overlap_repo.csv).
- **4-Way CVE-Disjoint Development Roles & Visible-Input Quarantine (`34,406` pilot rows, `0` test rows):**
  - `base_train` (`28,363`, `1,622` vul) $\rightarrow$ trains base `CodeBERT` and `R-GCN`.
  - `select` (`1,491`, `89` vul) $\rightarrow$ base-detector early-stopping checkpoint selection only.
  - `fusion_fit` (`1,521`, `87` vul) $\rightarrow$ fits fusion controls, EvidenceTrust gate, and risk models.
  - `calibrate_tune` (`1,508`, `88` vul) $\rightarrow$ fits temperature calibrators and freezes operating thresholds.
  - `pilot_assess` (`1,523`, `85` vul) $\rightarrow$ held-out development pilot assessment role (untouched by fitting, tuning, or diagnostic-audit sample selection).
  - `39` cross-role model-visible duplicate rows (`visible_hash_audit.csv`) were quarantined before freeze (`split_manifest.json`).

---

## 3. Verified Development Baseline Results (`v2.0-dec2026`, Tesla T4 GPU)

> *Historical note (`S04` checkpoint provenance audit):* An earlier Week-2 CodeBERT checkpoint (`PR-AUC 0.3302` on historical `40,578` split) was formally **rejected** in [`docs/evidence/checkpoint_audit.json`](docs/evidence/checkpoint_audit.json) because `4,171` old training UIDs shifted into new `val` and `3,567` into locked `test`. Both detectors below were trained fresh on `v2.0-dec2026` `base_train` with early stopping strictly on `select` and thresholds frozen on `calibrate_tune`.

### 3.1 Held-Out `pilot_assess` Comparison (`N = 1,523`, `85` vulnerable; `test` locked)

| Branch | Subset (`pilot_assess`) | $N$ | PR-AUC | ROC-AUC | MCC | F1 | Recall | Brier $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CodeBERT (`S08`)** | All (`thr = 0.37`) | 1,523 | `0.2573` | `0.8207` | `0.2674` | `0.3011` | `0.4941` | `0.0735` |
| CodeBERT (`S09`) | Non-truncated ($\le 510$ tok) | 1,317 | `0.2082` | `0.8024` | `0.2060` | `0.2353` | `0.3704` | `0.0577` |
| CodeBERT (`S09`) | Truncated ($> 510$ tok) | 206 | `0.3540` | `0.7606` | `0.2872` | `0.4037` | `0.7097` | **`0.1744`** (`3.02×` worse) |
| **R-GCN (`R11`)** | All (raw `thr = 0.86`) | 1,523 | `0.1716` | `0.7773` | `0.1106` | `0.1111` | `0.0706` | **`0.1838`** |
| R-GCN | Non-truncated ($\le 128$ nodes) | 1,363 | `0.1259` | `0.7516` | `0.0235` | `0.0286` | `0.0167` | `0.1585` |
| R-GCN | Truncated ($> 128$ nodes) | 160 | `0.2765` | `0.7156` | `0.1870` | `0.2632` | `0.2000` | **`0.3989`** (`2.52×` worse) |

- **R-GCN Architecture Note (`src/evidencetrust/structural/model.py`):** Implements a 3-layer bidirectional 5-relation (`AST`, `CFG`, `CDG`, `REACHING_DEF`, `CALL` → 10 directed relations + self-loop) Schlichtkrull R-GCN with LayerNorm, residual connections, and mean + attention graph pooling directly in pure PyTorch (avoiding compiled `torch-scatter` build fragility), while `torch-geometric>=2.5.0,<3` (`2.8.1` on Colab) is pinned in `requirements.txt`.
- **Branch Gate (`R12`):** `paired_predictions.parquet` aligns `34,406 / 34,406` dev pilot UIDs (`both_available = 34,406`, `0` test rows) with strict `uid`/`split`/`label`/`dev_role` validation.
- **Calibration Motivation (`WS 09`):** Both branches show strong ranking (`ROC-AUC = 0.8207` CodeBERT, `0.7773` R-GCN on `pilot_assess`, `0.8393` R-GCN on `select`), while `pos_weight=15` strongly inflates R-GCN's uncalibrated probabilities (`Brier = 0.1838`), motivating temperature calibration before fusion and selective review.

---

## 4. Repository Structure

```text
evidencetrust/
├── configs/
│   └── data.yaml                     # Dataset paths, split & CodeBERT / R-GCN hyper-parameters
├── docs/evidence/                    # Versioned supervisor evidence pack (baseline, audits, schemas, CSV/JSON reports)
├── notebooks/
│   ├── 00_setup_data_audit.ipynb     # Data preparation & audit notebook
│   ├── 01_codebert_semantic.ipynb    # Semantic tokenization & CodeBERT notebook
│   └── 02_rgcn_structural.ipynb      # Dec 15 Colab T4 run: CodeBERT (S05-S09) + R-GCN (R02, R08-R11) + Branch Gate (R12)
├── scripts/
│   ├── prepare_data.py               # Raw megavul.json -> clean.parquet + frozen split
│   ├── run_data_gate.py              # Data Gate (D10-D21), S04 audit, T08 sizes, D1-D4 pilot exports, V01 audit set
│   ├── build_semantic_inputs.py      # Tokenization + legacy & AST D1/D2 + source-hashed cache manifest
│   ├── build_structural_inputs.py    # Parallel Joern CPG conversion + column-span D3/D4 + source-hashed cache manifest
│   ├── train_semantic.py             # CodeBERT trainer (strict manifest verification, S05-S09 exports)
│   ├── train_structural.py           # Multi-Relational R-GCN trainer (strict manifest verification, R08-R11 exports)
│   ├── join_branch_outputs.py        # Strict canonical-UID & metadata-checked Branch Gate join (R12)
│   ├── analyse_semantic.py           # CVE-grouped semantic shortcut & exploratory H1 audit
│   └── analyse_structural.py         # CVE-grouped structural shortcut, H1 & cross-branch preview audit
├── src/evidencetrust/
│   ├── data/                         # load_megavul.py, dedup.py (single-pass Java lexer), split.py (linked-family + commit), audit.py
│   ├── diagnostics/                  # java_ast.py (Tree-sitter), semantic.py (legacy + AST D1/D2), structural.py (col-span D3 + D4)
│   ├── semantic/                     # tokenize.py, model.py (CodeBERT + AP/ROC/MCC/confusion metrics)
│   ├── structural/                   # cpg.py (Joern 5-rel converter), model.py (pure-PyTorch bidirectional R-GCN)
│   └── utils/                        # config.py, cache.py (source-hashed cache & frozen manifest verification)
└── tests/                            # Automated unit, adversarial regression & protocol test suite
```

---

## 5. Quick Start

```bash
pip install -r requirements.txt && pip install -e .
pytest -v
```

```bash
# Refresh diagnostic caches with verified source-code manifests & Data Gate pilot exports
python scripts/build_semantic_inputs.py D:/FYP/dataset
python scripts/build_structural_inputs.py D:/FYP/dataset
python scripts/run_data_gate.py --drive-root D:/FYP/dataset --refresh-diagnostics-only
```
