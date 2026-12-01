# EvidenceTrust

**Representation-Adequacy-Aware Semantic–Structural Fusion for Reliable Java Vulnerability Detection**

**Final Year Project (`6COSC023C` / `6COSC023W`)**  
- **Student:** Kirushnabalan Vijayabalan (`20232531`)  
- **Programme:** BSc (Hons) Computer Science — Informatics Institute of Technology (IIT) / University of Westminster  
- **Supervisor:** Mr. Guhanathan Poravi  

---

## 1. Overview & Problem Statement

Modern AI vulnerability detectors calculate prediction confidence solely from **what enters the model**, with no awareness of **what source-code evidence was lost before inference**:
1. **Semantic Limitation:** Sequence encoders (`CodeBERT`, `LineVul`) truncate inputs at $512$ subword tokens, omitting tail statements and breaking long-range identifier context.
2. **Structural Limitation:** Program-graph pipelines (`Joern CPG` $\rightarrow$ `PyG` $\rightarrow$ `R-GCN`) can fail to map complex statements or drop control/data-flow/call relations during extraction and conversion.
3. **Decision Limitation:** A detector can output a high-confidence *"Non-vulnerable"* verdict even when the vulnerability sink fell outside its input window.

**EvidenceTrust** introduces four label-free, source-grounded representation coverage diagnostics (**$\text{D1–D4}$**) and tests whether they improve error detection (**RQ1**), accurately measure seen and unseen evidence loss (**RQ2**), and reduce missed vulnerabilities (*unsafe clearances*) under a fixed human review budget (**RQ3**).

### Coverage Diagnostics ($\text{D1–D4}$)

| Diagnostic | Branch | What It Measures | Implementation |
| :--- | :--- | :--- | :--- |
| **$\text{D1}$ (`d1`, `d1_raw`)** | Semantic (`CodeBERT`) | **Token & Salient Sink Visibility:** Raw visible token share ($\text{D1}_{\text{raw}}$) and salient call-site visibility ($\text{D1}_{\text{v2}}$, weighting 80+ Java CWE security sinks $3\times$) inside the 510-token window. | [`src/evidencetrust/diagnostics/semantic.py`](src/evidencetrust/diagnostics/semantic.py) |
| **$\text{D2}$ (`d2`)** | Semantic (`CodeBERT`) | **Context Co-Visibility:** Fraction of reused non-keyword Java identifier pairs `(first_pos, later_pos)` where both occurrences fall inside the visible token window. | [`src/evidencetrust/diagnostics/semantic.py`](src/evidencetrust/diagnostics/semantic.py) |
| **$\text{D3}$ (`d3`)** | Structural (`CPG + R-GCN`) | **Source-to-Graph Traceability:** Fraction of executable source statements mapped to retained nodes in the Code Property Graph. | *Weeks 3–4* |
| **$\text{D4}$ (`d4`)** | Structural (`CPG + R-GCN`) | **Graph Relation Preservation:** Fraction of applicable `AST`, `CFG`, `DFG`, and `CALL` relations preserved in the final R-GCN tensor. | *Weeks 3–4* |

### Research Questions & Hypotheses

| RQ / Hypothesis | Focus | Primary Metric & Success Criterion |
| :--- | :--- | :--- |
| **RQ1 (`H1`)** | **Error Detection** | Does adding $\text{D1–D4}$ improve spotting wrong predictions (`Error AUPRC`, `Error AUROC`, `Brier`, `ECE`) beyond confidence, branch disagreement, and code length? |
| **RQ2 (`H2`)** | **Diagnostic Validity** | How accurately do $\text{D1–D4}$ measure lost code/graph evidence (`MAE`, Spearman $\rho$) across natural limits, controlled seen degradations, and unseen degradation families? |
| **RQ3 (`H3`)** | **Review Safety** | How much does EvidenceTrust reduce **Unsafe Clearances** (vulnerable functions wrongly marked safe) at **$5\%$, $10\%$ (primary), and $20\%$ review budgets** against 4 fair rivals without lowering `PR-AUC`? |

---

## 2. Dataset & Data Governance (`MegaVul-Java`)

We use the Java subset of **MegaVul** (Ni et al., 2024), containing **41,949 raw functions** (`2,433` vulnerable, `39,516` non-vulnerable) across **362 open-source repositories** and **775 CVEs**.

### Strict Data Rules Enforced in Code
- **Labels:** `label = 1` $\rightarrow$ pre-fix vulnerable function (`func_before`); `label = 0` $\rightarrow$ unchanged non-vulnerable function. Patched post-fix versions (`func_after`) are stored in `code_after` for paired analysis and **never** used as negative training examples.
- **Comment-Safe Deduplication:** Functions are compared after stripping `//` and `/* */` comments and normalising whitespace (while protecting string literals). Same code + same label keeps one copy (`1,343` duplicates removed); same code + conflicting labels drops all copies (`28` conflicts removed), yielding **40,578 clean functions** (`2,318` vulnerable, $5.71\%$).
- **Zero-Leakage Frozen Split:** 70% Train (`28,348` functions, `1,620` vul) / 15% Validation (`6,113` functions, `351` vul) / 15% Test (`6,117` functions, `347` vul), stratified by label and **grouped by CVE** (`StratifiedGroupKFold`, `group_overlap = 0`, `seed = 42`).
- **Locked Test Set:** `test_ids.csv` is locked until the final dissertation freeze. All interim (IPD) model selection and diagnostic analyses are performed strictly on `val`.

### External Dataset Layout (Google Drive / Local `D:/FYP/dataset`)
Dataset files and trained checkpoints live outside Git:
```text
dataset/
├── raw/        megavul.json, megavul_graph/
├── splits/     train_ids.csv, val_ids.csv, test_ids.csv, split_summary.json   (frozen)
├── processed/  clean.parquet, lengths.parquet, semantic_inputs.parquet, dedup_report.json
└── artifacts/
    ├── checkpoints/  codebert.pt
    ├── preds/        semantic.parquet
    └── reports/      semantic.json, semantic_analysis.json, audit/
```

---

## 3. Verified Empirical Findings (Weeks 1–2)

### 3.1 Truncation Audit (`audit.json` & `semantic_diagnostics.json`)
- **$36.54\%$ of vulnerable Java functions** exceed CodeBERT's 512-token limit, compared to only **$13.38\%$ of non-vulnerable functions** ($14.70\%$ overall).
- On truncated functions, CodeBERT only sees **$60.45\%$ of source tokens** ($\text{D1}_{\text{raw}}$), **$62.87\%$ of salient call-site weight** ($\text{D1}_{\text{v2}}$), and **$56.28\%$ of identifier co-occurrence pairs** ($\text{D2}$).

### 3.2 CodeBERT Baseline & Length-Shortcut Audit (`semantic.json` & `semantic_analysis.json`)
**Protocol (preliminary, validation only — test set locked and never predicted):** `val` is split into two CVE-grouped, label-stratified halves (`assign_val_parts`, seed 42). The decision threshold is chosen on **val/select** ($N = 3,107$, $172$ vul) and metrics are reported on **val/report** ($N = 3,006$, $179$ vul). *Caveat:* the current checkpoint was selected on full `val` before this protocol existed; the next Colab run selects the epoch on val/select only.

Fine-tuned `microsoft/codebert-base`, threshold $= 0.08$ (best F1 on val/select), metrics on **val/report**:

| Subset (val/report) | Functions ($N$) | Vulnerable | PR-AUC | ROC-AUC | F1 | Precision | Recall | Brier Score $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Functions** | 3,006 | 179 ($5.95\%$) | `0.3302` | `0.8078` | `0.3654` | `0.3274` | `0.4134` | `0.0498` |
| **Non-Truncated ($\le 510$ tok)** | 2,690 | 115 | `0.1581` | `0.7579` | `0.2318` | `0.2288` | `0.2348` | `0.0405` |
| **Truncated ($> 510$ tok)** | 316 | 64 | `0.5850` | `0.8289` | `0.5465` | `0.4352` | `0.7344` | **`0.1294`** |

On val/select the same model scores PR-AUC `0.2489`, so a single half is noisy (±0.04); multi-seed runs with bootstrap CIs are planned.

- **Length-Shortcut Finding (all val, threshold 0.08):** CodeBERT's predicted probability correlates strongly with token count (Spearman $\rho = 0.5726$), producing **$6.05\times$ more false alarms** on truncated functions ($22.85\%$ vs. $3.78\%$) and a **$2.92\times$ worse Brier score** ($0.1161$ vs. $0.0397$), while still missing **$40 / 129$ ($31.0\%$) truncated vulnerabilities**.
- **Error Accumulation Under Low Coverage:** CodeBERT's error rate is **$3.37\times$ higher** when $\text{D1} < 1.0$ ($23.93\%$ vs. $7.09\%$).
- **Exploratory `H1` Signal (Semantic Branch Alone, honest reading):** 5-fold out-of-fold error models on `val` + 1,000-iteration paired bootstrap. Adding $\text{D1}/\text{D2}$ to confidence + length raises `Error AUPRC` by **`+0.0157`** ($95\%$ CI $[+0.0021, +0.0306]$, $p = 0.015$; `0.5506` → `0.5665`), but against confidence alone the gain is **not significant** (`+0.0078`, CI $[-0.0043, +0.0211]$), `Error AUROC` is **significantly lower** (`-0.0038`, CI $[-0.0072, -0.0007]$), and at the 10% review budget errors caught are unchanged (369 vs 369). On truncated functions $\text{D1}_{\text{v2}}$ still correlates $-0.91$ (Spearman) with token count, so the semantic diagnostics alone are largely a length proxy. The reliability gain must therefore come from a stricter sink-only $\text{D1}$, the structural diagnostics ($\text{D3/D4}$), cross-branch disagreement and the review policy (Weeks 3–6); a null result will be reported as such.

---

## 4. Repository Structure

```text
evidencetrust/
├── configs/
│   └── data.yaml                     # Dataset paths, expected MegaVul counts, split & CodeBERT hyper-parameters
├── notebooks/
│   ├── 00_setup_data_audit.ipynb     # Colab notebook: data preparation, deduplication, split freeze & token audit
│   └── 01_codebert_semantic.ipynb    # Colab GPU notebook: D1/D2 build & CodeBERT fine-tuning
├── scripts/
│   ├── prepare_data.py               # Raw megavul.json -> deduplicated clean.parquet + frozen CVE split
│   ├── audit_data.py                 # Token length & CWE distribution audit + plots
│   ├── build_semantic_inputs.py      # CodeBERT tokenisation + D1 (raw & v2 salient) + D2 diagnostics
│   ├── train_semantic.py             # Fine-tune CodeBERT on train split & save val/all predictions
│   └── analyse_semantic.py           # Length-shortcut audit + 5-fold CV bootstrap exploratory H1 test
├── src/evidencetrust/
│   ├── data/
│   │   ├── load_megavul.py           # JSON record loader & pre-fix vulnerability labelling rules
│   │   ├── dedup.py                  # Comment/whitespace-invariant normalisation & conflict removal
│   │   ├── split.py                  # CVE-grouped StratifiedGroupKFold 70/15/15 splitter
│   │   └── audit.py                  # CodeBERT token-length & truncation auditor
│   ├── diagnostics/
│   │   └── semantic.py               # D1 (raw token share & v2 salient API visibility) and D2 co-visibility
│   ├── semantic/
│   │   ├── tokenize.py               # Offset-tracked CodeBERT tokeniser
│   │   └── model.py                  # CodeBERT classifier, batch framing, metrics & single-fn predict_one()
│   └── utils/
│       └── config.py                 # YAML config loader & deterministic seed helper
└── tests/
    ├── test_data.py                  # Unit tests for loader, comment stripping, deduplication & zero-leakage split
    ├── test_semantic_diag.py         # Unit tests for D1_raw, D1 v2 salient sink visibility & D2 co-visibility
    ├── test_semantic_model.py        # Unit tests for [CLS]/[SEP] padding, stratified metrics & predict_one()
    └── test_protocol.py              # Locked-test guard, CVE-disjoint val select/report halves, analysis protocol
```

---

## 5. Quick Start

### Local Environment (Windows / Linux / macOS)
```bash
pip install -r requirements.txt && pip install -e .
pytest -q
```

Run the data preparation and semantic analysis scripts locally:
```bash
python scripts/prepare_data.py --drive-root D:/FYP/dataset
python scripts/audit_data.py D:/FYP/dataset
python scripts/build_semantic_inputs.py D:/FYP/dataset
python scripts/analyse_semantic.py D:/FYP/dataset
```

### Google Colab (GPU Training)
1. Upload `megavul.json` (or `processed/clean.parquet` and `processed/semantic_inputs.parquet`) to `MyDrive/dataset/` in Google Drive.
2. Open [`notebooks/01_codebert_semantic.ipynb`](notebooks/01_codebert_semantic.ipynb) in Google Colab with a **T4 GPU** runtime.
3. Run all cells to train CodeBERT and export `checkpoints/codebert.pt`, `preds/semantic.parquet`, and `reports/semantic.json` to Drive.

---

## 6. Milestone Status

| Week | Milestone | Key Deliverables | Status |
| :---: | :--- | :--- | :---: |
| **1** | Data preparation, deduplication, frozen split & audit | `clean.parquet`, `splits/`, `audit.json`, `test_data.py` | ✅ **Done** |
| **2** | Semantic branch: CodeBERT + $\text{D1/D2}$ diagnostics | `semantic.py` ($\text{D1}_{\text{v2}}, \text{D2}$), `model.py`, `semantic.parquet`, `semantic_analysis.json` | ✅ **Done** |
| **3–4** | Structural branch: Joern CPG + $\text{R-GCN}$ + $\text{D3/D4}$ | `cpg.py`, `diagnostics/structural.py`, `rgcn.py`, `structural.parquet` | 🔄 **In Progress** |
| **5–6** | Calibration, 4 Fair Rivals, Fusion Gate & Review Policy (`RQ1–RQ3`) | `calibration.py`, `rivals.py`, `evidencetrust.py`, `degradation/`, `evaluation/` | ⏳ **Pending** |
| **7–8** | End-to-End Pipeline, FastAPI Backend, Web UI & Hosting | `pipeline.py`, `api/`, `web/`, `Dockerfile`, hosted demo | ⏳ **Pending** |
