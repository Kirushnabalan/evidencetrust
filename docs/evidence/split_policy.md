# EvidenceTrust — Data Split Policy & PP Slide 13 Reconciliation (`D08`)

- **Task IDs:** `D08`, `D09`, `D13–D18`
- **Active Policy (`configs/data.yaml`):** `group_by: cve_id`, `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` → `14` train (`70%`) / `3` val (`15%`) / `3` locked test (`15%`).

## 1. Explicit Distinction: CVE-Grouped Split vs. PP Slide 13 Repository-Disjoint Mention

Proposal Presentation (PP) Slide 13 referred to *"repository-disjoint splits"*. During implementation auditing on MegaVul-Java (`40,570` deduplicated functions across `362` repositories and `775` CVEs), we quantitatively evaluated both grouping policies:

| Criterion | **Adopted Primary Policy: `group_by = cve_id`** | Alternative: `group_by = repo` |
|---|---|---|
| Train / Val / Test Share | **`69.91% / 14.99% / 15.10%`** (`28,363 / 6,082 / 6,125`) | `78.2% / 9.3% / 12.5%` (severely skewed by Android mega-repo) |
| Vulnerability Prevalence | **`5.72% / 5.74% / 5.67%`** (consistent across splits) | `5.26% / 8.46% / 6.80%` (distribution shift into val) |
| Cross-Split CVE Overlap | **`0` / `0` / `0`** | `2` multi-repo CVEs leak across `train`/`val` |
| Cross-Split Commit Overlap | **`0` / `0` / `0`** | `0` / `0` / `0` |
| Cross-Split Exact Code Overlap | **`0` / `0` / `0`** | `0` / `0` / `0` |
| Cross-Split `code_after` Family Overlap | **`0`** (`18` cross-CVE pairs unified via `D09`) | N/A |
| Cross-Split Repository Overlap | **Non-zero** (`train_val = 30`, `train_test = 31`, `val_test = 13`) — **disclosed explicitly in `overlap_repo.csv`** | `0` / `0` / `0` |

### Decision & Disclosure
1. **Primary Split:** We adopt **CVE-grouped, label-stratified splitting (`group_by: cve_id`)** with fallback chain `cve_id -> commit -> repo -> uid -> row_index` (no `"fb_None"` collapse). On MegaVul-Java, `0` records have missing `cve_id`, `commit`, or `repo`.
2. **No False Disjointness Claim:** All documentation, reports, and the final dissertation explicitly state **CVE-grouped and commit-disjoint splits** (not repository-disjoint), alongside the exact repository overlap counts recorded in `docs/evidence/overlap_repo.csv` (`D16`). A secondary repository-held-out sensitivity check is tracked under stretch task `XD01`.
3. **Linked Vulnerable/Fixed Family Rule (`D07` / `D09`):**
   - Patched post-fix functions (`func_after`) are stored only in `code_after` metadata and are **never** inserted as separate negative (`label = 0`) samples.
   - During our `D07` audit on MegaVul-Java, `assert_no_linked_family_leakage()` caught **18 real cross-CVE vulnerable/fixed pairs** where a vulnerable function's patched `code_after` later appeared as an unchanged non-vulnerable neighbor under a different CVE.
   - `make_groups()` (`D09`) now runs a deterministic Union-Find pass uniting any CVE groups linked by `code_hash(code_after) == code_hash(code)`, guaranteeing **`cve_overlap = 0`**, **`commit_overlap = 0`**, and **`code_after_cross_split_matches = 0`**.
4. **Model-Visible Input Duplicate Quarantine (`D17A`):**
   - Two distinct functions differing only after CodeBERT's 510-token limit or R-GCN's 128-node cap can produce identical model-visible inputs across splits/roles.
   - `visible_hash_audit.csv` logs every cross-split and cross-role collision on `vis_sem_hash` (`input_ids[:510]`) and `vis_str_hash` (bounded 128-node CPG). Any non-train row colliding with another role or split is **quarantined** out of `pilot_cohort.csv` (`D17B`) before freeze (`D18`), guaranteeing `0` cross-role visible-input overlap in development evaluation.

## 2. Group-Separated Development Roles (`D17`)

Within the development set (`train + val`; locked `test` is strictly excluded until final dissertation evaluation):
- `base_train` (`train` split): Trains base semantic (`CodeBERT`) and structural (`R-GCN`) detectors.
- `select` (`val` fold 0, CVE-disjoint): Selects best base-model epoch checkpoint only.
- `fusion_fit` (`val` fold 1, CVE-disjoint): Fits fusion controls, EvidenceTrust gate, and error-risk rankers.
- `calibrate_tune` (`val` fold 2, CVE-disjoint): Fits branch/fusion temperature calibrators and freezes operating thresholds.
- `pilot_assess` (`val` fold 3, CVE-disjoint): Held-out development assessment role for pilot reporting; never touched during fitting, calibration, or threshold selection.
