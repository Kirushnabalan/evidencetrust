# EvidenceTrust — Dataset Partitioning & Anti-Leakage Policy

- **Active Policy (`configs/data.yaml`):** `group_by: cve_id`, `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` → `14` train (`70%`) / `3` validation (`15%`) / `3` locked test (`15%`).

## 1. Grouping Policy Comparison: CVE-Grouped vs. Repository-Grouped

On the frozen MegaVul-Java corpus (`40,570` deduplicated functions across `362` repositories and `775` CVEs), we quantitatively compared CVE-grouped and repository-grouped splitting:

| Criterion | **Adopted Primary Policy: `group_by = cve_id`** | Alternative: `group_by = repo` |
|---|---|---|
| Train / Val / Test Share | **`69.91% / 14.99% / 15.10%`** (`28,363 / 6,082 / 6,125`) | `78.2% / 9.3% / 12.5%` (skewed by large repositories) |
| Vulnerability Prevalence | **`5.72% / 5.74% / 5.67%`** (balanced across splits) | `5.26% / 8.46% / 6.80%` (class-rate shift into val) |
| Cross-Split CVE Overlap | **`0` / `0` / `0`** | `2` multi-repo CVEs cross `train`/`val` |
| Cross-Split Commit Overlap | **`0` / `0` / `0`** | `0` / `0` / `0` |
| Cross-Split Exact Code Overlap | **`0` / `0` / `0`** | `0` / `0` / `0` |
| Cross-Split `code_after` Family Overlap | **`0`** (`18` cross-CVE pairs unified via Union-Find) | N/A |
| Cross-Split Repository Overlap | **Non-zero** (`train_val = 30`, `train_test = 31`, `val_test = 13`) — **disclosed in `overlap_repo.csv`** | `0` / `0` / `0` |

### Enforced Split Rules
1. **Primary Split:** We adopt **CVE-grouped, label-stratified splitting (`group_by: cve_id`)** with null-safe fallback chain `cve_id -> commit -> repo -> uid -> row_index`. On MegaVul-Java, `0` records lack `cve_id`, `commit`, or `repo`.
2. **Explicit Scope Disclosure:** All experiments describe this protocol as **CVE-grouped, commit-disjoint, and linked-family-controlled** (not unseen-repository generalisation), reporting exact repository overlap counts in `docs/evidence/overlap_repo.csv`.
3. **Linked Vulnerable/Fixed Family & Shared-Commit Unification:**
   - Patched post-fix functions (`func_after`) are stored only in `code_after` metadata and are **never** inserted as negative (`label = 0`) samples.
   - `make_groups()` runs a deterministic Union-Find pass uniting any groups sharing a commit or matching `code_hash(code_after) == code_hash(code)` (`18` cross-CVE vulnerable/fixed pairs unified on MegaVul-Java), guaranteeing **`cve_overlap = 0`**, **`commit_overlap = 0`**, and **`code_after_cross_split_matches = 0`**.
4. **Model-Visible Input Duplicate Quarantine:**
   - Two distinct functions differing only after CodeBERT's 510-token limit or R-GCN's 128-node cap can yield identical model-visible inputs across roles.
   - `visible_hash_audit.csv` logs every cross-role collision on `vis_sem_hash` (`input_ids[:510]`) and `vis_str_hash` (bounded 128-node CPG including `node_type_ids`, `node_token_hash`, `node_is_sink`, `node_rel_line`, and directed edges). Non-primary duplicates are quarantined out of `pilot_cohort.csv` prior to manifest freeze, guaranteeing `0` cross-role visible-input overlap during development.

## 2. Group-Separated Development Roles

Within the development cohort (`train + val`; locked `test` is strictly excluded until final evaluation):
- `base_train` (`train` split): Trains base semantic (`CodeBERT`) and structural (`R-GCN`) detectors.
- `select` (`val` fold 0, CVE-disjoint): Selects best base-model epoch checkpoint only.
- `fusion_fit` (`val` fold 1, CVE-disjoint): Fits fusion baselines, diagnostic-aware fusion, and error-risk rankers.
- `calibrate_tune` (`val` fold 2, CVE-disjoint): Fits branch/fusion probability calibrators and freezes operating thresholds.
- `pilot_assess` (`val` fold 3, CVE-disjoint): Held-out development assessment fold; never touched during fitting, calibration, threshold selection, or diagnostic audit sampling.
