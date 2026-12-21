# EvidenceTrust — Post-Hoc RQ1 Statistical Audit, Diagnostic Redundancy, and Branch Complementarity Briefing

**Base Commit:** `9ff5f0b` (`v2.0` frozen MegaVul-Java benchmark)  
**Scope Classification:** Strictly **post-hoc and exploratory** follow-up analysis  
**Locked Test Rows Accessed:** `0` (`6,125` locked test functions strictly untouched)  
**Pre-Registered RQ1 Verdict Preserved:** `0 / 16` primary confirmatory cells passed (unchanged)

---

## 1. Executive Summary

This briefing addresses the statistical interpretation and diagnostic-value questions raised on the frozen `9ff5f0b` repository without modifying any frozen dataset, pre-registered hypothesis, or existing RQ1 result. Every calculation below is reproducible via `scripts/run_reliability_followup.py`, verified by SHA-256 provenance (`docs/evidence/reliability_followup_summary.json`), and strictly labeled as **post-hoc and exploratory**.

### Four Empirical Findings

1. **The `0 / 16` RQ1 null on primary proper-scoring RMSE is tightly bounded, not merely low power:** Across all `8` `E5 vs. E3` primary confirmatory cells on `pilot_assess` (`N = 1,523`, `30` CVE clusters), paired 80%-power Minimum Detectable Effects (`MDE_80`) span just **`0.36%–0.69%`** relative RMSE (median **`0.47%`**). Every single cell rules out any favorable RMSE reduction `>= 0.50%` at 95% confidence (maximum plausible improvement across all 8 cells = **`0.41%`** = `0.00070` RMSE). By contrast, secondary rare-event false-negative classification (`y_fn_best_f1`, `85` positives) has a median `MDE_80` of **`19.09%`** relative AUPRC — **`41x`** wider relative uncertainty.
2. **Confirmatory equivalence testing (TOST) is NOT justified; post-hoc sensitivity bounding IS:** Because no Smallest Effect Size of Interest (`SESOI`) was pre-registered in `docs/evidence/statistical_evaluation_plan.md`, claiming confirmatory equivalence post-hoc would be circular. However, reporting precision bounds across transparent benchmark margins (`±0.5%`, `±1.0%`, `±2.0%`, `±5.0%`) shows that all `8 / 8` `E5 vs. E3` and `8 / 8` `E5 vs. E4` primary cells fall entirely within `±1.0%` relative RMSE (even under the stricter 95% CVE-cluster CI).
3. **Diagnostic redundancy + ceiling dilution explains *mechanistically* why `E3` absorbed `D1–D4` on natural data:**
   - Broad coverage metrics (`d1_raw` `99.7%`, `d4` `99.3%`, `d2_legacy_identifier` `95.8%`, `d1_legacy_regex` `93.0%`, `d3_convert` `92.9%`, `d1_call_complete` `92.9%`, `d2_defuse` `92.1%`) are overwhelmingly predictable from `E3` complexity + applicability controls on `pilot_assess`, while `d3_extract` is constant (`1.0`, `std = 0.0`) and median **`84.55%`** of applicable functions sit at ceiling.
   - **Crucial distinction:** The *security-specific* revised diagnostics carry substantial independent variance beyond complexity — **`n_omitted_sinks` (`R² = 34.0%`, `19.9%` on truncated-only)**, **`d4_critical` (`R² = 54.7%`, `18.7%` on truncated-only)**, **`d1_sink_complete` (`R² = 56.9%`, `38.6%` on truncated-only)**, and **`d2_sink_defuse` (`R² = 59.5%`, `39.4%` on truncated-only)** — yet are simultaneously applicable and truncated on only **`3.9%–4.9%`** (`59–74` functions) of natural `pilot_assess`. This directly motivates controlled equal-volume degradation (G2) where complexity is held constant.
4. **R-GCN's `8 / 85` (`9.4%`) recall at `frozen_best_f1` is an operating-threshold artifact, and the two branches show real complementarity:** The `calibrate_tune` `best_f1` threshold (`0.1502`) flagged only `25` functions (`1.64%`). At `calibrate_tune`-frozen matched-recall thresholds, R-GCN reaches `37.6%` (`32/85`), `56.5%` (`48/85`), `78.8%` (`67/85`), and `85.9%` (`73/85`) recall (with lower precision than CodeBERT, e.g., `15.4%` vs. `22.4%` at `Target R>=50%`), while capturing **`6–16` unique vulnerabilities missed by CodeBERT** (`+7.1%` to `+18.8%` of all positives). Even at equal threshold-free Top-10% (`152` flags each), R-GCN catches **`8` vulnerabilities missed by CodeBERT** (union `47/85 = 55.3%`; Spearman `rho = 0.6792` on vulnerable functions).

---

## 2. Primary Confirmatory RQ1 Effect Sizes & Post-Hoc Precision Bounds (`pilot_assess`, `N = 1,523`)

Source: `docs/evidence/reliability_followup_effect_sizes.csv` (see `figures/fig_followup_effect_tost.png`). Lower RMSE is better; negative `Rel Δ` indicates improvement for `E5`.

| Branch | Target | Family | `E3` RMSE | `E5` RMSE | `Rel Δ (%)` | CVE 95% CI (`%`) | `p_Holm` | `MDE_80 (%)` | Max Plausible Gain (`%`) | `E5` Beats `E6` (`%` perms) | Within `±1.0%` (95% CI) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| CodeBERT | `brier_err` | Linear | `0.16886` | `0.16972` | `+0.51%` | `[+0.03, +0.99]` | `0.440` | `0.69%` | `0.00%` | `12.0%` | Yes |
| CodeBERT | `brier_err` | Nonlinear | `0.17093` | `0.17084` | `-0.05%` | `[-0.41, +0.27]` | `1.000` | `0.49%` | `0.41%` | `39.5%` | Yes |
| CodeBERT | `nll_err` | Linear | `0.54531` | `0.54807` | `+0.51%` | `[+0.17, +0.86]` | **`0.048`** | `0.49%` | `0.00%` | `11.0%` | Yes |
| CodeBERT | `nll_err` | Nonlinear | `0.55077` | `0.55094` | `+0.03%` | `[-0.20, +0.36]` | `1.000` | `0.40%` | `0.20%` | `20.5%` | Yes |
| R-GCN | `brier_err` | Linear | `0.18082` | `0.18085` | `+0.02%` | `[-0.32, +0.40]` | `1.000` | `0.51%` | `0.32%` | `70.5%` | Yes |
| R-GCN | `brier_err` | Nonlinear | `0.18153` | `0.18151` | `-0.01%` | `[-0.22, +0.29]` | `1.000` | `0.36%` | `0.22%` | `41.0%` | Yes |
| R-GCN | `nll_err` | Linear | `0.55820` | `0.55843` | `+0.04%` | `[-0.26, +0.37]` | `1.000` | `0.45%` | `0.26%` | `65.5%` | Yes |
| R-GCN | `nll_err` | Nonlinear | `0.55969` | `0.56027` | `+0.10%` | `[-0.15, +0.40]` | `1.000` | `0.40%` | `0.15%` | `9.0%` | Yes |

*Note on equivalence testing:* Formal confirmatory TOST is **not** claimed because no equivalence margin was pre-registered before viewing RQ1 results. The `±1.0%` and `±0.5%` columns serve strictly as post-hoc precision-bounding sensitivity diagnostics.

---

## 3. Diagnostic Redundancy With Complexity Controls (`pilot_assess`)

Source: `docs/evidence/diagnostic_complexity_redundancy.csv` (see `figures/fig_followup_redundancy.png`). Nonlinear `HistGradientBoostingRegressor` fit via 5-fold CVE-grouped CV on `fusion_fit` applicable rows using `E3` complexity + applicability masks (excluding confidence/disagreement), transferred once to `pilot_assess`.

| Diagnostic | Group | Applicable `n` (`%`) | Applicable & Truncated `n` (`%`) | Ceiling (`%`) | `R²` All Applicable (`pilot`) | `R²` Truncated Only (`pilot`) | Unexplained Share | Top Complexity Correlate (`rho`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `n_omitted_sinks` | Revised | `164` (`10.8%`) | `65` (`4.3%`) | `78.1%` | **`34.0%`** | **`19.9%`** | **`51.1%`** | `node_truncated` (`+0.684`) |
| `d4_critical` | Revised | `219` (`14.4%`) | `74` (`4.9%`) | `78.5%` | **`54.7%`** | **`18.7%`** | **`45.3%`** | `node_truncated` (`-0.725`) |
| `d1_sink_complete` | Revised | `164` (`10.8%`) | `65` (`4.3%`) | `78.1%` | **`56.9%`** | **`38.6%`** | **`43.1%`** | `node_truncated` (`-0.686`) |
| `d2_sink_defuse` | Revised | `142` (`9.3%`) | `59` (`3.9%`) | `78.9%` | **`59.5%`** | **`39.4%`** | **`40.5%`** | `node_truncated` (`-0.646`) |
| `d2_defuse` | Revised | `1,174` (`77.1%`) | `203` (`13.3%`) | `84.9%` | `92.1%` | `78.4%` | `7.9%` | `truncated` (`-0.917`) |
| `d1_call_complete` | Revised | `1,275` (`83.7%`) | `206` (`13.5%`) | `84.6%` | `92.9%` | `76.4%` | `7.1%` | `truncated` (`-0.969`) |
| `d3_convert` | Revised | `1,503` (`98.7%`) | `160` (`10.5%`) | `90.4%` | `92.9%` | `78.0%` | `7.1%` | `node_truncated` (`-0.945`) |
| `d4` | Revised | `1,523` (`100.0%`) | `160` (`10.5%`) | `89.5%` | `99.3%` | `97.2%` | `0.8%` | `node_truncated` (`-0.998`) |
| `d3_extract` | Revised | `1,503` (`98.7%`) | `160` (`10.5%`) | `100.0%` | `N/A (std=0)` | `N/A (std=0)` | `N/A` | Constant at `1.0` |
| `d1_raw` | Legacy | `1,523` (`100.0%`) | `206` (`13.5%`) | `86.5%` | `99.7%` | `98.9%` | `0.3%` | `truncated` (`-0.997`) |
| `d2_legacy_identifier` | Legacy | `1,523` (`100.0%`) | `206` (`13.5%`) | `87.5%` | `95.8%` | `86.9%` | `4.2%` | `truncated` (`-0.952`) |
| `d1_legacy_regex` | Legacy | `1,523` (`100.0%`) | `206` (`13.5%`) | `87.4%` | `93.0%` | `79.3%` | `7.0%` | `truncated` (`-0.957`) |

---

## 4. Exploratory RQ1 Findings & Branch Complementarity (`pilot_assess`)

### A. Cross-Branch Disagreement Signals (`E2 vs. E1`, Exploratory)
Source: `docs/evidence/reliability_exploratory_summary.csv`. Nine `E2 vs. E1` contrasts showed favorable 95% CVE-cluster CIs excluding zero on `pilot_assess`, concentrated strongly on R-GCN:
- **R-GCN `brier_err` RMSE:** Linear `0.1853 → 0.1816` (`-1.98%`, `p = 0.0020`); Nonlinear `0.1867 → 0.1823` (`-2.33%`, `p = 0.0360`).
- **R-GCN `nll_err` RMSE:** Linear `0.5690 → 0.5594` (`-1.69%`, `p = 0.0040`); Nonlinear `0.5725 → 0.5614` (`-1.94%`, `p = 0.0280`).
- **R-GCN `y_err_best_f1` AUPRC (Nonlinear):** `0.2837 → 0.3562` (`+25.6%`, `p = 0.001`).
- **R-GCN `y_fn_best_f1` AUPRC (Nonlinear):** `0.1242 → 0.2726` (**`+119.4%`**, 95% CI `[+0.0814, +0.2104]`, `p = 0.001`).
- **CodeBERT `y_err_high_recall_80` AUPRC (Linear):** `0.8126 → 0.8477` (`+4.33%`, `p = 0.001`).

### B. Matched-Recall Operating Points & Complementarity (`calibrate_tune` Thresholds → `pilot_assess`)
Source: `docs/evidence/branch_matched_recall.csv` (see `figures/fig_followup_branch_recall.png`).

| Operating Point (Fit on `calibrate_tune`) | CodeBERT Recall (Prec / Flags) | R-GCN Recall (Prec / Flags) | Both TP | CodeBERT Only TP | **R-GCN Only TP** | Union Recall (`TP/85`) |
|---|---|---|---|---:|---:|---:|
| `frozen_best_f1` (`0.225` / `0.150`) | `25.9%` (`40.7%` / `54`) | `9.4%` (`32.0%` / `25`) | `4` | `18` | **`4`** (`+4.7%`) | `30.6%` (`26/85`) |
| `matched_recall_30` (`0.199` / `0.106`) | `31.8%` (`38.0%` / `71`) | `37.6%` (`18.8%` / `170`) | `16` | `11` | **`16`** (`+18.8%`) | `50.6%` (`43/85`) |
| `matched_recall_50` (`0.105` / `0.080`) | `48.2%` (`22.4%` / `183`) | `56.5%` (`15.4%` / `312`) | `36` | `5` | **`12`** (`+14.1%`) | `62.4%` (`53/85`) |
| `frozen_base_rate` (`0.058` / `0.058`) | `68.2%` (`16.4%` / `354`) | `76.5%` (`12.5%` / `521`) | `53` | `5` | **`12`** (`+14.1%`) | `82.4%` (`70/85`) |
| `matched_recall_70` (`0.046` / `0.056`) | `77.6%` (`13.9%` / `475`) | `78.8%` (`12.3%` / `547`) | `58` | `8` | **`9`** (`+10.6%`) | `88.2%` (`75/85`) |
| `matched_recall_80` (`0.037` / `0.044`) | `83.5%` (`11.9%` / `598`) | `85.9%` (`10.6%` / `690`) | `67` | `4` | **`6`** (`+7.1%`) | `90.6%` (`77/85`) |
| *Equal Top-10% (`152` flags each)* | `45.9%` (`39/85`) | `36.5%` (`31/85`) | `23` | `16` | **`8`** (`+9.4%`) | `55.3%` (`47/85`) |

---

## 5. Honest Limitations & Immediate Research Roadmap

### Current Limitations (Transparently Disclosed)
1. **Post-hoc exploratory status:** None of the analyses in this briefing alter the pre-registered `0 / 16` RQ1 outcome or establish confirmatory equivalence.
2. **Single-seed base detectors (`seed = 42`):** Both CodeBERT and R-GCN logits reflect one training seed; multi-seed R-GCN variance and checkpoint SHA-256 verification remain pending on GPU.
3. **Rare-event binary uncertainty:** While primary RMSE (`N = 1,523`) has tight precision (`MDE_80 = 0.36%–0.69%`), rare missed-vulnerability classification (`85` positives across `30` CVE clusters) remains noisy (`MDE_80 = 13.8%–26.8%`).
4. **Natural-data confounding:** Natural truncation co-occurs with code size and vulnerability prevalence (`3.36x` structural truncation enrichment on vulnerable functions); controlled equal-volume degradation is required to isolate evidence relevance cleanly.
5. **Generalisability & historical disclosure:** The primary split is CVE-grouped and linked-family-controlled (not repository-disjoint; repository overlap disclosed), and historical v1 checkpoint exposure remains documented. Locked `test` (`6,125` functions) remains strictly untouched.

### Immediate Execution Priorities (Repository Snapshot `9ff5f0b` Forward)
1. **Execute and commit controlled equal-volume & unseen degradation (G2 / RQ2)** alongside solo blinded verification of `MAN-01..MAN-20` (compliant with Class 1 Ethics — zero external participants).
2. **Execute and commit multimodal fusion & fixed-budget selective review (G3 / RQ3)** including capacity-matched complexity control, literature quality-aware comparator (QMF-style), and missing-branch stress checks.
3. **Ground-truth patch-line visibility (`code` vs. `code_after`) & GPU degradation sensitivity:** Measure whether true patched lines fall outside the 510-token / 128-node budget, run frozen detectors on equal-volume degraded inputs, compare evidence-centred vs. sliding-window inputs, and complete 3-seed R-GCN + checkpoint SHA-256 verification.
4. **Final single-shot locked `test` evaluation (`6,125` functions):** Strictly after all models, rules, and provenance digests are frozen.
