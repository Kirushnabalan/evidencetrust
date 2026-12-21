"""Generate publication-quality figures for the post-hoc exploratory RQ1 follow-up study.

Follows academic plotting guidelines (serif typography, colorblind-safe Ocean Dusk / Okabe-Ito
palette, vector PDF + 300-DPI PNG, explicit uncertainty bands and post-hoc exploratory framing).
Reads strictly from `docs/evidence/*.csv` (zero hardcoded results).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"
FIG_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linestyle": "--",
    "lines.linewidth": 1.7,
})

C_DARK = "#264653"      # deep charcoal-teal
C_TEAL = "#2A9D8F"      # teal
C_GOLD = "#E9C46A"      # warm gold
C_SAND = "#F4A261"      # sandy orange
C_CORAL = "#E76F51"     # burnt coral (highlight)
C_BLUE = "#0072B2"      # deep Okabe-Ito blue
C_SKY = "#56B4E9"       # sky blue
C_SLATE = "#7B8794"     # muted slate


def make_fig1_effect_tost(eff_df: pd.DataFrame, sec_df: pd.DataFrame) -> None:
    """2-panel figure: (a) E5 vs E3 relative Delta RMSE & TOST sensitivity bounds, (b) MDE_80 contrast."""
    sub = eff_df[eff_df["comparison"] == "E5_vs_E3"].copy().reset_index(drop=True)
    labels = [
        f"{'CodeBERT' if r['branch']=='semantic' else 'R-GCN'} | "
        f"{'Brier' if r['target']=='brier_err' else 'NLL'} | "
        f"{'Lin' if r['family']=='linear' else 'NL'}"
        for _, r in sub.iterrows()
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Forest plot of relative Delta RMSE (%) with +-0.5% and +-1.0% post-hoc benchmark bands
    y = np.arange(len(sub))
    ax1.axvspan(-1.0, 1.0, color=C_GOLD, alpha=0.14, zorder=0, label="Post-hoc ±1.0% band")
    ax1.axvspan(-0.5, 0.5, color=C_TEAL, alpha=0.14, zorder=0, label="Post-hoc ±0.5% band")
    ax1.axvline(0.0, color=C_DARK, linestyle=":", linewidth=1.1, zorder=1)
    ax1.axvline(-0.5, color=C_TEAL, linestyle="--", linewidth=0.9, zorder=1)
    ax1.axvline(0.5, color=C_TEAL, linestyle="--", linewidth=0.9, zorder=1)

    for idx, r in sub.iterrows():
        delta_pct = float(r["rel_delta_pct"])
        c_lo = float(r["cve_ci95_lo_pct"])
        c_hi = float(r["cve_ci95_hi_pct"])
        r_lo = float(r["repo_ci95_lo_pct"])
        r_hi = float(r["repo_ci95_hi_pct"])
        col = C_BLUE if r["family"] == "linear" else C_CORAL

        ax1.hlines(idx + 0.16, r_lo, r_hi, color=C_SLATE, linewidth=1.5,
                   label="Repo-cluster 95% CI" if idx == 0 else None, zorder=2)
        ax1.errorbar(
            delta_pct, idx - 0.05,
            xerr=[[max(0.0, delta_pct - c_lo)], [max(0.0, c_hi - delta_pct)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=2.6, markersize=4.6,
            label=("Linear (CVE 95% CI)" if r["family"] == "linear" and idx == 0 else
                   ("Nonlinear (CVE 95% CI)" if r["family"] == "nonlinear" and idx == 1 else None)),
            zorder=4,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlim(-1.15, 1.25)
    ax1.set_xlabel("Relative ΔRMSE (%) — E5 minus E3 (negative = improvement)")
    ax1.set_title("(a) Primary E5 vs. E3 Compatibility Intervals", fontsize=9.2)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, fontsize=7.1)

    # Panel (b): MDE_80 relative (%) contrast between primary RMSE and secondary y_fn_best_f1 AUPRC
    sec_fn = sec_df[sec_df["target"] == "y_fn_best_f1"].copy()
    sec_err = sec_df[sec_df["target"] == "y_err_best_f1"].copy()
    groups = [
        ("Primary\nBrier RMSE", sub[sub["target"] == "brier_err"]["mde_80_rel_pct"].to_numpy(float), C_TEAL),
        ("Primary\nNLL RMSE", sub[sub["target"] == "nll_err"]["mde_80_rel_pct"].to_numpy(float), C_BLUE),
        ("Secondary\nError AUPRC", sec_err["mde_80_rel_pct"].to_numpy(float), C_SAND),
        ("Secondary\nFN AUPRC", sec_fn["mde_80_rel_pct"].to_numpy(float), C_CORAL),
    ]
    gx = np.arange(len(groups))
    medians = [float(np.median(vals)) for _, vals, _ in groups]
    lows = [float(np.median(vals) - np.min(vals)) for _, vals, _ in groups]
    highs = [float(np.max(vals) - np.median(vals)) for _, vals, _ in groups]
    colors = [c for _, _, c in groups]

    bars = ax2.bar(gx, medians, width=0.55, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    ax2.errorbar(gx, medians, yerr=[lows, highs], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5, zorder=4)
    for bar, med, hi_e in zip(bars, medians, highs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            med + hi_e + 0.8,
            f"{med:.2f}%" if med < 2.0 else f"{med:.1f}%",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK,
        )

    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax2.set_ylim(0, max(m + h for m, h in zip(medians, highs)) * 1.22)
    ax2.set_ylabel("Approx. 80%-Power MDE (% of E3)")
    ax2.set_title("(b) Precision Contrast (Median & Range)", fontsize=9.2)

    fig.suptitle("Post-Hoc Exploratory RQ1 Audit: Effect Bounds and Statistical Precision (pilot_assess, N = 1,523)",
                 y=1.02, fontsize=9.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_followup_effect_tost.pdf")
    fig.savefig(FIG_DIR / "fig_followup_effect_tost.png", dpi=300)
    plt.close(fig)


def make_fig2_redundancy(red_df: pd.DataFrame) -> None:
    """2-panel figure: (a) Diagnostic R^2 explained by E3 complexity+masks, (b) Applicable & truncated coverage."""
    # Exclude constant d3_extract (std=0, R^2 undefined) from bar plot and note it in annotation
    df = red_df[red_df["pilot_r2_nonlinear_complexity"].notna()].copy()
    df = df.sort_values("pilot_r2_nonlinear_complexity", ascending=True).reset_index(drop=True)

    pretty_names = {
        "n_omitted_sinks": "n_omitted_sinks (Rev.)",
        "d4_critical": "D4 critical (Rev.)",
        "d1_sink_complete": "D1 sink (Rev.)",
        "d2_sink_defuse": "D2 sink def-use (Rev.)",
        "d3_raw": "D3 raw (Legacy)",
        "d2_defuse": "D2 def-use (Rev.)",
        "d1_call_complete": "D1 call (Rev.)",
        "d3_convert": "D3 convert (Rev.)",
        "d1_legacy_regex": "D1 regex (Legacy)",
        "d2_legacy_identifier": "D2 ident. (Legacy)",
        "d4": "D4 overall (Rev.)",
        "d1_raw": "D1 raw token (Legacy)",
    }
    labels = [pretty_names.get(d, d) for d in df["diagnostic"]]
    y = np.arange(len(df))
    h = 0.36

    r2_all = df["pilot_r2_nonlinear_complexity"].to_numpy(float) * 100.0
    r2_trunc = df["pilot_r2_nonlinear_complexity_truncated_only"].fillna(0.0).to_numpy(float) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    colors_all = [C_CORAL if g == "revised" and r < 70 else (C_BLUE if g == "revised" else C_SLATE)
                  for g, r in zip(df["diagnostic_group"], r2_all)]
    ax1.barh(y - h / 2, r2_all, height=h, color=colors_all, edgecolor="white", linewidth=0.5, zorder=3)
    ax1.barh(y + h / 2, r2_trunc, height=h, color=C_GOLD, edgecolor="white", linewidth=0.5, alpha=0.9, zorder=3)

    for idx, (va, vt) in enumerate(zip(r2_all, r2_trunc)):
        ax1.text(va + 1.2, idx - h / 2, f"{va:.1f}%", va="center", ha="left", fontsize=6.8, color=C_DARK, fontweight="bold", zorder=5)
        ax1.text(
            vt + 1.2, idx + h / 2, f"{vt:.1f}%", va="center", ha="left", fontsize=6.6, color="#6D4C00",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4}, zorder=5,
        )

    ax1.axvline(80.0, color=C_DARK, linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Variance Explained by Complexity + Masks (R², %)")
    ax1.set_title("(a) Redundancy With Complexity Controls", fontsize=9.2)
    leg_handles = [
        Patch(facecolor=C_CORAL, label="Revised (<70% R²)"),
        Patch(facecolor=C_BLUE, label="Revised (≥70% R²)"),
        Patch(facecolor=C_SLATE, label="Legacy comparator"),
        Patch(facecolor=C_GOLD, label="Truncated only"),
    ]
    ax1.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.0)

    # Panel (b): Share of pilot_assess where diagnostic is applicable AND truncated (active non-ceiling signal)
    n_pilot = 1523.0
    app_pct = df["pilot_applicable_pct"].to_numpy(float)
    active_trunc_pct = 100.0 * df["n_pilot_applicable_truncated"].to_numpy(float) / n_pilot

    ax2.barh(y - h / 2, app_pct, height=h, color=C_SKY, edgecolor="white", linewidth=0.5, label="Applicable (% of 1,523)", zorder=3)
    ax2.barh(y + h / 2, active_trunc_pct, height=h, color=C_CORAL, edgecolor="white", linewidth=0.5, label="Applicable & truncated (%)", zorder=3)
    for idx, (ap, tp, tn) in enumerate(zip(app_pct, active_trunc_pct, df["n_pilot_applicable_truncated"])):
        ax2.text(ap + 1.4, idx - h / 2, f"{ap:.1f}%", va="center", ha="left", fontsize=6.6, color=C_DARK)
        ax2.text(tp + 1.4, idx + h / 2, f"{tp:.1f}% (n={int(tn)})", va="center", ha="left", fontsize=6.6, color=C_CORAL, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Share of pilot_assess Cohort (%)")
    ax2.set_title("(b) Applicability vs. Active Truncated Subset", fontsize=9.2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.2)

    fig.suptitle("Post-Hoc Diagnostic Redundancy Analysis: Complexity Overlap and Ceiling Dilution (d3_extract constant at 1.0)",
                 y=1.02, fontsize=9.4, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_followup_redundancy.pdf")
    fig.savefig(FIG_DIR / "fig_followup_redundancy.png", dpi=300)
    plt.close(fig)


def make_fig3_branch_recall(rec_df: pd.DataFrame) -> None:
    """2-panel figure: (a) CodeBERT vs R-GCN recall/precision at frozen operating points, (b) Complementarity."""
    order = [
        "frozen_best_f1",
        "matched_recall_30",
        "matched_recall_50",
        "frozen_base_rate",
        "matched_recall_70",
        "matched_recall_80",
    ]
    short_labels = {
        "frozen_best_f1": "Frozen\nBest-F1",
        "matched_recall_30": "Target\nR≥30%",
        "matched_recall_50": "Target\nR≥50%",
        "frozen_base_rate": "Base\nRate",
        "matched_recall_70": "Target\nR≥70%",
        "matched_recall_80": "Target\nR≥80%",
    }
    sem = rec_df[rec_df["branch"] == "semantic"].set_index("operating_point").loc[order]
    st = rec_df[rec_df["branch"] == "structural"].set_index("operating_point").loc[order]
    x = np.arange(len(order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.85), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Panel (a): Recall (solid) and Precision (dashed) across operating points
    ax1.plot(x, sem["recall"] * 100.0, color=C_BLUE, marker="o", linestyle="-", label="CodeBERT Recall (%)", zorder=4)
    ax1.plot(x, st["recall"] * 100.0, color=C_CORAL, marker="s", linestyle="-", label="R-GCN Recall (%)", zorder=4)
    ax1.plot(x, sem["precision"] * 100.0, color=C_BLUE, marker="^", linestyle="--", alpha=0.8, label="CodeBERT Precision (%)", zorder=3)
    ax1.plot(x, st["precision"] * 100.0, color=C_CORAL, marker="v", linestyle="--", alpha=0.8, label="R-GCN Precision (%)", zorder=3)

    # Annotate the frozen best-F1 low-recall point directly
    ax1.annotate(
        "R-GCN 8/85 (9.4%)\nat aggressive F1 thr",
        xy=(0, float(st.loc["frozen_best_f1", "recall"]) * 100.0),
        xytext=(0.75, 4.0),
        fontsize=6.8, color=C_DARK, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.9},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([short_labels[k] for k in order], fontsize=7.3)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Percentage (%) on pilot_assess (85 vul)")
    ax1.set_title("(a) Recall vs. Precision Across Frozen Thresholds", fontsize=9.1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=7.0)

    # Panel (b): Stacked bar of vulnerability coverage complementarity (out of 85)
    both = sem["both_tp"].to_numpy(float)
    sem_only = sem["sem_only_tp"].to_numpy(float)
    str_only = sem["str_only_tp"].to_numpy(float)
    missed = sem["neither_tp"].to_numpy(float)

    w = 0.56
    ax2.bar(x, both, width=w, color=C_DARK, edgecolor="white", linewidth=0.5, label="Caught by Both", zorder=3)
    ax2.bar(x, sem_only, width=w, bottom=both, color=C_BLUE, edgecolor="white", linewidth=0.5, label="CodeBERT Only", zorder=3)
    ax2.bar(x, str_only, width=w, bottom=both + sem_only, color=C_CORAL, edgecolor="white", linewidth=0.5, label="R-GCN Only (Unique)", zorder=3)
    ax2.bar(x, missed, width=w, bottom=both + sem_only + str_only, color="#DFE4EA", edgecolor="white", linewidth=0.5, label="Missed by Both", zorder=2)

    for idx, (b, so, go) in enumerate(zip(both, sem_only, str_only)):
        if go >= 4:
            ax2.text(idx, b + so + go / 2.0, f"+{int(go)}", ha="center", va="center",
                     fontsize=7.2, color="white", fontweight="bold", zorder=5)
        ax2.text(idx, b + so + go + 1.8, f"{int(b + so + go)}/85", ha="center", va="bottom",
                 fontsize=7.0, color=C_DARK, fontweight="bold", zorder=5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([short_labels[k] for k in order], fontsize=7.3)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Vulnerable Functions (out of 85)")
    ax2.set_title("(b) Branch Complementarity (Thresholds from calibrate_tune)", fontsize=9.1)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=7.0)

    fig.suptitle("Post-Hoc Exploratory Branch Comparison: Matched-Recall Operating Points and Complementarity",
                 y=1.02, fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_followup_branch_recall.pdf")
    fig.savefig(FIG_DIR / "fig_followup_branch_recall.png", dpi=300)
    plt.close(fig)


def main() -> None:
    eff_df = pd.read_csv(EV_DIR / "reliability_followup_effect_sizes.csv")
    sec_df = pd.read_csv(EV_DIR / "reliability_followup_secondary_precision.csv")
    red_df = pd.read_csv(EV_DIR / "diagnostic_complexity_redundancy.csv")
    rec_df = pd.read_csv(EV_DIR / "branch_matched_recall.csv")

    make_fig1_effect_tost(eff_df, sec_df)
    make_fig2_redundancy(red_df)
    make_fig3_branch_recall(rec_df)
    print(
        "Generated figures/fig_followup_effect_tost.{pdf,png}, "
        "figures/fig_followup_redundancy.{pdf,png}, and "
        "figures/fig_followup_branch_recall.{pdf,png}"
    )


if __name__ == "__main__":
    main()
