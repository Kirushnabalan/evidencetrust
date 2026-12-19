"""Generate publication-quality incremental reliability (RQ1) figures from verified CSV outputs.

Follows academic plotting best practices (serif typography, colorblind-safe palette,
vector PDF + 300-DPI PNG export, explicit 95% cluster-bootstrap CIs and null baselines).
Reads strictly from `docs/evidence/reliability_study_*.csv` (zero hardcoded results).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"
FIG_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linestyle": "--",
    "lines.linewidth": 1.6,
})

# Colorblind-safe Ocean Dusk / Okabe-Ito accents
C_LIN = "#0072B2"       # deep blue (linear family)
C_NL = "#2A9D8F"        # teal (nonlinear family)
C_OUR = "#E76F51"       # burnt coral (E5 highlight)
C_PLACEBO = "#E9C46A"   # warm gold (E6 placebo band)
C_MUTED = "#7B8794"     # slate gray (baselines / secondary CI)
C_DARK = "#264653"      # deep charcoal-teal


def make_fig1_tier_progression(metrics: pd.DataFrame, placebo: pd.DataFrame) -> None:
    """2x2 panel: E1->E5 progression + E6 placebo band on held-out pilot_assess."""
    pa = metrics[metrics["eval_role"] == "pilot_assess"]
    pl = placebo[placebo["eval_role"] == "pilot_assess"]
    tiers = ["E1", "E2", "E3", "E4", "E5"]
    x = np.arange(len(tiers))

    specs = [
        ("semantic", "brier_err", "rmse", "CodeBERT (Semantic) — Brier Error RMSE (↓)", "RMSE (lower is better)"),
        ("structural", "brier_err", "rmse", "R-GCN (Structural) — Brier Error RMSE (↓)", "RMSE (lower is better)"),
        ("semantic", "y_err_best_f1", "auprc", "CodeBERT (Semantic) — Binary Error AUPRC (↑)", "Error-AUPRC (higher is better)"),
        ("structural", "y_err_best_f1", "auprc", "R-GCN (Structural) — Binary Error AUPRC (↑)", "Error-AUPRC (higher is better)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True)
    for ax, (branch, target, mcol, title, ylabel) in zip(axes.flat, specs):
        for fam, color, marker, ls, lbl in [
            ("linear", C_LIN, "o", "-", "Linear (L2)"),
            ("nonlinear", C_NL, "s", "--", "Nonlinear (HGB)"),
        ]:
            sub = pa[(pa["branch"] == branch) & (pa["target"] == target) & (pa["family"] == fam)]
            vals = [float(sub.loc[sub["tier"] == t, mcol].iloc[0]) for t in tiers]
            ax.plot(x, vals, color=color, marker=marker, linestyle=ls, markersize=4.8, label=lbl, zorder=3)
            ax.scatter([x[-1]], [vals[-1]], color=C_OUR, edgecolor="white", s=42, zorder=4)

            psub = pl[(pl["branch"] == branch) & (pl["target"] == target) & (pl["family"] == fam)]
            if len(psub) == 1:
                pr = psub.iloc[0]
                off = -0.14 if fam == "linear" else 0.14
                ax.errorbar(
                    x[-1] + off,
                    float(pr["e6_mean"]),
                    yerr=[
                        [max(0.0, float(pr["e6_mean"]) - float(pr["e6_ci95_lo"]))],
                        [max(0.0, float(pr["e6_ci95_hi"]) - float(pr["e6_mean"]))],
                    ],
                    fmt="D",
                    color=C_PLACEBO,
                    markeredgecolor=C_DARK,
                    ecolor=C_DARK,
                    elinewidth=1.0,
                    capsize=2.5,
                    markersize=3.8,
                    zorder=2,
                    label="E6 Placebo (95% perm CI)" if (fam == "linear" and ax is axes.flat[0]) else None,
                )

        ax.set_title(title, fontsize=9.2)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["E1\nConf.", "E2\n+Disagr.", "E3\n+Comp/Mask", "E4\n+Legacy", "E5\n+AST D1-D4"], fontsize=7.8)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=8.5)
    fig.suptitle(
        "Incremental Reliability (RQ1): Error-Prediction Progression Across Tiers E1–E5 vs. E6 Placebo (pilot_assess, N = 1,523)",
        y=1.08,
        fontsize=10.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_reliability_tier_progression.pdf")
    fig.savefig(FIG_DIR / "fig_reliability_tier_progression.png", dpi=300)
    plt.close(fig)


def make_fig2_confirmatory_deltas(comp: pd.DataFrame) -> None:
    """Forest plot of confirmatory primary deltas (E5 vs E3 & E5 vs E4) with CVE + Repo 95% CIs."""
    sub = comp[
        (comp["eval_role"] == "pilot_assess")
        & (comp["study_role"] == "confirmatory")
        & (comp["comparison"].isin(["E5_vs_E3", "E5_vs_E4"]))
    ].copy()
    sub = sub.sort_values(["target", "branch", "family", "comparison"]).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=False)
    for ax, target, title in [
        (axes[0], "brier_err", "Primary Target: Brier Error ΔRMSE (↓ better)"),
        (axes[1], "nll_err", "Primary Target: Log-Loss Error ΔRMSE (↓ better)"),
    ]:
        tdf = sub[sub["target"] == target].reset_index(drop=True)
        y_pos = np.arange(len(tdf))
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)

        for idx, row in tdf.iterrows():
            delta = float(row["delta_b_minus_a"])
            c_lo, c_hi = float(row["cve_ci95_lo"]), float(row["cve_ci95_hi"])
            r_lo, r_hi = float(row["repo_ci95_lo"]), float(row["repo_ci95_hi"])
            col = C_OUR if row["comparison"] == "E5_vs_E3" else C_LIN

            if np.isfinite(r_lo) and np.isfinite(r_hi):
                ax.plot([r_lo, r_hi], [idx + 0.16, idx + 0.16], color=C_MUTED, linewidth=1.3, alpha=0.85,
                        label="Repo-cluster 95% CI" if (idx == 0 and ax is axes[0]) else None)
            ax.plot([c_lo, c_hi], [idx - 0.05, idx - 0.05], color=col, linewidth=2.2,
                    label=("CVE-cluster 95% CI (E5 − E3)" if row["comparison"] == "E5_vs_E3" else "CVE-cluster 95% CI (E5 − E4)")
                    if (idx in (0, 1) and ax is axes[0]) else None)
            ax.scatter([delta], [idx - 0.05], color=col, edgecolor="white", s=34, zorder=4)

            ph = float(row["p_holm_primary_family"])
            p_txt = f"p_H={ph:.3f}" if ph < 0.10 else f"p_H={ph:.2f}"
            x_txt = max(c_hi, r_hi if np.isfinite(r_hi) else c_hi)
            ax.text(x_txt, idx, f"  {delta:+.4f} ({p_txt})", va="center", ha="left", fontsize=7.0, color="#333333")

        ylabels = [
            f"{'Sem' if r['branch']=='semantic' else 'Str'} | {'Lin' if r['family']=='linear' else 'HGB'} | {r['comparison'].replace('_vs_', '−')}"
            for _, r in tdf.iterrows()
        ]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabels, fontsize=7.6)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9.2)
        ax.set_xlabel("Paired ΔRMSE (negative = E5 improves over baseline)", fontsize=8.2)
        xmin, xmax = ax.get_xlim()
        span = max(1e-4, xmax - xmin)
        ax.set_xlim(xmin - 0.08 * span, xmax + 0.55 * span)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=8.2)
    fig.suptitle(
        "Confirmatory RQ1 Paired Deltas on Held-Out pilot_assess (2,000-Iter CVE & Repo Cluster CIs)",
        y=1.08,
        fontsize=10.3,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_reliability_confirmatory_deltas.pdf")
    fig.savefig(FIG_DIR / "fig_reliability_confirmatory_deltas.png", dpi=300)
    plt.close(fig)


def make_fig3_ablation_and_placebo(comp: pd.DataFrame, placebo: pd.DataFrame) -> None:
    """Two-panel figure: (Left) Exploratory E7 single-diagnostic ablation; (Right) E5 vs E6 placebo intervals."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.2, 3.5))

    abl_names = ["E7_add_D1_vs_E3", "E7_add_D2_vs_E3", "E7_add_D3_vs_E3", "E7_add_D4_vs_E3", "E5_vs_E3"]
    abl_labels = ["+D1", "+D2", "+D3", "+D4", "+All (E5)"]
    y_pos = np.arange(len(abl_names))
    sub_l = comp[
        (comp["eval_role"] == "pilot_assess")
        & (comp["target"] == "brier_err")
        & (comp["metric"] == "rmse")
        & (comp["family"] == "linear")
        & (comp["comparison"].isin(abl_names))
    ]
    ax_l.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    for branch, color, offset, lbl in [
        ("semantic", C_LIN, -0.15, "CodeBERT (Semantic)"),
        ("structural", C_OUR, 0.15, "R-GCN (Structural)"),
    ]:
        bsub = sub_l[sub_l["branch"] == branch]
        for i, cname in enumerate(abl_names):
            r = bsub[bsub["comparison"] == cname].iloc[0]
            d = float(r["delta_b_minus_a"])
            lo, hi = float(r["cve_ci95_lo"]), float(r["cve_ci95_hi"])
            ax_l.errorbar(
                d, i + offset,
                xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                fmt="o" if branch == "semantic" else "s",
                color=color, capsize=2.5, markersize=4.5, linewidth=1.4,
                label=lbl if i == 0 else None,
            )
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(abl_labels)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Δ Brier RMSE vs. E3 (↓ better)")
    ax_l.set_title("Exploratory E7 Ablation (Linear, pilot_assess)", fontsize=9.2, pad=22)
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=7.6)

    sub_r = placebo[
        (placebo["eval_role"] == "pilot_assess")
        & (placebo["study_role"] == "confirmatory")
    ].sort_values(["target", "branch", "family"]).reset_index(drop=True)
    yr = np.arange(len(sub_r))
    ax_r.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    for i, r in sub_r.iterrows():
        mean_p = float(r["e6_mean"])
        obs = float(r["e5_obs"]) - mean_p
        lo = float(r["e6_ci95_lo"]) - mean_p
        hi = float(r["e6_ci95_hi"]) - mean_p
        ax_r.plot([lo, hi], [i, i], color=C_PLACEBO, linewidth=5.0, solid_capstyle="round",
                  label="E6 Placebo 95% null band" if i == 0 else None)
        ax_r.scatter([obs], [i], color=C_OUR, edgecolor=C_DARK, s=36, zorder=4,
                     label="Observed E5 − E6 mean" if i == 0 else None)
        ax_r.text(max(hi, obs), i, f"  p={float(r['p_two_sided']):.2f}", va="center", ha="left", fontsize=7.0, color="#333333")

    rlabels = [
        f"{'Brier' if r['target']=='brier_err' else 'NLL'} | {'Sem' if r['branch']=='semantic' else 'Str'} | {'Lin' if r['family']=='linear' else 'HGB'}"
        for _, r in sub_r.iterrows()
    ]
    ax_r.set_yticks(yr)
    ax_r.set_yticklabels(rlabels, fontsize=7.5)
    ax_r.invert_yaxis()
    ax_r.set_xlabel("RMSE Centered at E6 Placebo Mean (↓ better)")
    ax_r.set_title("Confirmatory E5 vs. E6 Placebo (200 Perms)", fontsize=9.2, pad=22)
    xmin, xmax = ax_r.get_xlim()
    span = max(1e-4, xmax - xmin)
    ax_r.set_xlim(xmin - 0.08 * span, xmax + 0.35 * span)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=7.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_reliability_ablation_placebo.pdf")
    fig.savefig(FIG_DIR / "fig_reliability_ablation_placebo.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(EV_DIR / "reliability_study_metrics.csv")
    comp = pd.read_csv(EV_DIR / "reliability_study_comparisons.csv")
    placebo = pd.read_csv(EV_DIR / "reliability_study_placebo.csv")

    make_fig1_tier_progression(metrics, placebo)
    make_fig2_confirmatory_deltas(comp)
    make_fig3_ablation_and_placebo(comp, placebo)
    print("Generated 3 publication figures (PDF + 300-DPI PNG) in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
