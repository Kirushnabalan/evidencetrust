"""Post-hoc exploratory diagnostics for RQ1 incremental reliability and branch complementarity.

Every metric computed in this module is strictly labeled as **post-hoc and exploratory**.
It preserves all pre-registered RQ1 confirmatory findings verbatim, never modifies frozen
datasets or manifests, and refuses any locked `test` rows.

Analyses implemented:
1. Effect-size, precision (MDE_80), and post-hoc TOST sensitivity audit across all 16 primary
   confirmatory cells and secondary binary error targets.
2. Diagnostic redundancy with `E3` complexity and applicability controls via CVE-grouped
   out-of-fold regression on `fusion_fit` and single-shot transfer to `pilot_assess`, plus
   Spearman rank correlations and ceiling-rate quantification.
3. Structured summary of existing exploratory RQ1 signals (`E2 vs E1` disagreement, `E3 vs E2`
   complexity/masks, `E4 vs E3`, and `E7` single-diagnostic / leave-one-out ablations).
4. Matched-recall branch operating-point and complementarity analysis (CodeBERT vs. R-GCN)
   with all thresholds frozen strictly on `calibrate_tune` and evaluated on `pilot_assess`.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evidencetrust.fusion.reliability import (
    APPLICABILITY_MASK_COLS,
    COMPLEXITY_COLS,
    EPS,
    LEGACY_DIAG_COLS,
    LINEAR_RIDGE_ALPHAS,
    NONLINEAR_HGB_GRID,
    REVISED_DIAG_COLS,
    REVISED_DIAG_MASK_MAP,
    SEED_DEFAULT,
    build_feature_frame,
    make_cve_folds,
)

Z_975 = float(norm.ppf(0.975))  # 1.959964
Z_950 = float(norm.ppf(0.95))   # 1.644854
Z_800 = float(norm.ppf(0.80))   # 0.841621
MDE_80_MULT = Z_975 + Z_800     # 2.801585 (two-sided alpha=0.05, 80% power)

POSTHOC_TOST_REL_MARGINS_PCT: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)
MATCHED_RECALL_TARGETS: tuple[float, ...] = (0.30, 0.50, 0.70, 0.80)

LEGACY_DIAG_MASK_MAP: dict[str, str | None] = {
    "d1_raw": None,
    "d1_legacy_regex": None,
    "d2_legacy_identifier": None,
    "d3_raw": None,
}

ALL_REDUNDANCY_DIAG_SPECS: tuple[tuple[str, str, str | None], ...] = (
    # (column_name, diagnostic_group, applicability_mask_col)
    ("d1_call_complete", "revised", REVISED_DIAG_MASK_MAP["d1_call_complete"]),
    ("d1_sink_complete", "revised", REVISED_DIAG_MASK_MAP["d1_sink_complete"]),
    ("n_omitted_sinks", "revised", REVISED_DIAG_MASK_MAP["n_omitted_sinks"]),
    ("d2_defuse", "revised", REVISED_DIAG_MASK_MAP["d2_defuse"]),
    ("d2_sink_defuse", "revised", REVISED_DIAG_MASK_MAP["d2_sink_defuse"]),
    ("d3_extract", "revised", REVISED_DIAG_MASK_MAP["d3_extract"]),
    ("d3_convert", "revised", REVISED_DIAG_MASK_MAP["d3_convert"]),
    ("d4", "revised", REVISED_DIAG_MASK_MAP["d4"]),
    ("d4_critical", "revised", REVISED_DIAG_MASK_MAP["d4_critical"]),
    ("d1_raw", "legacy", None),
    ("d1_legacy_regex", "legacy", None),
    ("d2_legacy_identifier", "legacy", None),
    ("d3_raw", "legacy", None),
)


def _safe_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _compute_tost_row(
    *,
    metric_a: float,
    delta: float,
    ci95_lo: float,
    ci95_hi: float,
    higher_is_better: bool,
    margins_pct: Sequence[float] = POSTHOC_TOST_REL_MARGINS_PCT,
) -> dict[str, Any]:
    """Compute relative effect sizes, approximate MDE_80, favorable bound, and post-hoc TOST sensitivity."""
    denom = abs(metric_a) if abs(metric_a) > EPS else float("nan")
    rel_delta_pct = 100.0 * delta / denom
    ci95_lo_pct = 100.0 * ci95_lo / denom
    ci95_hi_pct = 100.0 * ci95_hi / denom
    ci95_half_width = 0.5 * (ci95_hi - ci95_lo)
    approx_se = ci95_half_width / Z_975 if ci95_half_width >= 0.0 else float("nan")
    mde_80_abs = MDE_80_MULT * approx_se
    mde_80_rel_pct = 100.0 * mde_80_abs / denom

    # Largest favorable improvement compatible with the 95% CVE-cluster CI
    if higher_is_better:
        max_plausible_gain_abs = max(0.0, ci95_hi)
    else:
        max_plausible_gain_abs = max(0.0, -ci95_lo)
    max_plausible_gain_rel_pct = 100.0 * max_plausible_gain_abs / denom

    # Normal-calibrated 90% TOST interval (alpha=0.05 per one-sided test) + conservative 95% CI containment
    ci90_approx_lo = delta - Z_950 * approx_se
    ci90_approx_hi = delta + Z_950 * approx_se

    row: dict[str, Any] = {
        "rel_delta_pct": round(rel_delta_pct, 4),
        "cve_ci95_lo_pct": round(ci95_lo_pct, 4),
        "cve_ci95_hi_pct": round(ci95_hi_pct, 4),
        "cve_ci95_half_width": round(ci95_half_width, 6),
        "approx_se_cve": round(approx_se, 6),
        "mde_80_abs": round(mde_80_abs, 6),
        "mde_80_rel_pct": round(mde_80_rel_pct, 4),
        "max_plausible_gain_abs": round(max_plausible_gain_abs, 6),
        "max_plausible_gain_rel_pct": round(max_plausible_gain_rel_pct, 4),
        "ci90_approx_lo": round(ci90_approx_lo, 6),
        "ci90_approx_hi": round(ci90_approx_hi, 6),
    }

    for pct in margins_pct:
        margin_abs = (pct / 100.0) * denom
        tag = str(pct).replace(".", "p")
        # Conservative check: entire 95% cluster-bootstrap CI inside [-margin, +margin]
        within_ci95 = bool(ci95_lo >= -margin_abs and ci95_hi <= margin_abs)
        # Approximate two one-sided tests at alpha=0.05 using bootstrap SE
        if approx_se > EPS:
            z_lower = (delta - (-margin_abs)) / approx_se
            z_upper = (margin_abs - delta) / approx_se
            p_tost = float(max(1.0 - norm.cdf(z_lower), 1.0 - norm.cdf(z_upper)))
        else:
            p_tost = 0.0 if abs(delta) < margin_abs else 1.0
        row[f"within_ci95_pm_{tag}pct"] = within_ci95
        row[f"tost_approx_p_pm_{tag}pct"] = round(min(1.0, max(0.0, p_tost)), 6)
        # One-sided non-superiority: rules out favorable gain >= pct% at 95% confidence
        row[f"rules_out_gain_ge_{tag}pct"] = bool(max_plausible_gain_rel_pct < pct)

    return row


def analyse_confirmatory_effect_sizes_and_tost(
    comparisons_df: pd.DataFrame,
    placebo_df: pd.DataFrame,
    eval_role: str = "pilot_assess",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit effect sizes, uncertainty, MDE_80, and post-hoc TOST sensitivity on frozen RQ1 outputs."""
    primary = comparisons_df[
        (comparisons_df["eval_role"] == eval_role)
        & (comparisons_df["target_priority"] == "primary")
        & (comparisons_df["study_role"] == "confirmatory")
        & (comparisons_df["metric"] == "rmse")
    ].copy()
    if primary.empty:
        raise ValueError(f"No primary confirmatory RMSE rows found for eval_role={eval_role!r}.")

    pl_sub = placebo_df[
        (placebo_df["eval_role"] == eval_role) & (placebo_df["target_priority"] == "primary")
    ].set_index(["branch", "target", "family"])

    primary_rows: list[dict[str, Any]] = []
    for _, r in primary.iterrows():
        key = (r["branch"], r["target"], r["family"])
        pl = pl_sub.loc[key] if key in pl_sub.index else None
        tost = _compute_tost_row(
            metric_a=float(r["metric_a"]),
            delta=float(r["delta_b_minus_a"]),
            ci95_lo=float(r["cve_ci95_lo"]),
            ci95_hi=float(r["cve_ci95_hi"]),
            higher_is_better=bool(r["higher_is_better"]),
        )
        repo_denom = abs(float(r["metric_a"])) if abs(float(r["metric_a"])) > EPS else float("nan")
        rec: dict[str, Any] = {
            "analysis_role": "post_hoc_exploratory_audit_of_frozen_confirmatory_cells",
            "branch": str(r["branch"]),
            "target": str(r["target"]),
            "family": str(r["family"]),
            "eval_role": str(r["eval_role"]),
            "comparison": str(r["comparison"]),
            "metric": str(r["metric"]),
            "metric_a": round(float(r["metric_a"]), 6),
            "metric_b": round(float(r["metric_b"]), 6),
            "delta_b_minus_a": round(float(r["delta_b_minus_a"]), 6),
            "favorable_direction": bool(r["favorable_direction"]),
            "cve_ci95_lo": round(float(r["cve_ci95_lo"]), 6),
            "cve_ci95_hi": round(float(r["cve_ci95_hi"]), 6),
            "cve_p_two_sided": round(float(r["cve_p_two_sided"]), 6),
            "p_holm_primary_family": round(float(r["p_holm_primary_family"]), 6),
            "repo_ci95_lo_pct": round(100.0 * float(r["repo_ci95_lo"]) / repo_denom, 4),
            "repo_ci95_hi_pct": round(100.0 * float(r["repo_ci95_hi"]) / repo_denom, 4),
            "repo_p_two_sided": round(float(r["repo_p_two_sided"]), 6),
            "e6_placebo_mean": round(float(pl["e6_mean"]), 6) if pl is not None else None,
            "e6_placebo_sd": round(float(pl["e6_sd"]), 6) if pl is not None else None,
            "delta_e5_minus_e6_mean": round(float(pl["delta_e5_minus_e6_mean"]), 6) if pl is not None else None,
            "pct_placebo_beaten": round(float(pl["pct_placebo_beaten"]), 4) if pl is not None else None,
            "e6_p_two_sided": round(float(pl["p_two_sided"]), 6) if pl is not None else None,
            **tost,
        }
        primary_rows.append(rec)
    primary_df = pd.DataFrame(primary_rows)

    # Secondary binary targets (E5_vs_E3) precision contrast
    sec = comparisons_df[
        (comparisons_df["eval_role"] == eval_role)
        & (comparisons_df["target_priority"] == "secondary")
        & (comparisons_df["comparison"] == "E5_vs_E3")
        & (comparisons_df["metric"] == "auprc")
    ].copy()
    sec_rows: list[dict[str, Any]] = []
    for _, r in sec.iterrows():
        tost = _compute_tost_row(
            metric_a=float(r["metric_a"]),
            delta=float(r["delta_b_minus_a"]),
            ci95_lo=float(r["cve_ci95_lo"]),
            ci95_hi=float(r["cve_ci95_hi"]),
            higher_is_better=True,
        )
        sec_rows.append({
            "analysis_role": "post_hoc_exploratory_precision_contrast",
            "branch": str(r["branch"]),
            "target": str(r["target"]),
            "family": str(r["family"]),
            "eval_role": str(r["eval_role"]),
            "comparison": str(r["comparison"]),
            "metric": str(r["metric"]),
            "metric_a": round(float(r["metric_a"]), 6),
            "metric_b": round(float(r["metric_b"]), 6),
            "delta_b_minus_a": round(float(r["delta_b_minus_a"]), 6),
            "cve_ci95_lo": round(float(r["cve_ci95_lo"]), 6),
            "cve_ci95_hi": round(float(r["cve_ci95_hi"]), 6),
            "cve_p_two_sided": round(float(r["cve_p_two_sided"]), 6),
            **tost,
        })
    secondary_df = pd.DataFrame(sec_rows)

    e5_e3 = primary_df[primary_df["comparison"] == "E5_vs_E3"]
    e5_e4 = primary_df[primary_df["comparison"] == "E5_vs_E4"]

    tost_assessment = {
        "confirmatory_tost_justified": False,
        "exploratory_sensitivity_tost_justified": True,
        "justification_rationale": (
            "Confirmatory TOST equivalence testing is NOT justified on the existing RQ1 study because no "
            "Smallest Effect Size of Interest (SESOI) was pre-registered in docs/evidence/statistical_evaluation_plan.md "
            "prior to observing results. Selecting an equivalence margin post-hoc and claiming confirmatory equivalence "
            "would introduce circularity. However, post-hoc precision-bounding (compatibility intervals and TOST "
            "sensitivity across transparent benchmark margins of +-0.5%, +-1.0%, +-2.0%, +-5.0% relative RMSE) IS "
            "scientifically justified to distinguish an underpowered null from a tightly bounded negligible effect."
        ),
        "primary_e5_vs_e3_n_cells": int(len(e5_e3)),
        "primary_e5_vs_e3_favorable_point_count": int(e5_e3["favorable_direction"].sum()),
        "primary_e5_vs_e3_max_plausible_gain_rel_pct": round(float(e5_e3["max_plausible_gain_rel_pct"].max()), 4),
        "primary_e5_vs_e3_median_mde_80_rel_pct": round(float(e5_e3["mde_80_rel_pct"].median()), 4),
        "primary_e5_vs_e3_range_mde_80_rel_pct": [
            round(float(e5_e3["mde_80_rel_pct"].min()), 4),
            round(float(e5_e3["mde_80_rel_pct"].max()), 4),
        ],
        "primary_e5_vs_e3_within_ci95_counts": {
            f"pm_{str(p).replace('.', 'p')}pct": int(e5_e3[f"within_ci95_pm_{str(p).replace('.', 'p')}pct"].sum())
            for p in POSTHOC_TOST_REL_MARGINS_PCT
        },
        "primary_e5_vs_e3_rules_out_gain_counts": {
            f"ge_{str(p).replace('.', 'p')}pct": int(e5_e3[f"rules_out_gain_ge_{str(p).replace('.', 'p')}pct"].sum())
            for p in POSTHOC_TOST_REL_MARGINS_PCT
        },
        "primary_e5_vs_e4_within_ci95_pm_1p0pct": int(e5_e4["within_ci95_pm_1p0pct"].sum()),
        "secondary_y_fn_best_f1_median_mde_80_rel_pct": (
            round(float(secondary_df[secondary_df["target"] == "y_fn_best_f1"]["mde_80_rel_pct"].median()), 2)
            if not secondary_df.empty and (secondary_df["target"] == "y_fn_best_f1").any()
            else None
        ),
    }
    return primary_df, secondary_df, tost_assessment


def _cv_fit_predict_redundancy(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    labels_fit: np.ndarray,
    cves_fit: np.ndarray,
    family: str,
    seed: int = SEED_DEFAULT,
) -> tuple[float | None, float | None, float | None, Any]:
    """CVE-grouped OOF R^2 on fusion_fit and transfer R^2 / RMSE on pilot_assess for predicting a diagnostic."""
    if len(y_fit) < 25 or float(np.std(y_fit)) < 1e-9 or len(np.unique(cves_fit)) < 5:
        return None, None, None, None

    # Use up to 5 CVE-grouped folds (stratified on vulnerability label when possible)
    n_pos_cves = int(len(np.unique(cves_fit[labels_fit == 1])))
    n_splits = min(5, int(len(np.unique(cves_fit))), max(2, n_pos_cves))
    if n_splits < 2:
        return None, None, None, None
    folds = make_cve_folds(labels_fit, cves_fit, n_splits=n_splits)

    grid: Sequence[Any] = LINEAR_RIDGE_ALPHAS if family == "linear" else NONLINEAR_HGB_GRID
    best_param = grid[0]
    best_rmse = float("inf")
    best_oof = np.zeros_like(y_fit, dtype=np.float64)

    for param in grid:
        oof = np.zeros_like(y_fit, dtype=np.float64)
        for tr, va in folds:
            if family == "linear":
                est = Pipeline([
                    ("impute", SimpleImputer(strategy="mean")),
                    ("scale", StandardScaler()),
                    ("model", Ridge(alpha=float(param))),
                ])
            else:
                est = HistGradientBoostingRegressor(
                    max_iter=60,
                    max_depth=int(param["max_depth"]),
                    l2_regularization=float(param["l2_regularization"]),
                    learning_rate=0.08,
                    min_samples_leaf=20,
                    random_state=seed,
                )
            est.fit(X_fit[tr], y_fit[tr])
            oof[va] = est.predict(X_fit[va])
        rmse = float(np.sqrt(np.mean((y_fit - oof) ** 2)))
        if rmse < best_rmse - 1e-12:
            best_rmse = rmse
            best_param = param
            best_oof = oof

    oof_r2 = float(r2_score(y_fit, best_oof))

    if family == "linear":
        full_est = Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=float(best_param))),
        ])
    else:
        full_est = HistGradientBoostingRegressor(
            max_iter=60,
            max_depth=int(best_param["max_depth"]),
            l2_regularization=float(best_param["l2_regularization"]),
            learning_rate=0.08,
            min_samples_leaf=20,
            random_state=seed,
        )
    full_est.fit(X_fit, y_fit)

    if len(X_eval) < 5:
        return oof_r2, None, None, best_param
    pred_eval = full_est.predict(X_eval)
    return oof_r2, pred_eval, None, best_param


def analyse_diagnostic_complexity_redundancy(
    df: pd.DataFrame,
    seed: int = SEED_DEFAULT,
) -> pd.DataFrame:
    """Measure how much variance in each D1-D4 metric is predictable from E3 complexity/masks."""
    if (df["split"] == "test").any():
        raise ValueError("Locked test rows detected; refusing redundancy analysis.")

    feat, tiers = build_feature_frame(df, branch="semantic")
    # Pure complexity + applicability masks (no model probabilities)
    complexity_mask_cols = list(COMPLEXITY_COLS) + list(APPLICABILITY_MASK_COLS)
    # Full E3 controls (semantic confidence + cross-branch disagreement + complexity + masks)
    full_e3_cols = list(tiers["E3"])
    corr_proxies = ("n_tokens", "truncated_num", "n_nodes_ref", "node_truncated_num", "n_edges_ref")

    fit_mask = (df["dev_role"] == "fusion_fit").to_numpy()
    eval_mask = (df["dev_role"] == "pilot_assess").to_numpy()
    labels_all = df["label"].to_numpy(dtype=np.int64)
    cves_all = df["cve_id"].astype(str).to_numpy()

    rows: list[dict[str, Any]] = []
    for diag_col, diag_group, mask_col in ALL_REDUNDANCY_DIAG_SPECS:
        y_all = feat[diag_col].to_numpy(dtype=np.float64)
        app_all = np.isfinite(y_all)
        if mask_col is not None:
            app_all = app_all & (feat[mask_col].to_numpy(dtype=np.float64) > 0.5)

        fit_app = fit_mask & app_all
        eval_app = eval_mask & app_all
        n_fit = int(fit_app.sum())
        n_eval = int(eval_app.sum())
        y_fit = y_all[fit_app]
        y_eval = y_all[eval_app]

        # Exclude the diagnostic's own constant mask column from its predictor set (it is identically 1 on applicable rows)
        cm_cols = [c for c in complexity_mask_cols if c != mask_col]
        e3_cols = [c for c in full_e3_cols if c != mask_col]

        X_cm_fit = feat.loc[fit_app, cm_cols].to_numpy(dtype=np.float64)
        X_cm_eval = feat.loc[eval_app, cm_cols].to_numpy(dtype=np.float64)
        X_e3_fit = feat.loc[fit_app, e3_cols].to_numpy(dtype=np.float64)
        X_e3_eval = feat.loc[eval_app, e3_cols].to_numpy(dtype=np.float64)

        eval_std = float(np.std(y_eval)) if n_eval > 1 else 0.0
        eval_has_var = eval_std > 1e-9

        oof_r2_lin_cm, pred_lin_cm, _, _ = _cv_fit_predict_redundancy(
            X_cm_fit, y_fit, X_cm_eval, labels_all[fit_app], cves_all[fit_app], family="linear", seed=seed,
        )
        oof_r2_nl_cm, pred_nl_cm, _, _ = _cv_fit_predict_redundancy(
            X_cm_fit, y_fit, X_cm_eval, labels_all[fit_app], cves_all[fit_app], family="nonlinear", seed=seed,
        )
        oof_r2_nl_e3, pred_nl_e3, _, _ = _cv_fit_predict_redundancy(
            X_e3_fit, y_fit, X_e3_eval, labels_all[fit_app], cves_all[fit_app], family="nonlinear", seed=seed,
        )

        pilot_r2_lin_cm = float(r2_score(y_eval, pred_lin_cm)) if (pred_lin_cm is not None and eval_has_var) else None
        pilot_r2_nl_cm = float(r2_score(y_eval, pred_nl_cm)) if (pred_nl_cm is not None and eval_has_var) else None
        pilot_r2_nl_e3 = float(r2_score(y_eval, pred_nl_e3)) if (pred_nl_e3 is not None and eval_has_var) else None
        pilot_rmse_nl_cm = (
            float(np.sqrt(np.mean((y_eval - pred_nl_cm) ** 2))) if pred_nl_cm is not None else None
        )

        # Spearman correlations on pilot_assess applicable rows (and truncated subset)
        spearman_map: dict[str, float] = {}
        for px in corr_proxies:
            xv = feat.loc[eval_app, px].to_numpy(dtype=np.float64)
            if len(xv) >= 5 and float(np.std(xv)) > 1e-9 and eval_has_var:
                rho_val = float(spearmanr(y_eval, xv).statistic)
                if math.isfinite(rho_val):
                    spearman_map[px] = rho_val
        if spearman_map:
            top_proxy = max(spearman_map, key=lambda k: abs(spearman_map[k]))
            top_rho = spearman_map[top_proxy]
        else:
            top_proxy, top_rho = "none", float("nan")

        # Truncation-ceiling diagnostics on pilot_assess applicable rows
        is_sem_diag = diag_col.startswith(("d1", "d2", "n_omitted"))
        trunc_col = "truncated_num" if is_sem_diag else "node_truncated_num"
        trunc_eval = feat.loc[eval_app, trunc_col].to_numpy(dtype=np.float64) > 0.5
        n_eval_trunc = int(trunc_eval.sum())
        if diag_col == "n_omitted_sinks":
            pct_at_ceiling = float(np.mean(y_eval == 0.0)) if n_eval else float("nan")
        else:
            pct_at_ceiling = float(np.mean(np.isclose(y_eval, 1.0, atol=1e-9))) if n_eval else float("nan")

        best_pilot_r2_cm = max(
            [v for v in (pilot_r2_lin_cm, pilot_r2_nl_cm) if v is not None],
            default=float("nan"),
        )
        unexplained_share_cm = (
            max(0.0, 1.0 - max(0.0, best_pilot_r2_cm)) if math.isfinite(best_pilot_r2_cm) else float("nan")
        )

        # Also evaluate nonlinear R^2 restricted strictly to truncated applicable functions on pilot_assess
        if n_eval_trunc >= 10 and pred_nl_cm is not None and float(np.std(y_eval[trunc_eval])) > 1e-9:
            pilot_r2_nl_cm_trunc = float(r2_score(y_eval[trunc_eval], pred_nl_cm[trunc_eval]))
        else:
            pilot_r2_nl_cm_trunc = None

        rows.append({
            "analysis_role": "post_hoc_exploratory_redundancy",
            "diagnostic": diag_col,
            "diagnostic_group": diag_group,
            "applicability_mask": mask_col or "always_applicable",
            "n_fusion_fit_applicable": n_fit,
            "n_pilot_applicable": n_eval,
            "pilot_applicable_pct": round(100.0 * n_eval / max(1, int(eval_mask.sum())), 2),
            "n_pilot_applicable_truncated": n_eval_trunc,
            "pilot_pct_at_ceiling": round(100.0 * pct_at_ceiling, 2) if math.isfinite(pct_at_ceiling) else None,
            "pilot_std_all": round(eval_std, 5),
            "pilot_std_truncated": round(float(np.std(y_eval[trunc_eval])), 5) if n_eval_trunc > 1 else None,
            "oof_r2_linear_complexity": round(oof_r2_lin_cm, 4) if oof_r2_lin_cm is not None else None,
            "pilot_r2_linear_complexity": round(pilot_r2_lin_cm, 4) if pilot_r2_lin_cm is not None else None,
            "oof_r2_nonlinear_complexity": round(oof_r2_nl_cm, 4) if oof_r2_nl_cm is not None else None,
            "pilot_r2_nonlinear_complexity": round(pilot_r2_nl_cm, 4) if pilot_r2_nl_cm is not None else None,
            "pilot_r2_nonlinear_full_e3": round(pilot_r2_nl_e3, 4) if pilot_r2_nl_e3 is not None else None,
            "pilot_r2_nonlinear_complexity_truncated_only": (
                round(pilot_r2_nl_cm_trunc, 4) if pilot_r2_nl_cm_trunc is not None else None
            ),
            "pilot_rmse_nonlinear_complexity": round(pilot_rmse_nl_cm, 5) if pilot_rmse_nl_cm is not None else None,
            "unexplained_variance_share_pilot": (
                round(unexplained_share_cm, 4) if math.isfinite(unexplained_share_cm) else None
            ),
            "top_complexity_correlate": top_proxy,
            "top_spearman_rho": round(top_rho, 4) if math.isfinite(top_rho) else None,
            "spearman_n_tokens": round(spearman_map["n_tokens"], 4) if "n_tokens" in spearman_map else None,
            "spearman_n_nodes_ref": round(spearman_map["n_nodes_ref"], 4) if "n_nodes_ref" in spearman_map else None,
        })
    return pd.DataFrame(rows)


def summarise_exploratory_rq1_findings(
    comparisons_df: pd.DataFrame,
    eval_role: str = "pilot_assess",
) -> pd.DataFrame:
    """Compile exploratory RQ1 contrasts (E2_vs_E1, E3_vs_E2, E4_vs_E3, and E7 ablations) on pilot_assess."""
    keep_comps = (
        "E2_vs_E1",
        "E3_vs_E2",
        "E4_vs_E3",
        "E7_add_D1_vs_E3",
        "E7_add_D2_vs_E3",
        "E7_add_D3_vs_E3",
        "E7_add_D4_vs_E3",
        "E5_vs_drop_D1",
        "E5_vs_drop_D2",
        "E5_vs_drop_D3",
        "E5_vs_drop_D4",
    )
    sub = comparisons_df[
        (comparisons_df["eval_role"] == eval_role)
        & (comparisons_df["comparison"].isin(keep_comps))
        & (
            ((comparisons_df["target_priority"] == "primary") & (comparisons_df["metric"] == "rmse"))
            | ((comparisons_df["target_priority"] == "secondary") & (comparisons_df["metric"] == "auprc"))
        )
    ].copy()
    sub["analysis_role"] = "post_hoc_summary_of_exploratory_rq1_contrasts"
    sub["rel_delta_pct"] = (
        100.0 * sub["delta_b_minus_a"].astype(float) / sub["metric_a"].astype(float).abs().clip(lower=EPS)
    ).round(4)
    cols = [
        "analysis_role",
        "branch",
        "target",
        "target_priority",
        "family",
        "comparison",
        "metric",
        "higher_is_better",
        "metric_a",
        "metric_b",
        "delta_b_minus_a",
        "rel_delta_pct",
        "favorable_direction",
        "cve_ci95_lo",
        "cve_ci95_hi",
        "cve_ci_excludes_zero_favorable",
        "cve_p_two_sided",
    ]
    return sub[cols].reset_index(drop=True)


def _threshold_for_target_recall(y_tune: np.ndarray, p_tune: np.ndarray, target_recall: float) -> float:
    """Return the highest probability threshold on calibrate_tune achieving recall >= target_recall."""
    pos_scores = np.sort(p_tune[y_tune == 1])
    if len(pos_scores) == 0:
        raise ValueError("No positive observations in calibrate_tune for matched-recall threshold selection.")
    # Number of positives we must capture: ceil(target_recall * n_pos)
    n_pos = len(pos_scores)
    k_need = max(1, min(n_pos, int(math.ceil(target_recall * n_pos))))
    # k_need highest positive scores are pos_scores[n_pos - k_need :]
    return float(pos_scores[n_pos - k_need])


def _binary_operating_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = int(len(y))
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return {
        "threshold_calibrate_tune": round(float(threshold), 6),
        "n_flagged": int(tp + fp),
        "flag_rate": round(float((tp + fp) / max(1, n)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "recall": round(float(tp / max(1, n_pos)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4) if len(np.unique(pred)) > 1 else 0.0,
        "fpr": round(float(fp / max(1, n_neg)), 4),
    }


def analyse_branch_matched_recall(
    calibrated_df: pd.DataFrame,
    thresholds_payload: Mapping[str, Any],
    recall_targets: Sequence[float] = MATCHED_RECALL_TARGETS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare CodeBERT and R-GCN at matched recall targets with thresholds frozen strictly on calibrate_tune."""
    if (calibrated_df["split"] == "test").any():
        raise ValueError("Locked test rows detected; refusing matched-recall analysis.")

    tune = calibrated_df[calibrated_df["dev_role"] == "calibrate_tune"].reset_index(drop=True)
    eval_df = calibrated_df[calibrated_df["dev_role"] == "pilot_assess"].reset_index(drop=True)
    if tune.empty or eval_df.empty:
        raise ValueError("Expected non-empty calibrate_tune and pilot_assess cohorts.")

    y_tune = tune["label"].to_numpy(dtype=np.int64)
    p_sem_tune = tune["prob_sem_cal"].to_numpy(dtype=np.float64)
    p_str_tune = tune["prob_str_cal"].to_numpy(dtype=np.float64)

    y_eval = eval_df["label"].to_numpy(dtype=np.int64)
    p_sem_eval = eval_df["prob_sem_cal"].to_numpy(dtype=np.float64)
    p_str_eval = eval_df["prob_str_cal"].to_numpy(dtype=np.float64)
    n_pos_eval = int(y_eval.sum())

    # Assemble operating points (frozen thresholds from thresholds.json + calibrate_tune matched recall levels)
    sem_thr_frozen = thresholds_payload["branches"]["semantic"]["primary_thresholds"]
    str_thr_frozen = thresholds_payload["branches"]["structural"]["primary_thresholds"]

    op_specs: list[tuple[str, float, float]] = [
        ("frozen_best_f1", float(sem_thr_frozen["best_f1"]), float(str_thr_frozen["best_f1"])),
        ("frozen_base_rate", float(sem_thr_frozen["base_rate"]), float(str_thr_frozen["base_rate"])),
    ]
    for target in recall_targets:
        label = f"matched_recall_{int(round(target * 100))}"
        op_specs.append((
            label,
            _threshold_for_target_recall(y_tune, p_sem_tune, target),
            _threshold_for_target_recall(y_tune, p_str_tune, target),
        ))

    rows: list[dict[str, Any]] = []
    for op_name, thr_sem, thr_str in op_specs:
        sem_m = _binary_operating_metrics(y_eval, p_sem_eval, thr_sem)
        str_m = _binary_operating_metrics(y_eval, p_str_eval, thr_str)

        pred_sem = (p_sem_eval >= thr_sem).astype(np.int64)
        pred_str = (p_str_eval >= thr_str).astype(np.int64)
        pos_mask = y_eval == 1
        both_tp = int(((pred_sem == 1) & (pred_str == 1) & pos_mask).sum())
        sem_only_tp = int(((pred_sem == 1) & (pred_str == 0) & pos_mask).sum())
        str_only_tp = int(((pred_sem == 0) & (pred_str == 1) & pos_mask).sum())
        neither_tp = int(((pred_sem == 0) & (pred_str == 0) & pos_mask).sum())
        union_tp = both_tp + sem_only_tp + str_only_tp
        union_fp = int((((pred_sem == 1) | (pred_str == 1)) & (y_eval == 0)).sum())

        for branch_name, bm in (("semantic", sem_m), ("structural", str_m)):
            rows.append({
                "analysis_role": "post_hoc_exploratory_matched_recall",
                "operating_point": op_name,
                "branch": branch_name,
                "threshold_fit_role": "calibrate_tune",
                "eval_role": "pilot_assess",
                "n_eval": int(len(y_eval)),
                "n_vul_eval": n_pos_eval,
                **bm,
                "both_tp": both_tp,
                "sem_only_tp": sem_only_tp,
                "str_only_tp": str_only_tp,
                "neither_tp": neither_tp,
                "union_tp": union_tp,
                "union_recall": round(float(union_tp / max(1, n_pos_eval)), 4),
                "union_fp": union_fp,
                "unique_str_catch_pct_of_vul": round(100.0 * str_only_tp / max(1, n_pos_eval), 2),
                "unique_sem_catch_pct_of_vul": round(100.0 * sem_only_tp / max(1, n_pos_eval), 2),
            })

    rank_corr_all = float(spearmanr(p_sem_eval, p_str_eval).statistic)
    rank_corr_vul = float(spearmanr(p_sem_eval[y_eval == 1], p_str_eval[y_eval == 1]).statistic)
    rank_corr_nonvul = float(spearmanr(p_sem_eval[y_eval == 0], p_str_eval[y_eval == 0]).statistic)

    # Top-K overlap check (threshold-free complementarity at top 5%, 10%, 20% highest calibrated scores)
    topk_complementarity: dict[str, Any] = {}
    for pct in (5, 10, 20):
        k = max(1, int(round(len(y_eval) * (pct / 100.0))))
        top_sem = np.zeros(len(y_eval), dtype=bool)
        top_str = np.zeros(len(y_eval), dtype=bool)
        top_sem[np.argsort(-p_sem_eval, kind="mergesort")[:k]] = True
        top_str[np.argsort(-p_str_eval, kind="mergesort")[:k]] = True
        pos = y_eval == 1
        b_tp = int((top_sem & top_str & pos).sum())
        s_only = int((top_sem & ~top_str & pos).sum())
        g_only = int((~top_sem & top_str & pos).sum())
        topk_complementarity[f"top_{pct}pct"] = {
            "k_flagged": k,
            "semantic_tp": b_tp + s_only,
            "structural_tp": b_tp + g_only,
            "both_tp": b_tp,
            "semantic_only_tp": s_only,
            "structural_only_tp": g_only,
            "union_tp": b_tp + s_only + g_only,
            "union_recall": round(float((b_tp + s_only + g_only) / max(1, n_pos_eval)), 4),
        }

    meta = {
        "threshold_fit_role": "calibrate_tune",
        "eval_role": "pilot_assess",
        "n_tune": int(len(y_tune)),
        "n_vul_tune": int(y_tune.sum()),
        "n_eval": int(len(y_eval)),
        "n_vul_eval": n_pos_eval,
        "semantic_pr_auc": round(float(average_precision_score(y_eval, p_sem_eval)), 4),
        "semantic_roc_auc": round(float(roc_auc_score(y_eval, p_sem_eval)), 4),
        "structural_pr_auc": round(float(average_precision_score(y_eval, p_str_eval)), 4),
        "structural_roc_auc": round(float(roc_auc_score(y_eval, p_str_eval)), 4),
        "spearman_prob_all": round(rank_corr_all, 4),
        "spearman_prob_vul": round(rank_corr_vul, 4),
        "spearman_prob_nonvul": round(rank_corr_nonvul, 4),
        "topk_complementarity": topk_complementarity,
    }
    return pd.DataFrame(rows), meta
