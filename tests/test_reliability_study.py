"""Automated protocol, leakage, placebo, and statistical-inference tests for incremental reliability (RQ1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evidencetrust.fusion.reliability import (
    APPLICABILITY_MASK_COLS,
    LEGACY_DIAG_COLS,
    REVISED_DIAG_COLS,
    REVISED_DIAG_MASK_MAP,
    _ridge_fit_predict_grid,
    build_error_targets,
    build_feature_frame,
    evaluate_tier_cv_and_transfer,
    holm_bonferroni,
    make_cve_folds,
    metric_callable,
    paired_cluster_bootstrap,
    permute_revised_diagnostics_within_applicable,
    run_placebo_permutations,
)
from evidencetrust.utils.provenance import verify_provenance_block

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"


def _synthetic_reliability_df(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    p_sem = np.clip(0.15 + 0.55 * y + rng.normal(0, 0.15, n), 0.01, 0.99)
    p_str = np.clip(0.18 + 0.40 * y + rng.normal(0, 0.18, n), 0.01, 0.99)
    d1_sink_ok = rng.random(n) < 0.4
    d4_crit_ok = rng.random(n) < 0.5
    return pd.DataFrame({
        "uid": [f"u{i}" for i in range(n)],
        "split": ["val"] * n,
        "dev_role": ["fusion_fit"] * (n // 2) + ["pilot_assess"] * (n - n // 2),
        "label": y,
        "cve_id": [f"CVE-{i % 12}" for i in range(n)],
        "repo": [f"repo-{i % 6}" for i in range(n)],
        "prob_sem_cal": p_sem,
        "prob_str_cal": p_str,
        "logit_sem": np.log(p_sem / (1.0 - p_sem)),
        "logit_str": np.log(p_str / (1.0 - p_str)),
        "n_tokens": rng.integers(30, 800, n),
        "truncated": rng.random(n) < 0.25,
        "n_nodes_ref": rng.integers(10, 300, n),
        "n_nodes_kept": rng.integers(10, 128, n),
        "node_truncated": rng.random(n) < 0.20,
        "n_edges_ref": rng.integers(10, 600, n),
        "n_edges_kept": rng.integers(10, 250, n),
        "graph_valid": np.ones(n, dtype=bool),
        "d1_raw": rng.uniform(0.3, 1.0, n),
        "d1_legacy_regex": rng.uniform(0.3, 1.0, n),
        "d1_call_complete": rng.uniform(0.3, 1.0, n),
        "d1_call_state": ["ok"] * n,
        "d1_sink_complete": np.where(d1_sink_ok, rng.uniform(0.0, 1.0, n), np.nan),
        "d1_sink_state": np.where(d1_sink_ok, "ok", "not_applicable"),
        "n_omitted_sinks": np.where(d1_sink_ok, rng.integers(0, 4, n), 0),
        "d2_legacy_identifier": rng.uniform(0.4, 1.0, n),
        "d2_defuse": rng.uniform(0.4, 1.0, n),
        "d2_defuse_state": ["ok"] * n,
        "d2_sink_defuse": np.where(d1_sink_ok, rng.uniform(0.0, 1.0, n), np.nan),
        "d2_sink_defuse_state": np.where(d1_sink_ok, "ok", "not_applicable"),
        "d3_raw": rng.uniform(0.5, 1.0, n),
        "d3_extract": np.ones(n),
        "d3_convert": rng.uniform(0.5, 1.0, n),
        "d3_stmt_state": ["ok"] * n,
        "d4": rng.uniform(0.4, 1.0, n),
        "d4_state": ["ok"] * n,
        "d4_critical": np.where(d4_crit_ok, rng.uniform(0.2, 1.0, n), np.nan),
        "d4_critical_state": np.where(d4_crit_ok, "ok", "not_applicable"),
    })


def test_feature_tiers_include_all_applicability_masks_and_separate_legacy_vs_ast():
    df = _synthetic_reliability_df(40)
    feat, tiers = build_feature_frame(df, branch="semantic")

    # E3 must contain all 7 diagnostic applicability masks so API presence is controlled
    for mask_col in APPLICABILITY_MASK_COLS:
        assert mask_col in tiers["E3"], f"Missing applicability mask {mask_col} in E3"
        assert set(feat[mask_col].unique()).issubset({0.0, 1.0})

    # E4 adds only legacy D1-D4; E5 adds only revised Java-AST D1-D4
    e3_set = set(tiers["E3"])
    e4_added = set(tiers["E4"]) - e3_set
    e5_added = set(tiers["E5"]) - e3_set
    assert e4_added == set(LEGACY_DIAG_COLS)
    assert e5_added == set(REVISED_DIAG_COLS)
    assert "d1_legacy_regex" in e4_added and "d1_legacy_regex" not in e5_added
    assert "d1_sink_complete" in e5_added and "d1_sink_complete" not in e4_added
    assert "d2_legacy_identifier" in e4_added and "d2_defuse" in e5_added


def test_e6_placebo_permutes_only_applicable_diagnostics_and_preserves_e3_and_nans():
    df = _synthetic_reliability_df(80)
    feat, tiers = build_feature_frame(df, branch="semantic")
    e3_cols = list(tiers["E3"])
    e5_cols = list(tiers["E5"])

    orig = feat.loc[:, e5_cols].to_numpy(dtype=np.float64)
    perm = permute_revised_diagnostics_within_applicable(feat, e5_cols, np.random.default_rng(123))

    # Every E3 column (confidence, disagreement, complexity, applicability masks) is bit-for-bit unchanged
    n_e3 = len(e3_cols)
    assert np.array_equal(orig[:, :n_e3], perm[:, :n_e3])

    # Every revised diagnostic keeps exact NaN locations and exact multiset of applicable values
    for col in REVISED_DIAG_COLS:
        j = e5_cols.index(col)
        o_col, p_col = orig[:, j], perm[:, j]
        assert np.array_equal(np.isnan(o_col), np.isnan(p_col)), f"NaN mask altered for {col}"
        o_valid = np.sort(o_col[~np.isnan(o_col)])
        p_valid = np.sort(p_col[~np.isnan(p_col)])
        assert np.allclose(o_valid, p_valid), f"Applicable value multiset altered for {col}"

    # Regression check (Bug #2): n_omitted_sinks must stay 0 on d1_sink_ok == 0 rows
    # and permute strictly within d1_sink_ok == 1 rows
    assert REVISED_DIAG_MASK_MAP["n_omitted_sinks"] == "d1_sink_ok"
    j_omitted = e5_cols.index("n_omitted_sinks")
    sink_mask = feat["d1_sink_ok"].to_numpy() == 1.0
    assert (orig[~sink_mask, j_omitted] == 0.0).all()
    assert (perm[~sink_mask, j_omitted] == 0.0).all(), "Non-applicable sink rows received nonzero n_omitted_sinks"
    assert np.array_equal(np.sort(orig[sink_mask, j_omitted]), np.sort(perm[sink_mask, j_omitted]))

    # At least one continuous revised diagnostic actually moved
    j_d1 = e5_cols.index("d1_call_complete")
    assert not np.allclose(orig[:, j_d1], perm[:, j_d1])


def test_ridge_fast_path_matches_sklearn_on_constant_non_dyadic_float_column():
    """Regression check (Bug #3): constant 0.3 training column must not explode validation predictions."""
    rng = np.random.default_rng(11)
    X_tr = np.column_stack([np.full(60, 0.3, dtype=np.float64), rng.normal(size=60)])
    X_va = np.column_stack([np.full(20, 0.5, dtype=np.float64), rng.normal(size=20)])
    y_tr = 0.5 + 0.25 * X_tr[:, 1] + rng.normal(0.0, 0.05, size=60)

    fast_preds = _ridge_fit_predict_grid(X_tr, y_tr, X_va, [0.1, 10.0, 100.0])
    for alpha in (0.1, 10.0, 100.0):
        pipe = Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ])
        pipe.fit(X_tr, y_tr)
        sk_pred = pipe.predict(X_va)
        assert np.allclose(fast_preds[alpha], sk_pred, atol=1e-11), f"Mismatch at alpha={alpha}"


def test_nonlinear_placebo_is_symmetric_and_deterministic_across_workers():
    """Regression check (Bug #1): nonlinear E5/E6 share E3's leak-free per-fold outer_params & transfer_param."""
    df = _synthetic_reliability_df(120, seed=19)
    fit_df = df[df["dev_role"] == "fusion_fit"].reset_index(drop=True)
    ass_df = df[df["dev_role"] == "pilot_assess"].reset_index(drop=True)
    feat_fit, tiers = build_feature_frame(fit_df, branch="semantic")
    feat_ass, _ = build_feature_frame(ass_df, branch="semantic")
    e3_cols = tiers["E3"]
    e5_cols = tiers["E5"]

    y_fit = (fit_df["prob_sem_cal"].to_numpy() - fit_df["label"].to_numpy()) ** 2
    y_ass = (ass_df["prob_sem_cal"].to_numpy() - ass_df["label"].to_numpy()) ** 2
    folds = make_cve_folds(fit_df["label"].to_numpy(), fit_df["cve_id"].to_numpy(), n_splits=3)

    e3_res = evaluate_tier_cv_and_transfer(
        feat_fit.loc[:, list(e3_cols)].to_numpy(dtype=np.float64),
        y_fit,
        fit_df["label"].to_numpy(),
        fit_df["cve_id"].to_numpy(),
        feat_ass.loc[:, list(e3_cols)].to_numpy(dtype=np.float64),
        y_ass,
        family="nonlinear",
        kind="continuous",
        outer_folds=folds,
        seed=42,
    )
    e5_res = evaluate_tier_cv_and_transfer(
        feat_fit.loc[:, list(e5_cols)].to_numpy(dtype=np.float64),
        y_fit,
        fit_df["label"].to_numpy(),
        fit_df["cve_id"].to_numpy(),
        feat_ass.loc[:, list(e5_cols)].to_numpy(dtype=np.float64),
        y_ass,
        family="nonlinear",
        kind="continuous",
        outer_folds=folds,
        fixed_outer_params=e3_res["outer_params"],
        fixed_transfer_param=e3_res["transfer_param"],
        seed=42,
    )
    pl_1 = run_placebo_permutations(
        feat_fit, y_fit, fit_df["label"].to_numpy(), fit_df["cve_id"].to_numpy(),
        feat_ass, y_ass, e5_cols, e5_res,
        family="nonlinear", kind="continuous", primary_metric="rmse", higher_is_better=False,
        outer_folds=folds, n_permutations=6, seed=42, n_jobs=1,
        fixed_outer_params=e3_res["outer_params"],
        fixed_transfer_param=e3_res["transfer_param"],
    )
    pl_2 = run_placebo_permutations(
        feat_fit, y_fit, fit_df["label"].to_numpy(), fit_df["cve_id"].to_numpy(),
        feat_ass, y_ass, e5_cols, e5_res,
        family="nonlinear", kind="continuous", primary_metric="rmse", higher_is_better=False,
        outer_folds=folds, n_permutations=6, seed=42, n_jobs=2,
        fixed_outer_params=e3_res["outer_params"],
        fixed_transfer_param=e3_res["transfer_param"],
    )
    # Parallel execution must be bit-for-bit deterministic with single-worker execution
    assert np.isclose(pl_1["fusion_fit_oof"]["e6_mean"], pl_2["fusion_fit_oof"]["e6_mean"], atol=1e-12)
    assert np.isclose(pl_1["pilot_assess"]["e6_mean"], pl_2["pilot_assess"]["e6_mean"], atol=1e-12)
    # Under symmetric E3-locked per-fold capacity on random-noise diagnostics, zero outer-fold leakage shift
    assert abs(pl_1["fusion_fit_oof"]["delta_e5_minus_e6_mean"]) < 0.05


def test_holm_bonferroni_and_cluster_bootstrap_math():
    adj = holm_bonferroni([0.04, 0.01, 0.20, 0.03])
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotonic max=0.09), 0.20 (*1=0.20)
    assert np.allclose(adj, [0.09, 0.04, 0.20, 0.09])

    # Clear cluster-consistent improvement in RMSE (lower is better)
    rng = np.random.default_rng(0)
    n = 200
    clusters = np.repeat(np.arange(20), 10)
    y = rng.random(n)
    pred_bad = y + rng.normal(0, 0.35, n)
    pred_good = y + rng.normal(0, 0.05, n)
    res = paired_cluster_bootstrap(
        y, pred_bad, pred_good, clusters, metric_callable("rmse"), n_boot=300, seed=42, metric_name="rmse"
    )
    assert res["delta"] < 0.0
    assert res["ci95_hi"] < 0.0
    assert res["p_two_sided"] < 0.02
    assert res["n_clusters"] == 20

    # Verify exact machine-precision agreement between vectorized cluster bootstrap and explicit loop
    yb = (y > 0.7).astype(int)
    p1 = np.clip(0.3 + 0.4 * yb + rng.normal(0, 0.2, n), 0.01, 0.99)
    p2 = np.clip(0.2 + 0.6 * yb + rng.normal(0, 0.15, n), 0.01, 0.99)
    # Introduce deliberate score ties to test tie-handling equivalence
    p1[:10] = 0.5
    p2[:10] = 0.5
    for mname, yt, a_arr, b_arr in [
        ("rmse", y, pred_bad, pred_good),
        ("brier", yb, p1, p2),
        ("auprc", yb, p1, p2),
        ("auroc", yb, p1, p2),
    ]:
        fast = paired_cluster_bootstrap(yt, a_arr, b_arr, clusters, metric_callable(mname), n_boot=60, seed=99, metric_name=mname)
        slow = paired_cluster_bootstrap(yt, a_arr, b_arr, clusters, metric_callable(mname), n_boot=60, seed=99, metric_name=None)
        assert np.isclose(fast["delta"], slow["delta"], atol=1e-10)
        assert np.isclose(fast["ci95_lo"], slow["ci95_lo"], atol=1e-10)
        assert np.isclose(fast["ci95_hi"], slow["ci95_hi"], atol=1e-10)
        assert np.isclose(fast["p_two_sided"], slow["p_two_sided"], atol=1e-10)


def test_error_targets_include_threshold_free_and_frozen_threshold_targets():
    df = _synthetic_reliability_df(50)
    thr = {
        "branches": {
            "semantic": {"primary_thresholds": {"best_f1": 0.225, "high_recall_80": 0.0366}},
            "structural": {"primary_thresholds": {"best_f1": 0.1502, "high_recall_80": 0.0438}},
        }
    }
    t = build_error_targets(df, branch="semantic", thresholds_payload=thr)
    assert set(t.keys()) == {"brier_err", "nll_err", "y_err_best_f1", "y_fn_best_f1", "y_err_high_recall_80"}
    assert t["brier_err"]["priority"] == "primary" and t["nll_err"]["priority"] == "primary"
    assert (t["brier_err"]["values"] >= 0.0).all() and (t["brier_err"]["values"] <= 1.0).all()
    assert (t["nll_err"]["values"] >= 0.0).all()


def test_exported_reliability_study_artifacts_respect_protocol_and_verify_provenance():
    summary_path = EV_DIR / "reliability_study_summary.json"
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["test_rows_used"] == 0
    assert summary["cohorts"]["fusion_fit"]["n"] == 1521
    assert summary["cohorts"]["pilot_assess"]["n"] == 1523
    assert summary["inference_config"]["n_boot"] == 2000
    assert summary["inference_config"]["n_perm_placebo"] == 200
    assert summary["inference_config"]["bootstrap_p_sidedness"] == "two_sided_locked"

    ok, errs = verify_provenance_block(
        summary["provenance"],
        artifact_paths={
            "reliability_study_metrics_csv": EV_DIR / "reliability_study_metrics.csv",
            "reliability_study_comparisons_csv": EV_DIR / "reliability_study_comparisons.csv",
            "reliability_study_placebo_csv": EV_DIR / "reliability_study_placebo.csv",
        },
    )
    assert ok, f"Incremental reliability provenance verification failed: {errs}"

    comp = pd.read_csv(EV_DIR / "reliability_study_comparisons.csv")
    assert set(comp["study_role"].unique()) == {"confirmatory", "exploratory"}
    assert "repo_ci95_lo" in comp.columns and "p_holm_primary_family" in comp.columns
