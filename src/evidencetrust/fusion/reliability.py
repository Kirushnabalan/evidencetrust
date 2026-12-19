from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evidencetrust.utils.cache import verify_frozen_manifest

EPS = 1e-7
SEED_DEFAULT = 42

APPLICABILITY_MASK_COLS: tuple[str, ...] = (
    "d1_call_ok",
    "d1_sink_ok",
    "d2_defuse_ok",
    "d2_sink_defuse_ok",
    "d3_stmt_ok",
    "d4_ok",
    "d4_critical_ok",
)

COMPLEXITY_COLS: tuple[str, ...] = (
    "n_tokens",
    "truncated_num",
    "n_nodes_ref",
    "n_nodes_kept",
    "node_truncated_num",
    "n_edges_ref",
    "n_edges_kept",
    "graph_valid_num",
)

LEGACY_DIAG_COLS: tuple[str, ...] = (
    "d1_raw",
    "d1_legacy_regex",
    "d2_legacy_identifier",
    "d3_raw",
    "d4",
)

REVISED_D1_COLS: tuple[str, ...] = ("d1_call_complete", "d1_sink_complete", "n_omitted_sinks")
REVISED_D2_COLS: tuple[str, ...] = ("d2_defuse", "d2_sink_defuse")
REVISED_D3_COLS: tuple[str, ...] = ("d3_extract", "d3_convert")
REVISED_D4_COLS: tuple[str, ...] = ("d4", "d4_critical")

REVISED_DIAG_COLS: tuple[str, ...] = (
    *REVISED_D1_COLS,
    *REVISED_D2_COLS,
    *REVISED_D3_COLS,
    *REVISED_D4_COLS,
)

# Maps each revised diagnostic to its applicability mask column.
REVISED_DIAG_MASK_MAP: dict[str, str | None] = {
    "d1_call_complete": "d1_call_ok",
    "d1_sink_complete": "d1_sink_ok",
    "n_omitted_sinks": "d1_sink_ok",
    "d2_defuse": "d2_defuse_ok",
    "d2_sink_defuse": "d2_sink_defuse_ok",
    "d3_extract": "d3_stmt_ok",
    "d3_convert": "d3_stmt_ok",
    "d4": "d4_ok",
    "d4_critical": "d4_critical_ok",
}

LINEAR_RIDGE_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
LINEAR_LOGIT_CS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
NONLINEAR_HGB_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 2, "l2_regularization": 1.0},
    {"max_depth": 2, "l2_regularization": 10.0},
    {"max_depth": 3, "l2_regularization": 1.0},
    {"max_depth": 3, "l2_regularization": 10.0},
)


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), EPS, 1.0 - EPS)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def _bernoulli_jsd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), EPS, 1.0 - EPS)
    qc = np.clip(q.astype(np.float64), EPS, 1.0 - EPS)
    m = 0.5 * (pc + qc)
    kl_pm = pc * np.log(pc / m) + (1.0 - pc) * np.log((1.0 - pc) / (1.0 - m))
    kl_qm = qc * np.log(qc / m) + (1.0 - qc) * np.log((1.0 - qc) / (1.0 - m))
    return np.maximum(0.0, 0.5 * (kl_pm + kl_qm))


def load_reliability_dev_frame(cfg: Mapping[str, Any], repo_root: Path) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Path]]:
    """Load strictly verified development tables for incremental reliability analysis, refusing locked test rows."""
    P = cfg["abs"]
    exp_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))
    splits_dir = Path(P["splits_dir"])
    pilot_path = exp_dir / "pilot_cohort.csv"
    cal_path = exp_dir / "calibrated_branches.parquet"
    d1_path = exp_dir / "d1_pilot.parquet"
    d2_path = exp_dir / "d2_pilot.parquet"
    d3_path = exp_dir / "d3_pilot.parquet"
    d4_path = exp_dir / "d4_pilot.parquet"
    thr_path = repo_root / "docs" / "evidence" / "thresholds.json"

    manifest = verify_frozen_manifest(
        splits_dir,
        required_files={
            "clean_parquet": P["clean"],
            "pilot_cohort_csv": pilot_path,
        },
    )

    cb = pd.read_parquet(cal_path)
    pc = pd.read_csv(pilot_path, usecols=["uid", "split", "dev_role", "label", "cve_id", "repo", "n_tokens", "graph_valid", "n_nodes_ref", "n_nodes_kept"])
    d1 = pd.read_parquet(
        d1_path,
        columns=[
            "uid", "split", "dev_role", "label",
            "d1_raw", "d1_legacy_regex", "d1_call_complete", "d1_call_state",
            "d1_sink_complete", "d1_sink_state", "n_omitted_sinks",
        ],
    )
    d2 = pd.read_parquet(
        d2_path,
        columns=[
            "uid", "split", "dev_role", "label",
            "d2_legacy_identifier", "d2_defuse", "d2_defuse_state",
            "d2_sink_defuse", "d2_sink_defuse_state",
        ],
    )
    d3 = pd.read_parquet(
        d3_path,
        columns=[
            "uid", "split", "dev_role", "label",
            "d3_raw", "d3_extract", "d3_convert", "d3_stmt_state",
        ],
    )
    d4 = pd.read_parquet(
        d4_path,
        columns=[
            "uid", "split", "dev_role", "label",
            "n_edges_ref", "n_edges_kept", "d4", "d4_state",
            "d4_critical", "d4_critical_state",
        ],
    )

    # Hard protocol check: zero locked test rows anywhere in incremental reliability inputs
    for name, frame in [("calibrated_branches", cb), ("pilot_cohort", pc), ("d1", d1), ("d2", d2), ("d3", d3), ("d4", d4)]:
        if (frame["split"] == "test").any():
            raise ValueError(f"Locked test rows detected in {name}; refusing incremental reliability execution.")
        if not frame["uid"].is_unique:
            raise ValueError(f"Duplicate UIDs detected in {name}.")

    # Strict canonical metadata join
    df = cb.copy()
    for name, other, cols in [
        ("pilot_cohort", pc, ["n_tokens", "graph_valid", "n_nodes_ref", "n_nodes_kept"]),
        ("d1", d1, ["d1_raw", "d1_legacy_regex", "d1_call_complete", "d1_call_state", "d1_sink_complete", "d1_sink_state", "n_omitted_sinks"]),
        ("d2", d2, ["d2_legacy_identifier", "d2_defuse", "d2_defuse_state", "d2_sink_defuse", "d2_sink_defuse_state"]),
        ("d3", d3, ["d3_raw", "d3_extract", "d3_convert", "d3_stmt_state"]),
        ("d4", d4, ["n_edges_ref", "n_edges_kept", "d4", "d4_state", "d4_critical", "d4_critical_state"]),
    ]:
        merged = df[["uid", "split", "dev_role", "label"]].merge(
            other[["uid", "split", "dev_role", "label", *cols]],
            on="uid",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_rhs"),
        )
        if len(merged) != len(df):
            raise ValueError(f"UID alignment mismatch joining {name}: {len(merged)} != {len(df)}")
        for meta_col in ("split", "dev_role", "label"):
            if not (merged[meta_col].to_numpy() == merged[f"{meta_col}_rhs"].to_numpy()).all():
                raise ValueError(f"Metadata mismatch on {meta_col} when joining {name}")
        for col in cols:
            df[col] = merged[col].to_numpy()

    # Keep only the two pre-registered development roles (strict exclusion of base_train, select, calibrate_tune)
    reliability_df = df[df["dev_role"].isin(["fusion_fit", "pilot_assess"])].reset_index(drop=True)
    if (reliability_df["split"] == "test").any():
        raise ValueError("Locked test rows entered incremental reliability frame.")

    input_paths = {
        "pilot_cohort_csv": pilot_path,
        "calibrated_branches_parquet": cal_path,
        "d1_pilot_parquet": d1_path,
        "d2_pilot_parquet": d2_path,
        "d3_pilot_parquet": d3_path,
        "d4_pilot_parquet": d4_path,
        "thresholds_json": thr_path,
    }
    return reliability_df, manifest, input_paths


def build_feature_frame(df: pd.DataFrame, branch: str) -> tuple[pd.DataFrame, dict[str, tuple[str, ...]]]:
    """Construct pre-registered incremental reliability feature columns and tier-to-column mapping for a branch."""
    if branch not in ("semantic", "structural"):
        raise ValueError(f"Unsupported branch: {branch}")

    p_sem = np.clip(df["prob_sem_cal"].to_numpy(dtype=np.float64), EPS, 1.0 - EPS)
    p_str = np.clip(df["prob_str_cal"].to_numpy(dtype=np.float64), EPS, 1.0 - EPS)
    z_sem = df["logit_sem"].to_numpy(dtype=np.float64)
    z_str = df["logit_str"].to_numpy(dtype=np.float64)
    p_branch = p_sem if branch == "semantic" else p_str

    feat = pd.DataFrame(index=df.index)
    # E1: Calibrated branch confidence
    feat["prob_cal"] = p_branch
    feat["margin"] = np.abs(p_branch - 0.5)
    feat["entropy"] = _binary_entropy(p_branch)

    # E2: Cross-branch disagreement
    feat["prob_abs_diff"] = np.abs(p_sem - p_str)
    feat["logit_diff"] = z_sem - z_str
    feat["logit_abs_diff"] = np.abs(z_sem - z_str)
    feat["js_div"] = _bernoulli_jsd(p_sem, p_str)

    # E3: Complexity controls + all 7 diagnostic applicability masks
    feat["n_tokens"] = df["n_tokens"].to_numpy(dtype=np.float64)
    feat["truncated_num"] = df["truncated"].astype(np.float64).to_numpy()
    feat["n_nodes_ref"] = df["n_nodes_ref"].to_numpy(dtype=np.float64)
    feat["n_nodes_kept"] = df["n_nodes_kept"].to_numpy(dtype=np.float64)
    feat["node_truncated_num"] = df["node_truncated"].astype(np.float64).to_numpy()
    feat["n_edges_ref"] = df["n_edges_ref"].to_numpy(dtype=np.float64)
    feat["n_edges_kept"] = df["n_edges_kept"].to_numpy(dtype=np.float64)
    feat["graph_valid_num"] = df["graph_valid"].astype(np.float64).to_numpy()

    feat["d1_call_ok"] = (df["d1_call_state"] == "ok").astype(np.float64).to_numpy()
    feat["d1_sink_ok"] = (df["d1_sink_state"] == "ok").astype(np.float64).to_numpy()
    feat["d2_defuse_ok"] = (df["d2_defuse_state"] == "ok").astype(np.float64).to_numpy()
    feat["d2_sink_defuse_ok"] = (df["d2_sink_defuse_state"] == "ok").astype(np.float64).to_numpy()
    feat["d3_stmt_ok"] = (df["d3_stmt_state"] == "ok").astype(np.float64).to_numpy()
    feat["d4_ok"] = (df["d4_state"] == "ok").astype(np.float64).to_numpy()
    feat["d4_critical_ok"] = (df["d4_critical_state"] == "ok").astype(np.float64).to_numpy()

    # Legacy D1-D4 (E4) and Revised AST D1-D4 (E5)
    for col in sorted(set(LEGACY_DIAG_COLS) | set(REVISED_DIAG_COLS)):
        feat[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)

    e1 = ("prob_cal", "margin", "entropy")
    e2 = (*e1, "prob_abs_diff", "logit_diff", "logit_abs_diff", "js_div")
    e3 = (*e2, *COMPLEXITY_COLS, *APPLICABILITY_MASK_COLS)
    e4 = (*e3, *LEGACY_DIAG_COLS)
    e5 = (*e3, *REVISED_DIAG_COLS)

    tiers: dict[str, tuple[str, ...]] = {
        "E1": e1,
        "E2": e2,
        "E3": e3,
        "E4": e4,
        "E5": e5,
        # E7 exploratory single-diagnostic additions & leave-one-diagnostic-out ablations
        "E7_add_D1": (*e3, *REVISED_D1_COLS),
        "E7_add_D2": (*e3, *REVISED_D2_COLS),
        "E7_add_D3": (*e3, *REVISED_D3_COLS),
        "E7_add_D4": (*e3, *REVISED_D4_COLS),
        "E7_drop_D1": (*e3, *REVISED_D2_COLS, *REVISED_D3_COLS, *REVISED_D4_COLS),
        "E7_drop_D2": (*e3, *REVISED_D1_COLS, *REVISED_D3_COLS, *REVISED_D4_COLS),
        "E7_drop_D3": (*e3, *REVISED_D1_COLS, *REVISED_D2_COLS, *REVISED_D4_COLS),
        "E7_drop_D4": (*e3, *REVISED_D1_COLS, *REVISED_D2_COLS, *REVISED_D3_COLS),
    }
    return feat, tiers


def build_error_targets(
    df: pd.DataFrame,
    branch: str,
    thresholds_payload: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build primary threshold-free proper-scoring error targets and secondary thresholded binary targets."""
    p_col = "prob_sem_cal" if branch == "semantic" else "prob_str_cal"
    p = np.clip(df[p_col].to_numpy(dtype=np.float64), EPS, 1.0 - EPS)
    y = df["label"].to_numpy(dtype=np.int64)

    thr_info = thresholds_payload["branches"][branch]["primary_thresholds"]
    thr_f1 = float(thr_info["best_f1"])
    thr_hr80 = float(thr_info["high_recall_80"])

    brier_err = (p - y) ** 2
    nll_err = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    yhat_f1 = (p >= thr_f1).astype(np.int64)
    yhat_hr80 = (p >= thr_hr80).astype(np.int64)

    return {
        "brier_err": {
            "values": brier_err,
            "kind": "continuous",
            "priority": "primary",
            "primary_metric": "rmse",
            "higher_is_better": False,
        },
        "nll_err": {
            "values": nll_err,
            "kind": "continuous",
            "priority": "primary",
            "primary_metric": "rmse",
            "higher_is_better": False,
        },
        "y_err_best_f1": {
            "values": (yhat_f1 != y).astype(np.int64),
            "kind": "binary",
            "priority": "secondary",
            "primary_metric": "auprc",
            "higher_is_better": True,
            "threshold": thr_f1,
        },
        "y_fn_best_f1": {
            "values": ((y == 1) & (yhat_f1 == 0)).astype(np.int64),
            "kind": "binary",
            "priority": "secondary",
            "primary_metric": "auprc",
            "higher_is_better": True,
            "threshold": thr_f1,
        },
        "y_err_high_recall_80": {
            "values": (yhat_hr80 != y).astype(np.int64),
            "kind": "binary",
            "priority": "secondary",
            "primary_metric": "auprc",
            "higher_is_better": True,
            "threshold": thr_hr80,
        },
    }


def make_cve_folds(labels: np.ndarray, cve_groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic CVE-grouped folds stratified on vulnerability label."""
    cv = StratifiedGroupKFold(n_splits=n_splits)
    return list(cv.split(np.zeros(len(labels)), labels, groups=cve_groups))


def _build_estimator(family: str, kind: str, param: Any, seed: int = SEED_DEFAULT) -> Any:
    if family == "linear":
        if kind == "continuous":
            return Pipeline([
                ("impute", SimpleImputer(strategy="mean")),
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=float(param))),
            ])
        return Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=float(param), max_iter=1000, solver="lbfgs", random_state=seed)),
        ])
    if family == "nonlinear":
        if kind == "continuous":
            return HistGradientBoostingRegressor(
                max_iter=60,
                learning_rate=0.05,
                max_depth=int(param["max_depth"]),
                min_samples_leaf=20,
                l2_regularization=float(param["l2_regularization"]),
                random_state=seed,
            )
        return HistGradientBoostingClassifier(
            max_iter=60,
            learning_rate=0.05,
            max_depth=int(param["max_depth"]),
            min_samples_leaf=20,
            l2_regularization=float(param["l2_regularization"]),
            random_state=seed,
        )
    raise ValueError(f"Unsupported model family: {family}")


def _param_grid(family: str, kind: str) -> Sequence[Any]:
    if family == "linear":
        return LINEAR_RIDGE_ALPHAS if kind == "continuous" else LINEAR_LOGIT_CS
    if family == "nonlinear":
        return NONLINEAR_HGB_GRID
    raise ValueError(f"Unsupported model family: {family}")


def _predict_score(est: Any, X: np.ndarray, kind: str) -> np.ndarray:
    if kind == "continuous":
        return np.asarray(est.predict(X), dtype=np.float64)
    proba = est.predict_proba(X)
    if proba.shape[1] == 2:
        return np.asarray(proba[:, 1], dtype=np.float64)
    # Single-class guard
    cls = int(est.classes_[0])
    return np.full(len(X), 1.0 if cls == 1 else 0.0, dtype=np.float64)


def _selection_score(y_true: np.ndarray, pred: np.ndarray, kind: str) -> float:
    """Higher-is-better inner CV selection objective (-RMSE for continuous, AUPRC for binary)."""
    if kind == "continuous":
        return -float(np.sqrt(np.mean((y_true - pred) ** 2)))
    if len(np.unique(y_true)) < 2:
        return -float(np.mean((y_true - pred) ** 2))
    return float(average_precision_score(y_true, pred))


def _ridge_prepare_train_val(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy equivalent of `SimpleImputer(strategy='mean') + StandardScaler()` fit on X_tr."""
    means = np.nanmean(X_tr, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, means)
    Xv = np.where(np.isfinite(X_va), X_va, means)
    stds = np.std(Xt, axis=0)
    # Match sklearn StandardScaler._handle_zeros_in_scale floating-point tolerance on constant columns
    scale_tol = 10.0 * np.finfo(np.float64).eps
    constant_mask = stds <= scale_tol * np.maximum(1.0, np.abs(means))
    stds_safe = np.where(constant_mask, 1.0, stds)
    Xt_scaled = np.where(constant_mask, 0.0, (Xt - means) / stds_safe)
    Xv_scaled = (Xv - means) / stds_safe
    return Xt_scaled, Xv_scaled


def _ridge_fit_predict_grid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    alphas: Sequence[float],
) -> dict[float, np.ndarray]:
    """Closed-form standardized Ridge predictions matching sklearn Pipeline(SimpleImputer, StandardScaler, Ridge)."""
    Xt, Xv = _ridge_prepare_train_val(X_tr, X_va)
    y_mean = float(np.mean(y_tr))
    yc = y_tr - y_mean
    d = Xt.shape[1]
    xtx = Xt.T @ Xt
    xty = Xt.T @ yc
    eye = np.eye(d, dtype=np.float64)
    out: dict[float, np.ndarray] = {}
    for a in alphas:
        coef = np.linalg.solve(xtx + float(a) * eye, xty)
        out[float(a)] = y_mean + Xv @ coef
    return out


def select_best_param_cve_cv(
    X: np.ndarray,
    y: np.ndarray,
    strat_labels: np.ndarray,
    cve_groups: np.ndarray,
    family: str,
    kind: str,
    n_splits: int = 3,
    seed: int = SEED_DEFAULT,
) -> Any:
    """Select regularization hyperparameter strictly inside training data via CVE-grouped CV."""
    grid = _param_grid(family, kind)
    uniq_groups = np.unique(cve_groups)
    k = min(n_splits, len(uniq_groups))
    if k < 2:
        return grid[0]
    folds = make_cve_folds(strat_labels, cve_groups, n_splits=k)

    # Exact closed-form vectorized path for linear Ridge (bit-equivalent to sklearn Ridge)
    if family == "linear" and kind == "continuous":
        alphas = [float(a) for a in grid]
        oofs = {a: np.empty(len(y), dtype=np.float64) for a in alphas}
        for tr_i, va_i in folds:
            preds = _ridge_fit_predict_grid(X[tr_i], y[tr_i], X[va_i], alphas)
            for a in alphas:
                oofs[a][va_i] = preds[a]
        best_param = alphas[0]
        best_score = -math.inf
        for a in alphas:
            sc = _selection_score(y, oofs[a], kind)
            if sc > best_score:
                best_score = sc
                best_param = a
        return best_param

    # Fast exact path for linear LogisticRegression: pre-impute & pre-scale each fold once
    if family == "linear" and kind == "binary":
        cs = [float(c) for c in grid]
        oofs = {c: np.empty(len(y), dtype=np.float64) for c in cs}
        for tr_i, va_i in folds:
            Xt, Xv = _ridge_prepare_train_val(X[tr_i], X[va_i])
            y_tr = y[tr_i]
            for c in cs:
                clf = LogisticRegression(C=c, max_iter=1000, solver="lbfgs", random_state=seed)
                clf.fit(Xt, y_tr)
                oofs[c][va_i] = _predict_score(clf, Xv, kind)
        best_param = cs[0]
        best_score = -math.inf
        for c in cs:
            sc = _selection_score(y, oofs[c], kind)
            if sc > best_score:
                best_score = sc
                best_param = c
        return best_param

    best_param = grid[0]
    best_score = -math.inf
    for param in grid:
        oof = np.empty(len(y), dtype=np.float64)
        for tr_i, va_i in folds:
            est = _build_estimator(family, kind, param, seed=seed)
            est.fit(X[tr_i], y[tr_i])
            oof[va_i] = _predict_score(est, X[va_i], kind)
        sc = _selection_score(y, oof, kind)
        if sc > best_score:
            best_score = sc
            best_param = param
    return best_param


def evaluate_predictions(
    y_true: np.ndarray,
    pred: np.ndarray,
    kind: str,
    top10_cutoff: float | None = None,
) -> dict[str, float]:
    """Compute exact pre-registered metrics for continuous proper-error or binary error predictions."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    if kind == "continuous":
        rmse = float(np.sqrt(np.mean((y_arr - p_arr) ** 2)))
        mae = float(np.mean(np.abs(y_arr - p_arr)))
        r2 = float(r2_score(y_arr, p_arr)) if np.var(y_arr) > 0 else float("nan")
        rho_val = spearmanr(y_arr, p_arr).statistic
        rho = float(rho_val) if np.isfinite(rho_val) else 0.0
        cutoff = float(np.quantile(y_arr, 0.90)) if top10_cutoff is None else float(top10_cutoff)
        y_top = (y_arr >= cutoff).astype(np.int64)
        top10_auprc = float(average_precision_score(y_top, p_arr)) if len(np.unique(y_top)) == 2 else float("nan")
        return {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "spearman_rho": rho,
            "top10_auprc": top10_auprc,
        }
    y_bin = y_arr.astype(np.int64)
    p_clip = np.clip(p_arr, 0.0, 1.0)
    auprc = float(average_precision_score(y_bin, p_clip)) if len(np.unique(y_bin)) == 2 else float("nan")
    auroc = float(roc_auc_score(y_bin, p_clip)) if len(np.unique(y_bin)) == 2 else float("nan")
    brier = float(brier_score_loss(y_bin, p_clip))
    return {
        "auprc": auprc,
        "auroc": auroc,
        "brier": brier,
    }


def evaluate_tier_cv_and_transfer(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    labels_fit: np.ndarray,
    cves_fit: np.ndarray,
    X_assess: np.ndarray,
    y_assess: np.ndarray,
    family: str,
    kind: str,
    outer_folds: Sequence[tuple[np.ndarray, np.ndarray]],
    fixed_param: Any | None = None,
    fixed_outer_params: Sequence[Any] | None = None,
    fixed_transfer_param: Any | None = None,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """Run nested CVE-grouped OOF evaluation on `fusion_fit` and single-shot transfer to `pilot_assess`.

    When `fixed_outer_params` (length == `len(outer_folds)`) and `fixed_transfer_param` are supplied
    (e.g., frozen from the D1-D4-free `E3` baseline), every outer fold uses its own leak-free
    inner-CV parameter strictly fit inside `tr_i`, preserving zero outer-fold leakage and exact
    exchangeability across `E3`, `E4`, `E5`, `E7`, and all `E6` permutations.
    """
    if fixed_outer_params is not None and len(fixed_outer_params) != len(outer_folds):
        raise ValueError("fixed_outer_params length must match outer_folds length")

    oof_pred = np.empty(len(y_fit), dtype=np.float64)
    outer_params: list[Any] = []
    for fold_idx, (tr_i, va_i) in enumerate(outer_folds):
        if fixed_outer_params is not None:
            param = fixed_outer_params[fold_idx]
        elif fixed_param is not None:
            param = fixed_param
        else:
            param = select_best_param_cve_cv(
                X_fit[tr_i], y_fit[tr_i], labels_fit[tr_i], cves_fit[tr_i],
                family=family, kind=kind, n_splits=3, seed=seed,
            )
        outer_params.append(param)
        if family == "linear" and kind == "continuous":
            oof_pred[va_i] = _ridge_fit_predict_grid(X_fit[tr_i], y_fit[tr_i], X_fit[va_i], [float(param)])[float(param)]
        else:
            est = _build_estimator(family, kind, param, seed=seed)
            est.fit(X_fit[tr_i], y_fit[tr_i])
            oof_pred[va_i] = _predict_score(est, X_fit[va_i], kind)

    if fixed_transfer_param is not None:
        transfer_param = fixed_transfer_param
    elif fixed_param is not None:
        transfer_param = fixed_param
    else:
        transfer_param = select_best_param_cve_cv(
            X_fit, y_fit, labels_fit, cves_fit,
            family=family, kind=kind, n_splits=5, seed=seed,
        )
    if family == "linear" and kind == "continuous":
        assess_pred = _ridge_fit_predict_grid(X_fit, y_fit, X_assess, [float(transfer_param)])[float(transfer_param)]
    else:
        est_full = _build_estimator(family, kind, transfer_param, seed=seed)
        est_full.fit(X_fit, y_fit)
        assess_pred = _predict_score(est_full, X_assess, kind)

    top10_cutoff = float(np.quantile(y_fit, 0.90)) if kind == "continuous" else None
    oof_metrics = evaluate_predictions(y_fit, oof_pred, kind=kind, top10_cutoff=top10_cutoff)
    assess_metrics = evaluate_predictions(y_assess, assess_pred, kind=kind, top10_cutoff=top10_cutoff)

    return {
        "oof_pred": oof_pred,
        "assess_pred": assess_pred,
        "oof_metrics": oof_metrics,
        "assess_metrics": assess_metrics,
        "transfer_param": transfer_param,
        "outer_params": outer_params,
        "top10_cutoff": top10_cutoff,
    }


def permute_revised_diagnostics_within_applicable(
    feat_df: pd.DataFrame,
    cols: Sequence[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a copy of `feat_df[cols]` with revised D1-D4 permuted strictly within applicable rows.

    All E3 confidence, disagreement, complexity, and applicability-mask columns remain bit-for-bit
    identical, and non-applicable rows keep their exact NaN values.
    """
    sub = feat_df.loc[:, list(cols)].copy()
    for diag_col in REVISED_DIAG_COLS:
        if diag_col not in sub.columns:
            continue
        vals = sub[diag_col].to_numpy(dtype=np.float64, copy=True)
        mask_col = REVISED_DIAG_MASK_MAP.get(diag_col)
        if mask_col is not None and mask_col in feat_df.columns:
            valid_idx = np.flatnonzero((feat_df[mask_col].to_numpy() == 1.0) & np.isfinite(vals))
        else:
            valid_idx = np.flatnonzero(np.isfinite(vals))
        if len(valid_idx) > 1:
            vals[valid_idx] = vals[rng.permutation(valid_idx)]
        sub[diag_col] = vals
    return sub.to_numpy(dtype=np.float64)


def _init_placebo_worker(omp_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _run_single_placebo_perm(task: tuple[Any, ...]) -> tuple[float, float]:
    (
        perm_seed,
        feat_fit,
        y_fit,
        labels_fit,
        cves_fit,
        feat_assess,
        y_assess,
        e5_cols,
        family,
        kind,
        primary_metric,
        outer_folds,
        fixed_outer_params,
        fixed_transfer_param,
        model_seed,
    ) = task
    rng = np.random.default_rng(perm_seed)
    X_fit_perm = permute_revised_diagnostics_within_applicable(feat_fit, e5_cols, rng)
    X_ass_perm = permute_revised_diagnostics_within_applicable(feat_assess, e5_cols, rng)
    res_k = evaluate_tier_cv_and_transfer(
        X_fit_perm, y_fit, labels_fit, cves_fit,
        X_ass_perm, y_assess,
        family=family, kind=kind,
        outer_folds=outer_folds,
        fixed_outer_params=fixed_outer_params,
        fixed_transfer_param=fixed_transfer_param,
        seed=model_seed,
    )
    return float(res_k["oof_metrics"][primary_metric]), float(res_k["assess_metrics"][primary_metric])


def run_placebo_permutations(
    feat_fit: pd.DataFrame,
    y_fit: np.ndarray,
    labels_fit: np.ndarray,
    cves_fit: np.ndarray,
    feat_assess: pd.DataFrame,
    y_assess: np.ndarray,
    e5_cols: Sequence[str],
    e5_res: Mapping[str, Any],
    family: str,
    kind: str,
    primary_metric: str,
    higher_is_better: bool,
    outer_folds: Sequence[tuple[np.ndarray, np.ndarray]],
    n_permutations: int = 200,
    seed: int = SEED_DEFAULT,
    n_jobs: int = 1,
    fixed_outer_params: Sequence[Any] | None = None,
    fixed_transfer_param: Any | None = None,
) -> dict[str, Any]:
    """Run fully symmetric capacity-matched E6 shuffled-diagnostic placebo (N=200 perms) with locked two-sided p-value."""
    child_seeds = np.random.SeedSequence(seed).spawn(n_permutations)
    tasks = [
        (
            child_seeds[k],
            feat_fit,
            y_fit,
            labels_fit,
            cves_fit,
            feat_assess,
            y_assess,
            tuple(e5_cols),
            family,
            kind,
            primary_metric,
            tuple(outer_folds),
            tuple(fixed_outer_params) if fixed_outer_params is not None else None,
            fixed_transfer_param,
            seed,
        )
        for k in range(n_permutations)
    ]

    workers = max(1, min(int(n_jobs), n_permutations))
    if workers > 1:
        omp_per_worker = max(1, (os.cpu_count() or 2) // workers)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_placebo_worker,
            initargs=(omp_per_worker,),
        ) as ex:
            results = list(ex.map(_run_single_placebo_perm, tasks))
    else:
        results = [_run_single_placebo_perm(t) for t in tasks]

    oof_scores = np.array([r[0] for r in results], dtype=np.float64)
    assess_scores = np.array([r[1] for r in results], dtype=np.float64)

    def _summarize(obs: float, perms: np.ndarray) -> dict[str, float]:
        mean_p = float(np.mean(perms))
        sd_p = float(np.std(perms, ddof=1)) if len(perms) > 1 else 0.0
        lo, hi = np.quantile(perms, [0.025, 0.975])
        # Locked two-sided empirical permutation p-value centered at placebo mean
        p_two_sided = float((1 + np.sum(np.abs(perms - mean_p) >= abs(obs - mean_p))) / (len(perms) + 1))
        if higher_is_better:
            delta_vs_placebo = float(obs - mean_p)
            pct_beaten = float(np.mean(obs > perms))
        else:
            # Improvement is negative for RMSE (lower is better), keep signed delta (obs - mean_p)
            delta_vs_placebo = float(obs - mean_p)
            pct_beaten = float(np.mean(obs < perms))
        return {
            "e5_obs": float(obs),
            "e6_mean": mean_p,
            "e6_sd": sd_p,
            "e6_ci95_lo": float(lo),
            "e6_ci95_hi": float(hi),
            "delta_e5_minus_e6_mean": delta_vs_placebo,
            "pct_placebo_beaten": pct_beaten,
            "p_two_sided": p_two_sided,
        }

    return {
        "n_permutations": int(n_permutations),
        "fusion_fit_oof": _summarize(e5_res["oof_metrics"][primary_metric], oof_scores),
        "pilot_assess": _summarize(e5_res["assess_metrics"][primary_metric], assess_scores),
    }


def _cluster_boot_weights(clusters: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(cluster_inv_idx, W_boot, n_clusters)` where `W_boot[b, c]` is draw count of cluster `c`."""
    _, inv = np.unique(clusters, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    W = np.zeros((n_boot, n_clusters), dtype=np.float64)
    np.add.at(W, (np.arange(n_boot)[:, None], draws), 1.0)
    return inv, W, n_clusters


def _vectorized_rank_metric_boot(
    y_bin: np.ndarray,
    scores: np.ndarray,
    inv: np.ndarray,
    W: np.ndarray,
    n_clusters: int,
    metric_name: str,
) -> np.ndarray:
    """Exact tie-aware vectorized AUPRC or AUROC across all bootstrap cluster weight vectors W."""
    uniq_s, s_inv = np.unique(scores, return_inverse=True)
    # Reverse so index 0 is highest score
    k_bins = len(uniq_s)
    desc_bin = (k_bins - 1) - s_inv

    pos_mat = np.zeros((n_clusters, k_bins), dtype=np.float64)
    neg_mat = np.zeros((n_clusters, k_bins), dtype=np.float64)
    pos_mask = y_bin == 1
    np.add.at(pos_mat, (inv[pos_mask], desc_bin[pos_mask]), 1.0)
    np.add.at(neg_mat, (inv[~pos_mask], desc_bin[~pos_mask]), 1.0)

    # Shape: (n_boot, k_bins)
    P = W @ pos_mat
    N = W @ neg_mat
    TP = np.cumsum(P, axis=1)
    FP = np.cumsum(N, axis=1)
    tot_pos = TP[:, -1]
    tot_neg = FP[:, -1]
    valid = (tot_pos > 0.0) & (tot_neg > 0.0)
    out = np.full(W.shape[0], np.nan, dtype=np.float64)
    if not np.any(valid):
        return out

    if metric_name in ("auprc", "top10_auprc"):
        denom = TP[valid] + FP[valid]
        prec = np.divide(TP[valid], denom, out=np.zeros_like(TP[valid]), where=denom > 0.0)
        d_rec = P[valid] / tot_pos[valid, None]
        out[valid] = np.sum(prec * d_rec, axis=1)
        return out

    if metric_name == "auroc":
        tp_v = TP[valid]
        tp_prev = np.concatenate([np.zeros((tp_v.shape[0], 1), dtype=np.float64), tp_v[:, :-1]], axis=1)
        out[valid] = np.sum(0.5 * (tp_prev + tp_v) * N[valid], axis=1) / (tot_pos[valid] * tot_neg[valid])
        return out

    raise ValueError(f"Unsupported vectorized rank metric: {metric_name}")


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    clusters: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = SEED_DEFAULT,
    metric_name: str | None = None,
    top10_cutoff: float | None = None,
) -> dict[str, float]:
    """Paired cluster bootstrap for delta = metric(B) - metric(A) with locked two-sided empirical p-value."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    cl = np.asarray(clusters)

    obs_a = float(metric_fn(y_arr, pa))
    obs_b = float(metric_fn(y_arr, pb))
    obs_delta = obs_b - obs_a

    # Exact vectorized sufficient-statistic / rank-matrix paths (bit-identical to cluster resampling)
    if metric_name in ("rmse", "brier", "r2", "auprc", "top10_auprc", "auroc"):
        inv, W, n_clusters = _cluster_boot_weights(cl, n_boot=n_boot, seed=seed)
        if metric_name in ("rmse", "brier"):
            if metric_name == "brier":
                ea = (y_arr - np.clip(pa, 0.0, 1.0)) ** 2
                eb = (y_arr - np.clip(pb, 0.0, 1.0)) ** 2
            else:
                ea = (y_arr - pa) ** 2
                eb = (y_arr - pb) ** 2
            sse_a = np.bincount(inv, weights=ea, minlength=n_clusters)
            sse_b = np.bincount(inv, weights=eb, minlength=n_clusters)
            cnt = np.bincount(inv, minlength=n_clusters).astype(np.float64)
            tot_n = W @ cnt
            ma = (W @ sse_a) / tot_n
            mb = (W @ sse_b) / tot_n
            if metric_name == "rmse":
                ma = np.sqrt(ma)
                mb = np.sqrt(mb)
            deltas_all = mb - ma
        elif metric_name == "r2":
            ea = (y_arr - pa) ** 2
            eb = (y_arr - pb) ** 2
            sse_a = np.bincount(inv, weights=ea, minlength=n_clusters)
            sse_b = np.bincount(inv, weights=eb, minlength=n_clusters)
            sum_y = np.bincount(inv, weights=y_arr, minlength=n_clusters)
            sum_y2 = np.bincount(inv, weights=y_arr ** 2, minlength=n_clusters)
            cnt = np.bincount(inv, minlength=n_clusters).astype(np.float64)
            tot_n = W @ cnt
            tot_y = W @ sum_y
            tot_y2 = W @ sum_y2
            sst = tot_y2 - (tot_y ** 2) / tot_n
            valid = sst > 1e-15
            deltas_all = np.full(n_boot, np.nan, dtype=np.float64)
            deltas_all[valid] = ((W[valid] @ sse_a) - (W[valid] @ sse_b)) / sst[valid]
        else:
            if metric_name == "top10_auprc":
                cut = float(np.quantile(y_arr, 0.90)) if top10_cutoff is None else float(top10_cutoff)
                y_bin = (y_arr >= cut).astype(np.int64)
                sa, sb = pa, pb
            else:
                y_bin = y_arr.astype(np.int64)
                sa, sb = np.clip(pa, 0.0, 1.0), np.clip(pb, 0.0, 1.0)
            ma = _vectorized_rank_metric_boot(y_bin, sa, inv, W, n_clusters, metric_name)
            mb = _vectorized_rank_metric_boot(y_bin, sb, inv, W, n_clusters, metric_name)
            deltas_all = mb - ma

        valid_deltas = deltas_all[np.isfinite(deltas_all)]
        valid_count = int(len(valid_deltas))
    else:
        uniq_clusters = np.unique(cl)
        cluster_indices = [np.flatnonzero(cl == c) for c in uniq_clusters]
        n_clusters = len(cluster_indices)
        rng = np.random.default_rng(seed)
        deltas = np.empty(n_boot, dtype=np.float64)
        valid_count = 0
        for _ in range(n_boot):
            sampled = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([cluster_indices[i] for i in sampled])
            ma_val = metric_fn(y_arr[idx], pa[idx])
            mb_val = metric_fn(y_arr[idx], pb[idx])
            if np.isfinite(ma_val) and np.isfinite(mb_val):
                deltas[valid_count] = float(mb_val - ma_val)
                valid_count += 1
        valid_deltas = deltas[:valid_count]

    if valid_count < 10:
        return {
            "metric_a": obs_a,
            "metric_b": obs_b,
            "delta": obs_delta,
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_two_sided": float("nan"),
            "n_clusters": int(n_clusters),
            "n_valid_boot": int(valid_count),
        }

    lo, hi = np.quantile(valid_deltas, [0.025, 0.975])
    p_le = (1 + np.sum(valid_deltas <= 0.0)) / (valid_count + 1)
    p_ge = (1 + np.sum(valid_deltas >= 0.0)) / (valid_count + 1)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "metric_a": obs_a,
        "metric_b": obs_b,
        "delta": obs_delta,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_two_sided": p_two,
        "n_clusters": int(n_clusters),
        "n_valid_boot": int(valid_count),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error correction preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (math.inf if not np.isfinite(kv[1]) else kv[1]))
    adjusted = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        if not np.isfinite(pval):
            adjusted[orig_idx] = float("nan")
            continue
        adj = min(1.0, float(pval) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def metric_callable(metric_name: str, top10_cutoff: float | None = None) -> Callable[[np.ndarray, np.ndarray], float]:
    """Return a clean scalar metric function `(y_true, pred) -> float` for cluster bootstrapping."""
    if metric_name == "rmse":
        return lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
    if metric_name == "r2":
        return lambda y, p: float(r2_score(y, p)) if np.var(y) > 0 else float("nan")
    if metric_name == "spearman_rho":
        def _rho(y: np.ndarray, p: np.ndarray) -> float:
            val = spearmanr(y, p).statistic
            return float(val) if np.isfinite(val) else float("nan")
        return _rho
    if metric_name == "top10_auprc":
        def _t10(y: np.ndarray, p: np.ndarray) -> float:
            cut = float(np.quantile(y, 0.90)) if top10_cutoff is None else float(top10_cutoff)
            yt = (y >= cut).astype(np.int64)
            return float(average_precision_score(yt, p)) if len(np.unique(yt)) == 2 else float("nan")
        return _t10
    if metric_name == "auprc":
        return lambda y, p: float(average_precision_score(y.astype(np.int64), np.clip(p, 0.0, 1.0))) if len(np.unique(y.astype(np.int64))) == 2 else float("nan")
    if metric_name == "auroc":
        return lambda y, p: float(roc_auc_score(y.astype(np.int64), np.clip(p, 0.0, 1.0))) if len(np.unique(y.astype(np.int64))) == 2 else float("nan")
    if metric_name == "brier":
        return lambda y, p: float(brier_score_loss(y.astype(np.int64), np.clip(p, 0.0, 1.0)))
    raise ValueError(f"Unsupported metric_name: {metric_name}")
