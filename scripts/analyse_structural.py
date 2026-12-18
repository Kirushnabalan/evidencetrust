"""Analyse R-GCN structural validation predictions:
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evidencetrust.data.split import assign_val_parts, exclude_locked, make_groups
from evidencetrust.semantic.model import best_f1_threshold, eval_metrics
from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import build_provenance_record


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def _cluster_paired_bootstrap_ci(
    y_err: np.ndarray,
    score_base: np.ndarray,
    score_new: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """CVE-cluster paired bootstrap 95% CI for delta Error AUPRC and delta Error AUROC."""
    rng = np.random.default_rng(seed)
    uniq_groups = np.unique(groups)
    group_to_idx = {g: np.where(groups == g)[0] for g in uniq_groups}
    n_groups = len(uniq_groups)

    d_auprc, d_auroc = [], []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled])
        yb = y_err[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_auprc.append(average_precision_score(yb, score_new[idx]) - average_precision_score(yb, score_base[idx]))
        d_auroc.append(roc_auc_score(yb, score_new[idx]) - roc_auc_score(yb, score_base[idx]))

    ap_arr = np.asarray(d_auprc, dtype=float)
    roc_arr = np.asarray(d_auroc, dtype=float)
    raw_p = float((ap_arr <= 0).mean())
    return {
        "n_clusters": int(n_groups),
        "delta_auprc_mean": round(float(ap_arr.mean()), 4),
        "delta_auprc_95ci": [round(float(np.percentile(ap_arr, 2.5)), 4), round(float(np.percentile(ap_arr, 97.5)), 4)],
        "delta_auroc_mean": round(float(roc_arr.mean()), 4),
        "delta_auroc_95ci": [round(float(np.percentile(roc_arr, 2.5)), 4), round(float(np.percentile(roc_arr, 97.5)), 4)],
        "p_value_auprc_one_sided": f"<{1.0 / n_boot:.3f}" if raw_p == 0.0 else round(raw_p, 4),
    }


def _budget_error_precision(
    y_err: np.ndarray,
    score: np.ndarray,
    budgets: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict:
    """Of the top-k% functions flagged for review by `score`, how many are actual errors?"""
    n = len(y_err)
    total_err = max(1, int(y_err.sum()))
    order = np.argsort(-score, kind="mergesort")
    out = {}
    for b in budgets:
        k = max(1, int(round(n * b)))
        top_err = int(y_err[order[:k]].sum())
        out[f"{int(round(b * 100))}pct"] = {
            "n_reviewed": k,
            "errors_caught": top_err,
            "error_precision": round(top_err / k, 4),
            "error_recall": round(top_err / total_err, 4),
        }
    return out


def _safe_mean(series: pd.Series) -> float | None:
    clean = series.dropna()
    return round(float(clean.mean()), 4) if len(clean) else None


def _col_or_default(df: pd.DataFrame, col: str, default: float) -> tuple[np.ndarray, np.ndarray]:
    if col not in df.columns:
        n = len(df)
        return np.full(n, default, dtype=float), np.zeros(n, dtype=float)
    s = pd.to_numeric(df[col], errors="coerce")
    applicable = s.notna().to_numpy(dtype=float)
    vals = s.fillna(default).to_numpy(dtype=float)
    return vals, applicable


def analyse(preds_df: pd.DataFrame, sem_val_df: pd.DataFrame | None = None, n_boot: int = 1000) -> dict:
    """Analyse structural validation predictions (val split only, with val_part='select'/'report')."""
    val = preds_df[preds_df.split == "val"].reset_index(drop=True).copy()
    assert len(val) > 0, "empty val split"
    y = val["label"].to_numpy(dtype=int)
    p = val["prob_str"].to_numpy(dtype=float)
    trunc = val["node_truncated"].to_numpy(dtype=bool)

    sel = (val["val_part"] == "select").to_numpy()
    rep = (val["val_part"] == "report").to_numpy()
    thr = best_f1_threshold(y[sel], p[sel])
    perf = {
        "protocol": "threshold chosen on val/select; metrics reported on val/report (test locked)",
        "threshold": thr,
        "val_select": eval_metrics(y[sel], p[sel], truncated=trunc[sel], threshold=thr),
        "val_report": eval_metrics(y[rep], p[rep], truncated=trunc[rep], threshold=thr),
        "val_all": eval_metrics(y, p, truncated=trunc, threshold=thr),
    }

    pred = (p >= thr).astype(int)
    err = (pred != y).astype(int)

    # 1. Graph-size shortcut analysis
    rho_nodes_prob, _ = spearmanr(val["n_nodes_ref"], p)
    non_vul = y == 0
    fpr_short = float(pred[non_vul & (~trunc)].mean()) if (non_vul & (~trunc)).any() else 0.0
    fpr_trunc = float(pred[non_vul & trunc].mean()) if (non_vul & trunc).any() else 0.0

    # 2. D3 / D4 relationship with errors
    d3_conv, _ = _col_or_default(val, "d3_convert", 1.0)
    d4_vals = val["d4"].to_numpy(dtype=float)
    err_d3_full = float(err[d3_conv >= 0.9999].mean()) if (d3_conv >= 0.9999).any() else 0.0
    err_d3_lost = float(err[d3_conv < 0.9999].mean()) if (d3_conv < 0.9999).any() else 0.0
    err_d4_full = float(err[d4_vals >= 0.9999].mean()) if (d4_vals >= 0.9999).any() else 0.0
    err_d4_lost = float(err[d4_vals < 0.9999].mean()) if (d4_vals < 0.9999).any() else 0.0

    trunc_vul = val[trunc & (y == 1)]
    tp_mask = trunc_vul["prob_str"] >= thr
    fn_mask = ~tp_mask

    # 3. Exploratory structural H1 (matched capacity LogisticRegression, CVE-grouped CV + CVE-cluster bootstrap)
    conf = np.maximum(p, 1.0 - p)
    ent = _entropy(p)
    log_nodes = np.log1p(val["n_nodes_ref"].to_numpy(dtype=float))
    log_edges = np.log1p(val["n_edges_ref"].to_numpy(dtype=float))
    d3_raw = val["d3_raw"].to_numpy(dtype=float)
    d3_orig = val["d3"].to_numpy(dtype=float)
    d3_extract, _ = _col_or_default(val, "d3_extract", 1.0)
    d3_sink_stmt, d3_sink_app = _col_or_default(val, "d3_sink_stmt", 1.0)
    d4_crit, d4_crit_app = _col_or_default(val, "d4_critical", 1.0)
    log_unmapped = np.log1p(val["n_unmapped_sinks"].to_numpy(dtype=float)) if "n_unmapped_sinks" in val else np.zeros(len(val))

    X_conf = np.column_stack([p, conf, ent])
    X_size = np.column_stack([X_conf, log_nodes, log_edges])
    X_orig_diag = np.column_stack([X_size, d3_raw, d3_orig, d4_vals])
    X_imp_diag = np.column_stack([
        X_size, d3_extract, d3_conv, d3_sink_stmt, d3_sink_app, d4_crit, d4_crit_app, log_unmapped,
    ])

    groups = make_groups(val).to_numpy()
    n_splits = min(5, max(2, len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits=n_splits)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))

    s_conf = cross_val_predict(clf, X_conf, err, cv=cv, groups=groups, method="predict_proba")[:, 1]
    s_size = cross_val_predict(clf, X_size, err, cv=cv, groups=groups, method="predict_proba")[:, 1]
    s_orig = cross_val_predict(clf, X_orig_diag, err, cv=cv, groups=groups, method="predict_proba")[:, 1]
    s_imp = cross_val_predict(clf, X_imp_diag, err, cv=cv, groups=groups, method="predict_proba")[:, 1]

    ap_conf = float(average_precision_score(err, s_conf))
    ap_size = float(average_precision_score(err, s_size))
    ap_orig = float(average_precision_score(err, s_orig))
    ap_imp = float(average_precision_score(err, s_imp))

    out = {
        "performance": perf,
        "graph_size_shortcut_audit": {
            "spearman_nodes_vs_prob": round(float(rho_nodes_prob), 4),
            "vul_rate_non_truncated": round(float(y[~trunc].mean()), 4) if (~trunc).any() else 0.0,
            "vul_rate_truncated": round(float(y[trunc].mean()), 4) if trunc.any() else 0.0,
            "fpr_non_truncated": round(fpr_short, 4),
            "fpr_truncated": round(fpr_trunc, 4),
            "fpr_ratio_truncated_vs_non_truncated": round(fpr_trunc / max(1e-6, fpr_short), 2),
        },
        "diagnostics_vs_errors": {
            "error_rate_overall": round(float(err.mean()), 4),
            "n_errors_val": int(err.sum()),
            "error_rate_when_d3_convert_eq_1": round(err_d3_full, 4),
            "error_rate_when_d3_convert_lt_1": round(err_d3_lost, 4),
            "error_rate_ratio_d3_convert": round(err_d3_lost / max(1e-6, err_d3_full), 2),
            "error_rate_when_d4_eq_1": round(err_d4_full, 4),
            "error_rate_when_d4_lt_1": round(err_d4_lost, 4),
            "error_rate_ratio_d4": round(err_d4_lost / max(1e-6, err_d4_full), 2),
            "correct_predictions_mean": {
                "d3_raw": _safe_mean(val.loc[err == 0, "d3_raw"]),
                "d3": _safe_mean(val.loc[err == 0, "d3"]),
                "d3_convert": _safe_mean(val.loc[err == 0, "d3_convert"]) if "d3_convert" in val else None,
                "d3_sink_stmt": _safe_mean(val.loc[err == 0, "d3_sink_stmt"]) if "d3_sink_stmt" in val else None,
                "d4": _safe_mean(val.loc[err == 0, "d4"]),
                "d4_critical": _safe_mean(val.loc[err == 0, "d4_critical"]) if "d4_critical" in val else None,
            },
            "wrong_predictions_mean": {
                "d3_raw": _safe_mean(val.loc[err == 1, "d3_raw"]),
                "d3": _safe_mean(val.loc[err == 1, "d3"]),
                "d3_convert": _safe_mean(val.loc[err == 1, "d3_convert"]) if "d3_convert" in val else None,
                "d3_sink_stmt": _safe_mean(val.loc[err == 1, "d3_sink_stmt"]) if "d3_sink_stmt" in val else None,
                "d4": _safe_mean(val.loc[err == 1, "d4"]),
                "d4_critical": _safe_mean(val.loc[err == 1, "d4_critical"]) if "d4_critical" in val else None,
            },
            "truncated_vul_caught_vs_missed": {
                "n_truncated_vul": int(len(trunc_vul)),
                "caught_tp": int(tp_mask.sum()),
                "missed_fn": int(fn_mask.sum()),
            },
        },
        "h1_structural_signal_exploratory": {
            "evaluation_protocol": (
                f"{n_splits}-fold CVE-grouped StratifiedGroupKFold (matched-capacity LogisticRegression) "
                f"+ {n_boot}-iter CVE-cluster paired bootstrap"
            ),
            "confidence_only": {
                "error_auprc": round(ap_conf, 4),
                "error_auroc": round(float(roc_auc_score(err, s_conf)), 4),
                "budgets": _budget_error_precision(err, s_conf),
            },
            "confidence_plus_graph_size": {
                "error_auprc": round(ap_size, 4),
                "error_auroc": round(float(roc_auc_score(err, s_size)), 4),
                "budgets": _budget_error_precision(err, s_size),
            },
            "with_orig_d3_d4": {
                "error_auprc": round(ap_orig, 4),
                "error_auroc": round(float(roc_auc_score(err, s_orig)), 4),
                "budgets": _budget_error_precision(err, s_orig),
            },
            "with_improved_d3_d4": {
                "error_auprc": round(ap_imp, 4),
                "error_auroc": round(float(roc_auc_score(err, s_imp)), 4),
                "budgets": _budget_error_precision(err, s_imp),
            },
            "gain_orig_vs_size_auprc": round(ap_orig - ap_size, 4),
            "gain_improved_vs_size_auprc": round(ap_imp - ap_size, 4),
            "cluster_bootstrap_orig_vs_size": _cluster_paired_bootstrap_ci(err, s_size, s_orig, groups, n_boot=n_boot),
            "cluster_bootstrap_improved_vs_size": _cluster_paired_bootstrap_ci(err, s_size, s_imp, groups, n_boot=n_boot),
        },
    }

    # 4. Optional cross-branch complementarity preview on val/report
    if sem_val_df is not None and len(sem_val_df) > 0:
        sem_sub = sem_val_df[["uid", "prob_sem"]].copy()
        joined = val.merge(sem_sub, on="uid", how="inner", validate="one_to_one")
        j_sel = joined[joined.val_part == "select"]
        j_rep = joined[joined.val_part == "report"]
        if len(j_sel) > 0 and len(j_rep) > 0:
            thr_sem = best_f1_threshold(j_sel["label"].to_numpy(), j_sel["prob_sem"].to_numpy())
            y_r = j_rep["label"].to_numpy(dtype=int)
            p_sem_r = j_rep["prob_sem"].to_numpy(dtype=float)
            p_str_r = j_rep["prob_str"].to_numpy(dtype=float)
            p_avg_r = 0.5 * (p_sem_r + p_str_r)
            rho_branches, _ = spearmanr(p_sem_r, p_str_r)
            pred_sem_r = p_sem_r >= thr_sem
            pred_str_r = p_str_r >= thr
            vul_mask = y_r == 1
            n_vul = max(1, int(vul_mask.sum()))
            out["cross_branch_preview_val_report"] = {
                "n_val_report": int(len(j_rep)),
                "spearman_prob_sem_vs_str": round(float(rho_branches), 4),
                "mean_abs_disagreement": round(float(np.abs(p_sem_r - p_str_r).mean()), 4),
                "decision_disagreement_rate": round(float((pred_sem_r != pred_str_r).mean()), 4),
                "codebert_pr_auc": round(float(average_precision_score(y_r, p_sem_r)), 4),
                "rgcn_pr_auc": round(float(average_precision_score(y_r, p_str_r)), 4),
                "simple_average_pr_auc": round(float(average_precision_score(y_r, p_avg_r)), 4),
                "vul_caught_by_codebert": int((pred_sem_r & vul_mask).sum()),
                "vul_caught_by_rgcn": int((pred_str_r & vul_mask).sum()),
                "vul_caught_by_either": int(((pred_sem_r | pred_str_r) & vul_mask).sum()),
                "vul_caught_by_rgcn_only": int(((pred_str_r & (~pred_sem_r)) & vul_mask).sum()),
                "vul_total_val_report": int(vul_mask.sum()),
                "oracle_union_recall": round(float(((pred_sem_r | pred_str_r) & vul_mask).sum()) / n_vul, 4),
            }

    return out


def load_val_frame(P: dict, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load val structural predictions joined with latest D3/D4 inputs and select/report halves."""
    diag_cols = [
        "n_nodes_ref", "n_edges_ref", "node_truncated",
        "d3_raw", "d3", "d3_extract", "d3_convert", "d3_sink_stmt",
        "d4", "d4_critical", "n_unmapped_sinks",
    ]
    preds = exclude_locked(pd.read_parquet(P["structural_preds"]))
    val = preds[preds.split == "val"].drop(columns=[c for c in diag_cols + ["val_part"] if c in preds])

    str_in = Path(P["structural_inputs"])
    if str_in.exists():
        inp = pd.read_parquet(str_in, columns=["uid"] + diag_cols)
    else:
        avail = [c for c in diag_cols if c in preds.columns]
        inp = preds[["uid"] + avail]
    val = val.merge(inp, on="uid", how="left", validate="one_to_one")

    meta = pd.read_parquet(P["clean"], columns=["uid", "cve_id", "commit", "repo"])
    val = val.merge(meta, on="uid", how="left", validate="one_to_one").reset_index(drop=True)
    val["val_part"] = assign_val_parts(val, seed=seed).values

    sem_path = Path(P["semantic_preds"])
    sem_val = None
    if sem_path.exists():
        sem_df = exclude_locked(pd.read_parquet(sem_path, columns=["uid", "split", "prob_sem"]))
        sem_val = sem_df[sem_df.split == "val"].reset_index(drop=True)
    return val, sem_val


def main() -> None:
    drive_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    cfg = load_config("configs/data.yaml", drive_arg)
    P = cfg["abs"]
    repo_root = Path(__file__).resolve().parents[1]
    val, sem_val = load_val_frame(P, seed=cfg["split"]["seed"])
    res = analyse(val, sem_val_df=sem_val)
    manifest_p = Path(P["splits_dir"]) / "split_manifest.json"
    manifest_ver = json.loads(manifest_p.read_text(encoding="utf-8")).get("manifest_version") if manifest_p.is_file() else None
    res["provenance"] = build_provenance_record(
        script="scripts/analyse_structural.py",
        repo_root=repo_root,
        manifest_version=manifest_ver,
        split_manifest_path=manifest_p,
        inputs={"structural_preds": P["structural_preds"], "structural_inputs": P["structural_inputs"], "clean": P["clean"]},
        seed=int(cfg["split"]["seed"]),
    )
    out = Path(P["structural_report"]).with_name("structural_analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
