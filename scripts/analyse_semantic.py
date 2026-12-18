"""Analyse CodeBERT semantic validation predictions under CVE-grouped protocol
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
    raw_p = float((ap_arr <= 0).mean()) if len(ap_arr) else 1.0
    return {
        "n_clusters": int(n_groups),
        "delta_auprc_mean": round(float(ap_arr.mean()), 4) if len(ap_arr) else 0.0,
        "delta_auprc_95ci": [round(float(np.percentile(ap_arr, 2.5)), 4), round(float(np.percentile(ap_arr, 97.5)), 4)] if len(ap_arr) else [0.0, 0.0],
        "delta_auroc_mean": round(float(roc_arr.mean()), 4) if len(roc_arr) else 0.0,
        "delta_auroc_95ci": [round(float(np.percentile(roc_arr, 2.5)), 4), round(float(np.percentile(roc_arr, 97.5)), 4)] if len(roc_arr) else [0.0, 0.0],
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


def _col_or_default(df: pd.DataFrame, col: str, default: float) -> tuple[np.ndarray, np.ndarray]:
    if col not in df.columns:
        n = len(df)
        return np.full(n, default, dtype=float), np.zeros(n, dtype=float)
    s = pd.to_numeric(df[col], errors="coerce")
    applicable = s.notna().to_numpy(dtype=float)
    return s.fillna(default).to_numpy(dtype=float), applicable


def analyse(preds_df: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Analyse semantic val predictions using CVE-grouped CV and CVE-cluster bootstrap.

    Supports both the 4-role development protocol (`dev_role`: threshold from `calibrate_tune`,
    headline on `pilot_assess`) and the legacy `val_part` (`select`/`report`) interface.
    """
    val = preds_df[preds_df.split == "val"].reset_index(drop=True).copy()
    y = val["label"].to_numpy(dtype=int)
    p = val["prob_sem"].to_numpy(dtype=float)
    trunc = val["truncated"].to_numpy(dtype=bool)

    if "dev_role" in val.columns and (val["dev_role"] == "calibrate_tune").any() and (val["dev_role"] == "pilot_assess").any():
        cal = (val["dev_role"] == "calibrate_tune").to_numpy()
        ass = (val["dev_role"] == "pilot_assess").to_numpy()
        thr = best_f1_threshold(y[cal], p[cal])
        perf = {
            "protocol": "threshold chosen on dev_role='calibrate_tune'; headline reported on 'pilot_assess' (test locked)",
            "threshold": thr,
            "dev_calibrate_tune": eval_metrics(y[cal], p[cal], truncated=trunc[cal], threshold=thr),
            "dev_pilot_assess": eval_metrics(y[ass], p[ass], truncated=trunc[ass], threshold=thr),
            "val_all": eval_metrics(y, p, truncated=trunc, threshold=thr),
        }
        if "val_part" in val.columns:
            sel = (val["val_part"] == "select").to_numpy()
            rep = (val["val_part"] == "report").to_numpy()
            perf["val_select"] = eval_metrics(y[sel], p[sel], truncated=trunc[sel], threshold=thr)
            perf["val_report"] = eval_metrics(y[rep], p[rep], truncated=trunc[rep], threshold=thr)
    else:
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

    # 1. Length-shortcut analysis
    rho_len_prob, _ = spearmanr(val["n_tokens"], p)
    non_vul = y == 0
    fpr_short = float(pred[non_vul & (~trunc)].mean()) if (non_vul & (~trunc)).any() else 0.0
    fpr_trunc = float(pred[non_vul & trunc].mean()) if (non_vul & trunc).any() else 0.0

    # 2. D1/D2 relationship with errors
    d1_legacy_col = "d1_legacy_regex" if "d1_legacy_regex" in val.columns else "d1"
    d2_legacy_col = "d2_legacy_identifier" if "d2_legacy_identifier" in val.columns else "d2"
    err_d1_full = float(err[val[d1_legacy_col] == 1.0].mean()) if (val[d1_legacy_col] == 1.0).any() else 0.0
    err_d1_lost = float(err[val[d1_legacy_col] < 1.0].mean()) if (val[d1_legacy_col] < 1.0).any() else 0.0
    err_d2_full = float(err[val[d2_legacy_col] == 1.0].mean()) if (val[d2_legacy_col] == 1.0).any() else 0.0
    err_d2_lost = float(err[val[d2_legacy_col] < 1.0].mean()) if (val[d2_legacy_col] < 1.0).any() else 0.0

    trunc_vul = val[trunc & (y == 1)]
    tp_mask = trunc_vul["prob_sem"] >= thr
    fn_mask = ~tp_mask

    # 3. Exploratory H1 signal (CVE-grouped StratifiedGroupKFold + matched capacity + CVE-cluster bootstrap)
    conf = np.maximum(p, 1.0 - p)
    ent = _entropy(p)
    log_len = np.log1p(val["n_tokens"].to_numpy(dtype=float))
    d1_raw = val["d1_raw"].to_numpy(dtype=float)
    d1_leg = val[d1_legacy_col].to_numpy(dtype=float)
    d2_leg = val[d2_legacy_col].to_numpy(dtype=float)

    d1_call, d1_call_app = _col_or_default(val, "d1_call_complete", 1.0)
    d1_sink, d1_sink_app = _col_or_default(val, "d1_sink_complete", 1.0)
    d2_defuse, d2_defuse_app = _col_or_default(val, "d2_defuse", 1.0)
    d2_sink_du, d2_sink_du_app = _col_or_default(val, "d2_sink_defuse", 1.0)
    log_omitted_sinks = np.log1p(val["n_omitted_sinks"].to_numpy(dtype=float)) if "n_omitted_sinks" in val else np.zeros(len(val))

    X_conf = np.column_stack([p, conf, ent])
    X_conf_len = np.column_stack([X_conf, log_len, d1_call_app, d1_sink_app, d2_defuse_app])
    X_legacy = np.column_stack([X_conf_len, d1_raw, d1_leg, d2_leg])
    X_revised = np.column_stack([X_conf_len, d1_raw, d1_call, d1_sink, d2_defuse, d2_sink_du, d2_sink_du_app, log_omitted_sinks])

    groups = make_groups(val).to_numpy()
    n_splits = min(5, max(2, len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits=n_splits)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))

    s_conf = cross_val_predict(clf, X_conf, err, cv=cv, groups=groups, method="predict_proba")[:, 1]
    s_len = cross_val_predict(clf, X_conf_len, err, cv=cv, groups=groups, method="predict_proba")[:, 1]
    s_leg = cross_val_predict(clf, X_legacy, err, cv=cv, groups=groups, method="predict_proba")[:, 1]
    s_rev = cross_val_predict(clf, X_revised, err, cv=cv, groups=groups, method="predict_proba")[:, 1]

    ap_conf = float(average_precision_score(err, s_conf))
    ap_len = float(average_precision_score(err, s_len))
    ap_leg = float(average_precision_score(err, s_leg))
    ap_rev = float(average_precision_score(err, s_rev))

    return {
        "performance": perf,
        "length_shortcut_audit": {
            "spearman_tokens_vs_prob": round(float(rho_len_prob), 4),
            "vul_rate_non_truncated": round(float(y[~trunc].mean()), 4) if (~trunc).any() else 0.0,
            "vul_rate_truncated": round(float(y[trunc].mean()), 4) if trunc.any() else 0.0,
            "fpr_non_truncated": round(fpr_short, 4),
            "fpr_truncated": round(fpr_trunc, 4),
            "fpr_ratio_truncated_vs_short": round(fpr_trunc / max(1e-6, fpr_short), 2),
        },
        "diagnostics_vs_errors": {
            "error_rate_overall": round(float(err.mean()), 4),
            "n_errors_val": int(err.sum()),
            "error_rate_when_d1_eq_1": round(err_d1_full, 4),
            "error_rate_when_d1_lt_1": round(err_d1_lost, 4),
            "error_rate_ratio_d1": round(err_d1_lost / max(1e-6, err_d1_full), 2),
            "error_rate_when_d2_eq_1": round(err_d2_full, 4),
            "error_rate_when_d2_lt_1": round(err_d2_lost, 4),
            "correct_predictions_mean": {
                "d1_raw": round(float(val.loc[err == 0, "d1_raw"].mean()), 4),
                "d1_legacy_regex": round(float(val.loc[err == 0, d1_legacy_col].mean()), 4),
                "d2_legacy_identifier": round(float(val.loc[err == 0, d2_legacy_col].mean()), 4),
            },
            "wrong_predictions_mean": {
                "d1_raw": round(float(val.loc[err == 1, "d1_raw"].mean()), 4),
                "d1_legacy_regex": round(float(val.loc[err == 1, d1_legacy_col].mean()), 4),
                "d2_legacy_identifier": round(float(val.loc[err == 1, d2_legacy_col].mean()), 4),
            },
            "truncated_vul_caught_vs_missed": {
                "n_truncated_vul": int(len(trunc_vul)),
                "caught_tp": int(tp_mask.sum()),
                "missed_fn": int(fn_mask.sum()),
            },
        },
        "h1_semantic_signal_exploratory": {
            "evaluation_protocol": (
                f"{n_splits}-fold CVE-grouped StratifiedGroupKFold (matched-capacity LogisticRegression) "
                f"+ {n_boot}-iter CVE-cluster paired bootstrap"
            ),
            "confidence_only": {
                "error_auprc": round(ap_conf, 4),
                "error_auroc": round(float(roc_auc_score(err, s_conf)), 4),
                "budgets": _budget_error_precision(err, s_conf),
            },
            "confidence_plus_length_and_masks": {
                "error_auprc": round(ap_len, 4),
                "error_auroc": round(float(roc_auc_score(err, s_len)), 4),
                "budgets": _budget_error_precision(err, s_len),
            },
            "with_legacy_d1_d2": {
                "error_auprc": round(ap_leg, 4),
                "error_auroc": round(float(roc_auc_score(err, s_leg)), 4),
                "budgets": _budget_error_precision(err, s_leg),
            },
            "with_revised_ast_d1_d2": {
                "error_auprc": round(ap_rev, 4),
                "error_auroc": round(float(roc_auc_score(err, s_rev)), 4),
                "budgets": _budget_error_precision(err, s_rev),
            },
            "gain_legacy_vs_length_auprc": round(ap_leg - ap_len, 4),
            "gain_revised_vs_length_auprc": round(ap_rev - ap_len, 4),
            "cluster_bootstrap_legacy_vs_length": _cluster_paired_bootstrap_ci(err, s_len, s_leg, groups, n_boot=n_boot),
            "cluster_bootstrap_revised_vs_length": _cluster_paired_bootstrap_ci(err, s_len, s_rev, groups, n_boot=n_boot),
        },
    }


def load_val_frame(P: dict, seed: int = 42) -> pd.DataFrame:
    """Val predictions joined by uid with latest legacy & revised D1/D2 values and dev_role/val_part."""
    diag_cols = [
        "d1_raw", "d1_legacy_regex", "d1", "d1_call_complete", "d1_sink_complete", "n_omitted_sinks",
        "d2_legacy_identifier", "d2", "d2_defuse", "d2_sink_defuse", "n_sensitive_calls",
    ]
    preds = exclude_locked(pd.read_parquet(P["semantic_preds"]))
    val = preds[preds.split == "val"].drop(columns=[c for c in diag_cols + ["val_part"] if c in preds])
    sem_in = Path(P["semantic_inputs"])
    if sem_in.exists():
        all_cols = pd.read_parquet(sem_in, columns=["uid"]).columns
        avail = [c for c in diag_cols if c in pd.read_parquet(sem_in).columns]
        inp = pd.read_parquet(sem_in, columns=["uid"] + avail)
    else:
        avail = [c for c in diag_cols if c in preds.columns]
        inp = preds[["uid"] + avail]
    val = val.merge(inp, on="uid", how="left", validate="one_to_one")

    meta = pd.read_parquet(P["clean"], columns=["uid", "cve_id", "commit", "repo"])
    val = val.merge(meta, on="uid", how="left", validate="one_to_one").reset_index(drop=True)
    val["val_part"] = assign_val_parts(val, seed=seed).values
    return val


def main() -> None:
    cfg = load_config("configs/data.yaml", sys.argv[1] if len(sys.argv) > 1 else None)
    P = cfg["abs"]
    repo_root = Path(__file__).resolve().parents[1]
    res = analyse(load_val_frame(P, seed=cfg["split"]["seed"]))
    manifest_p = Path(P["splits_dir"]) / "split_manifest.json"
    manifest_ver = json.loads(manifest_p.read_text(encoding="utf-8")).get("manifest_version") if manifest_p.is_file() else None
    res["provenance"] = build_provenance_record(
        script="scripts/analyse_semantic.py",
        repo_root=repo_root,
        manifest_version=manifest_ver,
        split_manifest_path=manifest_p,
        inputs={"semantic_preds": P["semantic_preds"], "semantic_inputs": P["semantic_inputs"], "clean": P["clean"]},
        seed=int(cfg["split"]["seed"]),
    )
    out = Path(P["semantic_report"]).with_name("semantic_analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
