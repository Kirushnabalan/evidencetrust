#Analyse CodeBERT validation predictions: length shortcut check + exploratory H1 signal (5-fold CV + bootstrap CI + top-k% budget precision)
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from evidencetrust.data.split import assign_val_parts, exclude_locked
from evidencetrust.semantic.model import best_f1_threshold, eval_metrics
from evidencetrust.utils.config import load_config


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def _paired_bootstrap_ci(y_err: np.ndarray, score_base: np.ndarray, score_new: np.ndarray,
                         n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_err)
    d_auprc, d_auroc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_err[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_auprc.append(average_precision_score(yb, score_new[idx]) - average_precision_score(yb, score_base[idx]))
        d_auroc.append(roc_auc_score(yb, score_new[idx]) - roc_auc_score(yb, score_base[idx]))
    ap_arr = np.asarray(d_auprc, dtype=float)
    roc_arr = np.asarray(d_auroc, dtype=float)
    raw_p = float((ap_arr <= 0).mean())
    return {
        "delta_auprc_mean": round(float(ap_arr.mean()), 4),
        "delta_auprc_95ci": [round(float(np.percentile(ap_arr, 2.5)), 4), round(float(np.percentile(ap_arr, 97.5)), 4)],
        "delta_auroc_mean": round(float(roc_arr.mean()), 4),
        "delta_auroc_95ci": [round(float(np.percentile(roc_arr, 2.5)), 4), round(float(np.percentile(roc_arr, 97.5)), 4)],
        "p_value_auprc_one_sided": f"<{1.0 / n_boot:.3f}" if raw_p == 0.0 else round(raw_p, 4),
    }


def _budget_error_precision(y_err: np.ndarray, score: np.ndarray,
                            budgets: tuple[float, ...] = (0.05, 0.10, 0.20)) -> dict:
    """Of the top-k% functions flagged for review by `score`, how many are actual errors?"""
    n = len(y_err)
    total_err = max(1, int(y_err.sum()))
    order = np.argsort(-score)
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


def analyse(preds_df: pd.DataFrame) -> dict:
    """preds_df: val rows with a `val_part` column ('select' / 'report').

    The threshold is chosen on val/select only; headline performance is reported on val/report.
    Diagnostic analyses use all of val with that fixed threshold (the H1 error model is itself
    5-fold cross-validated, so it is never scored on rows it was fitted on)."""
    val = preds_df[preds_df.split == "val"].reset_index(drop=True).copy()
    y = val["label"].to_numpy(dtype=int)
    p = val["prob_sem"].to_numpy(dtype=float)
    trunc = val["truncated"].to_numpy(dtype=bool)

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
    fpr_short = float(pred[non_vul & (~trunc)].mean())
    fpr_trunc = float(pred[non_vul & trunc].mean())

    # 2. D1/D2 relationship with errors
    err_d1_full = float(err[val.d1 == 1.0].mean())
    err_d1_lost = float(err[val.d1 < 1.0].mean())
    err_d2_full = float(err[val.d2 == 1.0].mean())
    err_d2_lost = float(err[val.d2 < 1.0].mean())

    trunc_vul = val[trunc & (y == 1)]
    tp_mask = trunc_vul["prob_sem"] >= thr
    fn_mask = ~tp_mask

    # 3. Exploratory H1 signal (5-fold out-of-fold CV on val + 1000-iter paired bootstrap 95% CI)
    conf = np.maximum(p, 1.0 - p)
    ent = _entropy(p)
    log_len = np.log1p(val["n_tokens"].to_numpy(dtype=float))
    d1_raw = val["d1_raw"].to_numpy(dtype=float)
    d1 = val["d1"].to_numpy(dtype=float)
    d2 = val["d2"].to_numpy(dtype=float)
    n_sens = val["n_sensitive_calls"].to_numpy(dtype=float)

    X_conf = np.column_stack([p, conf, ent])
    X_conf_len = np.column_stack([X_conf, log_len])
    X_full = np.column_stack([
        X_conf_len, d1_raw, d1, d2,
        (1.0 - p) * (1.0 - d1),
        (1.0 - p) * (1.0 - d2),
        n_sens * (1.0 - d1),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    s_conf = cross_val_predict(LogisticRegression(max_iter=500), X_conf, err, cv=cv, method="predict_proba")[:, 1]
    s_len = cross_val_predict(LogisticRegression(max_iter=500), X_conf_len, err, cv=cv, method="predict_proba")[:, 1]
    s_diag = cross_val_predict(LogisticRegression(max_iter=500), X_full, err, cv=cv, method="predict_proba")[:, 1]

    ap_conf = float(average_precision_score(err, s_conf))
    ap_len = float(average_precision_score(err, s_len))
    ap_diag = float(average_precision_score(err, s_diag))

    return {
        "performance": perf,
        "length_shortcut_audit": {
            "spearman_tokens_vs_prob": round(float(rho_len_prob), 4),
            "vul_rate_non_truncated": round(float(y[~trunc].mean()), 4),
            "vul_rate_truncated": round(float(y[trunc].mean()), 4),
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
                "d1": round(float(val.loc[err == 0, "d1"].mean()), 4),
                "d2": round(float(val.loc[err == 0, "d2"].mean()), 4),
            },
            "wrong_predictions_mean": {
                "d1_raw": round(float(val.loc[err == 1, "d1_raw"].mean()), 4),
                "d1": round(float(val.loc[err == 1, "d1"].mean()), 4),
                "d2": round(float(val.loc[err == 1, "d2"].mean()), 4),
            },
            "truncated_vul_caught_vs_missed": {
                "n_truncated_vul": int(len(trunc_vul)),
                "caught_tp": int(tp_mask.sum()),
                "missed_fn": int(fn_mask.sum()),
            },
        },
        "h1_semantic_signal_exploratory": {
            "evaluation_protocol": "5-fold StratifiedKFold out-of-fold predictions on val + 1000-iteration paired bootstrap",
            "confidence_only": {
                "error_auprc": round(ap_conf, 4),
                "error_auroc": round(float(roc_auc_score(err, s_conf)), 4),
                "budgets": _budget_error_precision(err, s_conf),
            },
            "confidence_plus_length": {
                "error_auprc": round(ap_len, 4),
                "error_auroc": round(float(roc_auc_score(err, s_len)), 4),
                "budgets": _budget_error_precision(err, s_len),
            },
            "with_d1_d2": {
                "error_auprc": round(ap_diag, 4),
                "error_auroc": round(float(roc_auc_score(err, s_diag)), 4),
                "budgets": _budget_error_precision(err, s_diag),
            },
            "gain_vs_confidence_only_auprc": round(ap_diag - ap_conf, 4),
            "gain_vs_confidence_plus_length_auprc": round(ap_diag - ap_len, 4),
            "paired_bootstrap_vs_confidence_only": _paired_bootstrap_ci(err, s_conf, s_diag, n_boot=1000, seed=42),
            "paired_bootstrap_vs_confidence_plus_length": _paired_bootstrap_ci(err, s_len, s_diag, n_boot=1000, seed=42),
        },
    }


def load_val_frame(P: dict, seed: int = 42) -> pd.DataFrame:
    """Val predictions joined by uid with the latest D1/D2 values and the select/report halves."""
    diag_cols = ["d1_raw", "d1", "d2", "n_sensitive_calls"]
    preds = exclude_locked(pd.read_parquet(P["semantic_preds"]))
    val = preds[preds.split == "val"].drop(columns=[c for c in diag_cols + ["val_part"] if c in preds])
    sem_in = Path(P["semantic_inputs"])
    if sem_in.exists():
        inp = pd.read_parquet(sem_in, columns=["uid"] + diag_cols)
    else:  # fall back to the diagnostics stored with the predictions
        inp = preds[["uid"] + diag_cols]
    val = val.merge(inp, on="uid", how="left", validate="one_to_one")
    assert val[diag_cols].notna().all().all(), "missing D1/D2 for some val uids"

    meta = pd.read_parquet(P["clean"], columns=["uid", "cve_id", "commit", "repo"])
    val = val.merge(meta, on="uid", how="left", validate="one_to_one").reset_index(drop=True)
    val["val_part"] = assign_val_parts(val, seed=seed).values
    return val


def main() -> None:
    cfg = load_config("configs/data.yaml", sys.argv[1] if len(sys.argv) > 1 else None); P = cfg["abs"]
    res = analyse(load_val_frame(P, seed=cfg["split"]["seed"]))
    out = Path(P["semantic_report"]).with_name("semantic_analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
