"""Post-hoc probability calibration for binary vulnerability detector logits.

Implements two strictly monotonic, deterministic logit calibrators:
  1. TemperatureScaler: p = sigmoid(z / T), T > 0.
     Rescales logit sharpness without shifting the decision intercept at z = 0.
  2. PlattScaler: p = sigmoid(a * z + b), a > 0.
     Rescales both sharpness (1 / a) and prior intercept (b), correcting class-weighted
     loss shifts (e.g., BCEWithLogitsLoss with pos_weight > 1) while preserving exact
     prediction rank order (ROC-AUC and PR-AUC unchanged).

All calibrators and operating thresholds must be fit exclusively on the dedicated
`calibrate_tune` development fold and never on `pilot_assess` or locked `test`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

_EPS = 1e-12


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    arr = np.asarray(z, dtype=np.float64)
    return expit(np.clip(arr, -60.0, 60.0))


def binary_nll(y: np.ndarray, probs: np.ndarray) -> float:
    """Mean binary negative log-likelihood (cross-entropy / log-loss)."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0 - _EPS)
    return float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))


def brier_score(y: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared probability error (Brier score)."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.asarray(probs, dtype=np.float64)
    return float(np.mean((pv - yv) ** 2))


def expected_calibration_error(
    y: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Expected Calibration Error (ECE) using uniform or equal-mass quantile bins."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(yv)
    if n == 0:
        return 0.0

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(pv, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            return float(abs(pv.mean() - yv.mean()))
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        raise ValueError(f"Unknown ECE binning strategy: {strategy!r}")

    ece = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (pv >= lo) & (pv <= hi)
        else:
            mask = (pv >= lo) & (pv < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(yv[mask].mean()) - float(pv[mask].mean()))
    return float(ece)


def _valid_pair(logits: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lv = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(lv) & np.isfinite(yv)
    if not mask.any():
        raise ValueError("No finite (logit, label) observations available for calibration.")
    return lv[mask], yv[mask]


@dataclass(frozen=True)
class TemperatureScaler:
    """1-parameter temperature scaling: p = sigmoid(logit / temperature), temperature > 0."""

    temperature: float = 1.0
    fit_nll: float | None = None
    n_fit: int = 0

    @classmethod
    def fit(cls, logits: np.ndarray, y: np.ndarray) -> TemperatureScaler:
        lv, yv = _valid_pair(logits, y)

        def loss_fn(params: np.ndarray) -> float:
            t = float(np.exp(params[0]))
            return binary_nll(yv, sigmoid(lv / t))

        res = minimize(
            loss_fn,
            x0=np.array([0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(np.log(0.05), np.log(50.0))],
            options={"ftol": 1e-12, "gtol": 1e-10},
        )
        t_opt = float(np.exp(res.x[0]))
        return cls(
            temperature=t_opt,
            fit_nll=binary_nll(yv, sigmoid(lv / t_opt)),
            n_fit=int(len(yv)),
        )

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        ok = np.isfinite(arr)
        out[ok] = sigmoid(arr[ok] / self.temperature)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "temperature",
            "temperature": round(float(self.temperature), 6),
            "fit_nll": round(float(self.fit_nll), 6) if self.fit_nll is not None else None,
            "n_fit": int(self.n_fit),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TemperatureScaler:
        return cls(
            temperature=float(data["temperature"]),
            fit_nll=float(data["fit_nll"]) if data.get("fit_nll") is not None else None,
            n_fit=int(data.get("n_fit", 0)),
        )


@dataclass(frozen=True)
class PlattScaler:
    """Strictly monotonic Platt scaling: p = sigmoid(scale * logit + bias), scale > 0."""

    scale: float = 1.0
    bias: float = 0.0
    fit_nll: float | None = None
    n_fit: int = 0

    @classmethod
    def fit(cls, logits: np.ndarray, y: np.ndarray) -> PlattScaler:
        lv, yv = _valid_pair(logits, y)
        # Initialize bias to empirical log-odds so optimization starts near the true base rate
        p_bar = float(np.clip(yv.mean(), 1e-4, 1.0 - 1e-4))
        b0 = float(np.log(p_bar / (1.0 - p_bar)) - float(np.mean(lv)))

        def loss_fn(params: np.ndarray) -> float:
            a = float(np.exp(params[0]))
            b = float(params[1])
            return binary_nll(yv, sigmoid(a * lv + b))

        res = minimize(
            loss_fn,
            x0=np.array([0.0, b0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(np.log(0.05), np.log(20.0)), (-15.0, 15.0)],
            options={"ftol": 1e-12, "gtol": 1e-10},
        )
        a_opt = float(np.exp(res.x[0]))
        b_opt = float(res.x[1])
        return cls(
            scale=a_opt,
            bias=b_opt,
            fit_nll=binary_nll(yv, sigmoid(a_opt * lv + b_opt)),
            n_fit=int(len(yv)),
        )

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        ok = np.isfinite(arr)
        out[ok] = sigmoid(self.scale * arr[ok] + self.bias)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "platt",
            "scale": round(float(self.scale), 6),
            "effective_temperature": round(float(1.0 / self.scale), 6),
            "bias": round(float(self.bias), 6),
            "fit_nll": round(float(self.fit_nll), 6) if self.fit_nll is not None else None,
            "n_fit": int(self.n_fit),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlattScaler:
        return cls(
            scale=float(data["scale"]),
            bias=float(data["bias"]),
            fit_nll=float(data["fit_nll"]) if data.get("fit_nll") is not None else None,
            n_fit=int(data.get("n_fit", 0)),
        )


def select_best_calibrator(
    logits: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Compare raw, temperature, and Platt scaling via group-aware OOF CV inside `calibrate_tune`.

    Selects the method with the lowest out-of-fold NLL strictly on `calibrate_tune`, then
    fits both scalers on the full `calibrate_tune` slice so every comparator is available.
    """
    lv = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int64)
    gv = np.asarray(groups)
    mask = np.isfinite(lv)
    lv, yv, gv = lv[mask], yv[mask], gv[mask]

    n_unique_groups = int(len(np.unique(gv)))
    n_pos_groups = int(len(np.unique(gv[yv == 1])))
    k = min(n_splits, n_unique_groups, max(2, n_pos_groups))
    if k < 2:
        raise ValueError("Need at least 2 distinct groups with positive labels for group-aware calibration CV.")

    oof_raw = sigmoid(lv)
    oof_temp = np.zeros_like(lv, dtype=np.float64)
    oof_platt = np.zeros_like(lv, dtype=np.float64)

    sgkf = StratifiedGroupKFold(n_splits=k)
    for tr_idx, va_idx in sgkf.split(lv.reshape(-1, 1), yv, gv):
        oof_temp[va_idx] = TemperatureScaler.fit(lv[tr_idx], yv[tr_idx]).predict_proba(lv[va_idx])
        oof_platt[va_idx] = PlattScaler.fit(lv[tr_idx], yv[tr_idx]).predict_proba(lv[va_idx])

    cv_summary = {
        name: {
            "oof_log_loss": round(binary_nll(yv, p), 6),
            "oof_brier": round(brier_score(yv, p), 6),
            "oof_ece": round(expected_calibration_error(yv, p, n_bins=15, strategy="uniform"), 6),
            "oof_ece_adaptive": round(expected_calibration_error(yv, p, n_bins=15, strategy="quantile"), 6),
        }
        for name, p in [("raw", oof_raw), ("temperature", oof_temp), ("platt", oof_platt)]
    }

    # Select among calibrated methods strictly by lowest group-aware OOF NLL on calibrate_tune
    selected_method = min(("temperature", "platt"), key=lambda m: cv_summary[m]["oof_log_loss"])

    temp_full = TemperatureScaler.fit(lv, yv)
    platt_full = PlattScaler.fit(lv, yv)

    return {
        "n_fit": int(len(yv)),
        "n_vul_fit": int(yv.sum()),
        "n_groups_fit": n_unique_groups,
        "cv_folds": int(k),
        "cv_oof_selection": cv_summary,
        "selected_method": selected_method,
        "temperature_scaler": temp_full,
        "platt_scaler": platt_full,
    }


def find_operating_thresholds(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Freeze deterministic operating thresholds strictly on `calibrate_tune` probabilities."""
    yv = np.asarray(y, dtype=np.int64)
    pv = np.asarray(probs, dtype=np.float64)
    mask = np.isfinite(pv)
    yv, pv = yv[mask], pv[mask]

    # Fine deterministic grid combined with empirical score quantiles
    grid = np.unique(
        np.concatenate([
            np.linspace(0.01, 0.99, 197),
            np.quantile(pv, np.linspace(0.05, 0.99, 95)),
        ])
    )

    best_f1, thr_f1 = -1.0, 0.5
    best_mcc, thr_mcc = -2.0, 0.5
    thr_recall_80 = float(grid[0])

    for t in grid:
        pred = (pv >= t).astype(np.int64)
        f1 = float(f1_score(yv, pred, zero_division=0))
        mcc = float(matthews_corrcoef(yv, pred)) if len(np.unique(pred)) > 1 else 0.0
        rec = float(recall_score(yv, pred, zero_division=0))
        if f1 > best_f1 + 1e-12:
            best_f1, thr_f1 = f1, float(t)
        if mcc > best_mcc + 1e-12:
            best_mcc, thr_mcc = mcc, float(t)
        if rec >= 0.80:
            thr_recall_80 = float(t)

    return {
        "best_f1": round(thr_f1, 4),
        "best_mcc": round(thr_mcc, 4),
        "base_rate": round(float(yv.mean()), 4),
        "high_recall_80": round(thr_recall_80, 4),
    }


def calibration_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compute calibration (Brier, log-loss, ECE) and ranking/classification metrics."""
    yv = np.asarray(y, dtype=np.int64)
    pv = np.asarray(probs, dtype=np.float64)
    mask = np.isfinite(pv)
    yv, pv = yv[mask], pv[mask]

    n = int(len(yv))
    n_vul = int(yv.sum())
    has_both = len(np.unique(yv)) > 1
    out: dict[str, Any] = {
        "n": n,
        "vul": n_vul,
        "base_rate": round(float(yv.mean()), 4) if n else 0.0,
        "mean_pred_prob": round(float(pv.mean()), 4) if n else 0.0,
        "brier": round(brier_score(yv, pv), 5) if n else None,
        "log_loss": round(binary_nll(yv, pv), 5) if n else None,
        "ece": round(expected_calibration_error(yv, pv, n_bins=15, strategy="uniform"), 5) if n else None,
        "ece_adaptive": round(expected_calibration_error(yv, pv, n_bins=15, strategy="quantile"), 5) if n else None,
        "pr_auc": round(float(average_precision_score(yv, pv)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(yv, pv)), 4) if has_both else None,
    }
    if threshold is not None and n > 0:
        pred = (pv >= threshold).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
        out.update({
            "threshold": round(float(threshold), 4),
            "mcc": round(float(matthews_corrcoef(yv, pred)), 4) if len(np.unique(pred)) > 1 else 0.0,
            "f1": round(float(f1_score(yv, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(yv, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(yv, pred, zero_division=0)), 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        })
    return out
