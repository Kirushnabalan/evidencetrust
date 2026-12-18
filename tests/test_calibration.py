"""Unit and protocol integrity tests for post-hoc binary probability calibration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evidencetrust.fusion.calibration import (
    PlattScaler,
    TemperatureScaler,
    binary_nll,
    brier_score,
    expected_calibration_error,
    find_operating_thresholds,
    select_best_calibrator,
    sigmoid,
)

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"


def _synthetic_pos_weighted_logits(n: int = 1200, seed: int = 42):
    """Simulate a pos_weight=15 shifted binary classifier with known true prevalence (~6%)."""
    rng = np.random.default_rng(seed)
    z_true = rng.normal(-3.2, 1.4, size=n)
    p_true = sigmoid(z_true)
    y = rng.binomial(1, p_true)
    # Simulated raw logits with pos_weight=15 log-odds shift (+ln 15) and overconfident scale (1.6x)
    raw_logits = 1.6 * (z_true + np.log(15.0))
    groups = np.array([f"CVE-{i % 40}" for i in range(n)])
    return raw_logits, y, groups


def test_temperature_and_platt_are_deterministic_and_strictly_monotonic():
    logits, y, _ = _synthetic_pos_weighted_logits(n=1000, seed=7)

    t1 = TemperatureScaler.fit(logits, y)
    t2 = TemperatureScaler.fit(logits, y)
    assert t1.temperature == t2.temperature and t1.temperature > 0.0

    p1 = PlattScaler.fit(logits, y)
    p2 = PlattScaler.fit(logits, y)
    assert p1.scale == p2.scale and p1.bias == p2.bias and p1.scale > 0.0

    raw_p = sigmoid(logits)
    temp_p = t1.predict_proba(logits)
    platt_p = p1.predict_proba(logits)

    # Strictly monotonic rescaling preserves ROC-AUC and PR-AUC identically
    assert abs(roc_auc_score(y, raw_p) - roc_auc_score(y, temp_p)) < 1e-12
    assert abs(roc_auc_score(y, raw_p) - roc_auc_score(y, platt_p)) < 1e-12
    assert abs(average_precision_score(y, raw_p) - average_precision_score(y, temp_p)) < 1e-12
    assert abs(average_precision_score(y, raw_p) - average_precision_score(y, platt_p)) < 1e-12

    # Platt scaling eliminates pos_weight intercept bias and reduces NLL, Brier, and ECE substantially
    assert binary_nll(y, platt_p) < binary_nll(y, raw_p) * 0.6
    assert brier_score(y, platt_p) < brier_score(y, raw_p) * 0.6
    assert expected_calibration_error(y, platt_p) < expected_calibration_error(y, raw_p) * 0.3
    assert abs(float(platt_p.mean()) - float(y.mean())) < 0.01


def test_calibrators_preserve_nan_and_json_roundtrip():
    logits, y, _ = _synthetic_pos_weighted_logits(n=600, seed=3)
    ts = TemperatureScaler.fit(logits, y)
    ps = PlattScaler.fit(logits, y)

    ts_rt = TemperatureScaler.from_dict(ts.to_dict())
    ps_rt = PlattScaler.from_dict(ps.to_dict())
    assert abs(ts_rt.temperature - ts.temperature) < 1e-5
    assert abs(ps_rt.scale - ps.scale) < 1e-5 and abs(ps_rt.bias - ps.bias) < 1e-5

    probe = np.array([-2.0, np.nan, 0.0, 2.5, np.nan])
    out_t = ts_rt.predict_proba(probe)
    out_p = ps_rt.predict_proba(probe)
    assert np.isnan(out_t[1]) and np.isnan(out_t[4]) and np.isfinite(out_t[[0, 2, 3]]).all()
    assert np.isnan(out_p[1]) and np.isnan(out_p[4]) and np.isfinite(out_p[[0, 2, 3]]).all()


def test_group_cv_calibrator_selection_and_operating_thresholds():
    logits, y, groups = _synthetic_pos_weighted_logits(n=1000, seed=11)
    sel = select_best_calibrator(logits, y, groups, n_splits=5)
    assert sel["selected_method"] == "platt"
    assert sel["cv_oof_selection"]["platt"]["oof_log_loss"] < sel["cv_oof_selection"]["temperature"]["oof_log_loss"]

    probs = sel["platt_scaler"].predict_proba(logits)
    thrs = find_operating_thresholds(y, probs)
    assert 0.0 < thrs["best_f1"] < 1.0
    assert 0.0 < thrs["base_rate"] < 0.2
    assert thrs["high_recall_80"] <= thrs["best_f1"] + 0.25


def test_exported_calibration_artifacts_respect_dev_protocol():
    for fname in ("semantic_calibrator.json", "structural_calibrator.json", "thresholds.json", "calibration_report.csv"):
        assert (EV_DIR / fname).is_file(), f"Missing calibration artifact: {fname}"

    for bname in ("semantic_calibrator.json", "structural_calibrator.json"):
        rec = json.loads((EV_DIR / bname).read_text(encoding="utf-8"))
        assert rec["fit_role"] == "calibrate_tune"
        assert rec["test_rows_used"] == 0
        assert rec["pilot_assess_rows_used"] == 0
        mono = rec["monotonic_rank_preserved_on_pilot_assess"]
        assert abs(mono["raw_roc_auc"] - mono["platt_roc_auc"]) < 1e-4
        assert abs(mono["raw_roc_auc"] - mono["temperature_roc_auc"]) < 1e-4

    thrs = json.loads((EV_DIR / "thresholds.json").read_text(encoding="utf-8"))
    assert thrs["fit_role"] == "calibrate_tune" and thrs["test_rows_used"] == 0 and thrs["pilot_assess_rows_used"] == 0

    rep = pd.read_csv(EV_DIR / "calibration_report.csv")
    assert set(rep["branch"]) == {"semantic", "structural"}
    assert set(rep["dev_role"]) == {"calibrate_tune", "pilot_assess"}
    assert set(rep["method"]) == {"raw", "temperature", "platt"}

    # Confirm calibration genuinely improved Brier & Log-Loss on held-out pilot_assess for both branches
    pa = rep[(rep["dev_role"] == "pilot_assess") & (rep["subgroup"] == "all")]
    for br in ("semantic", "structural"):
        raw_row = pa[(pa["branch"] == br) & (pa["method"] == "raw")].iloc[0]
        plt_row = pa[(pa["branch"] == br) & (pa["method"] == "platt")].iloc[0]
        assert plt_row["brier"] < raw_row["brier"]
        assert plt_row["log_loss"] < raw_row["log_loss"]
        assert plt_row["ece"] < raw_row["ece"]
