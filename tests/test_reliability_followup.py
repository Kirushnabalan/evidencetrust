"""Regression and provenance tests for post-hoc RQ1 follow-up, redundancy, and matched-recall analyses."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evidencetrust.fusion.reliability_followup import (
    _compute_tost_row,
    _threshold_for_target_recall,
    analyse_branch_matched_recall,
    analyse_diagnostic_complexity_redundancy,
)
from evidencetrust.utils.provenance import verify_provenance_block

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"
FIG_DIR = ROOT / "figures"


def test_tost_and_mde_math_properties():
    # Tight null CI on RMSE (lower is better): [-0.0004, +0.0004] around 0.20 (+-0.20%)
    tight = _compute_tost_row(
        metric_a=0.20,
        delta=0.0,
        ci95_lo=-0.0004,
        ci95_hi=0.0004,
        higher_is_better=False,
    )
    assert tight["within_ci95_pm_0p5pct"] is True
    assert tight["rules_out_gain_ge_0p5pct"] is True
    assert tight["tost_approx_p_pm_0p5pct"] < 0.05
    assert tight["max_plausible_gain_rel_pct"] == pytest.approx(0.2, abs=1e-4)

    # Strictly worse RMSE CI [+0.001, +0.003] around 0.20 -> zero plausible improvement
    worse = _compute_tost_row(
        metric_a=0.20,
        delta=0.002,
        ci95_lo=0.001,
        ci95_hi=0.003,
        higher_is_better=False,
    )
    assert worse["max_plausible_gain_abs"] == 0.0
    assert worse["rules_out_gain_ge_0p5pct"] is True
    assert worse["within_ci95_pm_0p5pct"] is False

    # Wide binary AUPRC CI [-0.05, +0.05] around 0.15 (higher is better) -> low power, large MDE
    wide = _compute_tost_row(
        metric_a=0.15,
        delta=0.0,
        ci95_lo=-0.05,
        ci95_hi=0.05,
        higher_is_better=True,
    )
    assert wide["mde_80_rel_pct"] > 40.0
    assert wide["within_ci95_pm_5p0pct"] is False
    assert wide["rules_out_gain_ge_5p0pct"] is False


def test_matched_recall_thresholds_fit_exclusively_on_calibrate_tune_and_refuse_test():
    rng = np.random.default_rng(7)
    n_tune, n_eval = 100, 80
    y_tune = np.array([1] * 20 + [0] * (n_tune - 20), dtype=int)
    y_eval = np.array([1] * 16 + [0] * (n_eval - 16), dtype=int)

    df_tune = pd.DataFrame({
        "uid": [f"t{i}" for i in range(n_tune)],
        "split": ["val"] * n_tune,
        "dev_role": ["calibrate_tune"] * n_tune,
        "label": y_tune,
        "prob_sem_cal": np.where(y_tune == 1, rng.uniform(0.3, 0.9, n_tune), rng.uniform(0.01, 0.5, n_tune)),
        "prob_str_cal": np.where(y_tune == 1, rng.uniform(0.2, 0.8, n_tune), rng.uniform(0.01, 0.45, n_tune)),
    })
    df_eval = pd.DataFrame({
        "uid": [f"e{i}" for i in range(n_eval)],
        "split": ["val"] * n_eval,
        "dev_role": ["pilot_assess"] * n_eval,
        "label": y_eval,
        "prob_sem_cal": np.where(y_eval == 1, rng.uniform(0.25, 0.95, n_eval), rng.uniform(0.01, 0.5, n_eval)),
        "prob_str_cal": np.where(y_eval == 1, rng.uniform(0.25, 0.95, n_eval), rng.uniform(0.01, 0.5, n_eval)),
    })
    thr_payload = {
        "branches": {
            "semantic": {"primary_thresholds": {"best_f1": 0.4, "base_rate": 0.2}},
            "structural": {"primary_thresholds": {"best_f1": 0.4, "base_rate": 0.2}},
        }
    }

    base_df = pd.concat([df_tune, df_eval], ignore_index=True)
    res_a, _ = analyse_branch_matched_recall(base_df, thr_payload, recall_targets=(0.5, 0.8))

    # Altering pilot_assess probabilities must NEVER alter thresholds derived from calibrate_tune
    df_eval_alt = df_eval.copy()
    df_eval_alt["prob_sem_cal"] = 0.01
    df_eval_alt["prob_str_cal"] = 0.99
    res_b, _ = analyse_branch_matched_recall(
        pd.concat([df_tune, df_eval_alt], ignore_index=True), thr_payload, recall_targets=(0.5, 0.8),
    )
    assert list(res_a["threshold_calibrate_tune"]) == list(res_b["threshold_calibrate_tune"])

    # Complementarity accounting identity on every operating point
    for op, grp in res_a.groupby("operating_point"):
        sem_row = grp[grp["branch"] == "semantic"].iloc[0]
        str_row = grp[grp["branch"] == "structural"].iloc[0]
        assert sem_row["both_tp"] + sem_row["sem_only_tp"] == sem_row["tp"], f"sem TP mismatch at {op}"
        assert str_row["both_tp"] + str_row["str_only_tp"] == str_row["tp"], f"str TP mismatch at {op}"
        assert sem_row["both_tp"] + sem_row["sem_only_tp"] + sem_row["str_only_tp"] + sem_row["neither_tp"] == 16

    # Exact calibrate_tune threshold satisfies recall >= target_recall
    t50 = _threshold_for_target_recall(y_tune, df_tune["prob_sem_cal"].to_numpy(), 0.50)
    assert (df_tune.loc[y_tune == 1, "prob_sem_cal"] >= t50).mean() >= 0.50

    # Refuses locked test rows
    poisoned = pd.concat([base_df, df_eval.iloc[:1].assign(split="test")], ignore_index=True)
    with pytest.raises(ValueError, match="Locked test rows"):
        analyse_branch_matched_recall(poisoned, thr_payload)


def test_redundancy_analysis_detects_collinearity_and_refuses_test():
    rng = np.random.default_rng(13)

    def _mk_cohort(role: str, n: int, cve_offset: int):
        n_tok = rng.integers(50, 900, n).astype(float)
        trunc = n_tok > 510.0
        n_nodes = rng.integers(20, 260, n).astype(float)
        node_trunc = n_nodes > 128.0
        p_sem = rng.uniform(0.02, 0.8, n)
        p_str = rng.uniform(0.02, 0.8, n)
        # d1_raw is deterministically determined by n_tok; d1_sink_complete is pure independent noise
        d1_raw = np.minimum(1.0, 510.0 / n_tok)
        d1_sink = rng.uniform(0.1, 1.0, n)
        return pd.DataFrame({
            "uid": [f"{role}_{i}" for i in range(n)],
            "split": ["val"] * n,
            "dev_role": [role] * n,
            "label": (np.arange(n) % 5 == 0).astype(int),
            "cve_id": [f"CVE-{cve_offset + (i % 10)}" for i in range(n)],
            "prob_sem_cal": p_sem,
            "prob_str_cal": p_str,
            "logit_sem": np.log(p_sem / (1 - p_sem)),
            "logit_str": np.log(p_str / (1 - p_str)),
            "n_tokens": n_tok,
            "truncated": trunc,
            "n_nodes_ref": n_nodes,
            "n_nodes_kept": np.minimum(128.0, n_nodes),
            "node_truncated": node_trunc,
            "n_edges_ref": n_nodes * 2.0,
            "n_edges_kept": np.minimum(128.0, n_nodes) * 2.0,
            "graph_valid": [True] * n,
            "d1_raw": d1_raw,
            "d1_legacy_regex": d1_raw,
            "d1_call_complete": d1_raw,
            "d1_call_state": ["ok"] * n,
            "d1_sink_complete": d1_sink,
            "d1_sink_state": ["ok"] * n,
            "n_omitted_sinks": rng.integers(0, 4, n).astype(float),
            "d2_legacy_identifier": d1_raw,
            "d2_defuse": d1_raw,
            "d2_defuse_state": ["ok"] * n,
            "d2_sink_defuse": d1_sink,
            "d2_sink_defuse_state": ["ok"] * n,
            "d3_raw": np.minimum(1.0, 128.0 / n_nodes),
            "d3_extract": np.ones(n),
            "d3_convert": np.minimum(1.0, 128.0 / n_nodes),
            "d3_stmt_state": ["ok"] * n,
            "d4": np.minimum(1.0, 128.0 / n_nodes),
            "d4_state": ["ok"] * n,
            "d4_critical": d1_sink,
            "d4_critical_state": ["ok"] * n,
        })

    syn = pd.concat([_mk_cohort("fusion_fit", 180, 0), _mk_cohort("pilot_assess", 140, 100)], ignore_index=True)
    red = analyse_diagnostic_complexity_redundancy(syn, seed=42).set_index("diagnostic")
    assert red.loc["d1_raw", "pilot_r2_nonlinear_complexity"] > 0.85
    assert red.loc["d1_sink_complete", "unexplained_variance_share_pilot"] > 0.80

    with pytest.raises(ValueError, match="Locked test rows"):
        analyse_diagnostic_complexity_redundancy(pd.concat([syn, syn.iloc[:1].assign(split="test")], ignore_index=True))


def test_exported_followup_artifacts_preserve_frozen_rq1_and_verify_provenance():
    sum_path = EV_DIR / "reliability_followup_summary.json"
    eff_path = EV_DIR / "reliability_followup_effect_sizes.csv"
    sec_path = EV_DIR / "reliability_followup_secondary_precision.csv"
    red_path = EV_DIR / "diagnostic_complexity_redundancy.csv"
    exp_path = EV_DIR / "reliability_exploratory_summary.csv"
    rec_path = EV_DIR / "branch_matched_recall.csv"
    brief_path = EV_DIR / "progress_briefing.md"

    for p in (sum_path, eff_path, sec_path, red_path, exp_path, rec_path, brief_path):
        assert p.is_file(), f"Missing follow-up artifact: {p.name}"

    for stem in ("fig_followup_effect_tost", "fig_followup_redundancy", "fig_followup_branch_recall"):
        assert (FIG_DIR / f"{stem}.pdf").is_file(), f"Missing PDF figure: {stem}.pdf"
        assert (FIG_DIR / f"{stem}.png").is_file(), f"Missing PNG figure: {stem}.png"

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["analysis_classification"] == "post_hoc_and_exploratory_only"
    assert summary["preserves_preregistered_rq1_confirmatory_verdict"] is True
    assert summary["preregistered_rq1_passed_cells"] == 0
    assert summary["preregistered_rq1_total_cells"] == 16
    assert summary["test_rows_used"] == 0
    assert summary["effect_size_and_equivalence_assessment"]["confirmatory_tost_justified"] is False
    assert summary["effect_size_and_equivalence_assessment"]["exploratory_sensitivity_tost_justified"] is True

    eff_df = pd.read_csv(eff_path)
    assert len(eff_df) == 16
    assert (eff_df["eval_role"] == "pilot_assess").all()

    red_df = pd.read_csv(red_path)
    assert len(red_df) == 13
    assert {"d1_call_complete", "d1_sink_complete", "n_omitted_sinks", "d2_defuse", "d3_convert", "d4", "d4_critical"}.issubset(
        set(red_df["diagnostic"])
    )

    rec_df = pd.read_csv(rec_path)
    assert len(rec_df) == 12
    assert (rec_df["threshold_fit_role"] == "calibrate_tune").all()
    assert (rec_df["eval_role"] == "pilot_assess").all()

    ok, errs = verify_provenance_block(
        summary["provenance"],
        artifact_paths={
            "reliability_study_summary_json": EV_DIR / "reliability_study_summary.json",
            "reliability_study_metrics_csv": EV_DIR / "reliability_study_metrics.csv",
            "reliability_study_comparisons_csv": EV_DIR / "reliability_study_comparisons.csv",
            "reliability_study_placebo_csv": EV_DIR / "reliability_study_placebo.csv",
            "code_reliability_followup": ROOT / "src" / "evidencetrust" / "fusion" / "reliability_followup.py",
            "code_run_reliability_followup": ROOT / "scripts" / "run_reliability_followup.py",
            "reliability_followup_effect_sizes_csv": eff_path,
            "reliability_followup_secondary_precision_csv": sec_path,
            "diagnostic_complexity_redundancy_csv": red_path,
            "reliability_exploratory_summary_csv": exp_path,
            "branch_matched_recall_csv": rec_path,
        },
        require_clean_git=False,
    )
    assert ok, f"Follow-up provenance verification failed: {errs}"
