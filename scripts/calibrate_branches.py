from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.fusion.calibration import (
    calibration_metrics,
    find_operating_thresholds,
    select_best_calibrator,
)
from evidencetrust.utils.cache import verify_frozen_manifest
from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import build_provenance_record


def _evaluate_branch_subgroups(
    df: pd.DataFrame,
    branch: str,
    prob_cols: dict[str, str],
    thresholds: dict[str, float],
    trunc_col: str,
    avail_col: str,
) -> list[dict]:
    rows: list[dict] = []
    avail = df[df[avail_col]].copy()
    for role in ("calibrate_tune", "pilot_assess"):
        role_df = avail[avail["dev_role"] == role]
        subgroups = [
            ("all", role_df),
            ("non_truncated", role_df[~role_df[trunc_col].eq(True)]),
            ("truncated", role_df[role_df[trunc_col].eq(True)]),
        ]
        for sg_name, sub in subgroups:
            if len(sub) == 0:
                continue
            y_sub = sub["label"].to_numpy(dtype=np.int64)
            for method_name, pcol in prob_cols.items():
                p_sub = sub[pcol].to_numpy(dtype=np.float64)
                m = calibration_metrics(y_sub, p_sub, threshold=thresholds[method_name])
                rows.append({
                    "branch": branch,
                    "dev_role": role,
                    "subgroup": sg_name,
                    "method": method_name,
                    **m,
                })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    repo_root = Path(__file__).resolve().parents[1]
    ev_dir = repo_root / "docs" / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))

    manifest = verify_frozen_manifest(
        P["splits_dir"],
        required_files={"pilot_cohort_csv": experiments_dir / "pilot_cohort.csv"},
    )

    paired_path = experiments_dir / "paired_predictions.parquet"
    if not paired_path.is_file():
        raise FileNotFoundError(f"Missing aligned branch predictions at {paired_path}. Run scripts/join_branch_outputs.py first.")

    df = pd.read_parquet(paired_path)
    assert df["uid"].is_unique, "paired_predictions UIDs must be unique"
    assert not (df["split"] == "test").any(), "Locked test rows must never enter calibration!"

    cal_df = df[df["dev_role"] == "calibrate_tune"].copy()
    assert len(cal_df) > 0, "Empty calibrate_tune fold"

    branch_specs = [
        ("semantic", "logit_sem", "prob_sem", "sem_available", "truncated", "sem"),
        ("structural", "logit_str", "prob_str", "str_available", "node_truncated", "str"),
    ]

    out_cols = [
        "uid", "split", "dev_role", "label", "cve_id", "repo",
        "sem_available", "str_available", "both_available", "neither_available",
        "truncated", "node_truncated",
        "logit_sem", "prob_sem", "logit_str", "prob_str",
    ]
    cal_out = df[[c for c in out_cols if c in df.columns]].copy()

    thresholds_payload: dict = {
        "manifest_version": manifest["manifest_version"],
        "fit_role": "calibrate_tune",
        "test_rows_used": 0,
        "pilot_assess_rows_used": 0,
        "branches": {},
    }
    report_rows: list[dict] = []

    calibrator_records: dict[str, dict] = {}
    for branch_name, logit_col, raw_prob_col, avail_col, trunc_col, short in branch_specs:
        fit_sub = cal_df[cal_df[avail_col]].copy()
        sel = select_best_calibrator(
            logits=fit_sub[logit_col].to_numpy(dtype=np.float64),
            y=fit_sub["label"].to_numpy(dtype=np.int64),
            groups=fit_sub["cve_id"].to_numpy(),
            n_splits=5,
        )
        temp_scaler = sel["temperature_scaler"]
        platt_scaler = sel["platt_scaler"]
        selected_method = sel["selected_method"]

        all_logits = df[logit_col].to_numpy(dtype=np.float64)
        p_temp = np.where(df[avail_col].to_numpy(dtype=bool), temp_scaler.predict_proba(all_logits), np.nan)
        p_platt = np.where(df[avail_col].to_numpy(dtype=bool), platt_scaler.predict_proba(all_logits), np.nan)
        p_cal = p_platt if selected_method == "platt" else p_temp

        col_temp = f"prob_{short}_temp"
        col_platt = f"prob_{short}_platt"
        col_cal = f"prob_{short}_cal"
        cal_out[col_temp] = p_temp.astype(np.float32)
        cal_out[col_platt] = p_platt.astype(np.float32)
        cal_out[col_cal] = p_cal.astype(np.float32)

        # Verify strict rank preservation on held-out pilot_assess (monotonic calibration invariant)
        ass_mask = (cal_out["dev_role"] == "pilot_assess") & cal_out[avail_col]
        y_ass = cal_out.loc[ass_mask, "label"].to_numpy(dtype=np.int64)
        m_raw = calibration_metrics(y_ass, cal_out.loc[ass_mask, raw_prob_col].to_numpy(dtype=np.float64))
        m_tmp = calibration_metrics(y_ass, cal_out.loc[ass_mask, col_temp].to_numpy(dtype=np.float64))
        m_plt = calibration_metrics(y_ass, cal_out.loc[ass_mask, col_platt].to_numpy(dtype=np.float64))
        assert abs(m_raw["roc_auc"] - m_tmp["roc_auc"]) < 1e-4, f"{branch_name} temperature altered ROC-AUC!"
        assert abs(m_raw["roc_auc"] - m_plt["roc_auc"]) < 1e-4, f"{branch_name} platt altered ROC-AUC!"

        # Freeze operating thresholds strictly on calibrate_tune
        cal_mask = (cal_out["dev_role"] == "calibrate_tune") & cal_out[avail_col]
        y_cal = cal_out.loc[cal_mask, "label"].to_numpy(dtype=np.int64)
        thr_raw = find_operating_thresholds(y_cal, cal_out.loc[cal_mask, raw_prob_col].to_numpy(dtype=np.float64))
        thr_temp = find_operating_thresholds(y_cal, cal_out.loc[cal_mask, col_temp].to_numpy(dtype=np.float64))
        thr_platt = find_operating_thresholds(y_cal, cal_out.loc[cal_mask, col_platt].to_numpy(dtype=np.float64))
        thr_primary = thr_platt if selected_method == "platt" else thr_temp

        thresholds_payload["branches"][branch_name] = {
            "selected_calibration_method": selected_method,
            "primary_prob_col": col_cal,
            "primary_thresholds": thr_primary,
            "raw_thresholds": thr_raw,
            "temperature_thresholds": thr_temp,
            "platt_thresholds": thr_platt,
        }

        calibrator_records[branch_name] = {
            "branch": branch_name,
            "manifest_version": manifest["manifest_version"],
            "fit_role": "calibrate_tune",
            "test_rows_used": 0,
            "pilot_assess_rows_used": 0,
            "n_fit": sel["n_fit"],
            "n_vul_fit": sel["n_vul_fit"],
            "n_groups_fit": sel["n_groups_fit"],
            "cv_folds": sel["cv_folds"],
            "cv_oof_selection": sel["cv_oof_selection"],
            "selected_method": selected_method,
            "temperature": temp_scaler.to_dict(),
            "platt": platt_scaler.to_dict(),
            "monotonic_rank_preserved_on_pilot_assess": {
                "raw_roc_auc": m_raw["roc_auc"],
                "temperature_roc_auc": m_tmp["roc_auc"],
                "platt_roc_auc": m_plt["roc_auc"],
                "raw_pr_auc": m_raw["pr_auc"],
                "temperature_pr_auc": m_tmp["pr_auc"],
                "platt_pr_auc": m_plt["pr_auc"],
            },
        }

        report_rows.extend(
            _evaluate_branch_subgroups(
                cal_out,
                branch=branch_name,
                prob_cols={"raw": raw_prob_col, "temperature": col_temp, "platt": col_platt},
                thresholds={
                    "raw": thr_raw["best_f1"],
                    "temperature": thr_temp["best_f1"],
                    "platt": thr_platt["best_f1"],
                },
                trunc_col=trunc_col,
                avail_col=avail_col,
            )
        )

    assert not (cal_out["split"] == "test").any()
    cal_out_path = experiments_dir / "calibrated_branches.parquet"
    cal_out.to_parquet(cal_out_path, index=False)

    rep_df = pd.DataFrame(report_rows)
    rep_ev_path = ev_dir / "calibration_report.csv"
    rep_df.to_csv(rep_ev_path, index=False)
    rep_df.to_csv(experiments_dir / "calibration_report.csv", index=False)

    # Attach exact SHA-256 provenance linking frozen inputs -> calibrated outputs & Git state
    prov = build_provenance_record(
        script="scripts/calibrate_branches.py",
        repo_root=repo_root,
        manifest_version=manifest["manifest_version"],
        split_manifest_path=Path(P["splits_dir"]) / "split_manifest.json",
        inputs={
            "pilot_cohort_csv": experiments_dir / "pilot_cohort.csv",
            "paired_predictions_parquet": paired_path,
            "semantic_checkpoint": Path(P["semantic_ckpt"]),
            "structural_checkpoint": Path(P["structural_ckpt"]),
        },
        outputs={
            "calibrated_branches_parquet": cal_out_path,
            "calibration_report_csv": rep_ev_path,
        },
        seed=int(cfg["split"]["seed"]),
        missing_notes={
            "semantic_checkpoint": "stored_externally_on_drive_not_present_locally",
            "structural_checkpoint": "stored_externally_on_drive_not_present_locally",
        },
    )

    for branch_name, rec in calibrator_records.items():
        rec["provenance"] = prov
        fname = f"{branch_name}_calibrator.json"
        (ev_dir / fname).write_text(json.dumps(rec, indent=2), encoding="utf-8")
        (experiments_dir / fname).write_text(json.dumps(rec, indent=2), encoding="utf-8")

    thresholds_payload["provenance"] = prov
    (ev_dir / "thresholds.json").write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")
    (experiments_dir / "thresholds.json").write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")

    print(f"Branch Calibration COMPLETE in {time.perf_counter() - t0:.2f}s!\n", flush=True)
    pilot_all = rep_df[(rep_df["dev_role"] == "pilot_assess") & (rep_df["subgroup"] == "all")]
    print("=== Held-Out pilot_assess Calibration Summary (N = 1,523, 85 vul; test locked) ===")
    cols_show = ["branch", "method", "mean_pred_prob", "brier", "log_loss", "ece", "ece_adaptive", "pr_auc", "roc_auc", "threshold", "f1", "mcc", "recall"]
    print(pilot_all[cols_show].to_string(index=False))
    print("\n=== Held-Out pilot_assess Truncation Breakdown (Platt vs Raw) ===")
    pilot_tr = rep_df[(rep_df["dev_role"] == "pilot_assess") & (rep_df["subgroup"] != "all") & (rep_df["method"].isin(["raw", "platt"]))]
    print(pilot_tr[["branch", "subgroup", "method", "n", "vul", "mean_pred_prob", "brier", "log_loss", "ece"]].to_string(index=False))
    print("\nsaved ->", cal_out_path, "and docs/evidence/{semantic_calibrator.json,structural_calibrator.json,thresholds.json,calibration_report.csv}", flush=True)


if __name__ == "__main__":
    main()
