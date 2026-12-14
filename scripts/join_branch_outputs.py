"""Join semantic & structural branch outputs by canonical UID with explicit availability masks (Task R12 / Branch Gate).

Produces `artifacts/tracker/paired_predictions.parquet` containing unique, canonical-UID-aligned rows
across the development pilot cohort (`train + val` only; `0` test rows), retaining unmatched/unavailable
branch cases via explicit `sem_available` and `str_available` boolean masks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.utils.config import load_config


def join_branches(
    pilot_df: pd.DataFrame,
    sem_logits: pd.DataFrame,
    str_logits: pd.DataFrame,
    d1_df: pd.DataFrame | None = None,
    d2_df: pd.DataFrame | None = None,
    d3_df: pd.DataFrame | None = None,
    d4_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Canonical-UID left join anchored on `pilot_df`, preserving explicit availability masks."""
    assert pilot_df["uid"].is_unique, "pilot_df UIDs must be unique"
    assert not (pilot_df["split"] == "test").any(), "test rows cannot enter paired development predictions"
    assert sem_logits["uid"].is_unique, "sem_logits UIDs must be unique"
    assert str_logits["uid"].is_unique, "str_logits UIDs must be unique"

    base = pilot_df[["uid", "split", "dev_role", "label", "cve_id", "repo"]].copy()
    sem_sub = sem_logits[["uid", "logit_sem", "prob_sem", "sem_available"]].copy()
    str_sub = str_logits[["uid", "logit_str", "prob_str", "str_available"]].copy()

    paired = base.merge(sem_sub, on="uid", how="left", validate="one_to_one")
    paired = paired.merge(str_sub, on="uid", how="left", validate="one_to_one")
    paired["sem_available"] = paired["sem_available"].fillna(False).astype(bool) & paired["logit_sem"].notna()
    paired["str_available"] = paired["str_available"].fillna(False).astype(bool) & paired["logit_str"].notna()
    paired["both_available"] = paired["sem_available"] & paired["str_available"]
    paired["neither_available"] = (~paired["sem_available"]) & (~paired["str_available"])

    # Optionally join compact D1-D4 pilot columns for downstream calibration & fusion convenience
    for df_diag, drop_dups in [
        (d1_df, ["split", "dev_role", "label"]),
        (d2_df, ["split", "dev_role", "label", "n_tokens", "truncated"]),
        (d3_df, ["split", "dev_role", "label"]),
        (d4_df, ["split", "dev_role", "label", "graph_missing", "graph_valid", "graph_state"]),
    ]:
        if df_diag is not None:
            cols = [c for c in df_diag.columns if c not in drop_dups and (c == "uid" or c not in paired.columns)]
            paired = paired.merge(df_diag[cols], on="uid", how="left", validate="one_to_one")

    assert paired["uid"].is_unique
    assert len(paired) == len(pilot_df)
    assert not (paired["split"] == "test").any()
    assert np.isfinite(paired.loc[paired["sem_available"], "logit_sem"]).all()
    assert np.isfinite(paired.loc[paired["str_available"], "logit_str"]).all()

    summary = {
        "task_id": "R12",
        "n_rows": int(len(paired)),
        "test_rows": 0,
        "sem_available_count": int(paired["sem_available"].sum()),
        "str_available_count": int(paired["str_available"].sum()),
        "both_available_count": int(paired["both_available"].sum()),
        "sem_only_count": int((paired["sem_available"] & (~paired["str_available"])).sum()),
        "str_only_count": int(((~paired["sem_available"]) & paired["str_available"]).sum()),
        "neither_available_count": int(paired["neither_available"].sum()),
        "role_counts": paired["dev_role"].value_counts().to_dict(),
    }
    return paired, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    tracker_dir = Path(cfg["drive_root"]) / "artifacts" / "tracker"

    pilot_df = pd.read_csv(tracker_dir / "pilot_cohort.csv")
    sem_logits = pd.read_parquet(tracker_dir / "semantic_logits.parquet")
    str_logits = pd.read_parquet(tracker_dir / "structural_logits.parquet")

    d1 = pd.read_parquet(tracker_dir / "d1_pilot.parquet") if (tracker_dir / "d1_pilot.parquet").exists() else None
    d2 = pd.read_parquet(tracker_dir / "d2_pilot.parquet") if (tracker_dir / "d2_pilot.parquet").exists() else None
    d3 = pd.read_parquet(tracker_dir / "d3_pilot.parquet") if (tracker_dir / "d3_pilot.parquet").exists() else None
    d4 = pd.read_parquet(tracker_dir / "d4_pilot.parquet") if (tracker_dir / "d4_pilot.parquet").exists() else None

    paired, summary = join_branches(pilot_df, sem_logits, str_logits, d1, d2, d3, d4)
    out_path = tracker_dir / "paired_predictions.parquet"
    paired.to_parquet(out_path, index=False)
    sum_path = tracker_dir / "paired_predictions_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("saved ->", out_path, "and", sum_path, flush=True)


if __name__ == "__main__":
    main()
