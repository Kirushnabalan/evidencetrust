"""Join semantic & structural branch outputs by canonical UID with strict metadata & provenance checks.

Produces `artifacts/experiments/paired_predictions.parquet` containing unique, canonical-UID-aligned rows
across the development pilot cohort (`train + val` only; `0` test rows), retaining unmatched/unavailable
branch cases via explicit `sem_available` and `str_available` boolean masks.

Raises ValueError if ANY branch row contradicts the canonical pilot cohort on `split`, `label`, or `dev_role`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import build_provenance_record


def _validate_branch_alignment(
    base: pd.DataFrame,
    branch_df: pd.DataFrame,
    branch_name: str,
) -> None:
    """Reject any branch prediction whose `split`, `label`, or `dev_role` contradicts `pilot_df`."""
    if "split" in branch_df.columns and (branch_df["split"] == "test").any():
        raise ValueError(f"{branch_name} contains locked test rows!")
    common_meta = [c for c in ("split", "label", "dev_role") if c in branch_df.columns and c in base.columns]
    if not common_meta:
        return
    chk = base[["uid"] + common_meta].merge(
        branch_df[["uid"] + common_meta],
        on="uid",
        how="inner",
        suffixes=("_pilot", f"_{branch_name}"),
        validate="one_to_one",
    )
    for col in common_meta:
        a = chk[f"{col}_pilot"]
        b = chk[f"{col}_{branch_name}"]
        # Compare strictly (missing in branch is also a mismatch!)
        mismatch = a.isna() != b.isna()
        both_ok = (~a.isna()) & (~b.isna())
        if both_ok.any():
            mismatch = mismatch | (both_ok & (a.astype(str) != b.astype(str)))
        if mismatch.any():
            bad_uids = chk.loc[mismatch, "uid"].head(5).tolist()
            raise ValueError(
                f"Branch metadata mismatch in '{branch_name}' on column '{col}': "
                f"{int(mismatch.sum())} conflicting rows (sample UIDs: {bad_uids})"
            )


def join_branches(
    pilot_df: pd.DataFrame,
    sem_logits: pd.DataFrame,
    str_logits: pd.DataFrame,
    d1_df: pd.DataFrame | None = None,
    d2_df: pd.DataFrame | None = None,
    d3_df: pd.DataFrame | None = None,
    d4_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Canonical-UID left join anchored on `pilot_df`, enforcing exact metadata agreement & availability masks."""
    if not pilot_df["uid"].is_unique:
        raise ValueError("pilot_df UIDs must be unique")
    if (pilot_df["split"] == "test").any():
        raise ValueError("Locked test rows cannot enter paired development predictions")
    if not sem_logits["uid"].is_unique:
        raise ValueError("sem_logits UIDs must be unique")
    if not str_logits["uid"].is_unique:
        raise ValueError("str_logits UIDs must be unique")

    base = pilot_df[["uid", "split", "dev_role", "label", "cve_id", "repo"]].copy()
    _validate_branch_alignment(base, sem_logits, "semantic")
    _validate_branch_alignment(base, str_logits, "structural")

    sem_sub = sem_logits[["uid", "logit_sem", "prob_sem", "sem_available"]].copy()
    str_sub = str_logits[["uid", "logit_str", "prob_str", "str_available"]].copy()

    paired = base.merge(sem_sub, on="uid", how="left", validate="one_to_one")
    paired = paired.merge(str_sub, on="uid", how="left", validate="one_to_one")
    paired["sem_available"] = (
        paired["sem_available"].eq(True)
        & paired["logit_sem"].notna()
        & np.isfinite(paired["logit_sem"].fillna(0.0))
        & paired["prob_sem"].notna()
    )
    paired["str_available"] = (
        paired["str_available"].eq(True)
        & paired["logit_str"].notna()
        & np.isfinite(paired["logit_str"].fillna(0.0))
        & paired["prob_str"].notna()
    )
    paired["both_available"] = paired["sem_available"] & paired["str_available"]
    paired["neither_available"] = (~paired["sem_available"]) & (~paired["str_available"])

    # Optionally join compact D1-D4 pilot columns after validating metadata alignment
    for name, df_diag, drop_dups in [
        ("d1_pilot", d1_df, ["split", "dev_role", "label"]),
        ("d2_pilot", d2_df, ["split", "dev_role", "label", "n_tokens", "truncated"]),
        ("d3_pilot", d3_df, ["split", "dev_role", "label"]),
        ("d4_pilot", d4_df, ["split", "dev_role", "label", "graph_missing", "graph_valid", "graph_state"]),
    ]:
        if df_diag is not None:
            _validate_branch_alignment(base, df_diag, name)
            cols = [c for c in df_diag.columns if c not in drop_dups and (c == "uid" or c not in paired.columns)]
            paired = paired.merge(df_diag[cols], on="uid", how="left", validate="one_to_one")

    assert paired["uid"].is_unique
    assert len(paired) == len(pilot_df)
    assert not (paired["split"] == "test").any()
    assert np.isfinite(paired.loc[paired["sem_available"], "logit_sem"]).all()
    assert np.isfinite(paired.loc[paired["str_available"], "logit_str"]).all()

    summary = {
        "n_rows": int(len(paired)),
        "test_rows": 0,
        "metadata_alignment_verified": ["uid", "split", "label", "dev_role"],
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
    P = cfg["abs"]
    repo_root = Path(__file__).resolve().parents[1]
    experiments_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))
    splits_dir = Path(P["splits_dir"])

    pilot_path = experiments_dir / "pilot_cohort.csv"
    sem_logits_path = experiments_dir / "semantic_logits.parquet"
    str_logits_path = experiments_dir / "structural_logits.parquet"
    d1_path = experiments_dir / "d1_pilot.parquet"
    d2_path = experiments_dir / "d2_pilot.parquet"
    d3_path = experiments_dir / "d3_pilot.parquet"
    d4_path = experiments_dir / "d4_pilot.parquet"

    pilot_df = pd.read_csv(pilot_path)
    sem_logits = pd.read_parquet(sem_logits_path)
    str_logits = pd.read_parquet(str_logits_path)

    d1 = pd.read_parquet(d1_path) if d1_path.exists() else None
    d2 = pd.read_parquet(d2_path) if d2_path.exists() else None
    d3 = pd.read_parquet(d3_path) if d3_path.exists() else None
    d4 = pd.read_parquet(d4_path) if d4_path.exists() else None

    paired, summary = join_branches(pilot_df, sem_logits, str_logits, d1, d2, d3, d4)
    out_path = experiments_dir / "paired_predictions.parquet"
    paired.to_parquet(out_path, index=False)

    manifest_path = splits_dir / "split_manifest.json"
    manifest_ver = json.loads(manifest_path.read_text(encoding="utf-8")).get("manifest_version") if manifest_path.is_file() else None
    summary["provenance"] = build_provenance_record(
        script="scripts/join_branch_outputs.py",
        repo_root=repo_root,
        manifest_version=manifest_ver,
        split_manifest_path=manifest_path,
        inputs={
            "pilot_cohort_csv": pilot_path,
            "semantic_logits_parquet": sem_logits_path,
            "structural_logits_parquet": str_logits_path,
            "d1_pilot_parquet": d1_path if d1_path.exists() else None,
            "d2_pilot_parquet": d2_path if d2_path.exists() else None,
            "d3_pilot_parquet": d3_path if d3_path.exists() else None,
            "d4_pilot_parquet": d4_path if d4_path.exists() else None,
            "semantic_checkpoint": Path(P["semantic_ckpt"]),
            "structural_checkpoint": Path(P["structural_ckpt"]),
        },
        outputs={"paired_predictions_parquet": out_path},
        missing_notes={
            "semantic_checkpoint": "stored_externally_on_drive_not_present_locally",
            "structural_checkpoint": "stored_externally_on_drive_not_present_locally",
        },
    )
    sum_path = experiments_dir / "paired_predictions_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("saved ->", out_path, "and", sum_path, flush=True)


if __name__ == "__main__":
    main()
