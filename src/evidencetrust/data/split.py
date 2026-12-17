"""CVE-grouped (or repo-grouped), label-stratified splitting with multi-level overlap audits."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


from evidencetrust.data.dedup import code_hash


def _is_valid(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str).str.strip() != "") & (series.astype(str).str.lower() != "none")


def _union_linked_families(df: pd.DataFrame, base_groups: pd.Series) -> pd.Series:
    """Merge groups violating declared grouping constraints (Tasks D07 / D09):
      1. Records sharing the same non-empty `commit` (even across distinct CVE IDs) are unified.
      2. Records whose vulnerable `code_after` matches another record's `code` (normalised hash)
         are unified so pre-fix/post-fix families can never cross partition boundaries.
    """
    has_commit = "commit" in df.columns
    has_code_after = "code" in df.columns and "code_after" in df.columns and df["code_after"].notna().any()
    if not has_commit and not has_code_after:
        return base_groups

    g_vals = base_groups.tolist()
    uniq_g = sorted(set(g_vals))
    parent = {g: g for g in uniq_g}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Deterministic canonical root = lexicographically smaller group key
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Constraint 1: shared commit must never cross partitions even across distinct CVE IDs
    if has_commit:
        valid_cm = _is_valid(df["commit"])
        cm_to_group: dict[str, str] = {}
        for cm, ok, g in zip(df["commit"], valid_cm, g_vals):
            if not ok:
                continue
            key = str(cm).strip()
            if key in cm_to_group:
                union(cm_to_group[key], g)
            else:
                cm_to_group[key] = g

    # Constraint 2: linked vulnerable code_after <-> code families across CVEs
    if has_code_after:
        norm_col = df["norm_hash"].tolist() if "norm_hash" in df.columns else [code_hash(str(c)) for c in df["code"]]
        hash_to_groups: dict[str, set[str]] = {}
        for h, g in zip(norm_col, g_vals):
            hash_to_groups.setdefault(h, set()).add(g)

        for ca, g in zip(df["code_after"], g_vals):
            if pd.isna(ca) or not str(ca).strip():
                continue
            ha = code_hash(str(ca))
            for other_g in hash_to_groups.get(ha, ()):
                union(g, other_g)

    merged = [find(g) for g in g_vals]
    return pd.Series(merged, index=base_groups.index, dtype=str)


def make_groups(df: pd.DataFrame, group_by: str = "cve_id", link_vul_fixed: bool = True) -> pd.Series:
    """Build grouping key with clean fallback chain: group_by -> commit -> repo -> uid -> row_index,
    plus deterministic vulnerable/fixed family linking when `code` and `code_after` are present (D07/D09).

    Missing/None values in an intermediate fallback column are skipped cleanly so distinct
    records never collapse into a shared 'fb_None' bucket.
    """
    if group_by in df:
        raw = df[group_by].astype("object")
        valid = _is_valid(raw)
        g = raw.where(valid, None)
        if group_by == "repo":
            g = g.where(~valid, raw.astype(str).str.strip().str.lower())
    else:
        g = pd.Series([None] * len(df), index=df.index, dtype="object")

    for fb in ("commit", "repo", "uid"):
        if fb == group_by or fb not in df:
            continue
        col = df[fb].astype("object")
        valid_fb = _is_valid(col)
        need = g.isna()
        fill = need & valid_fb
        if fill.any():
            vals = col.astype(str).str.strip()
            if fb == "repo":
                vals = vals.str.lower()
            g = g.where(~fill, f"fb_{fb}_" + vals)

    still_missing = g.isna()
    if still_missing.any():
        g = g.where(~still_missing, "fb_idx_" + pd.Series(df.index, index=df.index).astype(str))
    g = g.astype(str)
    if link_vul_fixed:
        g = _union_linked_families(df, g)
    return g


def assign_splits(df, seed=42, n_folds=20, train_folds=14, val_folds=3, group_by="cve_id") -> pd.Series:
    groups = make_groups(df, group_by)
    n_folds = min(n_folds, groups.nunique())
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], groups)):
        fold[idx] = k
    order = np.random.default_rng(seed).permutation(n_folds)
    tr, va = order[:train_folds], order[train_folds:train_folds + val_folds]
    return pd.Series(np.where(np.isin(fold, tr), "train", np.where(np.isin(fold, va), "val", "test")),
                     index=df.index, name="split")


def _pairwise_overlap(values: pd.Series, split: pd.Series, lower: bool = False) -> dict[str, int]:
    valid = _is_valid(values)
    v = values.astype(str).str.strip()
    if lower:
        v = v.str.lower()
    sets = {s: set(v[(split == s) & valid]) for s in ("train", "val", "test")}
    return {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }


def summary(df, split, group_by="cve_id") -> dict:
    groups = make_groups(df, group_by)
    out: dict = {"group_by": group_by}
    for s in ("train", "val", "test"):
        m = split == s
        out[s] = {"n": int(m.sum()), "vul": int(df.loc[m, "label"].sum()),
                  "vul_ratio": round(float(df.loc[m, "label"].mean()), 4) if m.any() else 0.0,
                  "share": round(float(m.mean()), 4), "groups": int(groups[m].nunique())}
    out["group_overlap"] = _pairwise_overlap(groups, split)
    if "cve_id" in df:
        out["cve_overlap"] = _pairwise_overlap(df["cve_id"], split)
    if "commit" in df:
        out["commit_overlap"] = _pairwise_overlap(df["commit"], split)
    if "repo" in df:
        out["repo_overlap"] = _pairwise_overlap(df["repo"], split, lower=True)
    if "norm_hash" in df:
        out["duplicate_hash_overlap"] = _pairwise_overlap(df["norm_hash"], split)
    return out


LOCKED_SPLIT = "test"


def exclude_locked(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the locked test split. Every pre-freeze script must call this before inference or analysis."""
    return df[df["split"] != LOCKED_SPLIT].reset_index(drop=True)


def assign_val_parts(val_df: pd.DataFrame, seed: int = 42, group_by: str = "cve_id") -> pd.Series:
    """Split val into two CVE-grouped, label-stratified halves:
      'select' -> choose checkpoint / threshold / calibration
      'report' -> report preliminary metrics with those choices fixed
    Deterministic for a given seed, so it never needs to be saved to be reproduced."""
    groups = make_groups(val_df, group_by)
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    part = np.empty(len(val_df), dtype=object)
    for k, (_, idx) in enumerate(sgkf.split(val_df, val_df["label"], groups)):
        part[idx] = "select" if k == 0 else "report"
    return pd.Series(part, index=val_df.index, name="val_part")


DEV_VAL_ROLES = ("select", "fusion_fit", "calibrate_tune", "pilot_assess")


def assign_dev_roles(dev_df: pd.DataFrame, seed: int = 42, group_by: str = "cve_id") -> pd.Series:
    """Assign group-separated development roles (Task D17) on train + val only (test refused).

      train -> 'base_train'       (fit base semantic/structural detectors)
      val   -> 4 CVE-disjoint stratified folds:
        'select'          (base detector early-stopping checkpoint selection)
        'fusion_fit'      (fit fusion controls, EvidenceTrust gate, and risk models)
        'calibrate_tune'  (fit branch/fusion temperature calibrators & freeze decision thresholds)
        'pilot_assess'    (held-out development assessment role; never used for fitting/tuning)
    """
    if (dev_df["split"] == LOCKED_SPLIT).any():
        raise ValueError("Locked test rows cannot enter development role assignment.")
    roles = pd.Series("base_train", index=dev_df.index, name="dev_role", dtype="object")
    val_mask = dev_df["split"] == "val"
    if not val_mask.any():
        return roles
    val_sub = dev_df.loc[val_mask]
    groups = make_groups(val_sub, group_by)
    n_splits = min(len(DEV_VAL_ROLES), int(groups.nunique()))
    if n_splits < len(DEV_VAL_ROLES):
        raise ValueError(f"Need at least {len(DEV_VAL_ROLES)} distinct groups in val to form disjoint dev roles.")
    sgkf = StratifiedGroupKFold(n_splits=len(DEV_VAL_ROLES), shuffle=True, random_state=seed)
    val_roles = np.empty(len(val_sub), dtype=object)
    for k, (_, idx) in enumerate(sgkf.split(val_sub, val_sub["label"], groups)):
        val_roles[idx] = DEV_VAL_ROLES[k]
    roles.loc[val_mask] = val_roles
    return roles


def assert_no_linked_family_leakage(df: pd.DataFrame, split: pd.Series) -> dict[str, int]:
    """Verify linked vulnerable/fixed records sharing a CVE or commit never cross splits (Task D07).

    In EvidenceTrust, patched post-fix functions (`code_after`) are retained only as metadata
    on the pre-fix row and never injected as separate negative rows; additionally, every
    CVE ID and every fix commit must appear in at most one partition.
    """
    cve_ov = _pairwise_overlap(df["cve_id"], split) if "cve_id" in df else {"train_val": 0, "train_test": 0, "val_test": 0}
    commit_ov = _pairwise_overlap(df["commit"], split) if "commit" in df else {"train_val": 0, "train_test": 0, "val_test": 0}
    # Check if any vulnerable row's patched code_after equals another split's `code` (exact or normalised)
    after_cross = 0
    if "code_after" in df and "code" in df:
        norm_col = df["norm_hash"].tolist() if "norm_hash" in df.columns else [code_hash(str(c)) for c in df["code"]]
        hash_to_splits: dict[str, set[str]] = {}
        for h, sp in zip(norm_col, split):
            hash_to_splits.setdefault(h, set()).add(str(sp))
        for ca, sp in zip(df["code_after"], split):
            if pd.notna(ca) and str(ca).strip():
                ha = code_hash(str(ca))
                if any(other != str(sp) for other in hash_to_splits.get(ha, ())):
                    after_cross += 1
    report = {
        "cve_overlap_total": sum(cve_ov.values()),
        "commit_overlap_total": sum(commit_ov.values()),
        "code_after_cross_split_matches": int(after_cross),
    }
    if report["cve_overlap_total"] > 0 or report["commit_overlap_total"] > 0 or report["code_after_cross_split_matches"] > 0:
        raise AssertionError(f"Linked vulnerable/fixed family leakage detected: {report}")
    return report


def save_splits(df, split, out_dir, info) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        df.loc[split == s, ["uid", "label"]].to_csv(out_dir / f"{s}_ids.csv", index=False)
    (out_dir / "split_summary.json").write_text(json.dumps(info, indent=2))
