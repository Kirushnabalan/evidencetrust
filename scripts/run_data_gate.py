from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.data.dedup import deduplicate
from evidencetrust.data.load_megavul import load_records, summarise, to_frame
from evidencetrust.data.split import (
    DEV_VAL_ROLES,
    assert_no_linked_family_leakage,
    assign_dev_roles,
    assign_splits,
    exclude_locked,
    make_groups,
    save_splits,
    summary,
)
from evidencetrust.diagnostics.java_ast import extract_ast_statements
from evidencetrust.diagnostics.semantic import SENSITIVE_APIS
from evidencetrust.diagnostics.structural import _stmt_is_mapped
from evidencetrust.structural.cpg import load_joern_graph
from evidencetrust.utils.cache import collect_package_versions, hash_source_files, is_cache_valid, sha256_file
from evidencetrust.utils.config import load_config, set_seed

MANIFEST_VERSION = "v2.0-dec2026"
ROLE_PRIORITY = {"base_train": 0, "select": 1, "fusion_fit": 2, "calibrate_tune": 3, "pilot_assess": 4}


def _hash_seq(vals) -> str:
    return hashlib.sha1(str(list(vals)).encode("utf-8")).hexdigest()[:16]


def _hash_graph(nt, th, ns, rl, es, ed, er) -> str:
    """Hash ALL R-GCN node features (type, token_hash, is_sink, rel_line) and directed edges."""
    payload = f"{list(nt)}|{list(th)}|{list(ns)}|{list(rl)}|{list(es)}|{list(ed)}|{list(er)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split_manifest.json")
    ap.add_argument(
        "--refresh-diagnostics-only",
        action="store_true",
        help="preserve frozen v2.0-dec2026 clean.parquet & splits while refreshing verified D1-D4 pilot exports & V01",
    )
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    sp = cfg["split"]
    set_seed(sp["seed"])

    repo_root = Path(__file__).resolve().parents[1]
    ev_dir = repo_root / "docs" / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    tracker_dir = Path(cfg["drive_root"]) / "artifacts" / "tracker"
    tracker_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = Path(P["splits_dir"])

    if (splits_dir / "split_manifest.json").exists() and not a.force and not a.refresh_diagnostics_only:
        sys.exit(
            f"Manifest already frozen at {splits_dir / 'split_manifest.json'}. "
            "Pass --force to cut a new version or --refresh-diagnostics-only to refresh pilot diagnostic exports."
        )

    raw_path = Path(P["raw_json"])
    if a.refresh_diagnostics_only:
        print("[1-3/9] Preserving frozen v2.0-dec2026 clean.parquet & splits (verifying zero leakage under fixed rules)...", flush=True)
        clean = pd.read_parquet(P["clean"])
        split = clean["split"]
        info = summary(clean, split, sp["group_by"])
        assert sum(info["group_overlap"].values()) == 0
        assert_no_linked_family_leakage(clean, split)
    else:
        # Raw dataset checksum & counts
        print("[1/9] Computing raw dataset SHA-256 and loading megavul.json (D10)...", flush=True)
        raw_sha = sha256_file(raw_path)
        raw_bytes = raw_path.stat().st_size
        raw_df = to_frame(load_records(raw_path))
        raw_stats = summarise(raw_df, cfg["expected"])
        raw_manifest = {
            "task_id": "D10",
            "file": str(raw_path.name),
            "bytes": int(raw_bytes),
            "sha256": raw_sha,
            "summary": raw_stats,
        }
        (ev_dir / "raw_manifest.json").write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

        old_clean_path = Path(P["clean"])
        old_clean = pd.read_parquet(old_clean_path, columns=["uid", "split", "label"]) if old_clean_path.exists() else None
        old_n = int(len(old_clean)) if old_clean is not None else None

        # Corrected deduplication & lineage table
        print("[2/9] Running corrected literal-preserving deduplication (D11/D12)...", flush=True)
        clean, dedup_rep = deduplicate(raw_df)
        removed_vs_baseline = sorted(set(old_clean["uid"]) - set(clean["uid"])) if old_clean is not None else []
        dedup_payload = {
            "manifest_version": MANIFEST_VERSION,
            "raw": raw_stats,
            "dedup": dedup_rep,
            "delta_vs_1dec_baseline": {
                "baseline_n": old_n,
                "corrected_n": int(len(clean)),
                "removed_uids_count": len(removed_vs_baseline),
                "removed_uids": removed_vs_baseline,
            },
        }
        Path(P["dedup_report"]).write_text(json.dumps(dedup_payload, indent=2), encoding="utf-8")
        (ev_dir / "dedup_report.json").write_text(json.dumps(dedup_payload, indent=2), encoding="utf-8")

        lineage_rows = [
            {"stage": "raw_megavul_java", "n_records": int(raw_stats["total"]), "n_vul": int(raw_stats["vul"]),
             "n_non_vul": int(raw_stats["non_vul"]), "status": "verified", "notes": f"Official MegaVul-Java JSON (SHA-256: {raw_sha[:16]}...)"},
            {"stage": "historical_proposal_draft_40696", "n_records": 40696, "n_vul": None, "n_non_vul": None,
             "status": "unknown_historical_draft_superseded", "notes": "Earlier presentation figure; exact script state not preserved in Git."},
            {"stage": "baseline_1dec_fa20e3f", "n_records": 40578, "n_vul": 2318, "n_non_vul": 38260,
             "status": "superseded_pre_fix", "notes": "Commit fa20e3f dedup (pre-fix literal whitespace handling)."},
            {"stage": "corrected_dec2026_v2", "n_records": int(dedup_rep["output"]), "n_vul": int(dedup_rep["output_vul"]),
             "n_non_vul": int(dedup_rep["output_non_vul"]), "status": "active_frozen",
             "notes": "Single-pass Java lexical dedup + linked-family & commit-constrained split."},
        ]
        pd.DataFrame(lineage_rows).to_csv(ev_dir / "data_lineage.csv", index=False)

        # 3. D13-D16 + D07: Frozen CVE-grouped split + overlap audits
        print("[3/9] Generating frozen CVE-grouped split & overlap reports (D07/D13-D16)...", flush=True)
        split = assign_splits(clean, sp["seed"], sp["n_folds"], sp["train_folds"], sp["val_folds"], sp["group_by"])
        clean["split"] = split.values
        info = summary(clean, split, sp["group_by"])
        assert sum(info["group_overlap"].values()) == 0, "group leakage between splits!"
        linked_rep = assert_no_linked_family_leakage(clean, split)

        Path(P["clean"]).parent.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(P["clean"], index=False)
        save_splits(clean, split, splits_dir, {"manifest_version": MANIFEST_VERSION, "config": sp, **info, "linked_family_check": linked_rep})

        pairs = ("train_val", "train_test", "val_test")
        pd.DataFrame([{"partition_pair": p, "exact_norm_hash_overlap": int(info["duplicate_hash_overlap"][p])} for p in pairs]).to_csv(ev_dir / "overlap_code.csv", index=False)
        pd.DataFrame([{"partition_pair": p, "group_overlap": int(info["group_overlap"][p]), "cve_overlap": int(info["cve_overlap"][p]), "commit_overlap": int(info["commit_overlap"][p])} for p in pairs]).to_csv(ev_dir / "overlap_groups.csv", index=False)
        pd.DataFrame([{"partition_pair": p, "repo_overlap": int(info["repo_overlap"][p]), "policy_note": "Primary split is CVE-grouped (not repository-disjoint); disclosed explicitly per D08/D16."} for p in pairs]).to_csv(ev_dir / "overlap_repo.csv", index=False)

    # 4. Verify source-hashed cache provenance (Dec 15 Priority #4: NEVER stamp fresh manifest onto stale caches!)
    print("[4/9] Verifying source-hashed cache manifests for semantic_inputs & structural_inputs (D21)...", flush=True)
    clean_sha = sha256_file(P["clean"])
    env_vers = collect_package_versions()

    sem_code_hash = hash_source_files([
        repo_root / "src" / "evidencetrust" / "diagnostics" / "java_ast.py",
        repo_root / "src" / "evidencetrust" / "diagnostics" / "semantic.py",
        repo_root / "src" / "evidencetrust" / "semantic" / "tokenize.py",
    ])
    str_code_hash = hash_source_files([
        repo_root / "src" / "evidencetrust" / "diagnostics" / "java_ast.py",
        repo_root / "src" / "evidencetrust" / "diagnostics" / "structural.py",
        repo_root / "src" / "evidencetrust" / "structural" / "cpg.py",
    ])

    sem_in_path = Path(P["semantic_inputs"])
    ok_sem, reason_sem = is_cache_valid(
        sem_in_path,
        data_hash=clean_sha,
        config_params={"max_tokens": int(cfg["semantic"]["max_tokens"])},
        tokenizer_or_schema=f"{cfg['semantic']['model']}|d1_d2_ast_v2.1_legacy_sep",
        code_hash=sem_code_hash,
        env_versions=env_vers,
        verify_artifact_checksum=True,
    )
    if not ok_sem:
        sys.exit(f"semantic_inputs cache INVALID ({reason_sem}). Run `python scripts/build_semantic_inputs.py` first.")

    str_in_path = Path(P["structural_inputs"])
    ok_str, reason_str = is_cache_valid(
        str_in_path,
        data_hash=clean_sha,
        config_params={"max_nodes": int(cfg["structural"]["max_nodes"])},
        tokenizer_or_schema="joern_javasrc2cpg_5rel|d3_d4_col_span_v2.1",
        code_hash=str_code_hash,
        env_versions=env_vers,
        verify_artifact_checksum=True,
    )
    if not ok_str:
        sys.exit(f"structural_inputs cache INVALID ({reason_str}). Run `python scripts/build_structural_inputs.py` first.")

    sem_df = pd.read_parquet(sem_in_path)
    str_df = pd.read_parquet(str_in_path)
    assert (sem_df["uid"].to_numpy() == clean["uid"].to_numpy()).all(), "semantic_inputs UID alignment error"
    assert (str_df["uid"].to_numpy() == clean["uid"].to_numpy()).all(), "structural_inputs UID alignment error"

    # 5. D17, D17A, D17B: Group-separated dev roles, visible-hash audit & quarantine, pilot cohort
    print("[5/9] Building/verifying dev_roles.csv, full-feature visible_hash_audit.csv, and pilot_cohort.csv (D17/D17A/D17B)...", flush=True)
    dev_clean = exclude_locked(clean).copy()
    assert not (dev_clean["split"] == "test").any()
    dev_roles_path = tracker_dir / "dev_roles.csv"
    pilot_path = tracker_dir / "pilot_cohort.csv"
    all_roles = ("base_train",) + DEV_VAL_ROLES

    if a.refresh_diagnostics_only and dev_roles_path.exists():
        saved_roles = pd.read_csv(dev_roles_path, usecols=["uid", "dev_role"])
        dev_clean = dev_clean.merge(saved_roles, on="uid", how="inner", validate="one_to_one")
    else:
        dev_clean["dev_role"] = assign_dev_roles(dev_clean, seed=sp["seed"], group_by=sp["group_by"]).values
        dev_roles_df = dev_clean[["uid", "split", "dev_role", "label", "cve_id", "commit", "repo"]].copy()
        dev_roles_df.to_csv(dev_roles_path, index=False)

    # Verify zero CVE overlap between every pair of dev roles
    dev_groups = make_groups(dev_clean, sp["group_by"])
    for i, r1 in enumerate(all_roles):
        for r2 in all_roles[i + 1:]:
            ov = set(dev_groups[dev_clean["dev_role"] == r1]) & set(dev_groups[dev_clean["dev_role"] == r2])
            assert not ov, f"CVE overlap between dev roles {r1} and {r2}: {len(ov)}"

    # Compute exact model-visible input hashes on dev rows (D17A - includes node_is_sink & node_rel_line!)
    dev_sem = dev_clean[["uid", "split", "dev_role", "label", "cve_id"]].merge(
        sem_df[["uid", "input_ids", "n_tokens", "truncated"]], on="uid", how="inner", validate="one_to_one"
    )
    dev_str = dev_clean[["uid"]].merge(
        str_df[["uid", "graph_valid", "graph_state", "n_nodes_ref", "n_nodes_kept", "node_truncated",
                "node_type_ids", "node_token_hash", "node_is_sink", "node_rel_line", "edge_src", "edge_dst", "edge_rel"]],
        on="uid", how="inner", validate="one_to_one",
    )
    vis = dev_sem.merge(dev_str, on="uid", how="inner", validate="one_to_one")
    vis["vis_sem_hash"] = [_hash_seq(ids) for ids in vis["input_ids"]]
    vis["vis_str_hash"] = [
        _hash_graph(nt, th, ns, rl, es, ed, er)
        for nt, th, ns, rl, es, ed, er in zip(
            vis["node_type_ids"], vis["node_token_hash"], vis["node_is_sink"], vis["node_rel_line"],
            vis["edge_src"], vis["edge_dst"], vis["edge_rel"]
        )
    ]

    # Identify visible hashes spanning >1 dev_role and quarantine non-primary copies
    sem_role_counts = vis.groupby("vis_sem_hash")["dev_role"].nunique()
    str_role_counts = vis.groupby("vis_str_hash")["dev_role"].nunique()
    cross_sem_hashes = set(sem_role_counts[sem_role_counts > 1].index)
    cross_str_hashes = set(str_role_counts[str_role_counts > 1].index)

    vis["role_prio"] = vis["dev_role"].map(ROLE_PRIORITY)
    # For each cross-role hash, keep rows belonging to the highest-priority (lowest rank) role; quarantine other roles
    sem_keep_prio = vis.groupby("vis_sem_hash")["role_prio"].transform("min")
    str_keep_prio = vis.groupby("vis_str_hash")["role_prio"].transform("min")
    vis["cross_role_sem_dup"] = vis["vis_sem_hash"].isin(cross_sem_hashes)
    vis["cross_role_str_dup"] = vis["vis_str_hash"].isin(cross_str_hashes)
    vis["quarantined"] = (
        (vis["cross_role_sem_dup"] & (vis["role_prio"] > sem_keep_prio))
        | (vis["cross_role_str_dup"] & (vis["role_prio"] > str_keep_prio))
    )

    # Verify zero cross-role visible-hash overlap after quarantine!
    kept_vis = vis[~vis["quarantined"]]
    assert int((kept_vis.groupby("vis_sem_hash")["dev_role"].nunique() > 1).sum()) == 0
    assert int((kept_vis.groupby("vis_str_hash")["dev_role"].nunique() > 1).sum()) == 0

    audit_cols = [
        "uid", "split", "dev_role", "label", "cve_id",
        "vis_sem_hash", "vis_str_hash", "cross_role_sem_dup", "cross_role_str_dup", "quarantined",
    ]
    vis_audit_path = tracker_dir / "visible_hash_audit.csv"
    vis[vis["cross_role_sem_dup"] | vis["cross_role_str_dup"]][audit_cols].to_csv(vis_audit_path, index=False)

    vis_summary = {
        "task_id": "D17A",
        "total_dev_rows": int(len(vis)),
        "unique_vis_sem_hashes": int(vis["vis_sem_hash"].nunique()),
        "unique_vis_str_hashes": int(vis["vis_str_hash"].nunique()),
        "cross_role_sem_hashes_before_quarantine": int(len(cross_sem_hashes)),
        "cross_role_str_hashes_before_quarantine": int(len(cross_str_hashes)),
        "quarantined_rows_total": int(vis["quarantined"].sum()),
        "quarantined_by_role": vis.loc[vis["quarantined"], "dev_role"].value_counts().to_dict(),
        "cross_role_sem_hashes_after_quarantine": 0,
        "cross_role_str_hashes_after_quarantine": 0,
    }
    (ev_dir / "visible_hash_audit_summary.json").write_text(json.dumps(vis_summary, indent=2), encoding="utf-8")

    # D17B: Pilot cohort manifest (preserve exact frozen pilot_cohort.csv in refresh-diagnostics-only mode!)
    if a.refresh_diagnostics_only and pilot_path.exists():
        pilot_df = pd.read_csv(pilot_path)
        assert not (pilot_df["split"] == "test").any()
        # Verify zero cross-role visible-hash overlap inside frozen pilot_cohort under full R-GCN features!
        pil_vis = vis[vis["uid"].isin(set(pilot_df["uid"]))]
        assert int((pil_vis.groupby("vis_sem_hash")["dev_role"].nunique() > 1).sum()) == 0
        assert int((pil_vis.groupby("vis_str_hash")["dev_role"].nunique() > 1).sum()) == 0
    else:
        pilot_df = kept_vis[
            ["uid", "split", "dev_role", "label", "cve_id", "n_tokens", "truncated",
             "graph_valid", "graph_state", "n_nodes_ref", "n_nodes_kept", "node_truncated"]
        ].merge(dev_clean[["uid", "repo", "commit", "func_name"]], on="uid", how="left", validate="one_to_one")
        assert not (pilot_df["split"] == "test").any()
        pilot_df.to_csv(pilot_path, index=False)

    role_summary = {}
    for role in all_roles:
        sub_all = dev_clean[dev_clean["dev_role"] == role]
        sub_pil = pilot_df[pilot_df["dev_role"] == role]
        role_summary[role] = {
            "n_dev": int(len(sub_all)),
            "n_pilot_after_quarantine": int(len(sub_pil)),
            "vul_pilot": int(sub_pil["label"].sum()),
            "vul_rate_pilot": round(float(sub_pil["label"].mean()), 4) if len(sub_pil) else 0.0,
            "cves": int(sub_pil["cve_id"].nunique()),
            "truncated_sem_share": round(float(sub_pil["truncated"].mean()), 4) if len(sub_pil) else 0.0,
            "truncated_str_share": round(float(sub_pil["node_truncated"].mean()), 4) if len(sub_pil) else 0.0,
        }
    (ev_dir / "dev_roles_summary.json").write_text(
        json.dumps({"task_id": "D17/D17B", "test_rows_included": 0, "roles": role_summary}, indent=2),
        encoding="utf-8",
    )

    # 6. D18: Freeze manifest hashes
    print("[6/9] Freezing split_manifest.json SHA-256 hashes (D18)...", flush=True)
    hash_targets = {
        "megavul_raw_json": raw_path,
        "clean_parquet": Path(P["clean"]),
        "train_ids_csv": splits_dir / "train_ids.csv",
        "val_ids_csv": splits_dir / "val_ids.csv",
        "test_ids_csv": splits_dir / "test_ids.csv",
        "split_summary_json": splits_dir / "split_summary.json",
        "semantic_inputs_parquet": sem_in_path,
        "structural_inputs_parquet": str_in_path,
        "dev_roles_csv": dev_roles_path,
        "visible_hash_audit_csv": vis_audit_path,
        "pilot_cohort_csv": pilot_path,
    }
    split_manifest = {
        "task_id": "D18",
        "manifest_version": MANIFEST_VERSION,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "group_by": sp["group_by"],
        "seed": int(sp["seed"]),
        "n_total": int(len(clean)),
        "n_train": int((clean["split"] == "train").sum()),
        "n_val": int((clean["split"] == "val").sum()),
        "n_test_locked": int((clean["split"] == "test").sum()),
        "n_pilot_cohort_dev": int(len(pilot_df)),
        "sha256": {k: sha256_file(p) for k, p in hash_targets.items()},
    }
    (splits_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    (ev_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # 7. S04: Checkpoint provenance audit on existing CodeBERT checkpoint
    print("[7/9] Auditing Week-2 CodeBERT checkpoint provenance against frozen split (S04)...", flush=True)
    old_sem_preds_path = Path(P["semantic_preds"])
    new_train_uids = set(clean.loc[clean["split"] == "train", "uid"])
    new_val_uids = set(clean.loc[clean["split"] == "val", "uid"])
    new_test_uids = set(clean.loc[clean["split"] == "test", "uid"])

    ckpt_audit: dict = {
        "task_id": "S04",
        "manifest_version_target": MANIFEST_VERSION,
        "frozen_train_count": len(new_train_uids),
        "frozen_train_ids_sha256": split_manifest["sha256"]["train_ids_csv"],
    }
    if old_sem_preds_path.exists():
        old_sp = pd.read_parquet(old_sem_preds_path, columns=["uid", "split"])
        old_train_uids = set(old_sp.loc[old_sp["split"] == "train", "uid"])
        leaked_to_new_val = len(old_train_uids & new_val_uids)
        leaked_to_new_test = len(old_train_uids & new_test_uids)
        exact_match = (old_train_uids == new_train_uids)
        ckpt_audit.update({
            "existing_preds_file": str(old_sem_preds_path.name),
            "existing_train_count": len(old_train_uids),
            "exact_train_id_match": exact_match,
            "old_train_uids_now_in_new_val": leaked_to_new_val,
            "old_train_uids_now_in_new_test": leaked_to_new_test,
            "prior_selection_protocol_issue": "Historical Week-2 checkpoint selected best epoch on full val (6,113 rows) before isolated dev_role='select' existed.",
            "decision": "REUSABLE" if exact_match else "REJECTED_RETRAIN_REQUIRED",
            "action_required": (
                "Proceed with existing checkpoint"
                if exact_match
                else "Re-run scripts/train_semantic.py on Colab GPU (Task S05) using frozen v2.0-dec2026 train split and dev_role='select' early stopping."
            ),
        })
    else:
        ckpt_audit.update({"decision": "NO_EXISTING_CHECKPOINT", "action_required": "Run Task S05."})
    (ev_dir / "checkpoint_audit.json").write_text(json.dumps(ckpt_audit, indent=2), encoding="utf-8")

    # 8. T08 & A08/B07/C08/E05: Graph-size distribution + D1-D4 pilot parquet exports
    print("[8/9] Exporting graph_sizes.csv (T08) and d1-d4_pilot.parquet (A08/B07/C08/E05)...", flush=True)
    pilot_uids = pilot_df[["uid", "split", "dev_role", "label"]].copy()

    # T08: Pre-cap graph sizes on dev pilot cohort
    gs_df = pilot_uids.merge(str_df[["uid", "n_nodes_ref", "n_edges_ref", "node_truncated"]], on="uid", how="inner")
    gs_rows = []
    for grp_name, sub in [
        ("dev_pilot_all", gs_df),
        ("dev_pilot_vul", gs_df[gs_df["label"] == 1]),
        ("dev_pilot_non_vul", gs_df[gs_df["label"] == 0]),
    ] + [(f"role_{r}", gs_df[gs_df["dev_role"] == r]) for r in all_roles]:
        n = len(sub)
        nn = sub["n_nodes_ref"]
        gs_rows.append({
            "subgroup": grp_name,
            "n": int(n),
            "median_nodes": float(nn.median()),
            "p75_nodes": float(nn.quantile(0.75)),
            "p90_nodes": float(nn.quantile(0.90)),
            "p95_nodes": float(nn.quantile(0.95)),
            "max_nodes": int(nn.max()),
            "gt_128_count": int((nn > 128).sum()),
            "gt_128_share": round(float((nn > 128).mean()), 4),
            "gt_256_count": int((nn > 256).sum()),
            "gt_256_share": round(float((nn > 256).mean()), 4),
            "gt_512_count": int((nn > 512).sum()),
            "gt_512_share": round(float((nn > 512).mean()), 4),
        })
    pd.DataFrame(gs_rows).to_csv(ev_dir / "graph_sizes.csv", index=False)

    # A08: d1_pilot.parquet (explicitly separating d1_legacy_regex from revised AST D1!)
    d1_cols = [
        "uid", "n_tokens", "n_visible_tokens", "truncated", "visible_char_end", "visible_lines", "total_lines",
        "d1_raw", "d1_legacy_regex", "d1", "d1_call_complete", "d1_call_state", "n_ast_calls", "n_visible_ast_calls",
        "d1_sink_complete", "d1_sink_state", "n_sensitive_calls", "n_omitted_sinks",
    ]
    d1_pilot = pilot_uids.merge(sem_df[d1_cols], on="uid", how="inner", validate="one_to_one")
    d1_pilot.to_parquet(tracker_dir / "d1_pilot.parquet", index=False)

    # B07: d2_pilot.parquet (explicitly separating d2_legacy_identifier from revised lexical def-use D2!)
    d2_cols = [
        "uid", "n_tokens", "truncated",
        "d2_legacy_identifier", "d2", "d2_orig_state", "d2_defuse", "d2_defuse_state",
        "n_defuse_pairs", "n_visible_defuse_pairs",
        "d2_sink_defuse", "d2_sink_defuse_state", "n_sink_defuse_pairs",
    ]
    d2_pilot = pilot_uids.merge(sem_df[d2_cols], on="uid", how="inner", validate="one_to_one")
    d2_pilot.to_parquet(tracker_dir / "d2_pilot.parquet", index=False)

    # C08: d3_pilot.parquet (column-span D3 + mapping mode + shared-line statement count!)
    d3_cols = [
        "uid", "graph_missing", "graph_valid", "graph_state", "n_nodes_ref", "n_nodes_kept", "node_truncated",
        "mapped_exec_lines", "total_exec_lines", "mapped_sink_lines", "total_sink_lines", "n_unmapped_sinks",
        "n_ast_statements", "n_shared_line_stmts", "mapped_stmts_ref", "mapped_stmts_kept",
        "d3_raw", "d3", "d3_sink", "d3_extract", "d3_convert", "d3_stmt_state", "d3_sink_stmt", "d3_sink_state",
        "d3_mapping_mode",
    ]
    d3_pilot = pilot_uids.merge(str_df[d3_cols], on="uid", how="inner", validate="one_to_one")
    d3_pilot.to_parquet(tracker_dir / "d3_pilot.parquet", index=False)

    # E05: d4_pilot.parquet
    d4_cols = [
        "uid", "graph_missing", "graph_valid", "graph_state", "n_edges_ref", "n_edges_kept",
        "n_critical_edges_ref", "n_critical_edges_kept",
        "d4", "d4_state", "d4_overall_edge_share", "n_applicable_rels",
        "d4_critical", "d4_critical_state", "d4_ast", "d4_cfg", "d4_cdg", "d4_dfg", "d4_call",
    ]
    d4_pilot = pilot_uids.merge(str_df[d4_cols], on="uid", how="inner", validate="one_to_one")
    d4_pilot.to_parquet(tracker_dir / "d4_pilot.parquet", index=False)

    diag_summary = {
        "pilot_n": int(len(pilot_uids)),
        "d1": {
            "d1_raw_mean": round(float(d1_pilot["d1_raw"].mean()), 4),
            "d1_call_state": d1_pilot["d1_call_state"].value_counts().to_dict(),
            "d1_sink_state": d1_pilot["d1_sink_state"].value_counts().to_dict(),
            "n_omitted_sinks_total": int(d1_pilot["n_omitted_sinks"].sum()),
        },
        "d2": {
            "d2_orig_state": d2_pilot["d2_orig_state"].value_counts().to_dict(),
            "d2_defuse_state": d2_pilot["d2_defuse_state"].value_counts().to_dict(),
            "d2_sink_defuse_state": d2_pilot["d2_sink_defuse_state"].value_counts().to_dict(),
        },
        "d3": {
            "d3_extract_mean": round(float(d3_pilot["d3_extract"].dropna().mean()), 4),
            "d3_convert_mean": round(float(d3_pilot["d3_convert"].dropna().mean()), 4),
            "d3_stmt_state": d3_pilot["d3_stmt_state"].value_counts().to_dict(),
            "d3_sink_state": d3_pilot["d3_sink_state"].value_counts().to_dict(),
        },
        "d4": {
            "d4_mean": round(float(d4_pilot["d4"].mean()), 4),
            "d4_state": d4_pilot["d4_state"].value_counts().to_dict(),
            "d4_critical_mean": round(float(d4_pilot["d4_critical"].dropna().mean()), 4),
            "d4_critical_state": d4_pilot["d4_critical_state"].value_counts().to_dict(),
        },
    }
    (ev_dir / "pilot_diagnostics_summary.json").write_text(json.dumps(diag_summary, indent=2), encoding="utf-8")

    # 9. V01 & C03/C04: Stratified 20-function pilot audit set — strictly excludes BOTH `test` AND `pilot_assess`!
    print("[9/9] Selecting stratified 20-function pilot audit set (V01, excluding pilot_assess & test)...", flush=True)
    audit_roles = {"select", "fusion_fit", "calibrate_tune"}
    val_pool = (
        pilot_df[(pilot_df["split"] == "val") & (pilot_df["dev_role"].isin(audit_roles))]
        .merge(dev_clean[["uid", "code", "graph_path", "n_lines"]], on="uid", how="inner", validate="one_to_one")
        .merge(d1_pilot[["uid", "d1_raw", "d1_legacy_regex", "d1_call_complete", "d1_sink_complete", "d1_sink_state", "n_ast_calls", "n_sensitive_calls"]], on="uid")
        .merge(d2_pilot[["uid", "d2_legacy_identifier", "d2", "d2_defuse", "d2_defuse_state", "n_defuse_pairs"]], on="uid")
        .merge(d3_pilot[["uid", "d3_raw", "d3_extract", "d3_convert", "d3_mapping_mode", "n_ast_statements", "n_shared_line_stmts"]], on="uid")
        .merge(d4_pilot[["uid", "d4", "d4_critical", "d4_critical_state", "n_edges_ref", "n_edges_kept"]], on="uid")
    )
    assert not (val_pool["split"] == "test").any()
    assert not (val_pool["dev_role"] == "pilot_assess").any(), "audit sample must never draw from pilot_assess!"

    strata_defs = [
        ("short_full_graph", (~val_pool["truncated"]) & (~val_pool["node_truncated"])),
        ("sem_only_truncated", (val_pool["truncated"]) & (~val_pool["node_truncated"])),
        ("str_only_truncated", (~val_pool["truncated"]) & (val_pool["node_truncated"])),
        ("dual_truncated", (val_pool["truncated"]) & (val_pool["node_truncated"])),
    ]
    rng = np.random.default_rng(sp["seed"])
    picked_parts = []
    for s_name, mask in strata_defs:
        cand = val_pool[mask].sort_values("uid").reset_index(drop=True)
        # Prefer balanced vul/non-vul (2 vul + 3 non-vul where available) and include at least 1 sink case
        vul_c = cand[cand["label"] == 1]
        non_c = cand[cand["label"] == 0]
        n_v = min(2, len(vul_c))
        n_nv = min(5 - n_v, len(non_c))
        v_idx = rng.choice(len(vul_c), size=n_v, replace=False) if n_v > 0 else []
        nv_idx = rng.choice(len(non_c), size=n_nv, replace=False) if n_nv > 0 else []
        chosen = pd.concat([vul_c.iloc[v_idx], non_c.iloc[nv_idx]], ignore_index=True)
        # Ensure exact 5 per stratum if one class had < target
        if len(chosen) < 5:
            rem = cand[~cand["uid"].isin(chosen["uid"])]
            extra = rem.iloc[rng.choice(len(rem), size=min(5 - len(chosen), len(rem)), replace=False)]
            chosen = pd.concat([chosen, extra], ignore_index=True)
        chosen["audit_stratum"] = s_name
        picked_parts.append(chosen)

    audit_20 = pd.concat(picked_parts, ignore_index=True)
    assert len(audit_20) == 20 and audit_20["uid"].is_unique
    assert not (audit_20["split"] == "test").any()
    assert not (audit_20["dev_role"] == "pilot_assess").any()

    audit_csv_cols = [
        "uid", "audit_stratum", "split", "dev_role", "label", "cve_id", "repo", "func_name",
        "n_lines", "n_tokens", "truncated", "n_nodes_ref", "n_nodes_kept", "node_truncated",
        "n_ast_calls", "n_sensitive_calls", "n_defuse_pairs", "n_ast_statements", "n_shared_line_stmts",
        "n_edges_ref", "n_edges_kept",
        "d1_raw", "d1_legacy_regex", "d1_call_complete", "d1_sink_complete", "d1_sink_state",
        "d2_legacy_identifier", "d2_defuse", "d2_defuse_state",
        "d3_raw", "d3_extract", "d3_convert", "d3_mapping_mode",
        "d4", "d4_critical", "d4_critical_state",
    ]
    audit_20[audit_csv_cols].to_csv(ev_dir / "audit_sample.csv", index=False)

    # C03 / C04: Statement reference + column-span CPG mappings + ambiguity flags on the 20 audit functions
    graph_dir = Path(P["graph_dir"])
    stmt_refs = []
    for row in audit_20.itertuples(index=False):
        stmts = extract_ast_statements(row.code, SENSITIVE_APIS)
        grec = load_joern_graph(graph_dir / str(row.graph_path), row.code, max_nodes=int(cfg["structural"]["max_nodes"]))
        ref_lines = set(grec["ref_source_lines"])
        kept_lines = set(grec["kept_source_lines"])
        ref_locs = grec.get("ref_node_locs")
        kept_locs = grec.get("kept_node_locs")
        line_freq: dict[int, int] = {}
        for s in stmts:
            for ln in range(s["start_line"], s["end_line"] + 1):
                line_freq[ln] = line_freq.get(ln, 0) + 1
        mapped_stmts = []
        for sid, s in enumerate(stmts):
            span = range(s["start_line"], s["end_line"] + 1)
            in_ref = _stmt_is_mapped(s, ref_lines, ref_locs)
            in_kept = _stmt_is_mapped(s, kept_lines, kept_locs)
            ambiguous = any(line_freq[ln] > 1 for ln in span)
            mapped_stmts.append({
                "stmt_id": sid,
                "node_type": s["type"],
                "start_line": s["start_line"],
                "start_col": s["start_col"],
                "end_line": s["end_line"],
                "end_col": s["end_col"],
                "has_sensitive_sink": bool(s["has_sensitive_sink"]),
                "mapped_in_extracted_cpg": bool(in_ref),
                "mapped_in_retained_rgcn": bool(in_kept),
                "shared_line_ambiguous": bool(ambiguous),
            })
        stmt_refs.append({
            "uid": row.uid,
            "audit_stratum": row.audit_stratum,
            "func_name": row.func_name,
            "n_ast_statements": len(mapped_stmts),
            "n_mapped_extracted": sum(1 for x in mapped_stmts if x["mapped_in_extracted_cpg"]),
            "n_mapped_retained": sum(1 for x in mapped_stmts if x["mapped_in_retained_rgcn"]),
            "n_shared_line_ambiguous": sum(1 for x in mapped_stmts if x["shared_line_ambiguous"]),
            "statements": mapped_stmts[:30],  # cap inline dump per function while totals stay exact
        })
    (ev_dir / "statement_reference.json").write_text(
        json.dumps({"task_ids": ["C03", "C04", "V01"], "n_functions": len(stmt_refs), "functions": stmt_refs}, indent=2),
        encoding="utf-8",
    )

    print(f"\nData Gate + Pilot Exports COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)
    print(json.dumps({
        "manifest_version": MANIFEST_VERSION,
        "clean_rows": int(len(clean)),
        "splits": {s: info[s]["n"] for s in ("train", "val", "test")},
        "pilot_cohort_dev": int(len(pilot_df)),
        "quarantined_visible_dups": int(vis["quarantined"].sum()),
        "checkpoint_audit_decision": ckpt_audit["decision"],
        "audit_sample_n": int(len(audit_20)),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
