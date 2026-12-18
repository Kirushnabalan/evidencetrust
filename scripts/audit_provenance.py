from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from evidencetrust.utils.cache import sha256_file
from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    capture_git_state,
    hash_artifact_ref,
    verify_provenance_block,
)


def audit_artifact_chain(
    repo_root: Path,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Verify frozen manifest integrity and end-to-end SHA-256 lineage across artifacts."""
    P = cfg["abs"]
    ev_dir = repo_root / "docs" / "evidence"
    splits_dir = Path(P["splits_dir"])
    exp_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))

    errors: list[str] = []
    manifest_disk_path = splits_dir / "split_manifest.json"
    manifest_repo_path = ev_dir / "split_manifest.json"
    if not manifest_disk_path.is_file():
        return {"status": "FAILED", "error": f"Missing {manifest_disk_path}"}, [f"Missing {manifest_disk_path}"]

    split_manifest = json.loads(manifest_disk_path.read_text(encoding="utf-8"))
    repo_split_manifest_sha = sha256_file(manifest_repo_path) if manifest_repo_path.is_file() else None
    disk_split_manifest_sha = sha256_file(manifest_disk_path)
    if repo_split_manifest_sha and repo_split_manifest_sha != disk_split_manifest_sha:
        errors.append("docs/evidence/split_manifest.json diverges from splits/split_manifest.json")

    # 1. Verify every frozen hash in split_manifest.json against live disk artifacts
    frozen_targets: dict[str, Path] = {
        "megavul_raw_json": Path(P["raw_json"]),
        "clean_parquet": Path(P["clean"]),
        "train_ids_csv": splits_dir / "train_ids.csv",
        "val_ids_csv": splits_dir / "val_ids.csv",
        "test_ids_csv": splits_dir / "test_ids.csv",
        "split_summary_json": splits_dir / "split_summary.json",
        "semantic_inputs_parquet": Path(P["semantic_inputs"]),
        "structural_inputs_parquet": Path(P["structural_inputs"]),
        "dev_roles_csv": exp_dir / "dev_roles.csv",
        "visible_hash_audit_csv": exp_dir / "visible_hash_audit.csv",
        "pilot_cohort_csv": exp_dir / "pilot_cohort.csv",
    }
    expected_hashes = split_manifest.get("sha256", {})
    frozen_checks: dict[str, dict[str, Any]] = {}
    for key, fpath in frozen_targets.items():
        ref = hash_artifact_ref(fpath, role="frozen_manifest_target")
        exp_sha = expected_hashes.get(key)
        matched = (ref["sha256"] == exp_sha) if (ref["exists"] and exp_sha) else False
        if not matched:
            errors.append(f"frozen manifest hash mismatch for {key}")
        frozen_checks[key] = {**ref, "expected_sha256": exp_sha, "manifest_match": matched}

    # 2. Honest inventory of branch checkpoints and historical Colab outputs (no fabrication!)
    sem_ckpt_path = Path(P["semantic_ckpt"])
    str_ckpt_path = Path(P["structural_ckpt"])
    checkpoints = {
        "semantic_checkpoint": hash_artifact_ref(
            sem_ckpt_path,
            role="checkpoint",
            missing_status="stored_externally_on_drive_not_present_locally",
        ),
        "structural_checkpoint": hash_artifact_ref(
            str_ckpt_path,
            role="checkpoint",
            missing_status="stored_externally_on_drive_not_present_locally",
        ),
    }

    historical_branch_artifacts: dict[str, dict[str, Any]] = {}
    for key, fname in [
        ("semantic_logits_parquet", "semantic_logits.parquet"),
        ("structural_logits_parquet", "structural_logits.parquet"),
        ("semantic_report_json", "semantic_report.json"),
        ("structural_report_json", "structural_report.json"),
        ("semantic_train_history_json", "train_history.json"),
        ("structural_train_history_json", "training_history.json"),
        ("semantic_subgroups_csv", "semantic_subgroups.csv"),
    ]:
        fpath = exp_dir / fname
        ref = hash_artifact_ref(fpath, role="branch_output")
        entry: dict[str, Any] = {**ref}
        if fpath.is_file() and fpath.suffix == ".json":
            jdata = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(jdata.get("provenance"), dict):
                entry["has_embedded_provenance"] = True
                entry["recorded_git_commit_sha"] = jdata["provenance"].get("git", {}).get("commit_sha")
                entry["provenance_status"] = "verified_provenance_recorded"
            else:
                entry["has_embedded_provenance"] = False
                entry["recorded_git_commit_sha"] = None
                entry["provenance_status"] = "unrecorded_historical_gpu_run"
        historical_branch_artifacts[key] = entry

    # 3. Verify downstream reports that embed SHA-256 provenance chains
    downstream_reports: dict[str, dict[str, Any]] = {}
    downstream_specs = [
        (
            "paired_predictions_summary",
            exp_dir / "paired_predictions_summary.json",
            {
                "pilot_cohort_csv": exp_dir / "pilot_cohort.csv",
                "semantic_logits_parquet": exp_dir / "semantic_logits.parquet",
                "structural_logits_parquet": exp_dir / "structural_logits.parquet",
                "d1_pilot_parquet": exp_dir / "d1_pilot.parquet",
                "d2_pilot_parquet": exp_dir / "d2_pilot.parquet",
                "d3_pilot_parquet": exp_dir / "d3_pilot.parquet",
                "d4_pilot_parquet": exp_dir / "d4_pilot.parquet",
                "paired_predictions_parquet": exp_dir / "paired_predictions.parquet",
            },
        ),
        (
            "semantic_calibrator",
            ev_dir / "semantic_calibrator.json",
            {
                "pilot_cohort_csv": exp_dir / "pilot_cohort.csv",
                "paired_predictions_parquet": exp_dir / "paired_predictions.parquet",
                "calibrated_branches_parquet": exp_dir / "calibrated_branches.parquet",
                "calibration_report_csv": ev_dir / "calibration_report.csv",
            },
        ),
        (
            "structural_calibrator",
            ev_dir / "structural_calibrator.json",
            {
                "pilot_cohort_csv": exp_dir / "pilot_cohort.csv",
                "paired_predictions_parquet": exp_dir / "paired_predictions.parquet",
                "calibrated_branches_parquet": exp_dir / "calibrated_branches.parquet",
                "calibration_report_csv": ev_dir / "calibration_report.csv",
            },
        ),
        (
            "thresholds",
            ev_dir / "thresholds.json",
            {
                "pilot_cohort_csv": exp_dir / "pilot_cohort.csv",
                "paired_predictions_parquet": exp_dir / "paired_predictions.parquet",
                "calibrated_branches_parquet": exp_dir / "calibrated_branches.parquet",
                "calibration_report_csv": ev_dir / "calibration_report.csv",
            },
        ),
        (
            "diagnostic_audit_manifest",
            ev_dir / "diagnostic_audit_manifest.json",
            {
                "audit_sample_csv": ev_dir / "audit_sample.csv",
                "clean_parquet": Path(P["clean"]),
                "d1_pilot_parquet": exp_dir / "d1_pilot.parquet",
                "d2_pilot_parquet": exp_dir / "d2_pilot.parquet",
                "d3_pilot_parquet": exp_dir / "d3_pilot.parquet",
                "d4_pilot_parquet": exp_dir / "d4_pilot.parquet",
                "reference_d1_csv": ev_dir / "reference_d1.csv",
                "reference_d2_csv": ev_dir / "reference_d2.csv",
                "reference_d3_csv": ev_dir / "reference_d3.csv",
                "reference_d4_csv": ev_dir / "reference_d4.csv",
                "audit_metrics_csv": ev_dir / "audit_metrics.csv",
                "diagnostic_defects_csv": ev_dir / "diagnostic_defects.csv",
                "natural_diagnostics_csv": ev_dir / "natural_diagnostics.csv",
            },
        ),
    ]

    for name, report_path, file_map in downstream_specs:
        if not report_path.is_file():
            errors.append(f"missing downstream provenance report: {report_path.name}")
            downstream_reports[name] = {"exists": False, "verified": False, "errors": ["file_missing"]}
            continue
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        prov = payload.get("provenance")
        ok, errs = verify_provenance_block(prov, artifact_paths=file_map, require_clean_git=False)
        if prov and prov.get("split_manifest_sha256") != disk_split_manifest_sha:
            ok = False
            errs.append("split_manifest_sha256 mismatch with active frozen split_manifest.json")
        if not ok:
            errors.extend(f"{name}: {e}" for e in errs)
        downstream_reports[name] = {
            "file": report_path.name,
            "exists": True,
            "sha256": sha256_file(report_path),
            "verified": ok,
            "git_commit_sha": prov.get("git", {}).get("commit_sha") if isinstance(prov, dict) else None,
            "working_tree_dirty": prov.get("git", {}).get("working_tree_dirty") if isinstance(prov, dict) else None,
            "n_inputs_verified": sum(1 for v in (prov or {}).get("inputs", {}).values() if v.get("exists")),
            "n_outputs_verified": sum(1 for v in (prov or {}).get("outputs", {}).values() if v.get("exists")),
            "errors": errs,
        }

    # 4. Also hash derived binary/tabular artifacts directly for the central ledger
    derived_tables = {
        "d1_pilot_parquet": hash_artifact_ref(exp_dir / "d1_pilot.parquet", role="diagnostic_table"),
        "d2_pilot_parquet": hash_artifact_ref(exp_dir / "d2_pilot.parquet", role="diagnostic_table"),
        "d3_pilot_parquet": hash_artifact_ref(exp_dir / "d3_pilot.parquet", role="diagnostic_table"),
        "d4_pilot_parquet": hash_artifact_ref(exp_dir / "d4_pilot.parquet", role="diagnostic_table"),
        "paired_predictions_parquet": hash_artifact_ref(exp_dir / "paired_predictions.parquet", role="aligned_predictions"),
        "calibrated_branches_parquet": hash_artifact_ref(exp_dir / "calibrated_branches.parquet", role="calibrated_predictions"),
    }

    ledger = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "audited_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_version": split_manifest.get("manifest_version"),
        "split_manifest_sha256": disk_split_manifest_sha,
        "audit_git_state": capture_git_state(repo_root),
        "overall_status": "PASSED" if not errors else "FAILED",
        "n_errors": len(errors),
        "errors": errors,
        "frozen_manifest_checks": frozen_checks,
        "checkpoints": checkpoints,
        "historical_branch_artifacts": historical_branch_artifacts,
        "derived_tables": derived_tables,
        "downstream_provenance_reports": downstream_reports,
        "known_unrecorded_historical_gaps": [
            "Initial single-seed (seed=42) CodeBERT and R-GCN GPU runs preceded embedded Git-SHA provenance recording; their historical reports remain preserved unmodified with recorded_git_commit_sha=null.",
            "Trained .pt checkpoint weights (codebert.pt, rgcn.pt) reside on external Google Drive storage rather than local disk; their local SHA-256 digests are honestly recorded as null until verified in the GPU runtime.",
        ],
    }
    return ledger, errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify and export SHA-256 provenance ledger across EvidenceTrust artifacts.")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--check-only", action="store_true", help="verify without overwriting docs/evidence/provenance_ledger.json")
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    repo_root = Path(__file__).resolve().parents[1]
    ev_dir = repo_root / "docs" / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)

    ledger, errors = audit_artifact_chain(repo_root, cfg)
    if not a.check_only:
        out_path = ev_dir / "provenance_ledger.json"
        out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        print(f"saved -> {out_path}", flush=True)

    print(json.dumps({
        "overall_status": ledger["overall_status"],
        "manifest_version": ledger["manifest_version"],
        "audit_git_commit": ledger["audit_git_state"]["commit_short"],
        "working_tree_dirty": ledger["audit_git_state"]["working_tree_dirty"],
        "frozen_manifest_targets_verified": sum(1 for v in ledger["frozen_manifest_checks"].values() if v["manifest_match"]),
        "downstream_reports_verified": sum(1 for v in ledger["downstream_provenance_reports"].values() if v["verified"]),
        "n_errors": ledger["n_errors"],
        "errors": errors,
    }, indent=2), flush=True)

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
