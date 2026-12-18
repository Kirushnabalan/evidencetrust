"""Automated tests for Git/SHA-256 provenance integrity, tamper detection, and backward compatibility."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from evidencetrust.utils.cache import sha256_file
from evidencetrust.utils.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    build_provenance_record,
    capture_git_state,
    hash_artifact_ref,
    is_valid_sha256,
    read_json_provenance,
    verify_provenance_block,
)

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"


def test_capture_git_state_records_real_commit_and_handles_non_git_dir(tmp_path):
    state = capture_git_state(ROOT)
    assert state["git_available"] is True
    assert isinstance(state["commit_sha"], str) and len(state["commit_sha"]) == 40
    assert isinstance(state["working_tree_dirty"], bool)
    assert isinstance(state["dirty_files_count"], int) and state["dirty_files_count"] >= 0

    no_git = capture_git_state(tmp_path)
    assert no_git["git_available"] is False
    assert no_git["commit_sha"] is None
    assert no_git["working_tree_dirty"] is None


def test_provenance_block_verifies_sha256_detects_tampering_and_rejects_fabrication(tmp_path):
    in_file = tmp_path / "inputs.parquet"
    out_file = tmp_path / "outputs.parquet"
    manifest_file = tmp_path / "split_manifest.json"
    missing_ckpt = tmp_path / "missing_checkpoint.pt"

    in_file.write_bytes(b"input-payload-v1")
    out_file.write_bytes(b"output-payload-v1")
    manifest_file.write_text('{"manifest_version": "v2.0"}', encoding="utf-8")

    prov = build_provenance_record(
        script="scripts/example.py",
        repo_root=ROOT,
        manifest_version="v2.0",
        split_manifest_path=manifest_file,
        inputs={"in_table": in_file, "remote_ckpt": missing_ckpt},
        outputs={"out_table": out_file},
        seed=42,
        missing_notes={"remote_ckpt": "stored_externally"},
    )
    assert prov["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert prov["inputs"]["remote_ckpt"]["exists"] is False
    assert prov["inputs"]["remote_ckpt"]["sha256"] is None
    assert prov["inputs"]["remote_ckpt"]["status"] == "stored_externally"
    assert is_valid_sha256(prov["inputs"]["in_table"]["sha256"])
    assert is_valid_sha256(prov["outputs"]["out_table"]["sha256"])

    # Valid intact artifacts pass verification
    ok, errs = verify_provenance_block(prov, {"in_table": in_file, "out_table": out_file})
    assert ok and not errs

    # Tampering 1 byte of an output artifact is caught immediately
    out_file.write_bytes(b"output-payload-TAMPERED")
    ok_t, errs_t = verify_provenance_block(prov, {"in_table": in_file, "out_table": out_file})
    assert not ok_t and any("SHA-256 mismatch" in e for e in errs_t)
    out_file.write_bytes(b"output-payload-v1")

    # Tampering 1 byte of an input artifact is caught immediately
    in_file.write_bytes(b"input-payload-TAMPERED")
    ok_i, errs_i = verify_provenance_block(prov, {"in_table": in_file, "out_table": out_file})
    assert not ok_i and any("SHA-256 mismatch" in e for e in errs_i)
    in_file.write_bytes(b"input-payload-v1")

    # Fabricated non-null sha256 on a missing artifact is rejected
    bad_prov = json.loads(json.dumps(prov))
    bad_prov["inputs"]["remote_ckpt"]["sha256"] = "0" * 64
    ok_f, errs_f = verify_provenance_block(bad_prov)
    assert not ok_f and any("non-null sha256" in e for e in errs_f)

    # Non-hex fabricated digest on an existing artifact is rejected
    bad_hex = json.loads(json.dumps(prov))
    bad_hex["inputs"]["in_table"]["sha256"] = "not-a-real-sha256"
    ok_h, errs_h = verify_provenance_block(bad_hex)
    assert not ok_h and any("invalid sha256" in e for e in errs_h)


def test_backward_compatibility_with_legacy_json_reports(tmp_path):
    legacy = tmp_path / "legacy_report.json"
    legacy.write_text(json.dumps({"branch": "semantic", "dev_pilot_assess": {"pr_auc": 0.25}}), encoding="utf-8")
    assert read_json_provenance(legacy) is None

    # Existing calibrator JSON files preserve all original keys while adding `provenance`
    sem_cal = json.loads((EV_DIR / "semantic_calibrator.json").read_text(encoding="utf-8"))
    for key in ("branch", "manifest_version", "fit_role", "selected_method", "temperature", "platt", "provenance"):
        assert key in sem_cal
    assert hash_artifact_ref(None)["sha256"] is None


def test_exported_provenance_ledger_and_downstream_reports_verify():
    ledger_path = EV_DIR / "provenance_ledger.json"
    assert ledger_path.is_file(), "Missing docs/evidence/provenance_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

    assert ledger["overall_status"] == "PASSED"
    assert ledger["n_errors"] == 0
    assert ledger["manifest_version"] == "v2.0"

    # Frozen split_manifest.json SHA-256 matches ledger byte-for-byte
    assert ledger["split_manifest_sha256"] == sha256_file(EV_DIR / "split_manifest.json")
    for key, chk in ledger["frozen_manifest_checks"].items():
        assert chk["manifest_match"] is True, f"Frozen manifest check failed for {key}"

    # All 5 downstream reports verify cleanly with recorded Git SHA and dirty flag
    for name in ("paired_predictions_summary", "semantic_calibrator", "structural_calibrator", "thresholds", "diagnostic_audit_manifest"):
        rep = ledger["downstream_provenance_reports"][name]
        assert rep["verified"] is True, f"Downstream provenance check failed for {name}: {rep.get('errors')}"
        assert isinstance(rep["git_commit_sha"], str) and len(rep["git_commit_sha"]) == 40
        assert isinstance(rep["working_tree_dirty"], bool)

    # Checkpoints absent locally must NEVER carry fabricated SHA-256 hashes
    for ck in ("semantic_checkpoint", "structural_checkpoint"):
        ref = ledger["checkpoints"][ck]
        if not ref["exists"]:
            assert ref["sha256"] is None

    # Diagnostic audit manifest matches on-disk CSV artifacts in docs/evidence/
    da = json.loads((EV_DIR / "diagnostic_audit_manifest.json").read_text(encoding="utf-8"))
    ok_da, errs_da = verify_provenance_block(
        da["provenance"],
        artifact_paths={
            "audit_sample_csv": EV_DIR / "audit_sample.csv",
            "reference_d1_csv": EV_DIR / "reference_d1.csv",
            "reference_d2_csv": EV_DIR / "reference_d2.csv",
            "reference_d3_csv": EV_DIR / "reference_d3.csv",
            "reference_d4_csv": EV_DIR / "reference_d4.csv",
            "audit_metrics_csv": EV_DIR / "audit_metrics.csv",
            "diagnostic_defects_csv": EV_DIR / "diagnostic_defects.csv",
            "natural_diagnostics_csv": EV_DIR / "natural_diagnostics.csv",
        },
    )
    assert ok_da, f"Diagnostic audit manifest mismatch: {errs_da}"


def test_no_premature_mlflow_imports_in_src_or_scripts():
    for folder in (ROOT / "src", ROOT / "scripts"):
        for py in sorted(folder.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("mlflow"), f"Unexpected mlflow import in {py}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("mlflow"), f"Unexpected mlflow from-import in {py}"
