"""Automated tests for Git/SHA-256 provenance integrity, tamper detection, and backward compatibility."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from evidencetrust.utils.cache import (
    CACHE_FINGERPRINT_PACKAGES,
    PROVENANCE_PACKAGES,
    collect_package_versions,
    hash_source_files,
    is_cache_valid,
    sha256_file,
    write_cache_manifest,
)
from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    build_provenance_record,
    capture_git_state,
    collect_runtime_device,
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


def test_cache_fingerprint_packages_unchanged_and_frozen_caches_remain_valid(tmp_path):
    assert CACHE_FINGERPRINT_PACKAGES == ("tree-sitter", "tree-sitter-java", "transformers", "pandas")
    default_env = collect_package_versions()
    assert tuple(default_env.keys()) == CACHE_FINGERPRINT_PACKAGES

    # Synthetic 4-package cache manifest remains valid under default collect_package_versions()
    cache_file = tmp_path / "sample.parquet"
    cache_file.write_bytes(b"frozen-cache-bytes")
    write_cache_manifest(
        cache_file,
        data_hash="datahash",
        config_params={"max_tokens": 510},
        tokenizer_or_schema="schema_v1",
        code_hash="codehash",
        env_versions=default_env,
    )
    ok_syn, reason_syn = is_cache_valid(
        cache_file,
        data_hash="datahash",
        config_params={"max_tokens": 510},
        tokenizer_or_schema="schema_v1",
        code_hash="codehash",
        env_versions=collect_package_versions(),
        verify_artifact_checksum=True,
    )
    assert ok_syn, f"Synthetic cache unexpectedly invalidated: {reason_syn}"

    # Verify live frozen caches remain valid (checks SHA-256 + manifest only; never loads test rows)
    cfg = load_config(ROOT / "configs" / "data.yaml")
    P = cfg["abs"]
    clean_p = Path(P["clean"])
    sem_p = Path(P["semantic_inputs"])
    str_p = Path(P["structural_inputs"])
    if clean_p.is_file() and sem_p.is_file() and str_p.is_file():
        clean_sha = sha256_file(clean_p)
        sem_code_hash = hash_source_files([
            ROOT / "src" / "evidencetrust" / "diagnostics" / "java_ast.py",
            ROOT / "src" / "evidencetrust" / "diagnostics" / "semantic.py",
            ROOT / "src" / "evidencetrust" / "semantic" / "tokenize.py",
        ])
        str_code_hash = hash_source_files([
            ROOT / "src" / "evidencetrust" / "diagnostics" / "java_ast.py",
            ROOT / "src" / "evidencetrust" / "diagnostics" / "structural.py",
            ROOT / "src" / "evidencetrust" / "structural" / "cpg.py",
        ])
        ok_sem, r_sem = is_cache_valid(
            sem_p,
            data_hash=clean_sha,
            config_params={"max_tokens": int(cfg["semantic"]["max_tokens"])},
            tokenizer_or_schema=f"{cfg['semantic']['model']}|d1_d2_ast_v2.1_legacy_sep",
            code_hash=sem_code_hash,
            env_versions=collect_package_versions(),
            verify_artifact_checksum=True,
        )
        ok_str, r_str = is_cache_valid(
            str_p,
            data_hash=clean_sha,
            config_params={"max_nodes": int(cfg["structural"]["max_nodes"])},
            tokenizer_or_schema="joern_javasrc2cpg_5rel|d3_d4_col_span_v2.1",
            code_hash=str_code_hash,
            env_versions=collect_package_versions(),
            verify_artifact_checksum=True,
        )
        assert ok_sem, f"Frozen semantic cache invalidated: {r_sem}"
        assert ok_str, f"Frozen structural cache invalidated: {r_str}"


def test_provenance_records_extended_packages_and_runtime_device(tmp_path):
    prov = build_provenance_record(script="scripts/test_dummy.py", repo_root=ROOT, manifest_version="v2.0")
    assert set(PROVENANCE_PACKAGES).issubset(set(prov["packages"].keys()))
    for pkg in ("numpy", "scipy", "scikit-learn", "pyarrow", "torch"):
        assert pkg in prov["packages"]
    dev = collect_runtime_device()
    assert prov["runtime_device"] == dev
    assert {"torch_installed", "cuda_available", "cuda_version", "gpu_name"} == set(dev.keys())

    # Backward compatibility: legacy 4-package provenance block without runtime_device still verifies
    legacy_prov = json.loads(json.dumps(prov))
    legacy_prov.pop("runtime_device", None)
    legacy_prov["packages"] = collect_package_versions(CACHE_FINGERPRINT_PACKAGES)
    ok, errs = verify_provenance_block(legacy_prov)
    assert ok and not errs


def _load_script_module(script_name: str):
    path = ROOT / "scripts" / script_name
    mod_name = f"_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_input_builder_summaries_exclude_locked_test_rows():
    sem_mod = _load_script_module("build_semantic_inputs.py")
    str_mod = _load_script_module("build_structural_inputs.py")

    sem_dev = pd.DataFrame([
        {
            "split": "train", "label": 1, "truncated": True, "d1_raw": 0.5, "d1_legacy_regex": 0.6,
            "d1": 0.55, "d1_sink_complete": 0.5, "d1_sink_state": "ok", "d2": 0.7,
            "d2_defuse": 0.65, "d2_defuse_state": "ok", "n_omitted_sinks": 1,
        },
        {
            "split": "val", "label": 0, "truncated": False, "d1_raw": 1.0, "d1_legacy_regex": 1.0,
            "d1": 1.0, "d1_sink_complete": float("nan"), "d1_sink_state": "not_applicable", "d2": 1.0,
            "d2_defuse": 1.0, "d2_defuse_state": "ok", "n_omitted_sinks": 0,
        },
    ])
    sem_poisoned = pd.concat([
        sem_dev,
        pd.DataFrame([{
            "split": "test", "label": 1, "truncated": True, "d1_raw": 0.0, "d1_legacy_regex": 0.0,
            "d1": 0.0, "d1_sink_complete": 0.0, "d1_sink_state": "ok", "d2": 0.0,
            "d2_defuse": 0.0, "d2_defuse_state": "ok", "n_omitted_sinks": 999,
        }]),
    ], ignore_index=True)

    s_clean = sem_mod.summarize_semantic_diagnostics(sem_dev, runtime_seconds=1.0)
    s_with_test = sem_mod.summarize_semantic_diagnostics(sem_poisoned, runtime_seconds=1.0)
    assert "test" not in s_with_test and "all" not in s_with_test
    assert s_with_test["summary_scope"] == "dev_only_test_excluded"
    assert s_with_test["test_rows_excluded_from_summary"] == 1
    assert s_with_test["dev_all"] == s_clean["dev_all"]
    assert s_with_test["vul_vs_nonvul_dev"] == s_clean["vul_vs_nonvul_dev"]

    str_dev = pd.DataFrame([
        {
            "split": "train", "label": 1, "graph_valid": True, "graph_state": "ok",
            "d3_mapping_mode": "column_span", "node_truncated": True, "d3_raw": 0.7,
            "d3_extract": 1.0, "d3_convert": 0.6, "d4": 0.8, "d4_critical": 0.5,
        },
        {
            "split": "val", "label": 0, "graph_valid": True, "graph_state": "ok",
            "d3_mapping_mode": "mixed_col_and_line", "node_truncated": False, "d3_raw": 1.0,
            "d3_extract": 1.0, "d3_convert": 1.0, "d4": 1.0, "d4_critical": float("nan"),
        },
    ])
    str_poisoned = pd.concat([
        str_dev,
        pd.DataFrame([{
            "split": "test", "label": 1, "graph_valid": False, "graph_state": "missing_graph",
            "d3_mapping_mode": "poisoned_mode", "node_truncated": True, "d3_raw": 0.0,
            "d3_extract": 0.0, "d3_convert": 0.0, "d4": 0.0, "d4_critical": 0.0,
        }]),
    ], ignore_index=True)

    g_clean = str_mod.summarize_structural_diagnostics(str_dev, max_nodes=128, runtime_seconds=1.0)
    g_with_test = str_mod.summarize_structural_diagnostics(str_poisoned, max_nodes=128, runtime_seconds=1.0)
    assert "test" not in g_with_test and "all" not in g_with_test
    assert g_with_test["summary_scope"] == "dev_only_test_excluded"
    assert g_with_test["test_rows_excluded_from_summary"] == 1
    assert "poisoned_mode" not in g_with_test["d3_mapping_mode_counts_dev"]
    assert g_with_test["dev_all"] == g_clean["dev_all"]
    assert g_with_test["vul_vs_nonvul_dev"] == g_clean["vul_vs_nonvul_dev"]
