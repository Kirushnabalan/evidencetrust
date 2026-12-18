"""Reproducible Git and SHA-256 artifact provenance utilities for EvidenceTrust.

Provides lightweight, zero-external-dependency lineage recording without requiring an
external experiment server. Every downstream report can attach an additive `provenance`
block linking:
  - exact Git commit SHA, branch, and working-tree dirty state;
  - frozen `split_manifest.json` version and SHA-256 digest;
  - exact SHA-256 digests of every input artifact, checkpoint, prediction table, and output;
  - explicit, non-fabricated null markers when a historical run or external checkpoint
    was not recorded or is not present on local disk.
"""
from __future__ import annotations

import importlib.util
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

from evidencetrust.utils.cache import PROVENANCE_PACKAGES, collect_package_versions, sha256_file

PROVENANCE_SCHEMA_VERSION = "1.0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _run_git(args: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip()
        return False, proc.stderr.strip()
    except Exception as exc:
        return False, str(exc)


def capture_git_state(repo_root: str | Path | None = None, max_dirty_sample: int = 15) -> dict[str, Any]:
    """Capture current Git commit SHA, branch, and working-tree dirty state without fabricating values."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    ok_sha, sha = _run_git(["rev-parse", "HEAD"], root)
    if not ok_sha or not _GIT_SHA_RE.match(sha):
        return {
            "git_available": False,
            "commit_sha": None,
            "commit_short": None,
            "branch": None,
            "working_tree_dirty": None,
            "dirty_files_count": None,
            "dirty_files_sample": [],
        }

    ok_short, short_sha = _run_git(["rev-parse", "--short", "HEAD"], root)
    ok_br, branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    ok_st, status_out = _run_git(["status", "--porcelain"], root)
    dirty_lines = [ln for ln in status_out.splitlines() if ln.strip()] if ok_st else []

    return {
        "git_available": True,
        "commit_sha": sha,
        "commit_short": short_sha if ok_short else sha[:7],
        "branch": branch if ok_br else None,
        "working_tree_dirty": bool(len(dirty_lines) > 0) if ok_st else None,
        "dirty_files_count": int(len(dirty_lines)) if ok_st else None,
        "dirty_files_sample": dirty_lines[:max_dirty_sample],
    }


def hash_artifact_ref(
    path: str | Path | None,
    role: str = "input",
    missing_status: str = "not_present_on_disk",
) -> dict[str, Any]:
    """Compute an honest SHA-256 artifact reference; never fabricates hashes for absent files."""
    if path is None:
        return {
            "name": None,
            "role": role,
            "exists": False,
            "bytes": None,
            "sha256": None,
            "status": missing_status,
        }
    p = Path(path)
    if p.is_file():
        return {
            "name": p.name,
            "role": role,
            "exists": True,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "status": "verified_on_disk",
        }
    return {
        "name": p.name,
        "role": role,
        "exists": False,
        "bytes": None,
        "sha256": None,
        "status": missing_status,
    }


def collect_runtime_device() -> dict[str, Any]:
    """Capture non-intrusive PyTorch/CUDA runtime metadata without fabricating GPU details."""
    if importlib.util.find_spec("torch") is None:
        return {
            "torch_installed": False,
            "cuda_available": False,
            "cuda_version": None,
            "gpu_name": None,
        }
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else None
        cuda_ver = getattr(torch.version, "cuda", None)
        return {
            "torch_installed": True,
            "cuda_available": cuda_ok,
            "cuda_version": str(cuda_ver) if cuda_ver is not None else None,
            "gpu_name": gpu_name,
        }
    except Exception:
        return {
            "torch_installed": True,
            "cuda_available": None,
            "cuda_version": None,
            "gpu_name": None,
        }


def build_provenance_record(
    script: str,
    repo_root: str | Path | None = None,
    manifest_version: str | None = None,
    split_manifest_path: str | Path | None = None,
    inputs: Mapping[str, str | Path | None] | None = None,
    outputs: Mapping[str, str | Path | None] | None = None,
    seed: int | None = None,
    missing_notes: Mapping[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized, additive `provenance` metadata block for any pipeline report."""
    notes = dict(missing_notes or {})
    sm_sha: str | None = None
    if split_manifest_path is not None and Path(split_manifest_path).is_file():
        sm_sha = sha256_file(split_manifest_path)

    in_refs = {
        k: hash_artifact_ref(v, role="input", missing_status=notes.get(k, "not_present_on_disk"))
        for k, v in (inputs or {}).items()
    }
    out_refs = {
        k: hash_artifact_ref(v, role="output", missing_status=notes.get(k, "not_present_on_disk"))
        for k, v in (outputs or {}).items()
    }

    rec: dict[str, Any] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": str(script),
        "git": capture_git_state(repo_root),
        "manifest_version": manifest_version,
        "split_manifest_sha256": sm_sha,
        "seed": int(seed) if seed is not None else None,
        "python_version": platform.python_version(),
        "packages": collect_package_versions(PROVENANCE_PACKAGES),
        "runtime_device": collect_runtime_device(),
        "inputs": in_refs,
        "outputs": out_refs,
    }
    if extra:
        rec["extra"] = extra
    return rec


def is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def verify_provenance_block(
    provenance: Mapping[str, Any],
    artifact_paths: Mapping[str, str | Path] | None = None,
    require_clean_git: bool = False,
) -> tuple[bool, list[str]]:
    """Validate provenance schema, non-fabricated hashes, and live SHA-256 agreement on disk."""
    errors: list[str] = []
    if not isinstance(provenance, Mapping):
        return False, ["provenance block is missing or not a mapping"]

    if provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        errors.append(f"unexpected provenance schema_version: {provenance.get('schema_version')!r}")

    git = provenance.get("git")
    if not isinstance(git, Mapping):
        errors.append("missing git state block")
    else:
        if git.get("git_available") is True:
            sha = git.get("commit_sha")
            if not isinstance(sha, str) or not _GIT_SHA_RE.match(sha):
                errors.append(f"invalid git commit_sha: {sha!r}")
            if not isinstance(git.get("working_tree_dirty"), bool):
                errors.append("working_tree_dirty must be boolean when git_available is True")
            if require_clean_git and git.get("working_tree_dirty") is True:
                errors.append("working tree was dirty during execution")

    sm_sha = provenance.get("split_manifest_sha256")
    if sm_sha is not None and not is_valid_sha256(sm_sha):
        errors.append(f"invalid split_manifest_sha256: {sm_sha!r}")

    path_map = {k: Path(v) for k, v in (artifact_paths or {}).items()}
    for section in ("inputs", "outputs"):
        entries = provenance.get(section)
        if not isinstance(entries, Mapping):
            errors.append(f"missing {section} mapping in provenance")
            continue
        for key, ref in entries.items():
            if not isinstance(ref, Mapping):
                errors.append(f"{section}.{key} is not a mapping")
                continue
            exists_recorded = ref.get("exists")
            sha_recorded = ref.get("sha256")
            if exists_recorded is True:
                if not is_valid_sha256(sha_recorded):
                    errors.append(f"{section}.{key} claims exists=True with invalid sha256: {sha_recorded!r}")
            else:
                if sha_recorded is not None:
                    errors.append(f"{section}.{key} has non-null sha256 despite exists={exists_recorded!r}")

            if key in path_map and sha_recorded is not None:
                p = path_map[key]
                if not p.is_file():
                    errors.append(f"{section}.{key} expected on disk at {p.name} but file is missing")
                else:
                    actual = sha256_file(p)
                    if actual != sha_recorded:
                        errors.append(
                            f"{section}.{key} SHA-256 mismatch: recorded {sha_recorded[:16]}... != disk {actual[:16]}..."
                        )

    return len(errors) == 0, errors


def read_json_provenance(path: str | Path) -> dict[str, Any] | None:
    """Safely read an optional `provenance` block from a JSON report (backward-compatible with legacy reports)."""
    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    prov = data.get("provenance") if isinstance(data, dict) else None
    return prov if isinstance(prov, dict) else None
