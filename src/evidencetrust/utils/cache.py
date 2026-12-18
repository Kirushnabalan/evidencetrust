from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_source_files(paths: Iterable[str | Path]) -> str:
    """Deterministic SHA-256 over the contents of one or more source files (sorted by name)."""
    h = hashlib.sha256()
    for p in sorted((Path(x) for x in paths), key=lambda x: x.name):
        h.update(p.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


# Frozen 4-package tuple used by input cache manifest fingerprints.
# Do NOT alter this tuple without intentionally rebuilding frozen feature caches.
CACHE_FINGERPRINT_PACKAGES: tuple[str, ...] = (
    "tree-sitter",
    "tree-sitter-java",
    "transformers",
    "pandas",
)

# Extended package tuple for provenance reports (never mixed into cache fingerprints).
PROVENANCE_PACKAGES: tuple[str, ...] = (
    *CACHE_FINGERPRINT_PACKAGES,
    "numpy",
    "scipy",
    "scikit-learn",
    "pyarrow",
    "torch",
)


def collect_package_versions(packages: Iterable[str] = CACHE_FINGERPRINT_PACKAGES) -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in packages:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def compute_cache_fingerprint(
    data_hash: str,
    config_params: dict[str, Any],
    tokenizer_or_schema: str,
    code_hash: str = "",
    env_versions: dict[str, str] | None = None,
) -> str:
    payload = json.dumps(
        {
            "data_hash": str(data_hash),
            "config_params": config_params,
            "tokenizer_or_schema": str(tokenizer_or_schema),
            "code_hash": str(code_hash),
            "env_versions": env_versions or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_path_for(cache_path: str | Path) -> Path:
    p = Path(cache_path)
    return p.with_suffix(p.suffix + ".manifest.json")


def write_cache_manifest(
    cache_path: str | Path,
    data_hash: str,
    config_params: dict[str, Any],
    tokenizer_or_schema: str,
    code_hash: str = "",
    env_versions: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    cp = Path(cache_path)
    if not cp.is_file():
        raise FileNotFoundError(f"Cannot write cache manifest: artifact missing at {cp}")
    fp = compute_cache_fingerprint(data_hash, config_params, tokenizer_or_schema, code_hash=code_hash, env_versions=env_versions)
    art_sha = sha256_file(cp)
    mp = manifest_path_for(cp)
    mp.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "cache_file": str(cp.name),
        "artifact_sha256": art_sha,
        "fingerprint": fp,
        "data_hash": str(data_hash),
        "config_params": config_params,
        "tokenizer_or_schema": str(tokenizer_or_schema),
        "code_hash": str(code_hash),
        "env_versions": env_versions or {},
        **(extra or {}),
    }
    mp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return mp


def is_cache_valid(
    cache_path: str | Path,
    data_hash: str,
    config_params: dict[str, Any],
    tokenizer_or_schema: str,
    code_hash: str = "",
    env_versions: dict[str, str] | None = None,
    verify_artifact_checksum: bool = True,
) -> tuple[bool, str]:
    """Return `(valid, reason)` checking existence, manifest fingerprint, and artifact SHA-256."""
    cp = Path(cache_path)
    mp = manifest_path_for(cp)
    if not cp.is_file():
        return False, "cache_file_missing"
    if not mp.is_file():
        return False, "manifest_missing"
    try:
        stored = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return False, "manifest_corrupt"
    expected = compute_cache_fingerprint(
        data_hash, config_params, tokenizer_or_schema, code_hash=code_hash, env_versions=env_versions
    )
    if stored.get("fingerprint") != expected:
        if stored.get("data_hash") != str(data_hash):
            return False, "data_hash_mismatch"
        if stored.get("tokenizer_or_schema") != str(tokenizer_or_schema):
            return False, "tokenizer_or_schema_mismatch"
        if stored.get("code_hash", "") != str(code_hash):
            return False, "code_hash_mismatch"
        if stored.get("env_versions", {}) != (env_versions or {}):
            return False, "env_versions_mismatch"
        return False, "config_mismatch"
    if verify_artifact_checksum and stored.get("artifact_sha256"):
        if sha256_file(cp) != stored["artifact_sha256"]:
            return False, "artifact_checksum_mismatch"
    return True, "ok"


def verify_frozen_manifest(splits_dir: str | Path, required_files: dict[str, str | Path]) -> dict:
    """Hard-fail verification that `split_manifest.json` exists and every required file matches its SHA-256."""
    mp = Path(splits_dir) / "split_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(
            f"Frozen split_manifest.json missing at {mp}. Run scripts/freeze_dataset_manifest.py before training."
        )
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    expected_hashes = manifest.get("sha256") or {}
    for key, fpath in required_files.items():
        p = Path(fpath)
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen artifact '{key}' missing at {p}")
        if key in expected_hashes:
            actual = sha256_file(p)
            if actual != expected_hashes[key]:
                raise ValueError(
                    f"Checksum mismatch for frozen artifact '{key}' ({p}): "
                    f"expected {expected_hashes[key][:16]}..., got {actual[:16]}..."
                )
    return manifest
