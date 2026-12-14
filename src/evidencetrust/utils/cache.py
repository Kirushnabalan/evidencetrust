"""Cache manifest validation helper (Task D21).

Stores a deterministic SHA-256 fingerprint of upstream data hash, relevant config
parameters, and tokenizer/schema identifier alongside cached parquet artifacts so
any mismatch automatically invalidates stale caches.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_cache_fingerprint(
    data_hash: str,
    config_params: dict[str, Any],
    tokenizer_or_schema: str,
) -> str:
    payload = json.dumps(
        {
            "data_hash": str(data_hash),
            "config_params": config_params,
            "tokenizer_or_schema": str(tokenizer_or_schema),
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
    extra: dict[str, Any] | None = None,
) -> Path:
    fp = compute_cache_fingerprint(data_hash, config_params, tokenizer_or_schema)
    mp = manifest_path_for(cache_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "cache_file": str(Path(cache_path).name),
        "fingerprint": fp,
        "data_hash": str(data_hash),
        "config_params": config_params,
        "tokenizer_or_schema": str(tokenizer_or_schema),
        **(extra or {}),
    }
    mp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return mp


def is_cache_valid(
    cache_path: str | Path,
    data_hash: str,
    config_params: dict[str, Any],
    tokenizer_or_schema: str,
) -> tuple[bool, str]:
    """Return `(valid, reason)` checking both cache existence and exact manifest fingerprint match."""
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
    expected = compute_cache_fingerprint(data_hash, config_params, tokenizer_or_schema)
    if stored.get("fingerprint") != expected:
        if stored.get("data_hash") != str(data_hash):
            return False, "data_hash_mismatch"
        if stored.get("tokenizer_or_schema") != str(tokenizer_or_schema):
            return False, "tokenizer_or_schema_mismatch"
        return False, "config_mismatch"
    return True, "ok"
