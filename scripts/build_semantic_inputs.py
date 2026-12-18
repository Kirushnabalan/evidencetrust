"""Build tokenised semantic inputs + Original & Improved Java-AST D1/D2 diagnostics."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from evidencetrust.diagnostics.semantic import compute_semantic_diagnostics
from evidencetrust.semantic.tokenize import MAX_TOKENS, encode_frame, get_tokenizer
from evidencetrust.utils.cache import collect_package_versions, hash_source_files, sha256_file, write_cache_manifest
from evidencetrust.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SEM_CODE_FILES = [
    REPO_ROOT / "src" / "evidencetrust" / "diagnostics" / "java_ast.py",
    REPO_ROOT / "src" / "evidencetrust" / "diagnostics" / "semantic.py",
    REPO_ROOT / "src" / "evidencetrust" / "semantic" / "tokenize.py",
]


def summarize_semantic_diagnostics(enc: pd.DataFrame, runtime_seconds: float) -> dict:
    """Summarize semantic diagnostics strictly on development splits (locked `test` excluded)."""
    dev = enc[enc["split"] != "test"]
    summary: dict = {
        "runtime_seconds": round(float(runtime_seconds), 2),
        "summary_scope": "dev_only_test_excluded",
        "test_rows_excluded_from_summary": int((enc["split"] == "test").sum()),
    }
    for name, g in [("dev_all", dev)] + [(s, dev[dev["split"] == s]) for s in ("train", "val")]:
        tr = g[g["truncated"]]
        summary[name] = {
            "n": int(len(g)),
            "truncated": round(float(g["truncated"].mean()), 4) if len(g) else 0.0,
            "d1_raw_mean": round(float(g["d1_raw"].mean()), 4) if len(g) else 0.0,
            "d1_legacy_regex_mean": round(float(g["d1_legacy_regex"].mean()), 4) if len(g) else 0.0,
            "d1_mean": round(float(g["d1"].mean()), 4) if len(g) else 0.0,
            "d1_sink_complete_mean_applicable": round(float(g["d1_sink_complete"].dropna().mean()), 4)
            if g["d1_sink_complete"].notna().any()
            else None,
            "d1_sink_applicable_share": round(float((g["d1_sink_state"] == "ok").mean()), 4) if len(g) else 0.0,
            "d2_orig_mean": round(float(g["d2"].mean()), 4) if len(g) else 0.0,
            "d2_defuse_mean_applicable": round(float(g["d2_defuse"].dropna().mean()), 4)
            if g["d2_defuse"].notna().any()
            else None,
            "d2_defuse_applicable_share": round(float((g["d2_defuse_state"] == "ok").mean()), 4) if len(g) else 0.0,
            "d1_raw_mean_truncated": round(float(tr["d1_raw"].mean()), 4) if len(tr) else None,
            "d1_sink_mean_truncated": round(float(tr["d1_sink_complete"].dropna().mean()), 4)
            if len(tr) and tr["d1_sink_complete"].notna().any()
            else None,
            "d2_defuse_mean_truncated": round(float(tr["d2_defuse"].dropna().mean()), 4)
            if len(tr) and tr["d2_defuse"].notna().any()
            else None,
            "n_omitted_sinks_total": int(g["n_omitted_sinks"].sum()),
        }
    vul_dev = dev[dev["label"] == 1]
    non_vul_dev = dev[dev["label"] == 0]
    summary["vul_vs_nonvul_dev"] = {
        "vul_d1_raw": round(float(vul_dev["d1_raw"].mean()), 4) if len(vul_dev) else None,
        "non_vul_d1_raw": round(float(non_vul_dev["d1_raw"].mean()), 4) if len(non_vul_dev) else None,
        "vul_d1_sink": round(float(vul_dev["d1_sink_complete"].dropna().mean()), 4)
        if vul_dev["d1_sink_complete"].notna().any()
        else None,
        "non_vul_d1_sink": round(float(non_vul_dev["d1_sink_complete"].dropna().mean()), 4)
        if non_vul_dev["d1_sink_complete"].notna().any()
        else None,
        "vul_d2_defuse": round(float(vul_dev["d2_defuse"].dropna().mean()), 4)
        if vul_dev["d2_defuse"].notna().any()
        else None,
        "non_vul_d2_defuse": round(float(non_vul_dev["d2_defuse"].dropna().mean()), 4)
        if non_vul_dev["d2_defuse"].notna().any()
        else None,
    }
    return summary


def main() -> None:
    t0 = time.perf_counter()
    drive_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    retokenize = "--retokenize" in sys.argv
    cfg = load_config("configs/data.yaml", drive_arg); P = cfg["abs"]
    max_tokens = int(cfg.get("semantic", {}).get("max_tokens", MAX_TOKENS))
    df = pd.read_parquet(P["clean"], columns=["uid", "code", "label", "split"])
    out = Path(P["semantic_inputs"])

    if out.exists() and not retokenize:
        print("updating Original + Improved Java-AST D1/D2 on existing", out, "...", flush=True)
        enc = pd.read_parquet(out)
        code_s = enc[["uid"]].merge(df[["uid", "code"]], on="uid", how="left", validate="one_to_one")["code"]
        assert code_s.notna().all(), "semantic_inputs has uids missing from clean.parquet - rerun with --retokenize"
        diags = [
            compute_semantic_diagnostics(c, n_tokens=int(nt), visible_char_end=int(ve), max_tokens=max_tokens)
            for c, nt, ve in zip(code_s, enc["n_tokens"], enc["visible_char_end"])
        ]
        diag_df = pd.DataFrame(diags)
        for col in diag_df.columns:
            enc[col] = diag_df[col].values
    else:
        print("encoding", len(df), "functions...", flush=True)
        enc = encode_frame(df, get_tokenizer(cfg["semantic"]["model"]), max_tokens=max_tokens)
        enc.insert(1, "split", df["split"].values); enc.insert(2, "label", df["label"].values)

    enc.to_parquet(out, index=False)
    write_cache_manifest(
        out,
        data_hash=sha256_file(P["clean"]),
        config_params={"max_tokens": max_tokens},
        tokenizer_or_schema=f"{cfg['semantic']['model']}|d1_d2_ast_v2.1_legacy_sep",
        code_hash=hash_source_files(SEM_CODE_FILES),
        env_versions=collect_package_versions(),
        extra={"n_rows": int(len(enc)), "has_legacy_regex_d1": "d1_legacy_regex" in enc.columns},
    )

    summary = summarize_semantic_diagnostics(enc, runtime_seconds=time.perf_counter() - t0)

    Path(P["audit_dir"]).mkdir(parents=True, exist_ok=True)
    rep_path = Path(P["audit_dir"]) / "semantic_diagnostics.json"
    rep_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("saved ->", out, flush=True)


if __name__ == "__main__":
    main()
