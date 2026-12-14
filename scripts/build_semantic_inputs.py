"""Build tokenised semantic inputs + Original & Improved Java-AST D1/D2 diagnostics."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from evidencetrust.diagnostics.semantic import compute_semantic_diagnostics
from evidencetrust.semantic.tokenize import MAX_TOKENS, encode_frame, get_tokenizer
from evidencetrust.utils.config import load_config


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

    summary: dict = {"runtime_seconds": round(time.perf_counter() - t0, 2)}
    for name, g in [("all", enc)] + [(s, enc[enc.split == s]) for s in ("train", "val", "test")]:
        tr = g[g.truncated]
        summary[name] = {
            "n": int(len(g)),
            "truncated": round(float(g.truncated.mean()), 4),
            "d1_raw_mean": round(float(g.d1_raw.mean()), 4),
            "d1_mean": round(float(g.d1.mean()), 4),
            "d1_sink_complete_mean_applicable": round(float(g["d1_sink_complete"].dropna().mean()), 4),
            "d1_sink_applicable_share": round(float((g["d1_sink_state"] == "ok").mean()), 4),
            "d2_orig_mean": round(float(g.d2.mean()), 4),
            "d2_defuse_mean_applicable": round(float(g["d2_defuse"].dropna().mean()), 4),
            "d2_defuse_applicable_share": round(float((g["d2_defuse_state"] == "ok").mean()), 4),
            "d1_raw_mean_truncated": round(float(tr.d1_raw.mean()), 4),
            "d1_sink_mean_truncated": round(float(tr["d1_sink_complete"].dropna().mean()), 4),
            "d2_defuse_mean_truncated": round(float(tr["d2_defuse"].dropna().mean()), 4),
            "n_omitted_sinks_total": int(g["n_omitted_sinks"].sum()),
        }
    summary["vul_vs_nonvul"] = {
        "vul_d1_raw": round(float(enc.loc[enc.label == 1, "d1_raw"].mean()), 4),
        "non_vul_d1_raw": round(float(enc.loc[enc.label == 0, "d1_raw"].mean()), 4),
        "vul_d1_sink": round(float(enc.loc[enc.label == 1, "d1_sink_complete"].dropna().mean()), 4),
        "non_vul_d1_sink": round(float(enc.loc[enc.label == 0, "d1_sink_complete"].dropna().mean()), 4),
        "vul_d2_defuse": round(float(enc.loc[enc.label == 1, "d2_defuse"].dropna().mean()), 4),
        "non_vul_d2_defuse": round(float(enc.loc[enc.label == 0, "d2_defuse"].dropna().mean()), 4),
    }

    Path(P["audit_dir"]).mkdir(parents=True, exist_ok=True)
    rep_path = Path(P["audit_dir"]) / "semantic_diagnostics.json"
    rep_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("saved ->", out, flush=True)


if __name__ == "__main__":
    main()
