import json
import sys
from pathlib import Path

import pandas as pd

from evidencetrust.diagnostics.semantic import d1_salient_visibility, d1_token_visibility, n_sensitive_calls
from evidencetrust.semantic.tokenize import encode_frame, get_tokenizer
from evidencetrust.utils.config import load_config

drive_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
retokenize = "--retokenize" in sys.argv
cfg = load_config("configs/data.yaml", drive_arg); P = cfg["abs"]
df = pd.read_parquet(P["clean"], columns=["uid", "code", "label", "split"])
out = Path(P["clean"]).with_name("semantic_inputs.parquet")

if out.exists() and not retokenize:
    print("updating D1 v2 salient visibility on existing", out, "...")
    enc = pd.read_parquet(out)
    code = enc[["uid"]].merge(df[["uid", "code"]], on="uid", how="left", validate="one_to_one")["code"]
    assert code.notna().all(), "semantic_inputs has uids missing from clean.parquet - rerun with --retokenize"
    d1_raw = [round(d1_token_visibility(int(n)), 6) for n in enc["n_tokens"]]
    d1_sal = [
        round(d1_salient_visibility(c, int(ve), fallback=r), 6)
        for c, ve, r in zip(code, enc["visible_char_end"], d1_raw)
    ]
    n_sens = [n_sensitive_calls(c) for c in code]
    enc["d1_raw"] = d1_raw
    enc["d1"] = d1_sal
    enc["n_sensitive_calls"] = n_sens
else:
    print("encoding", len(df), "functions...")
    enc = encode_frame(df, get_tokenizer())
    enc.insert(1, "split", df["split"].values); enc.insert(2, "label", df["label"].values)

enc.to_parquet(out, index=False)

summary = {}
for name, g in [("all", enc)] + [(s, enc[enc.split == s]) for s in ("train", "val", "test")]:
    summary[name] = {
        "n": int(len(g)),
        "truncated": round(float(g.truncated.mean()), 4),
        "d1_raw_mean": round(float(g.d1_raw.mean()), 4),
        "d1_mean": round(float(g.d1.mean()), 4),
        "d2_mean": round(float(g.d2.mean()), 4),
        "d1_raw_mean_truncated": round(float(g.loc[g.truncated, "d1_raw"].mean()), 4),
        "d1_mean_truncated": round(float(g.loc[g.truncated, "d1"].mean()), 4),
        "d2_mean_truncated": round(float(g.loc[g.truncated, "d2"].mean()), 4),
    }
summary["vul_vs_nonvul_d1"] = {
    "vul_d1_raw": round(float(enc.loc[enc.label == 1, "d1_raw"].mean()), 4),
    "non_vul_d1_raw": round(float(enc.loc[enc.label == 0, "d1_raw"].mean()), 4),
    "vul_d1": round(float(enc.loc[enc.label == 1, "d1"].mean()), 4),
    "non_vul_d1": round(float(enc.loc[enc.label == 0, "d1"].mean()), 4),
}
Path(P["audit_dir"]).mkdir(parents=True, exist_ok=True)
(Path(P["audit_dir"]) / "semantic_diagnostics.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2)); print("saved ->", out)
