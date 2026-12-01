"""Evaluation-protocol guards: locked test split and val select/report halves."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.data.split import assign_val_parts, exclude_locked, make_groups

ROOT = Path(__file__).resolve().parents[1]


def _val_frame(n_cves=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cves):
        for f in range(int(rng.integers(3, 12))):
            label = int(f == 0)
            n_tok = int(rng.integers(50, 1500))
            rows.append({"uid": f"u{c}_{f}", "split": "val", "label": label, "cve_id": f"CVE-{c}",
                         "commit": f"c{c}", "repo": f"r{c % 10}", "n_tokens": n_tok, "truncated": n_tok > 510,
                         "prob_sem": float(np.clip(0.5 * label + rng.normal(0.2, 0.15), 0.001, 0.999)),
                         "d1_raw": min(1.0, 510 / n_tok), "d1": min(1.0, 510 / n_tok), "d2": min(1.0, 510 / n_tok),
                         "n_sensitive_calls": int(rng.integers(0, 4))})
    return pd.DataFrame(rows)


def test_exclude_locked_drops_test_only():
    df = pd.DataFrame({"uid": list("abcde"), "split": ["train", "val", "test", "test", "train"]})
    out = exclude_locked(df)
    assert list(out.uid) == ["a", "b", "e"] and "test" not in set(out.split)


def test_val_parts_are_cve_disjoint_balanced_and_deterministic():
    val = _val_frame()
    part = assign_val_parts(val, seed=42)
    assert set(part) == {"select", "report"}
    g = make_groups(val)
    assert not set(g[part == "select"]) & set(g[part == "report"])
    for p in ("select", "report"):
        assert val.loc[part == p, "label"].sum() > 0
        assert 0.35 < (part == p).mean() < 0.65
    assert (assign_val_parts(val, seed=42) == part).all()


def test_analyse_picks_threshold_on_select_and_reports_on_report():
    spec = importlib.util.spec_from_file_location("analyse_semantic", ROOT / "scripts" / "analyse_semantic.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    val = _val_frame()
    val["val_part"] = assign_val_parts(val).values
    res = mod.analyse(val)
    perf = res["performance"]
    sel = val[val.val_part == "select"]
    assert perf["threshold"] == mod.best_f1_threshold(sel.label.to_numpy(), sel.prob_sem.to_numpy())
    assert perf["val_report"]["all"]["n"] == int((val.val_part == "report").sum())
    assert perf["val_select"]["all"]["n"] + perf["val_report"]["all"]["n"] == len(val)
