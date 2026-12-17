"""Evaluation-protocol guards: locked test split and val select/report halves."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.data.split import (
    DEV_VAL_ROLES,
    assert_no_linked_family_leakage,
    assign_dev_roles,
    assign_splits,
    assign_val_parts,
    exclude_locked,
    make_groups,
)
from evidencetrust.utils.cache import is_cache_valid, sha256_file, verify_frozen_manifest, write_cache_manifest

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


def test_linked_vul_fixed_family_cannot_cross_partitions():
    # Task D07: linked CVE / commit / code_after versions must stay in one partition
    rows = []
    for c in range(60):
        for f in range(4):
            lbl = int(f == 0)
            code = f"int fn_{c}_{f}(int x) {{ return x + {f}; }}"
            rows.append({
                "uid": f"u_{c}_{f}",
                "code": code,
                "code_after": f"int fn_{c}_{f}(int x) {{ return x - {f}; }}" if lbl else None,
                "label": lbl,
                "cve_id": f"CVE-2021-{c:04d}",
                "commit": f"commit_{c:04d}",
                "repo": f"org/repo_{c % 10}",
            })
    # Link a cross-CVE vulnerable/fixed pair: CVE-2021-0000's patched code_after appears as code in CVE-2021-0001
    rows[4]["code"] = rows[0]["code_after"]
    df = pd.DataFrame(rows)
    sp = assign_splits(df, seed=42, n_folds=20, train_folds=14, val_folds=3, group_by="cve_id")
    assert sp.iloc[0] == sp.iloc[4], "linked cross-CVE vul/fixed pair must land in the same partition"
    rep = assert_no_linked_family_leakage(df, sp)
    assert rep["cve_overlap_total"] == 0
    assert rep["commit_overlap_total"] == 0
    assert rep["code_after_cross_split_matches"] == 0

    # Inject intentional cross-split commit leak and confirm guard raises
    bad_sp = sp.copy()
    bad_sp.iloc[0] = "train"
    bad_sp.iloc[1] = "val"
    try:
        assert_no_linked_family_leakage(df, bad_sp)
        assert False, "expected AssertionError on cross-split linked family"
    except AssertionError:
        pass


def test_dev_roles_are_cve_disjoint_and_refuse_locked_test():
    # Tasks D17 & D19: dev roles are CVE-disjoint across select/fusion_fit/calibrate_tune/pilot_assess and reject test
    val = _val_frame(n_cves=80, seed=1)
    tr = val.iloc[:20].copy()
    tr["split"] = "train"
    tr["uid"] = "tr_" + tr["uid"]
    tr["cve_id"] = "TR_" + tr["cve_id"]
    dev = pd.concat([tr, val], ignore_index=True)

    roles = assign_dev_roles(dev, seed=42)
    assert set(roles[dev.split == "train"]) == {"base_train"}
    assert set(roles[dev.split == "val"]) == set(DEV_VAL_ROLES)

    val_groups = make_groups(dev[dev.split == "val"])
    val_roles = roles[dev.split == "val"]
    for i, r1 in enumerate(DEV_VAL_ROLES):
        for r2 in DEV_VAL_ROLES[i + 1:]:
            assert not (set(val_groups[val_roles == r1]) & set(val_groups[val_roles == r2]))

    # Locked test row must be refused by assign_dev_roles
    with_test = dev.copy()
    with_test.loc[0, "split"] = "test"
    try:
        assign_dev_roles(with_test, seed=42)
        assert False, "assign_dev_roles must reject locked test rows"
    except ValueError:
        pass


def test_cache_manifest_invalidates_on_data_config_or_tokenizer_mismatch(tmp_path):
    # Task D21: mismatched data/config/tokenizer hash invalidates cache
    cache_file = tmp_path / "semantic_inputs.parquet"
    cache_file.write_bytes(b"fake-parquet")
    cfg = {"max_tokens": 510, "seed": 42}
    write_cache_manifest(cache_file, data_hash="abc123", config_params=cfg, tokenizer_or_schema="microsoft/codebert-base")

    ok, reason = is_cache_valid(cache_file, data_hash="abc123", config_params=cfg, tokenizer_or_schema="microsoft/codebert-base")
    assert ok and reason == "ok"

    ok_d, r_d = is_cache_valid(cache_file, data_hash="DIFFERENT", config_params=cfg, tokenizer_or_schema="microsoft/codebert-base")
    assert not ok_d and r_d == "data_hash_mismatch"

    ok_c, r_c = is_cache_valid(cache_file, data_hash="abc123", config_params={"max_tokens": 256, "seed": 42}, tokenizer_or_schema="microsoft/codebert-base")
    assert not ok_c and r_c == "config_mismatch"

    ok_t, r_t = is_cache_valid(cache_file, data_hash="abc123", config_params=cfg, tokenizer_or_schema="other-tokenizer")
    assert not ok_t and r_t == "tokenizer_or_schema_mismatch"

    # Dec 15 Priority #4: source code hash mismatch & actual artifact tampering must invalidate cache
    write_cache_manifest(cache_file, data_hash="abc123", config_params=cfg, tokenizer_or_schema="cb", code_hash="src_v1")
    ok_src, r_src = is_cache_valid(cache_file, data_hash="abc123", config_params=cfg, tokenizer_or_schema="cb", code_hash="src_v2")
    assert not ok_src and r_src == "code_hash_mismatch"

    cache_file.write_bytes(b"TAMPERED-PARQUET")
    ok_art, r_art = is_cache_valid(cache_file, data_hash="abc123", config_params=cfg, tokenizer_or_schema="cb", code_hash="src_v1")
    assert not ok_art and r_art == "artifact_checksum_mismatch"

    # Dec 15 Priority #5: verify_frozen_manifest hard-fails on missing manifest or mismatched artifact hash
    import json
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    try:
        verify_frozen_manifest(splits_dir, {"clean_parquet": cache_file})
        assert False, "expected FileNotFoundError when split_manifest.json is missing"
    except FileNotFoundError:
        pass

    (splits_dir / "split_manifest.json").write_text(
        json.dumps({"manifest_version": "v2.0", "sha256": {"clean_parquet": sha256_file(cache_file)}}),
        encoding="utf-8",
    )
    assert verify_frozen_manifest(splits_dir, {"clean_parquet": cache_file})["manifest_version"] == "v2.0"

    cache_file.write_bytes(b"CHANGED-AFTER-FREEZE")
    try:
        verify_frozen_manifest(splits_dir, {"clean_parquet": cache_file})
        assert False, "expected ValueError on frozen manifest checksum mismatch"
    except ValueError:
        pass
