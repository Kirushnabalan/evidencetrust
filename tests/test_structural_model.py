"""Unit and protocol tests for Multi-Relational R-GCN structural branch, batch collation, and analysis."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evidencetrust.data.split import assign_val_parts
from evidencetrust.structural.model import (
    UNKNOWN_LABEL_ID,
    build_rgcn_model,
    collate_graphs,
    extract_graph_records,
    load_trained_rgcn,
    predict_batches,
    predict_one_graph,
    save_checkpoint,
    train_rgcn,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
ROOT = Path(__file__).resolve().parents[1]

JAVA_SAMPLE = (
    "public ResultSet find(Connection conn, String id) throws Exception {\n"
    "  String sql = \"SELECT * FROM u WHERE id=\" + id;\n"
    "  Statement st = conn.createStatement();\n"
    "  if (id != null) {\n"
    "    return st.executeQuery(sql);\n"
    "  }\n"
    "  return null;\n"
    "}"
)


def _fake_joern_json() -> dict:
    return {
        "nodes": [
            {"id": 0, "_label": "META_DATA"},
            {"id": 1, "_label": "TYPE_DECL", "lineNumber": 1, "code": "public class Main"},
            {"id": 10, "_label": "METHOD", "lineNumber": 2, "order": 1, "name": "find", "code": "public ResultSet find(...)"},
            {"id": 11, "_label": "LOCAL", "lineNumber": 3, "order": 1, "name": "sql", "code": "String sql = ..."},
            {"id": 12, "_label": "CALL", "lineNumber": 4, "order": 1, "name": "createStatement", "code": "conn.createStatement()"},
            {"id": 13, "_label": "CONTROL_STRUCTURE", "lineNumber": 5, "order": 1, "code": "if (id != null)"},
            {"id": 14, "_label": "CALL", "lineNumber": 6, "order": 1, "name": "executeQuery", "code": "st.executeQuery(sql)"},
            {"id": 15, "_label": "RETURN", "lineNumber": 8, "order": 1, "code": "return null;"},
            {"id": 99, "_label": "METHOD", "name": "executeQuery", "code": "<empty>"},
        ],
        "edges": [
            {"outNode": 10, "inNode": 11, "etype": "AST"},
            {"outNode": 10, "inNode": 12, "etype": "AST"},
            {"outNode": 10, "inNode": 13, "etype": "AST"},
            {"outNode": 13, "inNode": 14, "etype": "AST"},
            {"outNode": 10, "inNode": 15, "etype": "AST"},
            {"outNode": 11, "inNode": 12, "etype": "CFG"},
            {"outNode": 12, "inNode": 13, "etype": "CFG"},
            {"outNode": 13, "inNode": 14, "etype": "CDG"},
            {"outNode": 11, "inNode": 14, "etype": "REACHING_DEF"},
            {"outNode": 14, "inNode": 99, "etype": "CALL"},
        ],
    }


def test_collate_graphs_offsets_edges_and_tracks_graph_indices():
    g1 = {
        "node_type_ids": [0, 5, 6],
        "node_token_hash": [10, 20, 30],
        "node_is_sink": [0, 1, 0],
        "node_rel_line": [0.1, 0.5, 0.9],
        "edge_src": [0, 1],
        "edge_dst": [1, 2],
        "edge_rel": [0, 3],
    }
    g2 = {
        "node_type_ids": [5, 7],
        "node_token_hash": [40, 0],
        "node_is_sink": [1, 0],
        "node_rel_line": [0.25, 0.75],
        "edge_src": [0],
        "edge_dst": [1],
        "edge_rel": [4],
    }
    b = collate_graphs([g1, g2])
    assert b["num_graphs"] == 2
    assert list(b["graph_sizes"]) == [3, 2]
    assert list(b["graph_idx"]) == [0, 0, 0, 1, 1]
    assert b["node_scalar"].shape == (5, 2)
    assert list(b["edge_src"]) == [0, 1, 3]
    assert list(b["edge_dst"]) == [1, 2, 4]
    assert list(b["edge_rel"]) == [0, 3, 4]


def test_collate_graphs_handles_empty_edges_and_zero_node_guard():
    empty_edges = {
        "node_type_ids": [1, 2],
        "node_token_hash": [5, 6],
        "node_is_sink": [0, 0],
        "node_rel_line": [0.2, 0.8],
        "edge_src": [],
        "edge_dst": [],
        "edge_rel": [],
    }
    zero_nodes = {
        "node_type_ids": [],
        "node_token_hash": [],
        "node_is_sink": [],
        "node_rel_line": [],
        "edge_src": [],
        "edge_dst": [],
        "edge_rel": [],
    }
    b = collate_graphs([empty_edges, zero_nodes])
    assert b["num_graphs"] == 2
    assert list(b["graph_sizes"]) == [2, 1]
    assert int(b["node_type_ids"][-1]) == UNKNOWN_LABEL_ID
    assert len(b["edge_src"]) == 0


def test_extract_graph_records_from_dataframe():
    df = pd.DataFrame([
        {
            "node_type_ids": [0, 5],
            "node_token_hash": [11, 22],
            "node_is_sink": [0, 1],
            "node_rel_line": [0.2, 0.8],
            "edge_src": [0],
            "edge_dst": [1],
            "edge_rel": [4],
        },
        {
            "node_type_ids": [],
            "node_token_hash": [],
            "node_is_sink": [],
            "node_rel_line": [],
            "edge_src": [],
            "edge_dst": [],
            "edge_rel": [],
        },
    ])
    recs = extract_graph_records(df)
    assert len(recs) == 2
    assert len(recs[0]["edge_src"]) == 1
    assert len(recs[1]["node_type_ids"]) == 1 and int(recs[1]["node_type_ids"][0]) == UNKNOWN_LABEL_ID


def test_predict_one_graph_diagnostics_only_without_torch():
    out_full = predict_one_graph(JAVA_SAMPLE, _fake_joern_json(), model=None, max_nodes=128)
    assert out_full["prob_str"] is None and out_full["graph_valid"] is True
    assert out_full["d3_extract"] == 1.0 and out_full["d3_convert"] == 1.0
    assert out_full["d4"] == 1.0 and out_full["d4_critical"] == 1.0

    out_trunc = predict_one_graph(JAVA_SAMPLE, _fake_joern_json(), model=None, max_nodes=4)
    assert out_trunc["node_truncated"] is True and out_trunc["d3_convert"] < 1.0 and out_trunc["d4"] < 1.0

    out_empty = predict_one_graph(JAVA_SAMPLE, {"nodes": [{"id": 0, "_label": "META_DATA"}], "edges": []}, model=None)
    assert out_empty["graph_valid"] is False and out_empty["graph_state"] == "empty_body"
    assert out_empty["d3"] == 0.0 and out_empty["d4"] == 0.0


def test_analyse_structural_protocol_select_vs_report_and_cross_branch():
    spec = importlib.util.spec_from_file_location("analyse_structural", ROOT / "scripts" / "analyse_structural.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    rows = []
    sem_rows = []
    for c in range(80):
        for f in range(int(rng.integers(3, 8))):
            uid = f"u{c}_{f}"
            label = int(f == 0)
            n_nodes = int(rng.integers(15, 240))
            trunc = n_nodes > 128
            p_str = float(np.clip(0.45 * label + rng.normal(0.22, 0.16), 0.001, 0.999))
            p_sem = float(np.clip(0.50 * label + rng.normal(0.20, 0.16), 0.001, 0.999))
            d_base = min(1.0, 128.0 / n_nodes)
            rows.append({
                "uid": uid,
                "split": "val",
                "label": label,
                "cve_id": f"CVE-{c}",
                "commit": f"cm{c}",
                "repo": f"r{c % 10}",
                "n_nodes_ref": n_nodes,
                "n_edges_ref": n_nodes * 2,
                "node_truncated": trunc,
                "d3_raw": d_base,
                "d3": d_base,
                "d3_extract": 1.0,
                "d3_convert": d_base,
                "d3_sink_stmt": d_base if (f % 2 == 0) else np.nan,
                "d4": d_base,
                "d4_critical": d_base if (f % 2 == 0) else np.nan,
                "n_unmapped_sinks": int(trunc and f % 2 == 0),
                "prob_str": p_str,
            })
            sem_rows.append({"uid": uid, "split": "val", "prob_sem": p_sem})

    val = pd.DataFrame(rows)
    val["val_part"] = assign_val_parts(val, seed=42).values
    sem_val = pd.DataFrame(sem_rows)

    res = mod.analyse(val, sem_val_df=sem_val, n_boot=40)
    perf = res["performance"]
    sel = val[val.val_part == "select"]
    assert perf["threshold"] == mod.best_f1_threshold(sel.label.to_numpy(), sel.prob_str.to_numpy())
    assert perf["val_report"]["all"]["n"] == int((val.val_part == "report").sum())
    assert perf["val_select"]["all"]["n"] + perf["val_report"]["all"]["n"] == len(val)
    assert "with_improved_d3_d4" in res["h1_structural_signal_exploratory"]
    assert "cross_branch_preview_val_report" in res
    cb = res["cross_branch_preview_val_report"]
    assert cb["vul_caught_by_either"] >= max(cb["vul_caught_by_codebert"], cb["vul_caught_by_rgcn"])


def test_join_branch_outputs_preserves_masks_and_refuses_test():
    # Canonical UID join retains unmatched/unavailable rows with explicit availability masks
    spec = importlib.util.spec_from_file_location("join_branch_outputs", ROOT / "scripts" / "join_branch_outputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pilot = pd.DataFrame([
        {"uid": "u1", "split": "val", "dev_role": "pilot_assess", "label": 1, "cve_id": "CVE-1", "repo": "r1"},
        {"uid": "u2", "split": "val", "dev_role": "pilot_assess", "label": 0, "cve_id": "CVE-2", "repo": "r2"},
        {"uid": "u3", "split": "val", "dev_role": "pilot_assess", "label": 0, "cve_id": "CVE-3", "repo": "r3"},
    ])
    sem = pd.DataFrame([
        {"uid": "u1", "logit_sem": 1.2, "prob_sem": 0.77, "sem_available": True},
        {"uid": "u2", "logit_sem": -1.5, "prob_sem": 0.18, "sem_available": True},
    ])
    st = pd.DataFrame([
        {"uid": "u1", "logit_str": 0.9, "prob_str": 0.71, "str_available": True},
        {"uid": "u2", "logit_str": np.nan, "prob_str": np.nan, "str_available": False},
    ])
    paired, summ = mod.join_branches(pilot, sem, st)
    assert len(paired) == 3 and paired["uid"].is_unique
    assert summ["both_available_count"] == 1
    assert summ["sem_only_count"] == 1
    assert summ["neither_available_count"] == 1
    assert bool(paired.loc[paired["uid"] == "u3", "neither_available"].iloc[0]) is True

    # Conflicting split, label, or dev_role metadata MUST be rejected with ValueError
    bad_sem = pd.DataFrame([
        {"uid": "u1", "split": "train", "label": 0, "dev_role": "base_train", "logit_sem": 1.2, "prob_sem": 0.77, "sem_available": True},
    ])
    try:
        mod.join_branches(pilot, bad_sem, st)
        assert False, "expected ValueError on conflicting split/label/dev_role metadata"
    except ValueError as exc:
        assert "metadata mismatch" in str(exc).lower()

    bad_label_str = pd.DataFrame([
        {"uid": "u1", "split": "val", "label": 0, "dev_role": "pilot_assess", "logit_str": 0.5, "prob_str": 0.62, "str_available": True},
    ])
    try:
        mod.join_branches(pilot, sem, bad_label_str)
        assert False, "expected ValueError on conflicting structural label"
    except ValueError as exc:
        assert "label" in str(exc).lower()


def test_pipeline_scripts_and_training_notebook_are_valid():
    import sys
    for rel in (
        "scripts/freeze_dataset_manifest.py",
        "scripts/audit_diagnostics.py",
        "scripts/audit_provenance.py",
        "scripts/calibrate_branches.py",
        "scripts/train_semantic.py",
        "scripts/train_structural.py",
        "scripts/join_branch_outputs.py",
        "scripts/extract_semantic_embs.py",
    ):
        spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        assert hasattr(mod, "main")

    nb = json.loads((ROOT / "notebooks" / "02_rgcn_structural.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "Kirushnabalan/evidencetrust.git" in src
    assert "scripts/train_semantic.py" in src
    assert "scripts/train_structural.py" in src
    assert "scripts/join_branch_outputs.py" in src
    assert "scripts/analyse_structural.py" in src


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local environment")
def test_rgcn_forward_backward_and_relation_sensitivity():
    import torch

    torch.manual_seed(0)
    model = build_rgcn_model(hidden_dim=32, num_layers=2, dropout=0.0, bidirectional=True)
    model.eval()

    g_ast = {
        "node_type_ids": [0, 5, 6, 7],
        "node_token_hash": [10, 20, 30, 40],
        "node_is_sink": [0, 1, 0, 0],
        "node_rel_line": [0.1, 0.4, 0.7, 1.0],
        "edge_src": [0, 1, 2],
        "edge_dst": [1, 2, 3],
        "edge_rel": [0, 0, 0],
    }
    g_dfg = {**g_ast, "edge_rel": [3, 3, 4]}

    l1, p1, e1 = predict_batches(model, [g_ast, g_dfg], batch_size=2, device="cpu")
    assert l1.shape == (2,) and p1.shape == (2,) and e1.shape == (2, 32)
    assert np.isfinite(l1).all() and ((p1 >= 0.0) & (p1 <= 1.0)).all()
    # Different edge relation types must produce distinct representations/logits
    assert not np.allclose(l1[0], l1[1], atol=1e-6)

    # Verify gradient flow
    model.train()
    batch = collate_graphs([g_ast, g_dfg])
    logits, _ = model(
        torch.from_numpy(batch["node_type_ids"]),
        torch.from_numpy(batch["node_token_hash"]),
        torch.from_numpy(batch["node_scalar"]),
        torch.from_numpy(batch["edge_src"]),
        torch.from_numpy(batch["edge_dst"]),
        torch.from_numpy(batch["edge_rel"]),
        torch.from_numpy(batch["graph_idx"]),
        torch.from_numpy(batch["graph_sizes"]),
    )
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.0, 1.0]))
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local environment")
def test_rgcn_empty_edges_checkpoint_roundtrip_and_mini_train(tmp_path):
    import torch

    torch.manual_seed(1)
    model = build_rgcn_model(hidden_dim=16, num_layers=2, dropout=0.1, bidirectional=True)
    empty_g = {
        "node_type_ids": [UNKNOWN_LABEL_ID],
        "node_token_hash": [0],
        "node_is_sink": [0],
        "node_rel_line": [0.0],
        "edge_src": [],
        "edge_dst": [],
        "edge_rel": [],
    }
    l_before, p_before, e_before = predict_batches(model, [empty_g], batch_size=1, device="cpu")
    assert np.isfinite(l_before).all()

    ckpt = tmp_path / "rgcn.pt"
    save_checkpoint(model, ckpt)
    loaded = load_trained_rgcn(ckpt, device="cpu")
    l_after, p_after, e_after = predict_batches(loaded, [empty_g], batch_size=1, device="cpu")
    assert np.allclose(l_before, l_after, atol=1e-6)
    assert np.allclose(e_before, e_after, atol=1e-6)

    one = predict_one_graph(JAVA_SAMPLE, _fake_joern_json(), model=loaded, device="cpu")
    assert one["prob_str"] is not None and 0.0 <= one["prob_str"] <= 1.0

    # Mini end-to-end training smoke test
    rows = []
    for i in range(24):
        lbl = i % 2
        rows.append({
            "label": lbl,
            "node_truncated": i % 4 == 0,
            "node_type_ids": [0, 5, 7],
            "node_token_hash": [10 + lbl, 20 + lbl, 30],
            "node_is_sink": [0, lbl, 0],
            "node_rel_line": [0.1, 0.5, 0.9],
            "edge_src": [0, 1],
            "edge_dst": [1, 2],
            "edge_rel": [0, 3 if lbl else 1],
        })
    df = pd.DataFrame(rows)
    trained, hist = train_rgcn(
        df.iloc[:16].reset_index(drop=True),
        df.iloc[16:].reset_index(drop=True),
        ckpt_path=tmp_path / "smoke_rgcn.pt",
        hidden_dim=16,
        num_layers=2,
        batch_size=8,
        epochs=2,
        patience=2,
    )
    assert (tmp_path / "smoke_rgcn.pt").is_file()
    assert len(hist) == 2
    _, probs, embs = predict_batches(trained, extract_graph_records(df.iloc[16:]), batch_size=8, device="cpu")
    assert probs.shape == (8,) and embs.shape == (8, 16)
