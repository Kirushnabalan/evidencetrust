"""Build preprocessed structural CPG inputs and D3/D4 diagnostics from MegaVul Joern JSONs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from evidencetrust.diagnostics.structural import compute_structural_diagnostics
from evidencetrust.structural.cpg import MAX_NODES, load_joern_graph
from evidencetrust.utils.config import load_config


def main() -> None:
    t0 = time.perf_counter()
    drive_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    cfg = load_config("configs/data.yaml", drive_arg); P = cfg["abs"]
    max_nodes = int(cfg.get("structural", {}).get("max_nodes", MAX_NODES))

    graph_dir = Path(P["graph_dir"])
    if not graph_dir.exists():
        # Fallback if graph folders were extracted directly under raw/
        graph_dir = Path(P["raw_json"]).parent

    df = pd.read_parquet(P["clean"], columns=["uid", "split", "label", "code", "graph_path"])
    print(f"Building structural inputs (max_nodes={max_nodes}) for {len(df)} functions from {graph_dir} ...")

    rows = []
    for idx, r in enumerate(df.itertuples(index=False)):
        gpath = (graph_dir / str(r.graph_path)) if pd.notna(r.graph_path) else None
        rec = load_joern_graph(gpath, r.code, max_nodes=max_nodes)
        diag = compute_structural_diagnostics(rec)
        pr = diag["per_relation"]
        rows.append({
            "uid": r.uid,
            "split": r.split,
            "label": int(r.label),
            "graph_missing": bool(diag["graph_missing"]),
            "n_nodes_ref": int(diag["n_nodes_ref"]),
            "n_nodes_kept": int(diag["n_nodes_kept"]),
            "node_truncated": bool(diag["node_truncated"]),
            "n_edges_ref": int(diag["n_edges_ref"]),
            "n_edges_kept": int(diag["n_edges_kept"]),
            "mapped_exec_lines": int(diag["mapped_exec_lines"]),
            "total_exec_lines": int(diag["total_exec_lines"]),
            "mapped_sink_lines": int(diag["mapped_sink_lines"]),
            "total_sink_lines": int(diag["total_sink_lines"]),
            "n_unmapped_sinks": int(diag["n_unmapped_sinks"]),
            "d3_raw": float(diag["d3_raw"]),
            "d3": float(diag["d3"]),
            "d3_sink": float(diag["d3_sink"]),
            "d4": float(diag["d4"]),
            "d4_overall_edge_share": float(diag["d4_overall_edge_share"]),
            "n_applicable_rels": int(diag["n_applicable_rels"]),
            "d4_ast": pr["AST"]["retention"],
            "d4_cfg": pr["CFG"]["retention"],
            "d4_cdg": pr["CDG"]["retention"],
            "d4_dfg": pr["REACHING_DEF"]["retention"],
            "d4_call": pr["CALL"]["retention"],
            # Compact R-GCN graph tensors (lists of ints/floats packed cleanly in Parquet)
            "node_type_ids": rec["node_type_ids"],
            "node_token_hash": rec["node_token_hash"],
            "node_is_sink": rec["node_is_sink"],
            "node_rel_line": rec["node_rel_line"],
            "edge_src": rec["edge_src"],
            "edge_dst": rec["edge_dst"],
            "edge_rel": rec["edge_rel"],
        })
        if (idx + 1) % 10000 == 0:
            print(f"  processed {idx + 1}/{len(df)} ({time.perf_counter() - t0:.1f}s)")

    out_df = pd.DataFrame(rows)
    out_path = Path(P["structural_inputs"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    summary: dict = {
        "max_nodes": max_nodes,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    for name, g in [("all", out_df)] + [(s, out_df[out_df.split == s]) for s in ("train", "val", "test")]:
        tr_g = g[g.node_truncated]
        summary[name] = {
            "n": int(len(g)),
            "graph_missing": int(g.graph_missing.sum()),
            "node_truncated": round(float(g.node_truncated.mean()), 4),
            "d3_raw_mean": round(float(g.d3_raw.mean()), 4),
            "d3_mean": round(float(g.d3.mean()), 4),
            "d4_mean": round(float(g.d4.mean()), 4),
            "d3_mean_truncated": round(float(tr_g.d3.mean()), 4) if len(tr_g) else 1.0,
            "d4_mean_truncated": round(float(tr_g.d4.mean()), 4) if len(tr_g) else 1.0,
        }
    summary["vul_vs_nonvul"] = {
        "vul_node_truncated": round(float(out_df.loc[out_df.label == 1, "node_truncated"].mean()), 4),
        "non_vul_node_truncated": round(float(out_df.loc[out_df.label == 0, "node_truncated"].mean()), 4),
        "vul_d3_raw": round(float(out_df.loc[out_df.label == 1, "d3_raw"].mean()), 4),
        "non_vul_d3_raw": round(float(out_df.loc[out_df.label == 0, "d3_raw"].mean()), 4),
        "vul_d3": round(float(out_df.loc[out_df.label == 1, "d3"].mean()), 4),
        "non_vul_d3": round(float(out_df.loc[out_df.label == 0, "d3"].mean()), 4),
        "vul_d4": round(float(out_df.loc[out_df.label == 1, "d4"].mean()), 4),
        "non_vul_d4": round(float(out_df.loc[out_df.label == 0, "d4"].mean()), 4),
    }

    Path(P["audit_dir"]).mkdir(parents=True, exist_ok=True)
    rep_path = Path(P["audit_dir"]) / "structural_diagnostics.json"
    rep_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("saved ->", out_path, "and", rep_path)


if __name__ == "__main__":
    main()
