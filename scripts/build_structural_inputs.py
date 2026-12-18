"""Build preprocessed structural CPG inputs + Original & Improved Java-AST D3/D4 diagnostics (parallelised)."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from evidencetrust.diagnostics.structural import compute_structural_diagnostics
from evidencetrust.structural.cpg import MAX_NODES, load_joern_graph
from evidencetrust.utils.cache import collect_package_versions, hash_source_files, sha256_file, write_cache_manifest
from evidencetrust.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
STR_CODE_FILES = [
    REPO_ROOT / "src" / "evidencetrust" / "diagnostics" / "java_ast.py",
    REPO_ROOT / "src" / "evidencetrust" / "diagnostics" / "structural.py",
    REPO_ROOT / "src" / "evidencetrust" / "structural" / "cpg.py",
]


def _process_one(args: tuple[str, str, int, str, str | None, int]) -> dict:
    uid, split, label, code, gpath_str, max_nodes = args
    rec = load_joern_graph(gpath_str, code, max_nodes=max_nodes)
    diag = compute_structural_diagnostics(rec)
    pr = diag["per_relation"]
    return {
        "uid": uid,
        "split": split,
        "label": int(label),
        "graph_missing": bool(diag["graph_missing"]),
        "graph_valid": bool(diag["graph_valid"]),
        "graph_state": str(diag["graph_state"]),
        "n_nodes_ref": int(diag["n_nodes_ref"]),
        "n_nodes_kept": int(diag["n_nodes_kept"]),
        "node_truncated": bool(diag["node_truncated"]),
        "n_edges_ref": int(diag["n_edges_ref"]),
        "n_edges_kept": int(diag["n_edges_kept"]),
        "n_critical_edges_ref": int(diag["n_critical_edges_ref"]),
        "n_critical_edges_kept": int(diag["n_critical_edges_kept"]),
        "mapped_exec_lines": int(diag["mapped_exec_lines"]),
        "total_exec_lines": int(diag["total_exec_lines"]),
        "mapped_sink_lines": int(diag["mapped_sink_lines"]),
        "total_sink_lines": int(diag["total_sink_lines"]),
        "n_unmapped_sinks": int(diag["n_unmapped_sinks"]),
        "n_ast_statements": int(diag["n_ast_statements"]),
        "n_shared_line_stmts": int(diag["n_shared_line_stmts"]),
        "mapped_stmts_ref": int(diag["mapped_stmts_ref"]),
        "mapped_stmts_kept": int(diag["mapped_stmts_kept"]),
        "d3_raw": float(diag["d3_raw"]),
        "d3": float(diag["d3"]),
        "d3_sink": float(diag["d3_sink"]),
        "d3_extract": diag["d3_extract"],
        "d3_convert": diag["d3_convert"],
        "d3_stmt_state": str(diag["d3_stmt_state"]),
        "d3_sink_stmt": diag["d3_sink_stmt"],
        "d3_sink_state": str(diag["d3_sink_state"]),
        "d3_mapping_mode": str(diag["d3_mapping_mode"]),
        "d4": float(diag["d4"]),
        "d4_state": str(diag["d4_state"]),
        "d4_overall_edge_share": float(diag["d4_overall_edge_share"]),
        "n_applicable_rels": int(diag["n_applicable_rels"]),
        "d4_critical": diag["d4_critical"],
        "d4_critical_state": str(diag["d4_critical_state"]),
        "d4_ast": pr["AST"]["retention"],
        "d4_cfg": pr["CFG"]["retention"],
        "d4_cdg": pr["CDG"]["retention"],
        "d4_dfg": pr["REACHING_DEF"]["retention"],
        "d4_call": pr["CALL"]["retention"],
        "node_type_ids": rec["node_type_ids"],
        "node_token_hash": rec["node_token_hash"],
        "node_is_sink": rec["node_is_sink"],
        "node_rel_line": rec["node_rel_line"],
        "edge_src": rec["edge_src"],
        "edge_dst": rec["edge_dst"],
        "edge_rel": rec["edge_rel"],
    }


def main() -> None:
    t0 = time.perf_counter()
    drive_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    cfg = load_config("configs/data.yaml", drive_arg); P = cfg["abs"]
    max_nodes = int(cfg.get("structural", {}).get("max_nodes", MAX_NODES))

    graph_dir = Path(P["graph_dir"])
    if not graph_dir.exists():
        graph_dir = Path(P["raw_json"]).parent

    df = pd.read_parquet(P["clean"], columns=["uid", "split", "label", "code", "graph_path"])
    workers = max(1, min(8, (os.cpu_count() or 4)))
    print(f"Building structural inputs (max_nodes={max_nodes}, workers={workers}) for {len(df)} functions...", flush=True)

    tasks = [
        (r.uid, r.split, int(r.label), r.code, str(graph_dir / str(r.graph_path)) if pd.notna(r.graph_path) else None, max_nodes)
        for r in df.itertuples(index=False)
    ]

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, row in enumerate(ex.map(_process_one, tasks, chunksize=128), start=1):
            rows.append(row)
            if idx % 10000 == 0:
                print(f"  processed {idx}/{len(df)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = Path(P["structural_inputs"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    write_cache_manifest(
        out_path,
        data_hash=sha256_file(P["clean"]),
        config_params={"max_nodes": max_nodes},
        tokenizer_or_schema="joern_javasrc2cpg_5rel|d3_d4_col_span_v2.1",
        code_hash=hash_source_files(STR_CODE_FILES),
        env_versions=collect_package_versions(),
        extra={"n_rows": int(len(out_df)), "mapping_modes": out_df["d3_mapping_mode"].value_counts().to_dict()},
    )

    summary = summarize_structural_diagnostics(out_df, max_nodes=max_nodes, runtime_seconds=time.perf_counter() - t0)

    Path(P["audit_dir"]).mkdir(parents=True, exist_ok=True)
    rep_path = Path(P["audit_dir"]) / "structural_diagnostics.json"
    rep_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("saved ->", out_path, "and", rep_path, flush=True)


def summarize_structural_diagnostics(out_df: pd.DataFrame, max_nodes: int, runtime_seconds: float) -> dict:
    """Summarize structural diagnostics strictly on development splits (locked `test` excluded)."""
    dev = out_df[out_df["split"] != "test"]
    summary: dict = {
        "max_nodes": int(max_nodes),
        "runtime_seconds": round(float(runtime_seconds), 2),
        "summary_scope": "dev_only_test_excluded",
        "test_rows_excluded_from_summary": int((out_df["split"] == "test").sum()),
        "graph_state_counts_dev": dev["graph_state"].value_counts().to_dict(),
        "d3_mapping_mode_counts_dev": dev["d3_mapping_mode"].value_counts().to_dict(),
    }
    for name, g in [("dev_all", dev)] + [(s, dev[dev["split"] == s]) for s in ("train", "val")]:
        tr_g = g[g["node_truncated"]]
        summary[name] = {
            "n": int(len(g)),
            "graph_valid": int(g["graph_valid"].sum()),
            "node_truncated": round(float(g["node_truncated"].mean()), 4) if len(g) else 0.0,
            "d3_raw_mean": round(float(g["d3_raw"].mean()), 4) if len(g) else 0.0,
            "d3_extract_mean": round(float(g["d3_extract"].dropna().mean()), 4)
            if g["d3_extract"].notna().any()
            else None,
            "d3_convert_mean": round(float(g["d3_convert"].dropna().mean()), 4)
            if g["d3_convert"].notna().any()
            else None,
            "d4_mean": round(float(g["d4"].mean()), 4) if len(g) else 0.0,
            "d4_critical_mean_applicable": round(float(g["d4_critical"].dropna().mean()), 4)
            if g["d4_critical"].notna().any()
            else None,
            "d3_convert_mean_truncated": round(float(tr_g["d3_convert"].dropna().mean()), 4)
            if len(tr_g) and tr_g["d3_convert"].notna().any()
            else None,
            "d4_critical_mean_truncated": round(float(tr_g["d4_critical"].dropna().mean()), 4)
            if len(tr_g) and tr_g["d4_critical"].notna().any()
            else None,
        }
    vul_dev = dev[dev["label"] == 1]
    non_vul_dev = dev[dev["label"] == 0]
    summary["vul_vs_nonvul_dev"] = {
        "vul_node_truncated": round(float(vul_dev["node_truncated"].mean()), 4) if len(vul_dev) else None,
        "non_vul_node_truncated": round(float(non_vul_dev["node_truncated"].mean()), 4) if len(non_vul_dev) else None,
        "vul_d3_extract": round(float(vul_dev["d3_extract"].dropna().mean()), 4)
        if vul_dev["d3_extract"].notna().any()
        else None,
        "non_vul_d3_extract": round(float(non_vul_dev["d3_extract"].dropna().mean()), 4)
        if non_vul_dev["d3_extract"].notna().any()
        else None,
        "vul_d3_convert": round(float(vul_dev["d3_convert"].dropna().mean()), 4)
        if vul_dev["d3_convert"].notna().any()
        else None,
        "non_vul_d3_convert": round(float(non_vul_dev["d3_convert"].dropna().mean()), 4)
        if non_vul_dev["d3_convert"].notna().any()
        else None,
        "vul_d4_critical": round(float(vul_dev["d4_critical"].dropna().mean()), 4)
        if vul_dev["d4_critical"].notna().any()
        else None,
        "non_vul_d4_critical": round(float(non_vul_dev["d4_critical"].dropna().mean()), 4)
        if non_vul_dev["d4_critical"].notna().any()
        else None,
    }
    return summary


if __name__ == "__main__":
    main()
