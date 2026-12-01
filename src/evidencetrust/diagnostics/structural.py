"""Source-grounded structural representation diagnostics (D3 and D4).

D3 (Source-to-Graph Traceability):
  Reference = executable source lines in the original Java function (`source_executable_lines`).
  Measures what fraction of executable source lines (and salient security-sink lines)
  mapped to at least one retained node in the final bounded R-GCN graph.

D4 (Graph Relation Preservation):
  Reference = extracted function-level Joern CPG before GNN node-cap / tensor conversion
  (`extracted_joern_cpg_before_gnn_conversion`).
  Measures retention across APPLICABLE relation families (AST, CFG, CDG, REACHING_DEF, CALL).
  Inapplicable relation types (where reference count == 0) are excluded from the denominator
  rather than penalised as failures.
"""
from __future__ import annotations

from evidencetrust.structural.cpg import REL_TYPES

SINK_LINE_WEIGHT = 3.0
EXEC_LINE_WEIGHT = 1.0


def d3_traceability(
    exec_lines: list[int],
    sink_lines: list[int],
    kept_source_lines: list[int],
    graph_missing: bool = False,
) -> dict:
    """Compute D3_raw, D3 (salient-weighted), D3_sink, and exact audit counts."""
    exec_set = set(exec_lines)
    sink_set = set(sink_lines)
    kept_set = set(kept_source_lines)

    if graph_missing or not exec_set:
        val = 0.0 if graph_missing else 1.0
        return {
            "d3_raw": val,
            "d3": val,
            "d3_sink": 0.0 if (graph_missing and sink_set) else 1.0,
            "mapped_exec_lines": 0,
            "total_exec_lines": len(exec_set),
            "mapped_sink_lines": 0,
            "total_sink_lines": len(sink_set),
            "n_unmapped_sinks": len(sink_set) if graph_missing else 0,
            "d3_reference": "source_executable_lines",
        }

    mapped_exec = len(exec_set & kept_set)
    mapped_sink = len(sink_set & kept_set)
    d3_raw = mapped_exec / len(exec_set)

    total_w = sum(SINK_LINE_WEIGHT if ln in sink_set else EXEC_LINE_WEIGHT for ln in exec_set)
    seen_w = sum((SINK_LINE_WEIGHT if ln in sink_set else EXEC_LINE_WEIGHT) for ln in exec_set if ln in kept_set)
    d3_salient = seen_w / total_w if total_w > 0 else d3_raw
    d3_sink = (mapped_sink / len(sink_set)) if sink_set else d3_raw

    return {
        "d3_raw": round(float(d3_raw), 6),
        "d3": round(float(d3_salient), 6),
        "d3_sink": round(float(d3_sink), 6),
        "mapped_exec_lines": int(mapped_exec),
        "total_exec_lines": int(len(exec_set)),
        "mapped_sink_lines": int(mapped_sink),
        "total_sink_lines": int(len(sink_set)),
        "n_unmapped_sinks": int(len(sink_set) - mapped_sink),
        "d3_reference": "source_executable_lines",
    }


def d4_relation_preservation(
    ref_counts: dict[str, int],
    kept_counts: dict[str, int],
    graph_missing: bool = False,
) -> dict:
    """Compute D4 across applicable Joern relation families (AST, CFG, CDG, REACHING_DEF, CALL)."""
    if graph_missing:
        return {
            "d4": 0.0,
            "d4_overall_edge_share": 0.0,
            "n_applicable_rels": 0,
            "per_relation": {
                r: {"applicable": False, "kept": 0, "ref": 0, "retention": 0.0}
                for r in REL_TYPES
            },
            "d4_reference": "extracted_joern_cpg_before_gnn_conversion",
        }

    per_rel: dict[str, dict] = {}
    app_scores: list[float] = []
    tot_ref, tot_kept = 0, 0

    for r in REL_TYPES:
        rc = int(ref_counts.get(r, 0))
        kc = int(kept_counts.get(r, 0))
        tot_ref += rc
        tot_kept += kc
        if rc > 0:
            ret = min(1.0, kc / rc)
            app_scores.append(ret)
            per_rel[r] = {"applicable": True, "kept": kc, "ref": rc, "retention": round(float(ret), 6)}
        else:
            per_rel[r] = {"applicable": False, "kept": 0, "ref": 0, "retention": None}

    d4_val = (sum(app_scores) / len(app_scores)) if app_scores else 1.0
    overall_share = min(1.0, tot_kept / tot_ref) if tot_ref > 0 else 1.0

    return {
        "d4": round(float(d4_val), 6),
        "d4_overall_edge_share": round(float(overall_share), 6),
        "n_applicable_rels": int(len(app_scores)),
        "per_relation": per_rel,
        "d4_reference": "extracted_joern_cpg_before_gnn_conversion",
    }


def compute_structural_diagnostics(graph_record: dict) -> dict:
    """Compute complete D3 and D4 structural diagnostics from a converted Joern CPG record."""
    missing = bool(graph_record.get("graph_missing", False))
    d3_info = d3_traceability(
        exec_lines=graph_record["exec_lines"],
        sink_lines=graph_record["sink_lines"],
        kept_source_lines=graph_record["kept_source_lines"],
        graph_missing=missing,
    )
    d4_info = d4_relation_preservation(
        ref_counts=graph_record["ref_counts"],
        kept_counts=graph_record["kept_counts"],
        graph_missing=missing,
    )
    return {
        "graph_missing": missing,
        "n_nodes_ref": int(graph_record["n_nodes_ref"]),
        "n_nodes_kept": int(graph_record["n_nodes_kept"]),
        "node_truncated": bool(graph_record["node_truncated"]),
        "n_edges_ref": int(graph_record["n_edges_ref"]),
        "n_edges_kept": int(graph_record["n_edges_kept"]),
        **d3_info,
        **d4_info,
    }
