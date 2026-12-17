"""Source-grounded structural representation diagnostics (D3 and D4).
"""
from __future__ import annotations

from evidencetrust.structural.cpg import REL_TYPES

SINK_LINE_WEIGHT = 3.0
EXEC_LINE_WEIGHT = 1.0


def _stmt_is_mapped(
    stmt: dict,
    mapped_lines: set[int],
    node_locs: list[tuple[int, int | None]] | None = None,
) -> bool:
    """Check whether a CPG node maps inside an AST statement's `(start_line, start_col)..(end_line, end_col)` span.

    Uses exact 1-indexed `(line, column)` bounds whenever Joern provides `columnNumber` (so distinct
    statements sharing one line like `int a = 10; process(a); return a;` are NOT all counted as mapped
    by a single node). Falls back to line-range matching only for nodes missing `columnNumber`.
    """
    s_ln, e_ln = int(stmt["start_line"]), int(stmt["end_line"])
    s_col = stmt.get("start_col")
    e_col = stmt.get("end_col")
    if node_locs is not None and s_col is not None and e_col is not None:
        start_pos = (s_ln, int(s_col))
        end_pos = (e_ln, int(e_col))
        for ln, col in node_locs:
            if col is not None:
                if start_pos <= (int(ln), int(col)) <= end_pos:
                    return True
            else:
                if s_ln <= int(ln) <= e_ln:
                    return True
        return False
    for ln in range(s_ln, e_ln + 1):
        if ln in mapped_lines:
            return True
    return False


def _mapping_mode(node_locs: list[tuple[int, int | None]] | None) -> str:
    if not node_locs:
        return "line_fallback"
    has_col = sum(1 for _, c in node_locs if c is not None)
    if has_col == len(node_locs):
        return "column_span"
    if has_col > 0:
        return "mixed_col_and_line"
    return "line_fallback"


def _count_shared_line_stmts(stmts: list[dict]) -> int:
    if not stmts:
        return 0
    line_freq: dict[int, int] = {}
    for s in stmts:
        for ln in range(int(s["start_line"]), int(s["end_line"]) + 1):
            line_freq[ln] = line_freq.get(ln, 0) + 1
    return sum(
        1 for s in stmts if any(line_freq[ln] > 1 for ln in range(int(s["start_line"]), int(s["end_line"]) + 1))
    )


def d3_traceability(
    exec_lines: list[int],
    sink_lines: list[int],
    kept_source_lines: list[int],
    graph_missing: bool = False,
    graph_valid: bool | None = None,
    ast_statements: list[dict] | None = None,
    ref_source_lines: list[int] | None = None,
    graph_state: str | None = None,
    ref_node_locs: list[tuple[int, int | None]] | None = None,
    kept_node_locs: list[tuple[int, int | None]] | None = None,
) -> dict:
    """Compute original line-level D3 + improved Java-AST statement-span D3 (extract vs convert)."""
    invalid = graph_missing or (graph_valid is False)
    unknown_loc = graph_state == "unknown_location"
    exec_set = set(exec_lines)
    sink_set = set(sink_lines)
    kept_set = set(kept_source_lines)
    ref_set = set(ref_source_lines) if ref_source_lines is not None else kept_set
    stmts = ast_statements or []
    sink_stmts = [s for s in stmts if s.get("has_sensitive_sink")]
    n_shared = _count_shared_line_stmts(stmts)
    map_mode = _mapping_mode(ref_node_locs if ref_node_locs is not None else kept_node_locs)

    if unknown_loc:
        return {
            "d3_raw": 0.0,
            "d3": 0.0,
            "d3_sink": 0.0,
            "mapped_exec_lines": 0,
            "total_exec_lines": len(exec_set),
            "mapped_sink_lines": 0,
            "total_sink_lines": len(sink_set),
            "n_unmapped_sinks": len(sink_set),
            "n_ast_statements": len(stmts),
            "n_shared_line_stmts": int(n_shared),
            "mapped_stmts_ref": 0,
            "mapped_stmts_kept": 0,
            "d3_extract": None,
            "d3_convert": None,
            "d3_stmt_state": "unknown_location",
            "d3_sink_stmt": None,
            "d3_sink_state": "unknown_location",
            "d3_mapping_mode": "unknown_location",
            "d3_reference": "java_ast_statement_column_span_with_line_fallback",
        }

    if invalid:
        return {
            "d3_raw": 0.0,
            "d3": 0.0,
            "d3_sink": 0.0 if sink_set else 0.0,
            "mapped_exec_lines": 0,
            "total_exec_lines": len(exec_set),
            "mapped_sink_lines": 0,
            "total_sink_lines": len(sink_set),
            "n_unmapped_sinks": len(sink_set),
            "n_ast_statements": len(stmts),
            "n_shared_line_stmts": int(n_shared),
            "mapped_stmts_ref": 0,
            "mapped_stmts_kept": 0,
            "d3_extract": 0.0,
            "d3_convert": 0.0,
            "d3_stmt_state": "invalid_graph",
            "d3_sink_stmt": 0.0 if sink_stmts else None,
            "d3_sink_state": "invalid_graph",
            "d3_mapping_mode": "invalid_graph",
            "d3_reference": "java_ast_statement_column_span_with_line_fallback",
        }

    # 1. Line-level D3 (with bug-free multiline-comment line numbers)
    if not exec_set:
        d3_raw, d3_salient, d3_sink = 1.0, 1.0, 1.0
        mapped_exec, mapped_sink = 0, 0
    else:
        mapped_exec = len(exec_set & kept_set)
        mapped_sink = len(sink_set & kept_set)
        d3_raw = mapped_exec / len(exec_set)
        total_w = sum(SINK_LINE_WEIGHT if ln in sink_set else EXEC_LINE_WEIGHT for ln in exec_set)
        seen_w = sum((SINK_LINE_WEIGHT if ln in sink_set else EXEC_LINE_WEIGHT) for ln in exec_set if ln in kept_set)
        d3_salient = seen_w / total_w if total_w > 0 else d3_raw
        d3_sink = (mapped_sink / len(sink_set)) if sink_set else d3_raw

    # 2. Improved Java-AST statement-span D3 (column-aware when Joern provides columnNumber)
    if stmts:
        mapped_stmts_ref = sum(1 for s in stmts if _stmt_is_mapped(s, ref_set, ref_node_locs))
        mapped_stmts_kept = sum(1 for s in stmts if _stmt_is_mapped(s, kept_set, kept_node_locs))
        d3_extract = mapped_stmts_ref / len(stmts)
        d3_convert = mapped_stmts_kept / len(stmts)
        d3_stmt_state = "ok"
    else:
        mapped_stmts_ref, mapped_stmts_kept = 0, 0
        d3_extract, d3_convert = None, None
        d3_stmt_state = "not_applicable"

    if sink_stmts:
        mapped_sink_stmts = sum(1 for s in sink_stmts if _stmt_is_mapped(s, kept_set, kept_node_locs))
        d3_sink_stmt = mapped_sink_stmts / len(sink_stmts)
        d3_sink_state = "ok"
    else:
        d3_sink_stmt = None
        d3_sink_state = "not_applicable"

    return {
        "d3_raw": round(float(d3_raw), 6),
        "d3": round(float(d3_salient), 6),
        "d3_sink": round(float(d3_sink), 6),
        "mapped_exec_lines": int(mapped_exec),
        "total_exec_lines": int(len(exec_set)),
        "mapped_sink_lines": int(mapped_sink),
        "total_sink_lines": int(len(sink_set)),
        "n_unmapped_sinks": int(len(sink_set) - mapped_sink),
        "n_ast_statements": int(len(stmts)),
        "n_shared_line_stmts": int(n_shared),
        "mapped_stmts_ref": int(mapped_stmts_ref),
        "mapped_stmts_kept": int(mapped_stmts_kept),
        "d3_extract": round(float(d3_extract), 6) if d3_extract is not None else None,
        "d3_convert": round(float(d3_convert), 6) if d3_convert is not None else None,
        "d3_stmt_state": d3_stmt_state,
        "d3_sink_stmt": round(float(d3_sink_stmt), 6) if d3_sink_stmt is not None else None,
        "d3_sink_state": d3_sink_state,
        "d3_mapping_mode": map_mode,
        "d3_reference": "java_ast_statement_column_span_with_line_fallback",
    }


def d4_relation_preservation(
    ref_counts: dict[str, int],
    kept_counts: dict[str, int],
    graph_missing: bool = False,
    graph_valid: bool | None = None,
    n_critical_ref: int = 0,
    n_critical_kept: int = 0,
) -> dict:
    """Compute D4 across applicable Joern relation families + security-critical relation retention."""
    invalid = graph_missing or (graph_valid is False)
    if invalid:
        return {
            "d4": 0.0,
            "d4_state": "invalid_graph",
            "d4_overall_edge_share": 0.0,
            "n_applicable_rels": 0,
            "d4_critical": 0.0,
            "d4_critical_state": "invalid_graph",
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

    if app_scores:
        d4_val = sum(app_scores) / len(app_scores)
        d4_state = "ok"
    else:
        d4_val = 0.0
        d4_state = "not_applicable"

    overall_share = min(1.0, tot_kept / tot_ref) if tot_ref > 0 else 0.0

    if n_critical_ref > 0:
        d4_crit = min(1.0, n_critical_kept / n_critical_ref)
        d4_crit_state = "ok"
    else:
        d4_crit = None
        d4_crit_state = "not_applicable"

    return {
        "d4": round(float(d4_val), 6),
        "d4_state": d4_state,
        "d4_overall_edge_share": round(float(overall_share), 6),
        "n_applicable_rels": int(len(app_scores)),
        "d4_critical": round(float(d4_crit), 6) if d4_crit is not None else None,
        "d4_critical_state": d4_crit_state,
        "per_relation": per_rel,
        "d4_reference": "extracted_joern_cpg_before_gnn_conversion",
    }


def compute_structural_diagnostics(graph_record: dict) -> dict:
    """Compute complete D3 and D4 structural diagnostics from a converted Joern CPG record."""
    missing = bool(graph_record.get("graph_missing", False))
    valid = bool(graph_record.get("graph_valid", not missing and graph_record.get("n_nodes_ref", 0) > 0))
    state = str(graph_record.get("graph_state", "missing" if missing else ("valid" if valid else "empty_body")))

    d3_info = d3_traceability(
        exec_lines=graph_record["exec_lines"],
        sink_lines=graph_record["sink_lines"],
        kept_source_lines=graph_record["kept_source_lines"],
        graph_missing=missing,
        graph_valid=valid,
        ast_statements=graph_record.get("ast_statements"),
        ref_source_lines=graph_record.get("ref_source_lines"),
        graph_state=state,
        ref_node_locs=graph_record.get("ref_node_locs"),
        kept_node_locs=graph_record.get("kept_node_locs"),
    )
    d4_info = d4_relation_preservation(
        ref_counts=graph_record["ref_counts"],
        kept_counts=graph_record["kept_counts"],
        graph_missing=missing,
        graph_valid=valid,
        n_critical_ref=int(graph_record.get("n_critical_edges_ref", 0)),
        n_critical_kept=int(graph_record.get("n_critical_edges_kept", 0)),
    )
    return {
        "graph_missing": missing,
        "graph_valid": valid,
        "graph_state": state,
        "n_nodes_ref": int(graph_record["n_nodes_ref"]),
        "n_nodes_kept": int(graph_record["n_nodes_kept"]),
        "node_truncated": bool(graph_record["node_truncated"]),
        "n_edges_ref": int(graph_record["n_edges_ref"]),
        "n_edges_kept": int(graph_record["n_edges_kept"]),
        "n_critical_edges_ref": int(graph_record.get("n_critical_edges_ref", 0)),
        "n_critical_edges_kept": int(graph_record.get("n_critical_edges_kept", 0)),
        **d3_info,
        **d4_info,
    }
