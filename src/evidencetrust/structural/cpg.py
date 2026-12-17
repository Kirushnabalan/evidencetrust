"""Joern CPG JSON loader and bounded multi-relational graph converter for R-GCN.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from evidencetrust.diagnostics.java_ast import extract_ast_statements
from evidencetrust.diagnostics.semantic import SENSITIVE_APIS, _CALL, _NOT_CALLS, _mask_comments_strings

REL_TYPES = ("AST", "CFG", "CDG", "REACHING_DEF", "CALL")
REL_TO_ID = {r: i for i, r in enumerate(REL_TYPES)}
CRITICAL_REL_TYPES = ("CDG", "REACHING_DEF", "CALL")

NODE_LABELS = (
    "METHOD",
    "METHOD_PARAMETER_IN",
    "METHOD_PARAMETER_OUT",
    "METHOD_RETURN",
    "BLOCK",
    "CALL",
    "CONTROL_STRUCTURE",
    "IDENTIFIER",
    "LITERAL",
    "LOCAL",
    "RETURN",
    "FIELD_IDENTIFIER",
    "JUMP_TARGET",
    "MODIFIER",
    "UNKNOWN",
)
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(NODE_LABELS)}

MAX_NODES = 128
TOKEN_BUCKETS = 2048
_WRAPPER_OFFSET = 1  # Joern line 1 is MegaVul's synthetic `public class Main`


def executable_source_lines(code: str) -> tuple[list[int], list[int]]:
    """Return 1-indexed (executable_lines, sensitive_sink_lines) from raw Java source code.

    Preserves exact original line numbers even when multiline comments (`/* ... \\n ... */`) appear.
    """
    if not code:
        return [], []
    masked = _mask_comments_strings(code)
    exec_lines: list[int] = []
    sink_lines: list[int] = []
    for idx, line in enumerate(masked.splitlines()):
        ln = idx + 1
        s = line.strip()
        if not s or s in ("{", "}", "};", ";", "(", ")", "),") or s.startswith("@"):
            continue
        exec_lines.append(ln)
        for m in _CALL.finditer(s):
            name = m.group(1)
            if name not in _NOT_CALLS and name in SENSITIVE_APIS:
                sink_lines.append(ln)
                break
    return exec_lines, sink_lines


def _hash_token(text: str, buckets: int = TOKEN_BUCKETS) -> int:
    if not text or text == "<empty>":
        return 0
    cleaned = re.sub(r"\s+", " ", text.strip())[:64]
    h = int(hashlib.md5(cleaned.encode("utf-8")).hexdigest()[:8], 16)
    return 1 + (h % (buckets - 1))


def _node_is_sensitive(node: dict) -> int:
    name = str(node.get("name") or "")
    code = str(node.get("code") or "")
    if name in SENSITIVE_APIS:
        return 1
    for m in _CALL.finditer(code):
        if m.group(1) in SENSITIVE_APIS:
            return 1
    return 0


def _empty_record(
    exec_lines: list[int],
    sink_lines: list[int],
    ast_statements: list[dict],
    graph_state: str,
) -> dict:
    return {
        "graph_missing": graph_state == "missing",
        "graph_valid": False,
        "graph_state": graph_state,
        "n_nodes_raw_json": 0,
        "n_nodes_ref": 0,
        "n_nodes_kept": 0,
        "node_truncated": False,
        "n_edges_ref": 0,
        "n_edges_kept": 0,
        "n_critical_edges_ref": 0,
        "n_critical_edges_kept": 0,
        "exec_lines": exec_lines,
        "sink_lines": sink_lines,
        "ast_statements": ast_statements,
        "ref_source_lines": [],
        "kept_source_lines": [],
        "ref_node_locs": [],
        "kept_node_locs": [],
        "ref_counts": {r: 0 for r in REL_TYPES},
        "kept_counts": {r: 0 for r in REL_TYPES},
        "node_type_ids": [LABEL_TO_ID["UNKNOWN"]],
        "node_token_hash": [0],
        "node_is_sink": [0],
        "node_rel_line": [0.0],
        "edge_src": [],
        "edge_dst": [],
        "edge_rel": [],
    }


def convert_joern_dict(data: dict, code: str, max_nodes: int = MAX_NODES) -> dict:
    """Convert an in-memory Joern JSON dict (`nodes`, `edges`) into a bounded R-GCN graph + audit counts."""
    exec_lines, sink_lines = executable_source_lines(code)
    ast_statements = extract_ast_statements(code, SENSITIVE_APIS)
    total_lines = max(1, code.count("\n") + 1)

    raw_nodes = data.get("nodes") or []
    raw_edges = data.get("edges") or []
    if not raw_nodes:
        return _empty_record(exec_lines, sink_lines, ast_statements, graph_state="missing")

    by_id = {n["id"]: n for n in raw_nodes if "id" in n}

    # 1. Select function-body nodes (lineNumber >= 2 -> source_line = lineNumber - 1)
    body_ids: set[int] = set()
    node_src_line: dict[int, int] = {}
    node_src_col: dict[int, int | None] = {}
    for nid, n in by_id.items():
        ln = n.get("lineNumber")
        if ln is None:
            continue
        ln_int = int(ln)
        if ln_int >= 2:
            src_ln = ln_int - _WRAPPER_OFFSET
            if 1 <= src_ln <= total_lines + 2:
                body_ids.add(nid)
                node_src_line[nid] = min(src_ln, total_lines)
                col_val = n.get("columnNumber")
                node_src_col[nid] = int(col_val) if col_val is not None else None

    # Fix: metadata-only / wrapper-only Joern JSON with 0 function-body nodes is NOT a valid graph!
    # Also distinguish Task C07: body-like syntax nodes exist but lack lineNumber location metadata -> 'unknown_location'.
    if not body_ids:
        _BODY_LIKE_LABELS = {"CALL", "BLOCK", "CONTROL_STRUCTURE", "RETURN", "LOCAL", "IDENTIFIER", "LITERAL"}
        has_unlocated_body = any(
            str(n.get("_label") or "") in _BODY_LIKE_LABELS and n.get("lineNumber") is None
            for n in raw_nodes
        )
        g_state = "unknown_location" if has_unlocated_body else "empty_body"
        rec = _empty_record(exec_lines, sink_lines, ast_statements, graph_state=g_state)
        rec["n_nodes_raw_json"] = len(raw_nodes)
        return rec

    # 2. Attach direct CALL target METHOD nodes so CALL edges are preserved
    callee_eff_line: dict[int, int] = {}
    for e in raw_edges:
        if e.get("etype") != "CALL":
            continue
        u, v = e.get("outNode"), e.get("inNode")
        if u in body_ids and v in by_id and v not in body_ids:
            u_ln = node_src_line[u]
            if v not in callee_eff_line or u_ln < callee_eff_line[v]:
                callee_eff_line[v] = u_ln

    ref_ids = body_ids | set(callee_eff_line.keys())
    critical_node_ids = {
        nid for nid in ref_ids
        if _node_is_sensitive(by_id[nid]) or str(by_id[nid].get("_label") or "") == "CONTROL_STRUCTURE"
    }

    # 3. Extract reference edges across the 5 CPG relation families
    ref_edges: list[tuple[int, int, str]] = []
    seen_edges: set[tuple[int, int, str]] = set()
    ref_counts = {r: 0 for r in REL_TYPES}
    ref_critical = 0

    for e in raw_edges:
        rel = e.get("etype")
        if rel not in REL_TO_ID:
            continue
        u, v = e.get("outNode"), e.get("inNode")
        if u not in ref_ids or v not in ref_ids or u == v:
            continue
        if rel == "AST" and (u not in body_ids or v not in body_ids):
            continue
        key = (u, v, rel)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        ref_edges.append(key)
        ref_counts[rel] += 1
        if rel in CRITICAL_REL_TYPES and (u in critical_node_ids or v in critical_node_ids):
            ref_critical += 1

    # 4. Sort reference nodes deterministically by source order and apply GNN node budget (`max_nodes`)
    def _sort_key(nid: int) -> tuple[int, int, int, int]:
        n = by_id[nid]
        is_callee = 1 if nid in callee_eff_line else 0
        eff_ln = callee_eff_line[nid] if is_callee else node_src_line[nid]
        order = int(n.get("order") or 0)
        return (eff_ln, is_callee, order, int(nid))

    ordered_ref_ids = sorted(ref_ids, key=_sort_key)
    kept_ids_list = ordered_ref_ids[:max_nodes]
    id_to_idx = {nid: idx for idx, nid in enumerate(kept_ids_list)}

    # 5. Encode kept nodes and kept edges
    node_type_ids: list[int] = []
    node_token_hash: list[int] = []
    node_is_sink: list[int] = []
    node_rel_line: list[float] = []
    ref_source_lines = sorted(set(node_src_line.values()))
    kept_source_lines: set[int] = set()
    ref_node_locs: list[tuple[int, int | None]] = [
        (node_src_line[nid], node_src_col[nid]) for nid in ordered_ref_ids if nid in body_ids
    ]
    kept_node_locs: list[tuple[int, int | None]] = []

    for nid in kept_ids_list:
        n = by_id[nid]
        lbl = str(n.get("_label") or "UNKNOWN")
        node_type_ids.append(LABEL_TO_ID.get(lbl, LABEL_TO_ID["UNKNOWN"]))
        tok_text = str(n.get("name") or n.get("code") or "")
        node_token_hash.append(_hash_token(tok_text))
        node_is_sink.append(_node_is_sensitive(n))
        if nid in body_ids:
            sln = node_src_line[nid]
            kept_source_lines.add(sln)
            kept_node_locs.append((sln, node_src_col[nid]))
            node_rel_line.append(round(sln / total_lines, 4))
        else:
            node_rel_line.append(round(callee_eff_line[nid] / total_lines, 4))

    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_rel: list[int] = []
    kept_counts = {r: 0 for r in REL_TYPES}
    kept_critical = 0

    for u, v, rel in ref_edges:
        if u in id_to_idx and v in id_to_idx:
            edge_src.append(id_to_idx[u])
            edge_dst.append(id_to_idx[v])
            edge_rel.append(REL_TO_ID[rel])
            kept_counts[rel] += 1
            if rel in CRITICAL_REL_TYPES and (u in critical_node_ids or v in critical_node_ids):
                kept_critical += 1

    return {
        "graph_missing": False,
        "graph_valid": True,
        "graph_state": "valid",
        "n_nodes_raw_json": len(raw_nodes),
        "n_nodes_ref": len(ordered_ref_ids),
        "n_nodes_kept": len(kept_ids_list),
        "node_truncated": len(ordered_ref_ids) > max_nodes,
        "n_edges_ref": len(ref_edges),
        "n_edges_kept": len(edge_src),
        "n_critical_edges_ref": int(ref_critical),
        "n_critical_edges_kept": int(kept_critical),
        "exec_lines": exec_lines,
        "sink_lines": sink_lines,
        "ast_statements": ast_statements,
        "ref_source_lines": ref_source_lines,
        "kept_source_lines": sorted(kept_source_lines),
        "ref_node_locs": ref_node_locs,
        "kept_node_locs": kept_node_locs,
        "ref_counts": ref_counts,
        "kept_counts": kept_counts,
        "node_type_ids": node_type_ids,
        "node_token_hash": node_token_hash,
        "node_is_sink": node_is_sink,
        "node_rel_line": node_rel_line,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_rel": edge_rel,
    }


def load_joern_graph(path: str | Path | None, code: str, max_nodes: int = MAX_NODES) -> dict:
    """Load a MegaVul Joern CPG JSON file and convert it to a bounded R-GCN graph + audit counts."""
    exec_lines, sink_lines = executable_source_lines(code)
    ast_statements = extract_ast_statements(code, SENSITIVE_APIS)
    if path is None:
        return _empty_record(exec_lines, sink_lines, ast_statements, graph_state="missing")
    p = Path(path)
    if not p.is_file():
        return _empty_record(exec_lines, sink_lines, ast_statements, graph_state="missing")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return _empty_record(exec_lines, sink_lines, ast_statements, graph_state="missing")
    return convert_joern_dict(data, code=code, max_nodes=max_nodes)
