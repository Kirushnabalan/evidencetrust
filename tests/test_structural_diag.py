"""Unit tests for Joern CPG conversion and D3 / D4 structural diagnostics (including reviewer regression tests)."""
from evidencetrust.diagnostics.structural import (
    compute_structural_diagnostics,
    d4_relation_preservation,
)
from evidencetrust.structural.cpg import convert_joern_dict, executable_source_lines, load_joern_graph

JAVA_CODE = (
    "public ResultSet find(Connection conn, String id) throws Exception {\n"  # line 1 -> Joern ln 2
    "  // comment line should be ignored\n"                                   # line 2 (not executable)
    "  String sql = \"SELECT * FROM u WHERE id=\" + id;\n"                    # line 3 -> Joern ln 4
    "  Statement st = conn.createStatement();\n"                              # line 4 -> Joern ln 5 (sink)
    "  if (id != null) {\n"                                                   # line 5 -> Joern ln 6
    "    return st.executeQuery(sql);\n"                                      # line 6 -> Joern ln 7 (sink)
    "  }\n"                                                                   # line 7 (brace only)
    "  return null;\n"                                                        # line 8 -> Joern ln 9
    "}"                                                                       # line 9 (brace only)
)


def _fake_joern_json() -> dict:
    return {
        "nodes": [
            {"id": 0, "_label": "META_DATA"},
            {"id": 1, "_label": "TYPE_DECL", "lineNumber": 1, "code": "public class Main"},
            {"id": 10, "_label": "METHOD", "lineNumber": 2, "order": 1, "name": "find", "code": "public ResultSet find(...)"},
            {"id": 11, "_label": "LOCAL", "lineNumber": 4, "order": 1, "name": "sql", "code": "String sql = ..."},
            {"id": 12, "_label": "CALL", "lineNumber": 5, "order": 1, "name": "createStatement", "code": "conn.createStatement()"},
            {"id": 13, "_label": "CONTROL_STRUCTURE", "lineNumber": 6, "order": 1, "code": "if (id != null)"},
            {"id": 14, "_label": "CALL", "lineNumber": 7, "order": 1, "name": "executeQuery", "code": "st.executeQuery(sql)"},
            {"id": 15, "_label": "RETURN", "lineNumber": 9, "order": 1, "code": "return null;"},
            {"id": 99, "_label": "METHOD", "name": "executeQuery", "code": "<empty>"},
            {"id": 98, "_label": "METHOD", "name": "createStatement", "code": "<empty>"},
            {"id": 97, "_label": "NAMESPACE_BLOCK", "code": "<empty>"},
        ],
        "edges": [
            {"outNode": 97, "inNode": 99, "etype": "AST"},  # external boilerplate -> must be ignored
            {"outNode": 10, "inNode": 11, "etype": "AST"},
            {"outNode": 10, "inNode": 12, "etype": "AST"},
            {"outNode": 10, "inNode": 13, "etype": "AST"},
            {"outNode": 13, "inNode": 14, "etype": "AST"},
            {"outNode": 10, "inNode": 15, "etype": "AST"},
            {"outNode": 11, "inNode": 12, "etype": "CFG"},
            {"outNode": 12, "inNode": 13, "etype": "CFG"},
            {"outNode": 13, "inNode": 14, "etype": "CFG"},
            {"outNode": 13, "inNode": 15, "etype": "CFG"},
            {"outNode": 13, "inNode": 14, "etype": "CDG"},
            {"outNode": 11, "inNode": 14, "etype": "REACHING_DEF"},
            {"outNode": 12, "inNode": 14, "etype": "REACHING_DEF"},
            {"outNode": 12, "inNode": 98, "etype": "CALL"},
            {"outNode": 14, "inNode": 99, "etype": "CALL"},
        ],
    }


def test_executable_source_lines_ignores_comments_and_braces():
    exec_ln, sink_ln = executable_source_lines(JAVA_CODE)
    assert exec_ln == [1, 3, 4, 5, 6, 8]
    assert sink_ln == [4, 6]


def test_multiline_comment_preserves_exact_line_numbers():
    # Regression test for Bug #5: 5-line function with a 2-line block comment must map method call to line 4!
    code = (
        "void f() {\n"           # line 1
        "  /* comment line 1\n"  # line 2
        "     comment line 2 */\n"  # line 3
        "  foo();\n"             # line 4
        "}"                      # line 5
    )
    exec_ln, _ = executable_source_lines(code)
    assert exec_ln == [1, 4]


def test_joern_full_conversion_preserves_all_five_relations_and_ast_statements():
    rec = convert_joern_dict(_fake_joern_json(), JAVA_CODE, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert diag["graph_valid"] is True and diag["graph_state"] == "valid"
    assert not diag["graph_missing"] and not diag["node_truncated"]
    assert diag["d3_raw"] == 1.0 and diag["d3"] == 1.0 and diag["d3_sink"] == 1.0
    assert diag["d3_extract"] == 1.0 and diag["d3_convert"] == 1.0 and diag["d3_sink_stmt"] == 1.0
    assert diag["d4"] == 1.0 and diag["d4_critical"] == 1.0 and diag["n_applicable_rels"] == 5
    assert diag["per_relation"]["AST"]["ref"] == 5
    assert diag["per_relation"]["CALL"]["kept"] == 2


def test_node_cap_truncation_separates_d3_extract_from_d3_convert():
    # Cap to 4 nodes -> unbounded Joern still has d3_extract == 1.0, while bounded d3_convert drops!
    rec = convert_joern_dict(_fake_joern_json(), JAVA_CODE, max_nodes=4)
    diag = compute_structural_diagnostics(rec)
    assert diag["node_truncated"]
    assert diag["d3_extract"] == 1.0
    assert diag["d3_convert"] < 1.0
    assert diag["d3_raw"] == 0.5
    assert diag["d3_sink"] == 0.5 and diag["n_unmapped_sinks"] == 1
    assert diag["d4"] < 1.0 and diag["d4_critical"] < 1.0


def test_d4_excludes_inapplicable_relations():
    d4 = d4_relation_preservation(
        ref_counts={"AST": 4, "CFG": 3, "CDG": 0, "REACHING_DEF": 0, "CALL": 0},
        kept_counts={"AST": 4, "CFG": 3, "CDG": 0, "REACHING_DEF": 0, "CALL": 0},
        graph_valid=True,
    )
    assert d4["d4"] == 1.0
    assert d4["n_applicable_rels"] == 2
    assert d4["per_relation"]["CALL"]["applicable"] is False
    assert d4["per_relation"]["CALL"]["retention"] is None


def test_metadata_only_joern_graph_scores_zero_not_one():
    # Regression test for Bug #6: graph containing ONLY META_DATA node must be marked invalid with D3=0, D4=0!
    meta_only = {"nodes": [{"id": 0, "_label": "META_DATA"}], "edges": []}
    rec = convert_joern_dict(meta_only, JAVA_CODE, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert diag["graph_valid"] is False
    assert diag["graph_state"] == "empty_body"
    assert diag["d3"] == 0.0 and diag["d3_extract"] == 0.0 and diag["d3_convert"] == 0.0
    assert diag["d4"] == 0.0 and diag["d4_state"] == "invalid_graph" and diag["d4_critical"] == 0.0


def test_missing_graph_file_returns_zero_d3_and_d4():
    rec = load_joern_graph("nonexistent_graph.json", JAVA_CODE, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert diag["graph_missing"] is True and diag["graph_valid"] is False
    assert diag["graph_state"] == "missing"
    assert diag["d3"] == 0.0 and diag["d3_raw"] == 0.0 and diag["d4"] == 0.0
    assert diag["n_unmapped_sinks"] == 2


def test_retained_edge_endpoints_in_bounds_and_node_cap_configurable():
    # Tasks T06 / T09: no retained edge references a removed node; max_nodes changes cap without code edits
    for cap in (3, 5, 128):
        rec = convert_joern_dict(_fake_joern_json(), JAVA_CODE, max_nodes=cap)
        n_kept = len(rec["node_type_ids"])
        assert n_kept <= cap
        for u, v in zip(rec["edge_src"], rec["edge_dst"]):
            assert 0 <= u < n_kept and 0 <= v < n_kept


def test_unknown_location_metadata_is_not_scored_as_complete():
    # Task C07: body-like nodes lacking lineNumber metadata expose 'unknown_location', never 1.0 coverage
    no_loc = {
        "nodes": [
            {"id": 0, "_label": "META_DATA"},
            {"id": 10, "_label": "CALL", "name": "executeQuery", "code": "st.executeQuery(sql)"},
            {"id": 11, "_label": "RETURN", "code": "return null;"},
        ],
        "edges": [{"outNode": 10, "inNode": 11, "etype": "CFG"}],
    }
    rec = convert_joern_dict(no_loc, JAVA_CODE, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert diag["graph_state"] == "unknown_location" and diag["graph_valid"] is False
    assert diag["d3_stmt_state"] == "unknown_location"
    assert diag["d3_extract"] is None and diag["d3_convert"] is None
    assert diag["d3"] == 0.0 and diag["d4"] == 0.0


def test_d4_zero_applicable_relations_state_and_edge_direction_identity():
    # Tasks E02 / E03: zero applicable relations -> explicit not_applicable; directed (u,v,rel) identity respected
    d4_zero = d4_relation_preservation(
        ref_counts={"AST": 0, "CFG": 0, "CDG": 0, "REACHING_DEF": 0, "CALL": 0},
        kept_counts={"AST": 0, "CFG": 0, "CDG": 0, "REACHING_DEF": 0, "CALL": 0},
        graph_valid=True,
    )
    assert d4_zero["d4_state"] == "not_applicable" and d4_zero["n_applicable_rels"] == 0

    # Directed edge (10 -> 11) and reverse (11 -> 10) are distinct identities; duplicate (10 -> 11, CFG) deduped
    g = {
        "nodes": [
            {"id": 10, "_label": "CALL", "lineNumber": 4, "order": 1, "code": "a()"},
            {"id": 11, "_label": "CALL", "lineNumber": 5, "order": 1, "code": "b()"},
        ],
        "edges": [
            {"outNode": 10, "inNode": 11, "etype": "CFG"},
            {"outNode": 10, "inNode": 11, "etype": "CFG"},  # exact duplicate
            {"outNode": 11, "inNode": 10, "etype": "CFG"},  # distinct reverse direction
        ],
    }
    rec = convert_joern_dict(g, JAVA_CODE, max_nodes=128)
    assert rec["ref_counts"]["CFG"] == 2 and rec["kept_counts"]["CFG"] == 2


def test_d3_column_span_distinguishes_multiple_statements_on_one_line():
    # Dec 15 review Section 8.3: 3 statements on 1 line with only 1 Joern node mapped -> must score 1/3, NOT 1.0!
    one_line_code = "void f() {\n  int a = 10; process(a); return a;\n}"
    # Line 2 (Joern lineNumber 3): `int a = 10;` starts at col 3; `process(a);` at col 15; `return a;` at col 27
    g_one_stmt_only = {
        "nodes": [
            {"id": 10, "_label": "METHOD", "lineNumber": 2, "columnNumber": 1, "order": 1, "name": "f", "code": "void f()"},
            {"id": 11, "_label": "LOCAL", "lineNumber": 3, "columnNumber": 3, "order": 1, "name": "a", "code": "int a = 10"},
        ],
        "edges": [{"outNode": 10, "inNode": 11, "etype": "AST"}],
    }
    rec = convert_joern_dict(g_one_stmt_only, one_line_code, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert diag["d3_mapping_mode"] == "column_span"
    assert diag["n_ast_statements"] == 3
    assert diag["n_shared_line_stmts"] == 3
    assert diag["mapped_stmts_kept"] == 1
    assert abs(diag["d3_convert"] - 1.0 / 3.0) < 1e-5
