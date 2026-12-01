"""Unit tests for Joern CPG conversion and D3 / D4 structural diagnostics."""
from evidencetrust.diagnostics.structural import (
    compute_structural_diagnostics,
    d3_traceability,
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
            {"id": 99, "_label": "METHOD", "name": "executeQuery", "code": "<empty>"},  # external CALL target (ln=None)
            {"id": 98, "_label": "METHOD", "name": "createStatement", "code": "<empty>"},
            {"id": 97, "_label": "NAMESPACE_BLOCK", "code": "<empty>"},
        ],
        "edges": [
            {"outNode": 97, "inNode": 99, "etype": "AST"},            # external boilerplate -> must be ignored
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


def test_joern_full_conversion_preserves_all_five_relations():
    rec = convert_joern_dict(_fake_joern_json(), JAVA_CODE, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert not diag["graph_missing"]
    assert not diag["node_truncated"]
    assert diag["d3_raw"] == 1.0 and diag["d3"] == 1.0 and diag["d3_sink"] == 1.0
    assert diag["d4"] == 1.0 and diag["n_applicable_rels"] == 5
    # External AST edge (97 -> 99) must not be counted in reference AST edges
    assert diag["per_relation"]["AST"]["ref"] == 5
    assert diag["per_relation"]["CALL"]["kept"] == 2


def test_node_cap_truncation_reduces_d3_and_d4_predictably():
    # Cap to 4 nodes -> keeps lines 1, 3, 4 (+ callee 98); drops lines 5, 6 (executeQuery sink), 8
    rec = convert_joern_dict(_fake_joern_json(), JAVA_CODE, max_nodes=4)
    diag = compute_structural_diagnostics(rec)
    assert diag["node_truncated"]
    assert diag["mapped_exec_lines"] == 3 and diag["total_exec_lines"] == 6
    assert diag["d3_raw"] == 0.5
    assert diag["d3_sink"] == 0.5 and diag["n_unmapped_sinks"] == 1
    assert diag["d4"] < 1.0


def test_d4_excludes_inapplicable_relations():
    # Straight-line method with AST + CFG only (no CDG, REACHING_DEF, or CALL)
    d4 = d4_relation_preservation(
        ref_counts={"AST": 4, "CFG": 3, "CDG": 0, "REACHING_DEF": 0, "CALL": 0},
        kept_counts={"AST": 4, "CFG": 3, "CDG": 0, "REACHING_DEF": 0, "CALL": 0},
    )
    assert d4["d4"] == 1.0
    assert d4["n_applicable_rels"] == 2
    assert d4["per_relation"]["CALL"]["applicable"] is False
    assert d4["per_relation"]["CALL"]["retention"] is None


def test_missing_graph_file_returns_zero_d3_and_d4():
    rec = load_joern_graph("nonexistent_graph.json", JAVA_CODE, max_nodes=128)
    diag = compute_structural_diagnostics(rec)
    assert diag["graph_missing"] is True
    assert diag["d3"] == 0.0 and diag["d3_raw"] == 0.0 and diag["d4"] == 0.0
    assert diag["n_unmapped_sinks"] == 2
