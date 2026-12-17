from evidencetrust.diagnostics.semantic import (
    compute_semantic_diagnostics,
    d1_salient_visibility,
    d1_token_visibility,
    d2_context_covisibility,
    identifier_pairs,
    salient_positions,
    visible_lines,
)
from evidencetrust.semantic.tokenize import encode_one

CODE = "int f(int a) {\n  int b = a + 1;\n  return b * a;\n}"


def test_d1():
    assert d1_token_visibility(100) == 1.0
    assert d1_token_visibility(1020) == 0.5
    assert d1_token_visibility(0) == 1.0


def test_pairs_ignore_keywords_comments_strings():
    p = identifier_pairs('int f(int a){ // a a a\n String s = "a"; return a; }')
    assert len(p) == 1          # only a(param) -> a(return)


def test_d2_full_and_partial():
    assert d2_context_covisibility(CODE, len(CODE)) == 1.0
    cut = CODE.index("return")  # last statement not visible
    assert abs(d2_context_covisibility(CODE, cut) - 1 / 3) < 1e-9


def test_visible_lines():
    assert visible_lines(CODE, len(CODE)) == (4, 4)
    assert visible_lines(CODE, CODE.index("return")) == (3, 4)


def test_encode_one_truncation():
    code = "a b c d e"
    offs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    r = encode_one(code, offs, [1, 2, 3, 4, 5], max_tokens=3)
    assert r["truncated"] and r["n_visible_tokens"] == 3 and r["visible_char_end"] == 5
    assert r["d1_raw"] == 0.6 and r["input_ids"] == [1, 2, 3]
    r2 = encode_one(code, offs, [1, 2, 3, 4, 5], max_tokens=10)
    assert not r2["truncated"] and r2["d1"] == 1.0 and r2["d2"] == 1.0


# ---------------- Java-AST D1 & D2 Regression Tests ----------------
SQL = ('void q(String id) {\n  log("start");\n  String s = "SELECT * FROM t WHERE id=" + id;\n'
       '  stmt.executeQuery(s);\n}')


def test_d1_ast_never_counts_method_declaration_as_call_site():
    # Regression test for Bug #3: `void f() { }` is a method declaration -> 0 calls!
    assert salient_positions("void f() { }") == []
    diag = compute_semantic_diagnostics("void f() { }", n_tokens=6, visible_char_end=12)
    assert diag["n_ast_calls"] == 0
    assert diag["d1_call_state"] == "not_applicable"
    assert diag["d1_sink_state"] == "not_applicable"
    assert diag["d1_sink_complete"] is None


def test_salient_ignores_method_header_keywords_and_strings():
    # In SQL: only `log("start")` (weight 1) and `stmt.executeQuery(s)` (weight 3) are real call sites!
    assert len(salient_positions(SQL)) == 2
    assert sum(w for _, w in salient_positions(SQL)) == 1 + 3


def test_d1_salient_depends_on_where_sink_is_not_length():
    cut = SQL.index("stmt")  # log visible, executeQuery omitted
    assert abs(d1_salient_visibility(SQL, cut) - 1 / 4) < 1e-9
    assert d1_salient_visibility(SQL, len(SQL)) == 1.0

    # Complete expression visibility checks that arguments `(s)` are also inside visible_char_end!
    mid_call_cut = SQL.index("executeQuery") + len("executeQuery")  # call name seen, `(s)` truncated!
    diag_partial = compute_semantic_diagnostics(SQL, n_tokens=40, visible_char_end=mid_call_cut)
    assert diag_partial["d1_sink_complete"] == 0.0 and diag_partial["n_omitted_sinks"] == 1

    # Same length, sink moved to top -> same cut keeps the sink completely visible
    top = SQL.replace('  log("start");', '  stmt.executeQuery(s);', 1).replace(
        '  stmt.executeQuery(s);\n}', '  log("start");\n}'
    )
    assert len(top) == len(SQL)
    assert d1_salient_visibility(top, cut) > d1_salient_visibility(SQL, cut)


def test_d1_salient_fallback_when_no_calls():
    assert d1_salient_visibility("void f() { int x = 1; }", 3, fallback=0.4) == 0.4


def test_d2_explicit_not_applicable_and_scope_aware_def_use():
    # Regression test for Bug #4: function with no identifier pairs marks not_applicable explicitly
    no_pairs = "void f() { int x = 1; }"
    diag0 = compute_semantic_diagnostics(no_pairs, n_tokens=8, visible_char_end=len(no_pairs))
    assert diag0["d2_orig_state"] == "not_applicable"
    assert diag0["d2_defuse_state"] == "not_applicable"
    assert diag0["d2_defuse"] is None

    # Scope-aware test: two sibling blocks define unrelated `int tmp` -> must NOT pair across blocks!
    scoped = (
        "void f(int a) {\n"
        "  { int tmp = a; }\n"
        "  { int tmp = 2; return; }\n"
        "}"
    )
    diag_sc = compute_semantic_diagnostics(scoped, n_tokens=20, visible_char_end=len(scoped))
    # Only `a` (param -> use inside block 1) is a real def-use pair; `tmp` in block 1 & block 2 are independent
    assert diag_sc["n_defuse_pairs"] == 1
    assert diag_sc["d2_defuse"] == 1.0 and diag_sc["d2_defuse_state"] == "ok"


def test_d2_sink_defuse_tracks_taint_flow_into_sensitive_sink():
    diag_full = compute_semantic_diagnostics(SQL, n_tokens=40, visible_char_end=len(SQL))
    assert diag_full["d2_sink_defuse_state"] == "ok"
    assert diag_full["d2_sink_defuse"] == 1.0
    cut = SQL.index("stmt")
    diag_cut = compute_semantic_diagnostics(SQL, n_tokens=40, visible_char_end=cut)
    assert diag_cut["d2_sink_defuse"] == 0.0


def test_encode_one_has_original_and_improved_fields():
    code = "void f() { a(); b(); c(); d(); e(); }"
    offs = [(0, 10), (11, 15), (16, 20), (21, 25), (26, 37)]
    r = encode_one(code, offs, [1, 2, 3, 4, 5], max_tokens=3)
    assert r["d1_raw"] == 0.6 and "d1_call_complete" in r and "d2_defuse" in r and "n_omitted_sinks" in r


def test_config_token_budget_and_exact_offset_mapping():
    # Tasks S01 / S02: configured token budget controls truncation & offsets map exact visible source span
    from evidencetrust.utils.config import load_config
    cfg = load_config("configs/data.yaml")
    assert cfg["semantic"]["max_tokens"] == 510
    code = "void f() { alpha(); beta(); gamma(); }"
    offs = [(0, 10), (11, 19), (20, 27), (28, 38)]
    r2 = encode_one(code, offs, [1, 2, 3, 4], max_tokens=2)
    assert r2["visible_char_end"] == 19 and code[:r2["visible_char_end"]] == "void f() { alpha();"
    assert r2["d1_raw"] == 0.5


def test_d2_input_audit_is_strictly_label_free():
    # Task B06: diagnostic signatures accept ONLY pre-fix code & tokenizer span (no label, code_after, diff_line_info)
    import inspect
    sig = inspect.signature(compute_semantic_diagnostics)
    forbidden = {"label", "y", "is_vul", "code_after", "diff_line_info", "patch"}
    assert not (forbidden & set(sig.parameters.keys()))


def test_legacy_regex_d1_is_genuinely_distinct_from_revised_ast_d1():
    # Dec 15 review Priority #6: E4 legacy regex D1 must remain distinct from E5 revised AST complete-expression D1
    # 1. Partial-call truncation: call name visible, argument `(s)` truncated!
    mid_cut = SQL.index("executeQuery") + len("executeQuery")
    diag = compute_semantic_diagnostics(SQL, n_tokens=40, visible_char_end=mid_cut)
    # Legacy regex checks start_char < visible_char_end -> sees executeQuery -> d1_legacy_regex == 1.0
    assert diag["d1_legacy_regex"] == 1.0
    # Revised AST checks COMPLETE expression end_char <= visible_char_end -> misses `(s)` -> d1_sink_complete == 0.0
    assert diag["d1_sink_complete"] == 0.0
    assert diag["d1_call_complete"] == 0.5
    assert "d2_legacy_identifier" in diag and diag["d2_legacy_identifier"] == diag["d2"]
