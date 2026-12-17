"""Java-aware AST extraction using tree-sitter-java for improved D1, D2, and D3 diagnostics.

Wraps standalone Java methods in a 1-line dummy class (`class _ETWrap {\\n...\\n}\\n`) so
tree-sitter parses isolated MegaVul functions with exact source line numbers and exact
Python character offsets (even in the presence of multiline comments or Unicode strings).
"""
from __future__ import annotations

from functools import lru_cache

import tree_sitter_java as tsjava
from tree_sitter import Language, Node, Parser

_WRAP_PREFIX = "class _ETWrap {\n"
_WRAP_PREFIX_BYTES = _WRAP_PREFIX.encode("utf-8")
_WRAP_PREFIX_LEN = len(_WRAP_PREFIX_BYTES)

_STATEMENT_TYPES = {
    "local_variable_declaration",
    "expression_statement",
    "if_statement",
    "for_statement",
    "enhanced_for_statement",
    "while_statement",
    "do_statement",
    "switch_expression",
    "switch_statement",
    "try_statement",
    "try_with_resources_statement",
    "return_statement",
    "throw_statement",
    "break_statement",
    "continue_statement",
    "assert_statement",
    "synchronized_statement",
    "labeled_statement",
    "yield_statement",
    "explicit_constructor_invocation",
}

_SCOPE_TYPES = {
    "method_declaration",
    "constructor_declaration",
    "block",
    "for_statement",
    "enhanced_for_statement",
    "catch_clause",
    "try_with_resources_statement",
    "lambda_expression",
    "switch_block_statement_group",
    "switch_rule",
}


@lru_cache(maxsize=1)
def _get_parser() -> Parser:
    return Parser(Language(tsjava.language()))


def _make_byte_to_char(code: str, wrapped_bytes: bytes):
    """Map UTF-8 byte offsets in `wrapped_bytes` to exact char offsets in `code`."""
    code_bytes = code.encode("utf-8")
    if len(code_bytes) == len(code):
        # Fast O(1) ASCII path (~99.5% of Java files)
        n = len(code)
        return lambda b: max(0, min(n, b - _WRAP_PREFIX_LEN))

    # Exact UTF-8 byte-to-char lookup table for non-ASCII source files
    b2c = [0] * (len(code_bytes) + 1)
    bi = 0
    for ci, ch in enumerate(code):
        clen = len(ch.encode("utf-8"))
        for k in range(clen):
            b2c[bi + k] = ci
        bi += clen
    b2c[len(code_bytes)] = len(code)

    def _convert(b: int) -> int:
        rel = b - _WRAP_PREFIX_LEN
        if rel <= 0:
            return 0
        if rel >= len(code_bytes):
            return len(code)
        return b2c[rel]

    return _convert


def _node_text(node: Node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")


def _extract_type_base_name(type_node: Node | None, src: bytes) -> str:
    if type_node is None:
        return ""
    txt = _node_text(type_node, src)
    # Strip generics and package qualifiers: java.io.File<T> -> File
    txt = txt.split("<", 1)[0].strip()
    return txt.rsplit(".", 1)[-1].strip()


def _parse_wrapped(code: str) -> tuple[Node, bytes, callable]:
    wrapped = _WRAP_PREFIX + code + "\n}\n"
    src = wrapped.encode("utf-8")
    tree = _get_parser().parse(src)
    b2c = _make_byte_to_char(code, src)
    return tree.root_node, src, b2c


def _wrapper_body(root: Node) -> Node:
    """Return the `class_body` of our synthetic `_ETWrap` class (falling back to `root`)."""
    for ch in root.children:
        if ch.type == "class_declaration":
            body = ch.child_by_field_name("body")
            if body is not None:
                return body
    return root


def extract_ast_calls(code: str, sensitive_apis: set[str]) -> list[dict]:
    """Extract real Java call sites (`method_invocation` and `object_creation_expression`) with full expression spans.

    Method/constructor declarations (e.g., `void f() { }`) are never returned as calls.
    """
    if not code or not code.strip():
        return []
    root, src, b2c = _parse_wrapped(code)
    start_node = _wrapper_body(root)
    calls: list[dict] = []

    def walk(node: Node) -> None:
        if node.type == "method_invocation":
            name_node = node.child_by_field_name("name")
            name = _node_text(name_node, src) if name_node is not None else ""
            if name:
                calls.append({
                    "name": name,
                    "kind": "method_invocation",
                    "start_char": b2c(node.start_byte),
                    "end_char": b2c(node.end_byte),
                    "name_start_char": b2c(name_node.start_byte) if name_node else b2c(node.start_byte),
                    "line_no": int(node.start_point[0]),  # 1-indexed in original `code`
                    "is_sensitive": name in sensitive_apis,
                })
        elif node.type == "object_creation_expression":
            type_node = node.child_by_field_name("type")
            name = _extract_type_base_name(type_node, src)
            if name:
                calls.append({
                    "name": name,
                    "kind": "object_creation",
                    "start_char": b2c(node.start_byte),
                    "end_char": b2c(node.end_byte),
                    "name_start_char": b2c(type_node.start_byte) if type_node else b2c(node.start_byte),
                    "line_no": int(node.start_point[0]),
                    "is_sensitive": name in sensitive_apis,
                })
        for ch in node.children:
            walk(ch)

    walk(start_node)
    return calls


def extract_scope_def_use_pairs(code: str, sensitive_apis: set[str]) -> list[dict]:
    """Extract scope-aware Java variable definition -> use pairs with exact character spans.

    Respects lexical block scopes (methods, blocks, loops, catch clauses, lambdas) so
    unrelated variables sharing a name in sibling scopes or field/method names are not paired.
    """
    if not code or not code.strip():
        return []
    root, src, b2c = _parse_wrapped(code)
    start_node = _wrapper_body(root)
    pairs: list[dict] = []
    scopes: list[dict[str, tuple[int, int]]] = [{}]

    def _lookup(name: str) -> tuple[int, int] | None:
        for sc in reversed(scopes):
            if name in sc:
                return sc[name]
        return None

    def _is_inside_sensitive_call(node: Node) -> bool:
        cur = node.parent
        while cur is not None:
            if cur.type == "method_invocation":
                nm = cur.child_by_field_name("name")
                if nm is not None and _node_text(nm, src) in sensitive_apis:
                    return True
            elif cur.type == "object_creation_expression":
                tp = cur.child_by_field_name("type")
                if _extract_type_base_name(tp, src) in sensitive_apis:
                    return True
            cur = cur.parent
        return False

    def _record_use(id_node: Node) -> None:
        name = _node_text(id_node, src)
        defn = _lookup(name)
        if defn is None:
            return
        use_start = b2c(id_node.start_byte)
        use_end = b2c(id_node.end_byte)
        if use_start > defn[0]:
            pairs.append({
                "name": name,
                "def_start": defn[0],
                "def_end": defn[1],
                "use_start": use_start,
                "use_end": use_end,
                "touches_sink": _is_inside_sensitive_call(id_node),
            })

    def walk(node: Node) -> None:
        pushed = node.type in _SCOPE_TYPES
        if pushed:
            scopes.append({})

        if node.type in ("formal_parameter", "spread_parameter", "resource"):
            nm = node.child_by_field_name("name")
            # Walk initializer/value first if resource has one
            val = node.child_by_field_name("value")
            if val is not None:
                walk(val)
            if nm is not None and nm.type == "identifier":
                scopes[-1][_node_text(nm, src)] = (b2c(nm.start_byte), b2c(nm.end_byte))
            if pushed:
                scopes.pop()
            return

        if node.type == "variable_declarator":
            val = node.child_by_field_name("value")
            if val is not None:
                walk(val)
            nm = node.child_by_field_name("name")
            if nm is not None and nm.type == "identifier":
                scopes[-1][_node_text(nm, src)] = (b2c(nm.start_byte), b2c(nm.end_byte))
            if pushed:
                scopes.pop()
            return

        if node.type == "enhanced_for_statement":
            # `for (Type x : iterable) body` -> evaluate iterable before binding x
            val = node.child_by_field_name("value")
            if val is not None:
                walk(val)
            nm = node.child_by_field_name("name")
            if nm is not None and nm.type == "identifier":
                scopes[-1][_node_text(nm, src)] = (b2c(nm.start_byte), b2c(nm.end_byte))
            body = node.child_by_field_name("body")
            if body is not None:
                walk(body)
            if pushed:
                scopes.pop()
            return

        if node.type == "assignment_expression":
            right = node.child_by_field_name("right")
            left = node.child_by_field_name("left")
            if right is not None:
                walk(right)
            if left is not None:
                if left.type == "identifier":
                    name = _node_text(left, src)
                    span = (b2c(left.start_byte), b2c(left.end_byte))
                    # Update nearest existing binding or create in current scope
                    for sc in reversed(scopes):
                        if name in sc:
                            sc[name] = span
                            break
                    else:
                        scopes[-1][name] = span
                else:
                    walk(left)
            if pushed:
                scopes.pop()
            return

        if node.type == "method_invocation":
            obj = node.child_by_field_name("object")
            args = node.child_by_field_name("arguments")
            if obj is not None:
                walk(obj)
            if args is not None:
                walk(args)
            if pushed:
                scopes.pop()
            return

        if node.type == "field_access":
            obj = node.child_by_field_name("object")
            if obj is not None:
                walk(obj)
            if pushed:
                scopes.pop()
            return

        if node.type == "identifier":
            parent = node.parent
            skip_parents = {
                "method_declaration", "constructor_declaration", "class_declaration",
                "type_identifier", "scoped_type_identifier", "annotation", "marker_annotation",
            }
            if parent is None or parent.type not in skip_parents:
                _record_use(node)
            if pushed:
                scopes.pop()
            return

        for ch in node.children:
            walk(ch)

        if pushed:
            scopes.pop()

    walk(start_node)
    return pairs


def extract_ast_statements(code: str, sensitive_apis: set[str]) -> list[dict]:
    """Extract real Java AST statements with 1-indexed `(start_line, start_col, end_line, end_col)` spans."""
    if not code or not code.strip():
        return []
    root, src, _ = _parse_wrapped(code)
    start_node = _wrapper_body(root)
    stmts: list[dict] = []

    def _has_sink(node: Node) -> bool:
        if node.type == "method_invocation":
            nm = node.child_by_field_name("name")
            if nm is not None and _node_text(nm, src) in sensitive_apis:
                return True
        elif node.type == "object_creation_expression":
            tp = node.child_by_field_name("type")
            if _extract_type_base_name(tp, src) in sensitive_apis:
                return True
        for ch in node.children:
            if ch.type not in _STATEMENT_TYPES and _has_sink(ch):
                return True
        return False

    def walk(node: Node) -> None:
        if node.type in _STATEMENT_TYPES:
            s_ln = max(1, int(node.start_point[0]))
            e_ln = max(s_ln, int(node.end_point[0]))
            s_col = int(node.start_point[1]) + 1  # 1-indexed to match Joern `columnNumber`
            e_col = int(node.end_point[1]) + 1
            stmts.append({
                "type": node.type,
                "start_line": s_ln,
                "start_col": s_col,
                "end_line": e_ln,
                "end_col": e_col,
                "has_sensitive_sink": _has_sink(node),
            })
        for ch in node.children:
            walk(ch)

    walk(start_node)
    return stmts
