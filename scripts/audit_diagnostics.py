"""Independent 20-function D1-D4 diagnostic reference audit and development-cohort distributions.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import build_provenance_record

# Independent copy of Java keywords & security-relevant API names (no import from diagnostics/)
_JAVA_KW = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
    "continue", "default", "do", "double", "else", "enum", "extends", "final", "finally", "float",
    "for", "goto", "if", "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "package", "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient", "try", "void",
    "volatile", "while", "true", "false", "null", "var", "record", "yield",
}
_NON_CALL_KW = {
    "if", "for", "while", "switch", "catch", "synchronized", "return", "throw", "assert",
    "super", "this", "new", "try", "else", "do", "case",
}
_DECL_MODIFIERS = {
    "public", "private", "protected", "static", "final", "abstract", "synchronized",
    "native", "strictfp", "transient", "volatile", "default",
}
_PRIMITIVES = {"boolean", "byte", "char", "short", "int", "long", "float", "double", "void"}
_REL_TYPES = ("AST", "CFG", "CDG", "REACHING_DEF", "CALL")

# Independent catalog of candidate Java security-sensitive API names & known crypto receivers
_SINK_NAMES = {
    "executeQuery", "executeUpdate", "execute", "addBatch", "prepareStatement", "createStatement",
    "createQuery", "createNativeQuery", "nativeQuery", "exec", "ProcessBuilder", "command",
    "readObject", "readUnshared", "XMLDecoder", "fromXML", "readValue", "enableDefaultTyping",
    "deserialize", "unmarshal", "ObjectInputStream", "DocumentBuilderFactory", "newDocumentBuilder",
    "SAXParserFactory", "newSAXParser", "XMLReader", "XMLInputFactory", "TransformerFactory",
    "newTransformer", "SchemaFactory", "parse", "setFeature", "File", "FileInputStream",
    "FileOutputStream", "FileReader", "FileWriter", "RandomAccessFile", "getCanonicalPath",
    "normalize", "resolve", "createTempFile", "delete", "renameTo", "newInputStream",
    "newOutputStream", "ZipEntry", "getNextEntry", "getParameter", "getParameterValues",
    "getHeader", "getQueryString", "getCookies", "getInputStream", "getReader", "getRequestURI",
    "sendRedirect", "forward", "include", "getWriter", "setHeader", "addCookie", "escapeHtml",
    "encodeForHTML", "forName", "loadClass", "newInstance", "invoke", "getMethod", "eval",
    "parseExpression", "getValue", "lookup", "search", "InitialContext", "openConnection",
    "URL", "Socket", "HttpURLConnection", "getInstance", "Cipher", "MessageDigest",
    "SecretKeySpec", "Random", "SecureRandom", "setHostnameVerifier", "TrustManager",
    "checkServerTrusted", "checkPermission", "isUserInRole", "hasPermission", "authenticate",
    "login", "setAccessible", "readAllBytes", "readLine", "Pattern", "compile", "matches",
}
_CRYPTO_RECEIVERS = {
    "Cipher", "MessageDigest", "Mac", "Signature", "KeyStore", "KeyGenerator", "KeyPairGenerator",
    "SecretKeyFactory", "KeyFactory", "SSLContext", "TrustManagerFactory", "KeyManagerFactory",
    "CertificateFactory", "SecureRandom", "AlgorithmParameters", "DocumentBuilderFactory",
    "SAXParserFactory", "TransformerFactory", "XMLInputFactory", "SchemaFactory",
}


@dataclass(frozen=True)
class Tok:
    kind: str  # IDENT, LIT, NUM, OP
    text: str
    start: int
    end: int
    line: int  # 1-indexed
    col: int   # 1-indexed


def lex_java_independent(code: str) -> list[Tok]:
    """Standalone single-pass Java lexer emitting tokens with exact char offset and 1-indexed (line, col)."""
    toks: list[Tok] = []
    n = len(code)
    i = 0
    line = 1
    col = 1

    def advance_text(s: str) -> None:
        nonlocal line, col
        nls = s.count("\n")
        if nls:
            line += nls
            col = len(s) - s.rfind("\n")
        else:
            col += len(s)

    while i < n:
        ch = code[i]
        if ch in " \t\r\n\f":
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1
            i += 1
            continue
        # Line comment
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i + 2)
            j = n if nl == -1 else nl
            advance_text(code[i:j])
            i = j
            continue
        # Block comment
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            end = code.find("*/", i + 2)
            j = n if end == -1 else end + 2
            advance_text(code[i:j])
            i = j
            continue
        # Text block
        if ch == '"' and code[i:i + 3] == '"""':
            sl, sc = line, col
            j = i + 3
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if code[j:j + 3] == '"""':
                    j += 3
                    break
                j += 1
            txt = code[i:j]
            toks.append(Tok("LIT", txt, i, j, sl, sc))
            advance_text(txt)
            i = j
            continue
        # String or char literal
        if ch in ('"', "'"):
            sl, sc = line, col
            quote = ch
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if code[j] == quote:
                    j += 1
                    break
                if code[j] == "\n":
                    break
                j += 1
            txt = code[i:j]
            toks.append(Tok("LIT", txt, i, j, sl, sc))
            advance_text(txt)
            i = j
            continue
        # Identifier
        if ch.isalpha() or ch in "_$":
            sl, sc = line, col
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] in "_$"):
                j += 1
            txt = code[i:j]
            toks.append(Tok("IDENT", txt, i, j, sl, sc))
            col += j - i
            i = j
            continue
        # Number
        if ch.isdigit():
            sl, sc = line, col
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] in "._"):
                j += 1
            txt = code[i:j]
            toks.append(Tok("NUM", txt, i, j, sl, sc))
            col += j - i
            i = j
            continue
        # Multi-char operators
        sl, sc = line, col
        two = code[i:i + 2]
        three = code[i:i + 3]
        if three == "...":
            toks.append(Tok("OP", "...", i, i + 3, sl, sc))
            col += 3
            i += 3
        elif two in ("::", "->", "==", "!=", "<=", ">=", "&&", "||", "++", "--", "+=", "-=", "*=", "/="):
            toks.append(Tok("OP", two, i, i + 2, sl, sc))
            col += 2
            i += 2
        else:
            toks.append(Tok("OP", ch, i, i + 1, sl, sc))
            col += 1
            i += 1
    return toks


def _find_matching(toks: list[Tok], open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for k in range(open_idx, len(toks)):
        t = toks[k].text
        if t == open_ch:
            depth += 1
        elif t == close_ch:
            depth -= 1
            if depth == 0:
                return k
    return len(toks) - 1


def _skip_generics(toks: list[Tok], idx: int) -> int:
    if idx < len(toks) and toks[idx].text == "<":
        depth = 0
        for k in range(idx, len(toks)):
            if toks[k].text == "<":
                depth += 1
            elif toks[k].text == ">":
                depth -= 1
                if depth == 0:
                    return k + 1
            elif toks[k].text in (";", "{", "}"):
                return idx
    return idx


def _find_method_header(toks: list[Tok]) -> tuple[int, int, int] | None:
    """Locate outer method header `(open_paren_idx, close_paren_idx, body_open_brace_idx)`."""
    n = len(toks)
    i = 0
    while i < n:
        if toks[i].text == "(":
            c = _find_matching(toks, i, "(", ")")
            j = c + 1
            if j < n and toks[j].text == "throws":
                j += 1
                while j < n and toks[j].text not in ("{", ";"):
                    j += 1
            if j < n and toks[j].text == "{":
                return i, c, j
        i += 1
    return None


# ==================== INDEPENDENT D1 VERIFIER ====================

def independent_d1(code: str, tokenizer, max_tokens: int = 510) -> dict:
    enc = tokenizer(code, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    n_tok = len(ids)
    n_vis = min(n_tok, max_tokens)
    vis_end = len(code) if n_tok <= max_tokens else int(offs[n_vis - 1][1])
    d1_raw = 1.0 if n_tok == 0 else min(1.0, n_vis / n_tok)

    toks = lex_java_independent(code)
    calls: list[dict] = []
    sink_fp_notes: list[str] = []
    n = len(toks)
    i = 0
    while i < n:
        t = toks[i]
        # Case A: Object creation `new Type<...>(...)`
        if t.kind == "IDENT" and t.text == "new" and i + 1 < n and toks[i + 1].kind == "IDENT":
            j = i + 1
            base_type = toks[j].text
            while j + 2 < n and toks[j + 1].text == "." and toks[j + 2].kind == "IDENT":
                j += 2
                base_type = toks[j].text
            k = _skip_generics(toks, j + 1)
            if k < n and toks[k].text == "(":
                close_p = _find_matching(toks, k, "(", ")")
                end_char = toks[close_p].end
                # Anonymous class body `{...}` extends the object_creation_expression in Java AST
                if close_p + 1 < n and toks[close_p + 1].text == "{":
                    close_b = _find_matching(toks, close_p + 1, "{", "}")
                    end_char = toks[close_b].end
                is_sink = base_type in _SINK_NAMES
                calls.append({
                    "name": base_type, "kind": "new", "start": t.start, "end": end_char,
                    "visible": end_char <= vis_end, "is_sink": is_sink,
                })
                i = k + 1
                continue

        # Case B: Method invocation `name(...)` (not declaration, not annotation, not keyword)
        if t.kind == "IDENT" and t.text not in _NON_CALL_KW and i + 1 < n and toks[i + 1].text == "(":
            prev_txt = toks[i - 1].text if i > 0 else ""
            if prev_txt == "@":
                i += 1
                continue
            close_p = _find_matching(toks, i + 1, "(", ")")
            after_txt = toks[close_p + 1].text if close_p + 1 < n else ""
            # Declaration check: method/constructor headers always have `{` or `throws` after `)`
            if after_txt in ("{", "throws"):
                i += 1
                continue
            # Also exclude `new Foo(...)` inner paren already counted above
            if prev_txt == "new" or (i >= 2 and toks[i - 2].text == "new" and prev_txt == "."):
                i += 1
                continue
            # Determine receiver if `obj.method(...)`
            receiver = toks[i - 2].text if (i >= 2 and prev_txt == "." and toks[i - 2].kind == "IDENT") else ""
            end_char = toks[close_p].end
            is_sink = t.text in _SINK_NAMES
            if is_sink and t.text == "getInstance" and receiver and receiver not in _CRYPTO_RECEIVERS:
                sink_fp_notes.append(f"{receiver}.getInstance() (non-crypto singleton matched by name-only sink list)")
            calls.append({
                "name": t.text, "kind": "call", "start": t.start, "end": end_char,
                "visible": end_char <= vis_end, "is_sink": is_sink,
            })
        i += 1

    n_calls = len(calls)
    n_vis_calls = sum(1 for c in calls if c["visible"])
    sinks = [c for c in calls if c["is_sink"]]
    n_sinks = len(sinks)
    n_vis_sinks = sum(1 for c in sinks if c["visible"])

    return {
        "ref_n_tokens": int(n_tok),
        "ref_n_visible_tokens": int(n_vis),
        "ref_visible_char_end": int(vis_end),
        "ref_d1_raw": round(float(d1_raw), 6),
        "ref_n_calls": int(n_calls),
        "ref_n_visible_calls": int(n_vis_calls),
        "ref_d1_call": round(float(n_vis_calls / n_calls), 6) if n_calls else None,
        "ref_d1_call_state": "ok" if n_calls else "not_applicable",
        "ref_n_sinks": int(n_sinks),
        "ref_n_visible_sinks": int(n_vis_sinks),
        "ref_d1_sink": round(float(n_vis_sinks / n_sinks), 6) if n_sinks else None,
        "ref_d1_sink_state": "ok" if n_sinks else "not_applicable",
        "sink_ambiguity_notes": "; ".join(sink_fp_notes) if sink_fp_notes else "",
    }


# ==================== INDEPENDENT D2 VERIFIER ====================

def _extract_param_names(toks: list[Tok], open_p: int, close_p: int) -> list[Tok]:
    """Extract parameter identifier tokens from a method `(Type a, final Type... b)` parameter list."""
    params: list[Tok] = []
    # Split top-level commas inside parameter list (ignoring commas inside `<...>`)
    seg_start = open_p + 1
    angle = 0
    for k in range(open_p + 1, close_p + 1):
        is_end = (k == close_p)
        if not is_end:
            if toks[k].text == "<":
                angle += 1
            elif toks[k].text == ">":
                angle = max(0, angle - 1)
        if is_end or (toks[k].text == "," and angle == 0):
            seg = toks[seg_start:k]
            # Parameter name is the last IDENT in the segment (ignoring trailing `[]`)
            for tok in reversed(seg):
                if tok.kind == "IDENT" and tok.text not in _JAVA_KW:
                    params.append(tok)
                    break
            seg_start = k + 1
    return params


def independent_d2(code: str, ref_visible_char_end: int) -> dict:
    """Independent brace-depth lexical def-use verifier (no tree-sitter, no diagnostics/ imports)."""
    toks = lex_java_independent(code)
    hdr = _find_method_header(toks)
    if hdr is None:
        return {
            "ref_n_defuse_pairs": 0,
            "ref_n_visible_defuse_pairs": 0,
            "ref_d2_defuse": None,
            "ref_d2_state": "not_applicable",
            "d2_notes": "no_method_header",
        }

    open_p, close_p, body_open = hdr
    scopes: list[dict[str, tuple[int, int]]] = [{}]
    for pt in _extract_param_names(toks, open_p, close_p):
        scopes[0][pt.text] = (pt.start, pt.end)

    pairs: list[tuple[int, int, int, int]] = []
    notes: list[str] = []
    n = len(toks)

    def lookup(name: str) -> tuple[int, int] | None:
        for sc in reversed(scopes):
            if name in sc:
                return sc[name]
        return None

    def try_parse_decl_at(idx: int) -> tuple[Tok | None, int]:
        """If tokens starting at `idx` form `[final|@Ann]* Type<...>[[]] varName (=|;|:)`, return (varTok, next_idx)."""
        k = idx
        while k < n:
            if toks[k].text == "@":
                k += 2
                if k < n and toks[k].text == "(":
                    k = _find_matching(toks, k, "(", ")") + 1
            elif toks[k].text in _DECL_MODIFIERS:
                k += 1
            else:
                break
        if k >= n or toks[k].kind != "IDENT":
            return None, idx
        if toks[k].text in _JAVA_KW and toks[k].text not in _PRIMITIVES and toks[k].text != "var":
            return None, idx
        # Walk qualified type name `A.B<T>[]`
        k += 1
        while k + 1 < n and toks[k].text == "." and toks[k + 1].kind == "IDENT":
            k += 2
        k = _skip_generics(toks, k)
        while k + 1 < n and toks[k].text == "[" and toks[k + 1].text == "]":
            k += 2
        if k < n and toks[k].text == "...":
            k += 1
        if k < n and toks[k].kind == "IDENT" and toks[k].text not in _JAVA_KW:
            nxt = toks[k + 1].text if k + 1 < n else ""
            if nxt in ("=", ";", ":", ")"):
                return toks[k], k + 1
        return None, idx

    stmt_start = True
    i = body_open + 1
    body_close = _find_matching(toks, body_open, "{", "}")
    pending_scoped_var: Tok | None = None

    while i < body_close:
        t = toks[i]
        if t.text == "{":
            scopes.append({})
            if pending_scoped_var is not None:
                scopes[-1][pending_scoped_var.text] = (pending_scoped_var.start, pending_scoped_var.end)
                pending_scoped_var = None
            stmt_start = True
            i += 1
            continue
        if t.text == "}":
            if len(scopes) > 1:
                scopes.pop()
            stmt_start = True
            i += 1
            continue
        if t.text == ";":
            stmt_start = True
            i += 1
            continue
        if t.text == "::":
            notes.append("method_reference_present")
            i += 2
            continue

        # `catch (Type e)` or `for (Type x : iterable)` or `for (Type i = 0; ...)`
        if t.kind == "IDENT" and t.text in ("catch", "for") and i + 1 < body_close and toks[i + 1].text == "(":
            cp = _find_matching(toks, i + 1, "(", ")")
            vtok, vnext = try_parse_decl_at(i + 2)
            if vtok is not None:
                # Scan RHS inside header first (after `:` or `=`)
                for u in range(vnext, cp):
                    ut = toks[u]
                    if ut.kind == "IDENT" and ut.text not in _JAVA_KW:
                        prev_t = toks[u - 1].text if u > 0 else ""
                        nxt_t = toks[u + 1].text if u + 1 < n else ""
                        if prev_t not in (".", "::") and nxt_t != "(":
                            d = lookup(ut.text)
                            if d is not None and ut.start > d[0]:
                                pairs.append((d[0], d[1], ut.start, ut.end))
                pending_scoped_var = vtok
                # If `for` has a third clause using the loop variable (like `i < n; i++`), record inside header too
                if t.text == "for" and vnext < cp and toks[vnext].text == "=":
                    semi = next((k for k in range(vnext, cp) if toks[k].text == ";"), cp)
                    for u in range(semi + 1, cp):
                        ut = toks[u]
                        if ut.kind == "IDENT" and ut.text == vtok.text:
                            pairs.append((vtok.start, vtok.end, ut.start, ut.end))
                i = cp + 1
                stmt_start = True
                continue

        # Local variable declaration at statement start
        if stmt_start:
            vtok, vnext = try_parse_decl_at(i)
            if vtok is not None:
                # If `Type x = <init>;`, evaluate `<init>` uses BEFORE binding `x`
                if vnext < body_close and toks[vnext].text == "=":
                    # Find end of initializer `;` at brace/paren depth 0
                    depth = 0
                    end_init = vnext + 1
                    while end_init < body_close:
                        ch = toks[end_init].text
                        if ch in ("(", "{", "["):
                            depth += 1
                        elif ch in (")", "}", "]"):
                            depth = max(0, depth - 1)
                        elif ch == ";" and depth == 0:
                            break
                        end_init += 1
                    for u in range(vnext + 1, end_init):
                        ut = toks[u]
                        if ut.kind == "IDENT" and ut.text not in _JAVA_KW:
                            prev_t = toks[u - 1].text if u > 0 else ""
                            nxt_t = toks[u + 1].text if u + 1 < n else ""
                            if prev_t not in (".", "::") and nxt_t != "(":
                                d = lookup(ut.text)
                                if d is not None and ut.start > d[0]:
                                    pairs.append((d[0], d[1], ut.start, ut.end))
                    scopes[-1][vtok.text] = (vtok.start, vtok.end)
                    i = end_init + 1
                    stmt_start = True
                    continue
                scopes[-1][vtok.text] = (vtok.start, vtok.end)
                i = vnext
                stmt_start = False
                continue

        # Simple reassignment `x = ...` (update definition in scope after RHS)
        if t.kind == "IDENT" and t.text not in _JAVA_KW and i + 1 < body_close and toks[i + 1].text == "=":
            prev_t = toks[i - 1].text if i > 0 else ""
            if prev_t not in (".", "::"):
                # Scan RHS until `;` at depth 0
                depth = 0
                end_rhs = i + 2
                while end_rhs < body_close:
                    ch = toks[end_rhs].text
                    if ch in ("(", "{", "["):
                        depth += 1
                    elif ch in (")", "}", "]"):
                        depth = max(0, depth - 1)
                    elif ch == ";" and depth == 0:
                        break
                    end_rhs += 1
                for u in range(i + 2, end_rhs):
                    ut = toks[u]
                    if ut.kind == "IDENT" and ut.text not in _JAVA_KW:
                        pt = toks[u - 1].text if u > 0 else ""
                        nt = toks[u + 1].text if u + 1 < n else ""
                        if pt not in (".", "::") and nt != "(":
                            d = lookup(ut.text)
                            if d is not None and ut.start > d[0]:
                                pairs.append((d[0], d[1], ut.start, ut.end))
                for sc in reversed(scopes):
                    if t.text in sc:
                        sc[t.text] = (t.start, t.end)
                        break
                i = end_rhs + 1
                stmt_start = True
                continue

        # Regular identifier use
        if t.kind == "IDENT" and t.text not in _JAVA_KW:
            prev_t = toks[i - 1].text if i > 0 else ""
            nxt_t = toks[i + 1].text if i + 1 < n else ""
            if prev_t not in (".", "::") and nxt_t != "(":
                d = lookup(t.text)
                if d is not None and t.start > d[0]:
                    pairs.append((d[0], d[1], t.start, t.end))
        stmt_start = False
        i += 1

    n_pairs = len(pairs)
    vis_pairs = sum(1 for ds, _de, _us, ue in pairs if ds < ref_visible_char_end and ue <= ref_visible_char_end)
    return {
        "ref_n_defuse_pairs": int(n_pairs),
        "ref_n_visible_defuse_pairs": int(vis_pairs),
        "ref_d2_defuse": round(float(vis_pairs / n_pairs), 6) if n_pairs else None,
        "ref_d2_state": "ok" if n_pairs else "not_applicable",
        "d2_notes": "; ".join(sorted(set(notes))) if notes else "",
    }


# ==================== INDEPENDENT RAW JOERN CPG VERIFIERS (D3 & D4) ====================

def _independent_extract_statements(code: str) -> list[dict]:
    """Independent lexical statement enumerator inside method body (no tree-sitter)."""
    toks = lex_java_independent(code)
    hdr = _find_method_header(toks)
    if hdr is None:
        return []
    _, _, body_open = hdr
    body_close = _find_matching(toks, body_open, "{", "}")

    stmts: list[dict] = []
    # Track simple `;`-terminated statements & control statements inside `{ ... }`
    i = body_open + 1
    paren_depth = 0
    cur_start: Tok | None = None
    _CTRL_KW = {"if", "for", "while", "do", "switch", "try", "synchronized"}

    while i < body_close:
        t = toks[i]
        if t.text == "(":
            paren_depth += 1
        elif t.text == ")":
            paren_depth = max(0, paren_depth - 1)

        if paren_depth == 0:
            if t.kind == "IDENT" and t.text in _CTRL_KW and cur_start is None:
                # Span from control keyword through its governed statement/block
                end_tok = t
                j = i + 1
                if j < body_close and toks[j].text == "(":
                    j = _find_matching(toks, j, "(", ")") + 1
                if j < body_close and toks[j].text == "{":
                    end_idx = _find_matching(toks, j, "{", "}")
                    end_tok = toks[end_idx]
                else:
                    # Single-statement body like `if (cond) foo();`
                    k = j
                    pd = 0
                    while k < body_close:
                        if toks[k].text == "(":
                            pd += 1
                        elif toks[k].text == ")":
                            pd = max(0, pd - 1)
                        elif toks[k].text == ";" and pd == 0:
                            end_tok = toks[k]
                            break
                        k += 1
                stmts.append({
                    "kind": t.text,
                    "start_line": t.line, "start_col": t.col,
                    "end_line": end_tok.line, "end_col": end_tok.col,
                })
                # Step into body (past header paren) to enumerate inner statements too
                if i + 1 < body_close and toks[i + 1].text == "(":
                    i = _find_matching(toks, i + 1, "(", ")") + 1
                else:
                    i += 1
                continue

            if t.text in ("{", "}") or (t.kind == "IDENT" and t.text in ("else", "catch", "finally")):
                cur_start = None
                if t.kind == "IDENT" and t.text == "catch" and i + 1 < body_close and toks[i + 1].text == "(":
                    i = _find_matching(toks, i + 1, "(", ")") + 1
                    continue
                i += 1
                continue

            if t.text == ";":
                if cur_start is not None:
                    stmts.append({
                        "kind": "simple_stmt",
                        "start_line": cur_start.line, "start_col": cur_start.col,
                        "end_line": t.line, "end_col": t.col,
                    })
                    cur_start = None
                i += 1
                continue

            if cur_start is None:
                cur_start = t
        i += 1
    return stmts


def independent_d3_and_d4(raw_graph_path: Path, code: str, max_nodes: int = 128) -> tuple[dict, dict]:
    """Independent raw-JSON Joern CPG verifier for D3 and D4."""
    data = json.loads(raw_graph_path.read_text(encoding="utf-8"))
    raw_nodes = data.get("nodes") or []
    raw_edges = data.get("edges") or []
    total_lines = max(1, code.count("\n") + 1)

    # Confirm wrapper offset from raw TYPE_DECL Main
    wrapper_lns = [
        int(n["lineNumber"]) for n in raw_nodes
        if n.get("_label") == "TYPE_DECL" and "Main" in str(n.get("code") or "") and n.get("lineNumber") is not None
    ]
    wrapper_offset = wrapper_lns[0] if wrapper_lns else 1

    by_id = {n["id"]: n for n in raw_nodes if "id" in n}
    body_ids: set[int] = set()
    body_line: dict[int, int] = {}
    body_col: dict[int, int | None] = {}
    n_missing_col = 0
    for nid, n in by_id.items():
        ln = n.get("lineNumber")
        if ln is None:
            continue
        ln_i = int(ln)
        if ln_i >= wrapper_offset + 1:
            sln = ln_i - wrapper_offset
            if 1 <= sln <= total_lines + 2:
                body_ids.add(nid)
                body_line[nid] = min(sln, total_lines)
                c = n.get("columnNumber")
                if c is None:
                    n_missing_col += 1
                    body_col[nid] = None
                else:
                    body_col[nid] = int(c)

    # Attach direct CALL callee METHOD stubs
    callee_line: dict[int, int] = {}
    for e in raw_edges:
        if e.get("etype") == "CALL":
            u, v = e.get("outNode"), e.get("inNode")
            if u in body_ids and v in by_id and v not in body_ids:
                uln = body_line[u]
                if v not in callee_line or uln < callee_line[v]:
                    callee_line[v] = uln

    ref_ids = body_ids | set(callee_line.keys())

    # Independently count raw vs deduplicated directed edge identities
    raw_mult_counts = {r: 0 for r in _REL_TYPES}
    dedup_edges: set[tuple[int, int, str]] = set()
    for e in raw_edges:
        rel = e.get("etype")
        if rel not in _REL_TYPES:
            continue
        u, v = e.get("outNode"), e.get("inNode")
        if u not in ref_ids or v not in ref_ids or u == v:
            continue
        if rel == "AST" and (u not in body_ids or v not in body_ids):
            continue
        raw_mult_counts[rel] += 1
        dedup_edges.add((u, v, rel))

    raw_dup_removed = sum(raw_mult_counts.values()) - len(dedup_edges)

    # Apply deterministic 128-node budget
    def sort_key(nid: int) -> tuple[int, int, int, int]:
        is_c = 1 if nid in callee_line else 0
        eln = callee_line[nid] if is_c else body_line[nid]
        order = int(by_id[nid].get("order") or 0)
        return (eln, is_c, order, int(nid))

    ordered_ids = sorted(ref_ids, key=sort_key)
    kept_set = set(ordered_ids[:max_nodes])

    # ---- Independent D3 ----
    ref_locs = [(body_line[nid], body_col[nid]) for nid in body_ids]
    kept_locs = [(body_line[nid], body_col[nid]) for nid in body_ids if nid in kept_set]
    stmts = _independent_extract_statements(code)

    def mapped(stmt: dict, locs: list[tuple[int, int | None]]) -> bool:
        sp = (stmt["start_line"], stmt["start_col"])
        ep = (stmt["end_line"], stmt["end_col"])
        for ln, col in locs:
            if col is not None:
                if sp <= (ln, col) <= ep:
                    return True
            elif stmt["start_line"] <= ln <= stmt["end_line"]:
                return True
        return False

    line_freq: dict[int, int] = {}
    for s in stmts:
        for ln in range(s["start_line"], s["end_line"] + 1):
            line_freq[ln] = line_freq.get(ln, 0) + 1
    n_shared = sum(1 for s in stmts if any(line_freq[ln] > 1 for ln in range(s["start_line"], s["end_line"] + 1)))

    n_stmts = len(stmts)
    m_ext = sum(1 for s in stmts if mapped(s, ref_locs))
    m_cvt = sum(1 for s in stmts if mapped(s, kept_locs))

    ambig_notes = []
    if n_missing_col > 0:
        ambig_notes.append(f"{n_missing_col}/{len(body_ids)} body nodes lack columnNumber (line fallback used for those nodes)")
    if n_shared > 0:
        ambig_notes.append(f"{n_shared}/{n_stmts} statements share a source line (e.g. nested/control blocks)")

    d3_ref = {
        "wrapper_offset_verified": int(wrapper_offset),
        "ref_n_nodes_extracted": int(len(ordered_ids)),
        "ref_n_nodes_kept": int(len(kept_set)),
        "ref_n_nodes_missing_col": int(n_missing_col),
        "ref_n_stmts": int(n_stmts),
        "ref_n_shared_line_stmts": int(n_shared),
        "ref_mapped_extract": int(m_ext),
        "ref_mapped_convert": int(m_cvt),
        "ref_d3_extract": round(float(m_ext / n_stmts), 6) if n_stmts else None,
        "ref_d3_convert": round(float(m_cvt / n_stmts), 6) if n_stmts else None,
        "ref_d3_state": "ok" if n_stmts else "not_applicable",
        "d3_ambiguity_notes": "; ".join(ambig_notes),
    }

    # ---- Independent D4 ----
    ref_counts = {r: 0 for r in _REL_TYPES}
    kept_counts = {r: 0 for r in _REL_TYPES}
    for u, v, r in dedup_edges:
        ref_counts[r] += 1
        if u in kept_set and v in kept_set:
            kept_counts[r] += 1

    app_rets = []
    per_rel_flat = {}
    for r in _REL_TYPES:
        rc, kc = ref_counts[r], kept_counts[r]
        per_rel_flat[f"ref_{r.lower()}_extracted"] = rc
        per_rel_flat[f"ref_{r.lower()}_kept"] = kc
        if rc > 0:
            ret = kc / rc
            app_rets.append(ret)
            per_rel_flat[f"ref_d4_{r.lower()}"] = round(float(ret), 6)
        else:
            per_rel_flat[f"ref_d4_{r.lower()}"] = None

    tot_ref = sum(ref_counts.values())
    tot_kept = sum(kept_counts.values())
    d4_ref = {
        "ref_total_edges_extracted": int(tot_ref),
        "ref_total_edges_kept": int(tot_kept),
        "raw_duplicate_edges_removed": int(raw_dup_removed),
        "ref_n_applicable_rels": int(len(app_rets)),
        "ref_d4_macro": round(float(sum(app_rets) / len(app_rets)), 6) if app_rets else None,
        "ref_d4_micro": round(float(tot_kept / tot_ref), 6) if tot_ref else 0.0,
        "ref_d4_state": "ok" if app_rets else "not_applicable",
        **per_rel_flat,
    }
    return d3_ref, d4_ref


def _compare_metric(
    name: str,
    auto_vals: pd.Series,
    ref_vals: pd.Series,
    auto_states: pd.Series | None = None,
    ref_states: pd.Series | None = None,
) -> dict:
    a = pd.to_numeric(auto_vals, errors="coerce")
    r = pd.to_numeric(ref_vals, errors="coerce")
    both_ok = a.notna() & r.notna()
    both_na = a.isna() & r.isna()
    state_mis = (~both_ok) & (~both_na)
    if auto_states is not None and ref_states is not None:
        state_mis = state_mis | (auto_states.astype(str) != ref_states.astype(str))

    n_ok = int(both_ok.sum())
    if n_ok > 0:
        diffs = np.abs(a[both_ok].to_numpy() - r[both_ok].to_numpy())
        mae = round(float(diffs.mean()), 6)
        max_err = round(float(diffs.max()), 6)
        within_01 = round(float((diffs <= 0.01).mean()), 4)
        within_05 = round(float((diffs <= 0.05).mean()), 4)
        if n_ok >= 3 and np.std(a[both_ok]) > 0 and np.std(r[both_ok]) > 0:
            rho = round(float(spearmanr(a[both_ok], r[both_ok])[0]), 4)
        else:
            rho = None
    else:
        mae, max_err, within_01, within_05, rho = None, None, None, None, None

    return {
        "diagnostic": name,
        "n_audit_total": int(len(a)),
        "n_both_applicable": n_ok,
        "n_both_na": int(both_na.sum()),
        "n_state_mismatch": int(state_mis.sum()),
        "mae_applicable": mae,
        "max_abs_error": max_err,
        "spearman_rho": rho,
        "exact_match_within_0_01": within_01,
        "agreement_within_0_05": within_05,
    }


def _natural_distributions(experiments_dir: Path) -> pd.DataFrame:
    """Natural diagnostic distributions & state counts across all 34,406 development rows (0 test rows)."""
    pilot = pd.read_csv(experiments_dir / "pilot_cohort.csv", usecols=["uid", "split", "dev_role", "label", "truncated", "node_truncated"])
    assert not (pilot["split"] == "test").any(), "test rows forbidden in natural_diagnostics.csv"

    d1 = pd.read_parquet(experiments_dir / "d1_pilot.parquet")
    d2 = pd.read_parquet(experiments_dir / "d2_pilot.parquet")
    d3 = pd.read_parquet(experiments_dir / "d3_pilot.parquet")
    d4 = pd.read_parquet(experiments_dir / "d4_pilot.parquet")

    df = (
        pilot
        .merge(d1.drop(columns=["split", "dev_role", "label", "truncated"]), on="uid", how="inner", validate="one_to_one")
        .merge(d2.drop(columns=["split", "dev_role", "label", "n_tokens", "truncated"]), on="uid", how="inner", validate="one_to_one")
        .merge(d3.drop(columns=["split", "dev_role", "label", "node_truncated"]), on="uid", how="inner", validate="one_to_one")
        .merge(d4.drop(columns=["split", "dev_role", "label", "graph_missing", "graph_valid", "graph_state"]), on="uid", how="inner", validate="one_to_one")
    )

    specs = [
        ("semantic", "d1_raw", None),
        ("semantic", "d1_legacy_regex", None),
        ("semantic", "d1_call_complete", "d1_call_state"),
        ("semantic", "d1_sink_complete", "d1_sink_state"),
        ("semantic", "d2_legacy_identifier", "d2_orig_state"),
        ("semantic", "d2_defuse", "d2_defuse_state"),
        ("semantic", "d2_sink_defuse", "d2_sink_defuse_state"),
        ("structural", "d3_raw", None),
        ("structural", "d3_extract", "d3_stmt_state"),
        ("structural", "d3_convert", "d3_stmt_state"),
        ("structural", "d3_sink_stmt", "d3_sink_state"),
        ("structural", "d4", "d4_state"),
        ("structural", "d4_overall_edge_share", "d4_state"),
        ("structural", "d4_critical", "d4_critical_state"),
    ]
    subgroups = [
        ("dev_all", df),
        ("vul", df[df["label"] == 1]),
        ("non_vul", df[df["label"] == 0]),
        ("sem_truncated", df[df["truncated"]]),
        ("str_truncated", df[df["node_truncated"]]),
    ]

    rows = []
    for sg_name, sub in subgroups:
        n_tot = len(sub)
        for branch, col, st_col in specs:
            vals = pd.to_numeric(sub[col], errors="coerce")
            if st_col and st_col in sub.columns:
                sc = sub[st_col].value_counts().to_dict()
                n_ok = int(sc.get("ok", 0))
                n_na = int(sc.get("not_applicable", 0))
                n_inv = int(sc.get("invalid_graph", 0))
                n_unk = int(sc.get("unknown_location", 0))
                ok_vals = vals[sub[st_col] == "ok"].dropna()
            else:
                ok_vals = vals.dropna()
                n_ok = int(len(ok_vals))
                n_na, n_inv, n_unk = int(n_tot - n_ok), 0, 0
            q = ok_vals.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).to_dict() if len(ok_vals) else {}
            rows.append({
                "subgroup": sg_name,
                "branch": branch,
                "diagnostic": col,
                "n_total": int(n_tot),
                "n_ok": n_ok,
                "n_not_applicable": n_na,
                "n_invalid_graph": n_inv,
                "n_unknown_location": n_unk,
                "applicable_share": round(n_ok / max(1, n_tot), 4),
                "mean": round(float(ok_vals.mean()), 4) if len(ok_vals) else None,
                "std": round(float(ok_vals.std()), 4) if len(ok_vals) > 1 else 0.0,
                "min": round(float(ok_vals.min()), 4) if len(ok_vals) else None,
                "p10": round(float(q.get(0.10)), 4) if q else None,
                "p25": round(float(q.get(0.25)), 4) if q else None,
                "p50": round(float(q.get(0.50)), 4) if q else None,
                "p75": round(float(q.get(0.75)), 4) if q else None,
                "p90": round(float(q.get(0.90)), 4) if q else None,
                "max": round(float(ok_vals.max()), 4) if len(ok_vals) else None,
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    max_tokens = int(cfg["semantic"]["max_tokens"])
    max_nodes = int(cfg["structural"]["max_nodes"])

    repo_root = Path(__file__).resolve().parents[1]
    ev_dir = repo_root / "docs" / "evidence"
    experiments_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))
    graph_dir = Path(P["graph_dir"])

    audit = pd.read_csv(ev_dir / "audit_sample.csv")
    assert len(audit) == 20
    assert not (audit["split"] == "test").any(), "audit_sample contains test rows!"
    assert not (audit["dev_role"] == "pilot_assess").any(), "audit_sample must exclude pilot_assess!"

    clean = pd.read_parquet(P["clean"], columns=["uid", "code", "graph_path"])
    d1_auto = pd.read_parquet(experiments_dir / "d1_pilot.parquet")
    d2_auto = pd.read_parquet(experiments_dir / "d2_pilot.parquet")
    d3_auto = pd.read_parquet(experiments_dir / "d3_pilot.parquet")
    d4_auto = pd.read_parquet(experiments_dir / "d4_pilot.parquet")

    df = (
        audit[["uid", "audit_stratum", "dev_role", "label", "func_name"]]
        .merge(clean, on="uid", how="inner", validate="one_to_one")
        .merge(d1_auto.drop(columns=["split", "dev_role", "label"]), on="uid", how="inner", validate="one_to_one")
        .merge(d2_auto.drop(columns=["split", "dev_role", "label", "n_tokens", "truncated"]), on="uid", how="inner", validate="one_to_one")
        .merge(d3_auto.drop(columns=["split", "dev_role", "label"]), on="uid", how="inner", validate="one_to_one")
        .merge(d4_auto.drop(columns=["split", "dev_role", "label", "graph_missing", "graph_valid", "graph_state"]), on="uid", how="inner", validate="one_to_one")
    )

    print("Loading HuggingFace CodeBERT tokenizer directly for independent D1 audit...", flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["semantic"]["model"], use_fast=True)

    ref_d1_rows, ref_d2_rows, ref_d3_rows, ref_d4_rows = [], [], [], []
    defect_rows = []

    for row in df.itertuples(index=False):
        r1 = independent_d1(row.code, tokenizer, max_tokens=max_tokens)
        r2 = independent_d2(row.code, r1["ref_visible_char_end"])
        r3, r4 = independent_d3_and_d4(graph_dir / str(row.graph_path), row.code, max_nodes=max_nodes)

        base = {"uid": row.uid, "audit_stratum": row.audit_stratum, "dev_role": row.dev_role, "func_name": row.func_name}
        ref_d1_rows.append({
            **base, **r1,
            "auto_n_tokens": int(row.n_tokens),
            "auto_d1_raw": float(row.d1_raw),
            "auto_d1_legacy_regex": float(row.d1_legacy_regex),
            "auto_d1_call_complete": row.d1_call_complete,
            "auto_d1_call_state": row.d1_call_state,
            "auto_d1_sink_complete": row.d1_sink_complete,
            "auto_d1_sink_state": row.d1_sink_state,
        })
        ref_d2_rows.append({
            **base, **r2,
            "auto_n_defuse_pairs": int(row.n_defuse_pairs),
            "auto_d2_defuse": row.d2_defuse,
            "auto_d2_defuse_state": row.d2_defuse_state,
            "auto_d2_legacy_identifier": float(row.d2_legacy_identifier),
        })
        ref_d3_rows.append({
            **base, **r3,
            "auto_n_ast_statements": int(row.n_ast_statements),
            "auto_d3_extract": row.d3_extract,
            "auto_d3_convert": row.d3_convert,
            "auto_d3_stmt_state": row.d3_stmt_state,
            "auto_d3_mapping_mode": row.d3_mapping_mode,
        })
        ref_d4_rows.append({
            **base, **r4,
            "auto_n_edges_ref": int(row.n_edges_ref),
            "auto_n_edges_kept": int(row.n_edges_kept),
            "auto_d4": float(row.d4),
            "auto_d4_state": row.d4_state,
            "auto_d4_ast": row.d4_ast,
            "auto_d4_cfg": row.d4_cfg,
            "auto_d4_cdg": row.d4_cdg,
            "auto_d4_dfg": row.d4_dfg,
            "auto_d4_call": row.d4_call,
        })

        # Log discrepancies and construct notes transparently
        def _log_if_diff(diag_name: str, auto_v, ref_v, auto_st: str | None, ref_st: str | None, cat: str, reason: str, disp: str) -> None:
            a_na = pd.isna(auto_v)
            r_na = pd.isna(ref_v)
            if (auto_st and ref_st and auto_st != ref_st) or (a_na != r_na):
                defect_rows.append({
                    **base, "diagnostic": diag_name,
                    "auto_value": None if a_na else round(float(auto_v), 4),
                    "ref_value": None if r_na else round(float(ref_v), 4),
                    "abs_diff": None,
                    "state_diff": f"auto={auto_st} vs ref={ref_st}",
                    "root_cause_category": cat,
                    "detailed_reason": reason,
                    "disposition": disp,
                })
            elif not a_na and not r_na:
                diff = abs(float(auto_v) - float(ref_v))
                if diff > 0.02:
                    defect_rows.append({
                        **base, "diagnostic": diag_name,
                        "auto_value": round(float(auto_v), 4),
                        "ref_value": round(float(ref_v), 4),
                        "abs_diff": round(diff, 4),
                        "state_diff": "none",
                        "root_cause_category": cat,
                        "detailed_reason": reason,
                        "disposition": disp,
                    })

        _log_if_diff(
            "d1_raw", row.d1_raw, r1["ref_d1_raw"], None, None,
            "tokenization_drift", "Tokenizer count/offset mismatch between cache and direct CodeBERT tokenizer.",
            "requires_fix",
        )
        _log_if_diff(
            "d1_call_complete", row.d1_call_complete, r1["ref_d1_call"], row.d1_call_state, r1["ref_d1_call_state"],
            "parser_granularity_difference",
            f"auto_calls={row.n_ast_calls} vs ref_calls={r1['ref_n_calls']} (chained calls, casts, or anonymous inner class spans).",
            "documented_parser_granularity",
        )
        _log_if_diff(
            "d1_sink_complete", row.d1_sink_complete, r1["ref_d1_sink"], row.d1_sink_state, r1["ref_d1_sink_state"],
            "sink_call_boundary_difference",
            f"auto_sinks={row.n_sensitive_calls} vs ref_sinks={r1['ref_n_sinks']}.",
            "documented_parser_granularity",
        )
        if r1["sink_ambiguity_notes"]:
            defect_rows.append({
                **base, "diagnostic": "d1_sink_complete",
                "auto_value": None if pd.isna(row.d1_sink_complete) else round(float(row.d1_sink_complete), 4),
                "ref_value": None if pd.isna(r1["ref_d1_sink"]) else round(float(r1["ref_d1_sink"]), 4),
                "abs_diff": 0.0,
                "state_diff": "none",
                "root_cause_category": "sink_name_heuristic_false_positive",
                "detailed_reason": r1["sink_ambiguity_notes"],
                "disposition": "documented_limitation_type_resolution",
            })
        _log_if_diff(
            "d2_defuse", row.d2_defuse, r2["ref_d2_defuse"], row.d2_defuse_state, r2["ref_d2_state"],
            "lexical_defuse_scope_boundary",
            f"auto_pairs={row.n_defuse_pairs} vs ref_pairs={r2['ref_n_defuse_pairs']} (enhanced-for, varargs, field/lambda or compound-assignment scoping). {r2['d2_notes']}",
            "documented_lexical_approximation",
        )
        _log_if_diff(
            "d3_extract", row.d3_extract, r3["ref_d3_extract"], row.d3_stmt_state, r3["ref_d3_state"],
            "statement_granularity_difference",
            f"auto_stmts={row.n_ast_statements} vs ref_stmts={r3['ref_n_stmts']}. {r3['d3_ambiguity_notes']}",
            "documented_ast_vs_lexical_statement_unit",
        )
        _log_if_diff(
            "d3_convert", row.d3_convert, r3["ref_d3_convert"], row.d3_stmt_state, r3["ref_d3_state"],
            "statement_granularity_difference",
            f"auto_stmts={row.n_ast_statements} (kept={row.mapped_stmts_kept}) vs ref_stmts={r3['ref_n_stmts']} (kept={r3['ref_mapped_convert']}). {r3['d3_ambiguity_notes']}",
            "documented_ast_vs_lexical_statement_unit",
        )
        _log_if_diff(
            "d4", row.d4, r4["ref_d4_macro"], row.d4_state, r4["ref_d4_state"],
            "edge_identity_mismatch",
            f"auto_edges={row.n_edges_ref}->{row.n_edges_kept} vs ref_edges={r4['ref_total_edges_extracted']}->{r4['ref_total_edges_kept']}.",
            "requires_fix",
        )
        if r4["raw_duplicate_edges_removed"] > 0:
            defect_rows.append({
                **base, "diagnostic": "d4",
                "auto_value": round(float(row.d4), 4),
                "ref_value": round(float(r4["ref_d4_macro"]), 4),
                "abs_diff": round(abs(float(row.d4) - float(r4["ref_d4_macro"])), 4),
                "state_diff": "none",
                "root_cause_category": "raw_joern_parallel_edge_dedup_note",
                "detailed_reason": f"Raw Joern JSON contained {r4['raw_duplicate_edges_removed']} parallel duplicate (outNode,inNode,etype) edge records collapsed by relation_policy.json.",
                "disposition": "expected_by_relation_policy",
            })

    d1_ref_df = pd.DataFrame(ref_d1_rows)
    d2_ref_df = pd.DataFrame(ref_d2_rows)
    d3_ref_df = pd.DataFrame(ref_d3_rows)
    d4_ref_df = pd.DataFrame(ref_d4_rows)

    d1_ref_df.to_csv(ev_dir / "reference_d1.csv", index=False)
    d2_ref_df.to_csv(ev_dir / "reference_d2.csv", index=False)
    d3_ref_df.to_csv(ev_dir / "reference_d3.csv", index=False)
    d4_ref_df.to_csv(ev_dir / "reference_d4.csv", index=False)

    # Agreement & MAE summary
    metrics_rows = [
        _compare_metric("d1_raw", d1_ref_df["auto_d1_raw"], d1_ref_df["ref_d1_raw"]),
        _compare_metric("d1_call_complete", d1_ref_df["auto_d1_call_complete"], d1_ref_df["ref_d1_call"], d1_ref_df["auto_d1_call_state"], d1_ref_df["ref_d1_call_state"]),
        _compare_metric("d1_sink_complete", d1_ref_df["auto_d1_sink_complete"], d1_ref_df["ref_d1_sink"], d1_ref_df["auto_d1_sink_state"], d1_ref_df["ref_d1_sink_state"]),
        _compare_metric("d2_defuse", d2_ref_df["auto_d2_defuse"], d2_ref_df["ref_d2_defuse"], d2_ref_df["auto_d2_defuse_state"], d2_ref_df["ref_d2_state"]),
        _compare_metric("d3_extract", d3_ref_df["auto_d3_extract"], d3_ref_df["ref_d3_extract"], d3_ref_df["auto_d3_stmt_state"], d3_ref_df["ref_d3_state"]),
        _compare_metric("d3_convert", d3_ref_df["auto_d3_convert"], d3_ref_df["ref_d3_convert"], d3_ref_df["auto_d3_stmt_state"], d3_ref_df["ref_d3_state"]),
        _compare_metric("d4", d4_ref_df["auto_d4"], d4_ref_df["ref_d4_macro"], d4_ref_df["auto_d4_state"], d4_ref_df["ref_d4_state"]),
        _compare_metric("d4_ast", d4_ref_df["auto_d4_ast"], d4_ref_df["ref_d4_ast"]),
        _compare_metric("d4_cfg", d4_ref_df["auto_d4_cfg"], d4_ref_df["ref_d4_cfg"]),
        _compare_metric("d4_cdg", d4_ref_df["auto_d4_cdg"], d4_ref_df["ref_d4_cdg"]),
        _compare_metric("d4_dfg", d4_ref_df["auto_d4_dfg"], d4_ref_df["ref_d4_reaching_def"]),
        _compare_metric("d4_call", d4_ref_df["auto_d4_call"], d4_ref_df["ref_d4_call"]),
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(ev_dir / "audit_metrics.csv", index=False)

    # Discrepancies and construct-limitation log
    defects_df = pd.DataFrame(defect_rows) if defect_rows else pd.DataFrame(
        columns=["uid", "audit_stratum", "dev_role", "func_name", "diagnostic", "auto_value", "ref_value", "abs_diff", "state_diff", "root_cause_category", "detailed_reason", "disposition"]
    )
    defects_df.to_csv(ev_dir / "diagnostic_defects.csv", index=False)

    # Natural diagnostic distributions over all 34,406 development rows
    nat_df = _natural_distributions(experiments_dir)
    nat_df.to_csv(ev_dir / "natural_diagnostics.csv", index=False)

    # Export SHA-256 provenance sidecar linking audit inputs to all 7 diagnostic audit tables
    splits_dir = Path(P["splits_dir"])
    manifest_p = splits_dir / "split_manifest.json"
    manifest_ver = json.loads(manifest_p.read_text(encoding="utf-8")).get("manifest_version") if manifest_p.is_file() else None
    audit_manifest = {
        "n_audit_functions": int(len(audit)),
        "n_natural_distribution_rows": int(len(nat_df)),
        "n_logged_discrepancies": int(len(defects_df)),
        "pilot_assess_excluded_from_audit_sample": True,
        "test_rows_included": 0,
        "provenance": build_provenance_record(
            script="scripts/audit_diagnostics.py",
            repo_root=repo_root,
            manifest_version=manifest_ver,
            split_manifest_path=manifest_p,
            inputs={
                "audit_sample_csv": ev_dir / "audit_sample.csv",
                "clean_parquet": Path(P["clean"]),
                "d1_pilot_parquet": experiments_dir / "d1_pilot.parquet",
                "d2_pilot_parquet": experiments_dir / "d2_pilot.parquet",
                "d3_pilot_parquet": experiments_dir / "d3_pilot.parquet",
                "d4_pilot_parquet": experiments_dir / "d4_pilot.parquet",
            },
            outputs={
                "reference_d1_csv": ev_dir / "reference_d1.csv",
                "reference_d2_csv": ev_dir / "reference_d2.csv",
                "reference_d3_csv": ev_dir / "reference_d3.csv",
                "reference_d4_csv": ev_dir / "reference_d4.csv",
                "audit_metrics_csv": ev_dir / "audit_metrics.csv",
                "diagnostic_defects_csv": ev_dir / "diagnostic_defects.csv",
                "natural_diagnostics_csv": ev_dir / "natural_diagnostics.csv",
            },
        ),
    }
    (ev_dir / "diagnostic_audit_manifest.json").write_text(json.dumps(audit_manifest, indent=2), encoding="utf-8")

    print(f"\nIndependent D1-D4 Reference Audit COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)
    print("\n=== Audit Agreement & MAE (20 stratified development functions) ===")
    print(metrics_df.to_string(index=False))
    print(f"\n=== Logged discrepancies & construct notes: {len(defects_df)} ===")
    if len(defects_df):
        print(defects_df[["uid", "diagnostic", "auto_value", "ref_value", "abs_diff", "root_cause_category", "disposition"]].to_string(index=False))
    print(f"\n=== Natural diagnostic distributions saved: {len(nat_df)} rows -> {ev_dir / 'natural_diagnostics.csv'} ===")


if __name__ == "__main__":
    main()
