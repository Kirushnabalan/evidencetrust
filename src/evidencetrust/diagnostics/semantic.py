"""Semantic representation diagnostics (D1 and D2) — Original comparators + Java-AST improved versions."""
from __future__ import annotations

import re

from evidencetrust.diagnostics.java_ast import extract_ast_calls, extract_scope_def_use_pairs

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
    "continue", "default", "do", "double", "else", "enum", "extends", "final", "finally", "float",
    "for", "goto", "if", "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "package", "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient", "try", "void",
    "volatile", "while", "true", "false", "null", "var", "record", "yield", "String", "Object",
}
_IDENT = re.compile(r"\b[A-Za-z_$][\w$]*\b")
_COMMENT_OR_STR = re.compile(
    r'//[^\n]*|/\*.*?\*/|"""[\s\S]*?"""|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.S,
)
_NON_NEWLINE = re.compile(r"[^\n]")


def _mask_comments_strings(code: str) -> str:
    """Replace comments and literals with spaces while PRESERVING newline characters so line numbers never shift."""
    return _COMMENT_OR_STR.sub(lambda m: _NON_NEWLINE.sub(" ", m.group(0)), code)


# ---------------- Security-relevant Java API names (label-free CWE catalog) ----------------
SENSITIVE_APIS = {
    # SQL / persistence (CWE-89)
    "executeQuery", "executeUpdate", "execute", "addBatch", "prepareStatement", "createStatement",
    "createQuery", "createNativeQuery", "nativeQuery",
    # OS command (CWE-78)
    "exec", "ProcessBuilder", "command",
    # deserialisation (CWE-502)
    "readObject", "readUnshared", "XMLDecoder", "fromXML", "readValue", "enableDefaultTyping",
    "deserialize", "unmarshal", "ObjectInputStream",
    # XML / XXE (CWE-611)
    "DocumentBuilderFactory", "newDocumentBuilder", "SAXParserFactory", "newSAXParser", "XMLReader",
    "XMLInputFactory", "TransformerFactory", "newTransformer", "SchemaFactory", "parse", "setFeature",
    # file / path (CWE-22)
    "File", "FileInputStream", "FileOutputStream", "FileReader", "FileWriter", "RandomAccessFile",
    "getCanonicalPath", "normalize", "resolve", "createTempFile", "delete", "renameTo", "newInputStream",
    "newOutputStream", "ZipEntry", "getNextEntry",
    # web input / output, XSS & redirects (CWE-79, 601)
    "getParameter", "getParameterValues", "getHeader", "getQueryString", "getCookies", "getInputStream",
    "getReader", "getRequestURI", "sendRedirect", "forward", "include", "getWriter", "setHeader", "addCookie",
    "escapeHtml", "encodeForHTML",
    # reflection / class loading / expression injection
    "forName", "loadClass", "newInstance", "invoke", "getMethod", "eval", "parseExpression", "getValue",
    "lookup", "search", "InitialContext",
    # network / SSRF
    "openConnection", "URL", "Socket", "HttpURLConnection",
    # crypto / randomness (CWE-327, 330)
    "getInstance", "Cipher", "MessageDigest", "SecretKeySpec", "Random", "SecureRandom",
    "setHostnameVerifier", "TrustManager", "checkServerTrusted",
    # auth / access checks (CWE-264, 284, 287)
    "checkPermission", "isUserInRole", "hasPermission", "authenticate", "login", "setAccessible",
    # resource limits (CWE-400)
    "readAllBytes", "readLine", "Pattern", "compile", "matches",
}
_CALL = re.compile(r"\b([A-Za-z_$][\w$]*)\s*\(")
_NOT_CALLS = {"if", "for", "while", "switch", "catch", "synchronized", "return", "throw", "assert",
              "super", "this", "new", "try"}
SINK_WEIGHT = 3.0
CALL_WEIGHT = 1.0


#ORIGINAL COMPARATORS 

def identifier_pairs(code: str) -> list[tuple[int, int]]:
    """Original D2 comparator: (first_pos, later_pos) for every reused non-keyword identifier."""
    first: dict[str, int] = {}
    pairs = []
    for m in _IDENT.finditer(_mask_comments_strings(code)):
        name = m.group(0)
        if name in JAVA_KEYWORDS:
            continue
        if name in first:
            pairs.append((first[name], m.start()))
        else:
            first[name] = m.start()
    return pairs


def d1_token_visibility(n_tokens: int, max_tokens: int = 510) -> float:
    """Baseline D1_raw: raw share of tokens visible inside max_tokens."""
    if n_tokens <= 0:
        return 1.0
    return min(1.0, max_tokens / n_tokens)


def d2_context_covisibility(code: str, visible_char_end: int) -> float:
    """Original D2 comparator (returns 1.0 when 0 pairs exist for backwards compatibility)."""
    pairs = identifier_pairs(code)
    if not pairs:
        return 1.0
    seen = sum(1 for a, b in pairs if a < visible_char_end and b < visible_char_end)
    return seen / len(pairs)


def visible_lines(code: str, visible_char_end: int) -> tuple[int, int]:
    """(fully/partly visible lines, total lines)."""
    total = code.count("\n") + 1
    vis = code[:visible_char_end].count("\n") + 1 if visible_char_end > 0 else 0
    return min(vis, total), total


def salient_positions_legacy_regex(code: str) -> list[tuple[int, float]]:
    """Legacy regex call-site extractor preserved as an ablation comparator against AST-based D1.

    Intentionally retains regex `_CALL` matching (start-character position only) so ablation
    experiments can isolate the gain of AST complete-expression visibility over regex heuristics.
    """
    masked = _mask_comments_strings(code)
    out: list[tuple[int, float]] = []
    for m in _CALL.finditer(masked):
        name = m.group(1)
        if name in _NOT_CALLS:
            continue
        out.append((m.start(), SINK_WEIGHT if name in SENSITIVE_APIS else CALL_WEIGHT))
    return out


def d1_legacy_regex_visibility(code: str, visible_char_end: int, fallback: float = 1.0) -> float:
    """Exact historical regex-based salient visibility (E4/M4 legacy comparator)."""
    pos = salient_positions_legacy_regex(code)
    if not pos:
        return fallback
    total = sum(w for _, w in pos)
    seen = sum(w for p, w in pos if p < visible_char_end)
    return seen / total


def salient_positions(code: str) -> list[tuple[int, float]]:
    """Java-AST call positions (fixed: never counts method declarations like `void f() {}` as calls)."""
    calls = extract_ast_calls(code, SENSITIVE_APIS)
    return [(c["start_char"], SINK_WEIGHT if c["is_sensitive"] else CALL_WEIGHT) for c in calls]


def d1_salient_visibility(code: str, visible_char_end: int, fallback: float = 1.0) -> float:
    """Weighted share of AST call sites (sensitive APIs x3) inside the visible region."""
    pos = salient_positions(code)
    if not pos:
        return fallback
    total = sum(w for _, w in pos)
    seen = sum(w for p, w in pos if p < visible_char_end)
    return seen / total


def n_sensitive_calls(code: str) -> int:
    return sum(1 for c in extract_ast_calls(code, SENSITIVE_APIS) if c["is_sensitive"])


# ==================== IMPROVED JAVA-AST DIAGNOSTICS (For M5) ====================

def compute_semantic_diagnostics(code: str, n_tokens: int, visible_char_end: int, max_tokens: int = 510) -> dict:
    """Compute explicitly separated legacy comparators (E4/M4) and revised Java-AST diagnostics (E5/M5):
      - Legacy:  d1_raw, d1_legacy_regex, d2_legacy_identifier (aliased as `d2`)
      - Revised: d1_call_complete, d1_sink_complete, d2_defuse, d2_sink_defuse (+ explicit `*_state` masks)
    """
    d1_raw = d1_token_visibility(n_tokens, max_tokens)
    d1_legacy = d1_legacy_regex_visibility(code, visible_char_end, fallback=d1_raw)

    # 1. Improved D1: AST call-site & sensitive-sink COMPLETE expression visibility (including arguments)
    ast_calls = extract_ast_calls(code, SENSITIVE_APIS)
    n_calls = len(ast_calls)
    vis_calls_complete = sum(1 for c in ast_calls if c["end_char"] <= visible_char_end)

    ast_sinks = [c for c in ast_calls if c["is_sensitive"]]
    n_sinks = len(ast_sinks)
    vis_sinks_complete = sum(1 for c in ast_sinks if c["end_char"] <= visible_char_end)
    n_omitted_sinks = n_sinks - vis_sinks_complete

    if n_calls > 0:
        d1_call_complete = vis_calls_complete / n_calls
        d1_call_state = "ok"
        tot_w = sum(SINK_WEIGHT if c["is_sensitive"] else CALL_WEIGHT for c in ast_calls)
        seen_w = sum((SINK_WEIGHT if c["is_sensitive"] else CALL_WEIGHT) for c in ast_calls if c["end_char"] <= visible_char_end)
        d1_salient = seen_w / tot_w
    else:
        d1_call_complete = None
        d1_call_state = "not_applicable"
        d1_salient = d1_raw

    if n_sinks > 0:
        d1_sink_complete = vis_sinks_complete / n_sinks
        d1_sink_state = "ok"
    else:
        d1_sink_complete = None
        d1_sink_state = "not_applicable"

    # 2. Original D2 + explicit state
    orig_pairs = identifier_pairs(code)
    if orig_pairs:
        d2_orig_seen = sum(1 for a, b in orig_pairs if a < visible_char_end and b < visible_char_end)
        d2_orig = d2_orig_seen / len(orig_pairs)
        d2_orig_state = "ok"
    else:
        d2_orig_seen = 0
        d2_orig = 1.0
        d2_orig_state = "not_applicable"

    # 3. Improved D2: Scope-aware Java AST definition -> use co-visibility
    du_pairs = extract_scope_def_use_pairs(code, SENSITIVE_APIS)
    n_du = len(du_pairs)
    if n_du > 0:
        vis_du = sum(1 for p in du_pairs if p["def_start"] < visible_char_end and p["use_end"] <= visible_char_end)
        d2_defuse = vis_du / n_du
        d2_defuse_state = "ok"
    else:
        vis_du = 0
        d2_defuse = None
        d2_defuse_state = "not_applicable"

    sink_du = [p for p in du_pairs if p["touches_sink"]]
    if sink_du:
        vis_sink_du = sum(1 for p in sink_du if p["def_start"] < visible_char_end and p["use_end"] <= visible_char_end)
        d2_sink_defuse = vis_sink_du / len(sink_du)
        d2_sink_defuse_state = "ok"
    else:
        vis_sink_du = 0
        d2_sink_defuse = None
        d2_sink_defuse_state = "not_applicable"

    return {
        # Explicit legacy comparators (for E4/M4 & backwards compatibility)
        "d1_raw": round(float(d1_raw), 6),
        "d1_legacy_regex": round(float(d1_legacy), 6),
        "d1": round(float(d1_salient), 6),
        "d2_legacy_identifier": round(float(d2_orig), 6),
        "d2": round(float(d2_orig), 6),
        "d2_orig_state": d2_orig_state,
        "n_sensitive_calls": int(n_sinks),
        # Improved Java-AST D1 (separated, complete expression visibility, explicit states)
        "d1_call_complete": round(float(d1_call_complete), 6) if d1_call_complete is not None else None,
        "d1_call_state": d1_call_state,
        "n_ast_calls": int(n_calls),
        "n_visible_ast_calls": int(vis_calls_complete),
        "d1_sink_complete": round(float(d1_sink_complete), 6) if d1_sink_complete is not None else None,
        "d1_sink_state": d1_sink_state,
        "n_omitted_sinks": int(n_omitted_sinks),
        # Improved Java-AST D2 (scope-aware lexical def-use co-visibility + sink def-use)
        "d2_defuse": round(float(d2_defuse), 6) if d2_defuse is not None else None,
        "d2_defuse_state": d2_defuse_state,
        "n_defuse_pairs": int(n_du),
        "n_visible_defuse_pairs": int(vis_du),
        "d2_sink_defuse": round(float(d2_sink_defuse), 6) if d2_sink_defuse is not None else None,
        "d2_sink_defuse_state": d2_sink_defuse_state,
        "n_sink_defuse_pairs": int(len(sink_du)),
    }
