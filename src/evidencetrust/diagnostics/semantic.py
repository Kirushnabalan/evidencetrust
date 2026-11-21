from __future__ import annotations

import re

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
    "continue", "default", "do", "double", "else", "enum", "extends", "final", "finally", "float",
    "for", "goto", "if", "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "package", "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient", "try", "void",
    "volatile", "while", "true", "false", "null", "var", "record", "yield", "String", "Object",
}
_IDENT = re.compile(r"\b[A-Za-z_$][\w$]*\b")
_COMMENT_OR_STR = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)


def _mask_comments_strings(code: str) -> str:
    return _COMMENT_OR_STR.sub(lambda m: " " * len(m.group(0)), code)


def identifier_pairs(code: str) -> list[tuple[int, int]]:
    """(char pos of first occurrence, char pos of later occurrence) for every reused identifier."""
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
    if n_tokens <= 0:
        return 1.0
    return min(1.0, max_tokens / n_tokens)


def d2_context_covisibility(code: str, visible_char_end: int) -> float:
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


#  D1 v2: salient-token visibility-
# Security-relevant API names (sinks / sources / dangerous operations) seen in Java CWE patterns.
# Label-free: chosen from API semantics, never from MegaVul labels.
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


def salient_positions(code: str) -> list[tuple[int, float]]:
    """(char position, weight) of every call site; sensitive APIs weigh more."""
    masked = _mask_comments_strings(code)
    out = []
    for m in _CALL.finditer(masked):
        name = m.group(1)
        if name in _NOT_CALLS:
            continue
        out.append((m.start(1), SINK_WEIGHT if name in SENSITIVE_APIS else CALL_WEIGHT))
    return out


def d1_salient_visibility(code: str, visible_char_end: int, fallback: float = 1.0) -> float:
    """Weighted share of call sites (sensitive APIs x3) inside the visible region.
    Functions without any call fall back to raw token visibility."""
    pos = salient_positions(code)
    if not pos:
        return fallback
    total = sum(w for _, w in pos)
    seen = sum(w for p, w in pos if p < visible_char_end)
    return seen / total


def n_sensitive_calls(code: str) -> int:
    return sum(1 for _, w in salient_positions(code) if w == SINK_WEIGHT)