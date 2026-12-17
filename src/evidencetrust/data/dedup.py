"""Deduplicate by single-pass Java-lexical-normalised code hash.
  same code, same label      -> keep one copy
  same code, different label -> drop all copies
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

_WS = re.compile(r"\s+")


def _scan_java_tokens(code: str) -> list[tuple[bool, str]]:
    """Single-pass left-to-right lexical scanner distinguishing Java comments and literals.

    Returns a list of `(is_literal, text)` segments:
      - `//...` line comments and `/*...*/` block comments are replaced by `(False, " ")`.
      - Java text blocks (`\"\"\"...\"\"\"`), string literals (`"..."`), and char literals (`'...'`)
        are emitted verbatim as `(True, literal_text)`.
      - All other source characters are emitted as `(False, chunk)`.

    Because comments and literals are scanned in a single pass, a quotation mark inside a
    comment (e.g., `// "`) is consumed by the comment and can never swallow subsequent code.
    """
    n = len(code)
    i = 0
    parts: list[tuple[bool, str]] = []
    buf_start = 0

    def flush_code(end_idx: int) -> None:
        if end_idx > buf_start:
            parts.append((False, code[buf_start:end_idx]))

    while i < n:
        ch = code[i]
        # 1. Line comment: // ... \n
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            flush_code(i)
            nl = code.find("\n", i + 2)
            i = n if nl == -1 else nl
            parts.append((False, " "))
            buf_start = i
            continue

        # 2. Block comment: /* ... */
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            flush_code(i)
            end = code.find("*/", i + 2)
            i = n if end == -1 else end + 2
            parts.append((False, " "))
            buf_start = i
            continue

        # 3. Java text block: """ ... """
        if ch == '"' and code[i:i + 3] == '"""':
            flush_code(i)
            j = i + 3
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if code[j:j + 3] == '"""':
                    j += 3
                    break
                j += 1
            parts.append((True, code[i:j]))
            i = j
            buf_start = i
            continue

        # 4. Double-quoted string literal: "..."
        if ch == '"':
            flush_code(i)
            j = i + 1
            while j < n:
                c = code[j]
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == '"':
                    j += 1
                    break
                if c == "\n":
                    break
                j += 1
            parts.append((True, code[i:j]))
            i = j
            buf_start = i
            continue

        # 5. Single-quoted char literal: '...'
        if ch == "'":
            flush_code(i)
            j = i + 1
            while j < n:
                c = code[j]
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "'":
                    j += 1
                    break
                if c == "\n":
                    break
                j += 1
            parts.append((True, code[i:j]))
            i = j
            buf_start = i
            continue

        i += 1

    flush_code(n)
    return parts


def normalise(code: str) -> str:
    """Strip comments and collapse non-literal whitespace while preserving exact literal contents."""
    if not code:
        return ""
    tokens = _scan_java_tokens(code)
    # Merge adjacent non-literal segments so comment replacements + surrounding whitespace collapse cleanly
    merged: list[tuple[bool, str]] = []
    for is_lit, txt in tokens:
        if not is_lit and merged and not merged[-1][0]:
            merged[-1] = (False, merged[-1][1] + txt)
        else:
            merged.append((is_lit, txt))

    out: list[str] = []
    last_idx = len(merged) - 1
    for idx, (is_lit, txt) in enumerate(merged):
        if is_lit:
            out.append(txt)
        else:
            norm_txt = _WS.sub(" ", txt)
            if idx == 0:
                norm_txt = norm_txt.lstrip(" ")
            if idx == last_idx:
                norm_txt = norm_txt.rstrip(" ")
            out.append(norm_txt)
    return "".join(out)


def code_hash(code: str) -> str:
    return hashlib.sha1(normalise(code).encode("utf-8")).hexdigest()


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["norm_hash"] = df["code"].map(code_hash)
    n_labels = df.groupby("norm_hash")["label"].nunique()
    conflict = set(n_labels[n_labels > 1].index)

    conflicts = df[df["norm_hash"].isin(conflict)]
    kept = df[~df["norm_hash"].isin(conflict)]
    dup_mask = kept.duplicated("norm_hash", keep="first")
    dups = kept[dup_mask]
    out = kept[~dup_mask].reset_index(drop=True)

    report = {
        "input": int(len(df)), "output": int(len(out)),
        "removed_exact_duplicates": int(len(dups)), "removed_duplicates_vul": int(dups["label"].sum()),
        "removed_label_conflicts": int(len(conflicts)), "conflict_groups": int(len(conflict)),
        "output_vul": int(out["label"].sum()), "output_non_vul": int((out["label"] == 0).sum()),
        "output_vul_ratio": round(float(out["label"].mean()), 4) if len(out) else 0.0,
    }
    return out, report
