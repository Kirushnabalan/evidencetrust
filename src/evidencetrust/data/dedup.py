"""Deduplicate by normalised code hash.
  same code, same label      -> keep one copy
  same code, different label -> drop all copies
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

_BLOCK = re.compile(r"/\*.*?\*/", re.S)
_LINE = re.compile(r"//[^\n]*")
# Protect Java text blocks ("""..."""), string literals ("..."), and char literals ('...')
_LIT = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_WS = re.compile(r"\s+")


def _unique_sentinel(code: str) -> str:
    tag = "\x00ETLIT"
    while tag in code:
        tag += "_"
    return tag


def normalise(code: str) -> str:
    """Strip comments and collapse non-literal whitespace while preserving exact literal contents."""
    literals: list[str] = []
    tag = _unique_sentinel(code)

    def keep(m: re.Match) -> str:
        idx = len(literals)
        literals.append(m.group(0))
        return f"{tag}{idx}\x00"

    c = _LIT.sub(keep, code)          # protect text blocks, strings ("http://...", "a  b"), and chars
    c = _BLOCK.sub(" ", c)
    c = _LINE.sub(" ", c)
    c = _WS.sub(" ", c).strip()       # collapse whitespace BEFORE restoring literals!
    for i, lit in enumerate(literals):
        c = c.replace(f"{tag}{i}\x00", lit)
    return c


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
