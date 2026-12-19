"""Unit and integrity tests for the independent D1-D4 diagnostic reference audit."""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"


def _load_diagnostic_audit():
    spec = importlib.util.spec_from_file_location("audit_diagnostics", ROOT / "scripts" / "audit_diagnostics.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_reference_verifier_has_zero_diagnostic_imports():
    # Guarantees the reference verifiers are independent of the production diagnostic implementation
    src = (ROOT / "scripts" / "audit_diagnostics.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_prefixes = (
        "evidencetrust.diagnostics",
        "evidencetrust.structural.cpg",
        "evidencetrust.semantic.tokenize",
        "tree_sitter",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(forbidden_prefixes), f"Forbidden from-import: {mod}"


def test_independent_lexer_and_defuse_edge_cases():
    mod = _load_diagnostic_audit()
    # Comment with unmatched quote must not corrupt lexed tokens
    toks = mod.lex_java_independent('void f() {\n  // "\n  foo("x");\n}')
    texts = [t.text for t in toks]
    assert "foo" in texts and '"x"' in texts

    # Independent def-use tracks scoped parameter -> use and excludes shadowed sibling scopes
    code = "void f(int a) {\n  { int tmp = a; }\n  { int tmp = 2; return; }\n}"
    r2 = mod.independent_d2(code, len(code))
    assert r2["ref_n_defuse_pairs"] == 1
    assert r2["ref_d2_defuse"] == 1.0 and r2["ref_d2_state"] == "ok"


def test_diagnostic_audit_artifacts_satisfy_purity():
    required = [
        "audit_sample.csv",
        "reference_d1.csv",
        "reference_d2.csv",
        "reference_d3.csv",
        "reference_d4.csv",
        "audit_metrics.csv",
        "diagnostic_defects.csv",
        "natural_diagnostics.csv",
    ]
    for fname in required:
        assert (EV_DIR / fname).is_file(), f"Missing diagnostic audit file: {fname}"

    for rname in ("reference_d1.csv", "reference_d2.csv", "reference_d3.csv", "reference_d4.csv"):
        rdf = pd.read_csv(EV_DIR / rname)
        assert len(rdf) == 20 and rdf["uid"].is_unique
        assert "pilot_assess" not in set(rdf["dev_role"])

    metrics = pd.read_csv(EV_DIR / "audit_metrics.csv")
    assert (metrics["n_state_mismatch"] == 0).all()
    assert (metrics["mae_applicable"].dropna() < 0.05).all()

    nat = pd.read_csv(EV_DIR / "natural_diagnostics.csv")
    assert set(nat["subgroup"]) == {"dev_all", "vul", "non_vul", "sem_truncated", "str_truncated"}
    assert int(nat.loc[nat["subgroup"] == "dev_all", "n_total"].iloc[0]) == 34406


def test_repository_naming_and_metadata_hygiene():
    """Ensure publication-grade naming across filenames, source, scripts, configs, notebooks, and docs."""
    import re

    forbidden_terms = [
        "track" + "er",
        "work" + "stream",
        "ws" + "08",
        "dec" + "15",
        "dec" + "2026",
        "dec" + "ember",
        "super" + "visor",
        "task" + "_id",
        "data" + "_gate",
        "data " + "gate",
        "branch " + "gate",
        "week" + "-2",
        "priority " + "#",
    ]
    regex_parts = [re.escape(t) for t in forbidden_terms] + [
        r"\b" + "sta" + r"ge\s*\d+\b",
        r"\b" + "st" + r"ep\s*\d+[a-z]?\b",
        r"\b" + "pha" + r"se\s*\d+\b",
    ]
    pattern = re.compile("|".join(regex_parts), re.IGNORECASE)

    scan_roots = [
        ROOT / "README.md",
        ROOT / "configs",
        ROOT / "src",
        ROOT / "scripts",
        ROOT / "tests",
        ROOT / "figures",
        ROOT / "notebooks",
        ROOT / "docs" / "evidence",
    ]
    violations: list[str] = []
    for entry in scan_roots:
        paths = [entry] if entry.is_file() else sorted(entry.rglob("*"))
        for p in paths:
            if not p.is_file() or "__pycache__" in p.parts or p.name == "pytest_report.txt":
                continue
            rel = p.relative_to(ROOT).as_posix()
            if pattern.search(rel):
                violations.append(f"filename: {rel}")
            if p.suffix in {".py", ".md", ".json", ".yaml", ".yml", ".csv", ".ipynb"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for ln_no, line in enumerate(txt.splitlines(), 1):
                    m = pattern.search(line)
                    if m:
                        violations.append(f"{rel}:L{ln_no}: matched '{m.group(0)}'")
    assert not violations, "Naming hygiene violations:\n" + "\n".join(violations[:20])

