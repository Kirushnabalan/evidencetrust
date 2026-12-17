# EvidenceTrust — Dataset & Diagnostic Revision Log

- **Initial Prototype Snapshot SHA:** `fa20e3fe4ade48e109cb1d251e33112be0409fc4`
- **Active Frozen Dataset Version:** `v2.0` (`docs/evidence/split_manifest.json`)

## Engineering Issues Identified at `v1` and Resolved in `v2.0`

1. **String-Literal Whitespace & Comment Lexing (`src/evidencetrust/data/dedup.py`):**
   - `v1` restored string literals prior to whitespace collapsing, causing literals differing only in internal whitespace (e.g., `"a  b"` vs. `"a b"`) to collide, and separate comment/literal regular expressions allowed an unmatched quote inside a comment to swallow subsequent code.
   - Resolved via a single-pass left-to-right Java lexical scanner handling line comments, block comments, string/char literals, escaped quotes, and Java text blocks (`"""`).
2. **Missing-Metadata & Linked-Family Grouping (`src/evidencetrust/data/split.py`):**
   - `v1` converted missing fallback fields directly to string without null checks (`"fb_None"` risk) and did not unify cross-CVE `code_after` ↔ `code` pairs or shared commits across distinct CVEs.
   - Resolved via null-safe fallback chains and deterministic Union-Find merging of shared commits and vulnerable/fixed code families (`18` cross-CVE pairs unified).
3. **AST Call-Expression Visibility in D1 (`src/evidencetrust/diagnostics/java_ast.py`, `semantic.py`):**
   - `v1` regex call extraction matched method declarations (`void f() {}`) as calls and checked only call start offsets.
   - Resolved with `tree-sitter-java` complete call-expression span extraction while freezing `d1_legacy_regex` as an explicit ablation comparator.
4. **Scoped Definition–Use Co-Visibility & Applicability States in D2 (`src/evidencetrust/diagnostics/java_ast.py`, `semantic.py`):**
   - `v1` returned `1.0` when zero repeated identifier pairs existed and ignored lexical shadowing.
   - Resolved with scope-aware lexical def–use extraction (`d2_defuse`, `d2_sink_defuse`) and explicit `not_applicable` states while preserving `d2_legacy_identifier`.
5. **Multiline-Comment Line Preservation & Column-Span Matching in D3 (`src/evidencetrust/structural/cpg.py`, `diagnostics/structural.py`):**
   - `v1` comment masking collapsed newlines (shifting subsequent line numbers), and line-only matching over-counted multiple statements sharing one line.
   - Resolved with newline-preserving masking, separation of `d3_extract` vs. `d3_convert`, 1-indexed Joern `(lineNumber, columnNumber)` span matching, and explicit `unknown_location` state.
6. **Empty / Metadata-Only Graph Handling in D4 (`src/evidencetrust/structural/cpg.py`, `diagnostics/structural.py`):**
   - `v1` scored metadata-only Joern graphs with zero function-body nodes as `graph_missing = False` and `D4 = 1.0`.
   - Resolved with explicit `graph_valid`, `graph_state` (`ok` / `empty_body` / `unknown_location` / `missing`), `d4_state`, and `d4_critical`.
7. **Source-Hashed Cache & Strict Branch Alignment (`src/evidencetrust/utils/cache.py`, `scripts/join_branch_outputs.py`):**
   - Added source-code SHA-256 hashing, dependency versioning, artifact checksum verification, hard-fail frozen-manifest checks, and strict `uid`/`split`/`label`/`dev_role` join validation.
8. **Split Policy Documentation (`docs/evidence/split_policy.md`):**
   - Explicitly documented the CVE-grouped, linked-family-controlled split policy alongside exact cross-split repository overlap counts in `docs/evidence/overlap_repo.csv`.
