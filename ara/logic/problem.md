# Problem Definition

## Observations
- **O1:** Sequence vulnerability detectors (`CodeBERT`) truncate Java methods at `510` source subword tokens, dropping tail logic and severing long-range definition–use links (`14.69%` of MegaVul-Java truncated overall; higher among vulnerable methods).
- **O2:** Graph vulnerability detectors (`Joern javasrc2cpg` -> bounded `R-GCN`, `max_nodes = 128`) drop tail statements and edges `3.36x` more often on vulnerable functions than non-vulnerable functions (`33.30%` vs. `10.28%`).
- **O3:** Even after global post-hoc Platt calibration reduces overall ECE to `0.0120` (CodeBERT) and `0.0149` (R-GCN) on `pilot_assess`, truncated functions retain **`4.75x` worse ECE** on CodeBERT (`0.0459` vs. `0.0097`) and **`10.7x` worse ECE** on R-GCN (`0.0791` vs. `0.0074`), systematically under-predicting vulnerability probability.
- **O4:** Sensitive-API sink applicability (`d1_sink_complete`) is `4.23x` enriched on vulnerable functions (`38.71%` vs. `9.15%`), meaning unmasked diagnostics can confound evidence loss with API presence.

## Research Gaps
- **G1 (RQ1 — Incremental Reliability Signal):** Existing uncertainty estimators rely solely on model confidence or ensemble disagreement and do not test whether label-free representation adequacy diagnostics (`D1–D4`) predict errors beyond code/graph complexity and applicability masks.
- **G2 (RQ2 — Diagnostic Validity & Robustness):** Heuristic token-coverage metrics confound adequacy with raw code length and lack independent reference validation and non-circular controlled degradation tests.
- **G3 (RQ3 — Diagnostic-Aware Fusion & Selective Review):** Multimodal semantic–structural detectors fuse branch predictions without accounting for asymmetric representation truncation, risking high-confidence false negatives (*unsafe clearances*) under fixed human review budgets.

## Key Insight
Label-free, AST- and CPG-grounded representation adequacy diagnostics (`D1–D4`) quantify *what source evidence failed to enter each detector* before inference, enabling error-risk estimation, diagnostic-conditioned fusion, and safer triage under fixed review budgets.

## Assumptions & Explicit Scope Boundaries
- Primary splits are **CVE-grouped, commit-disjoint, and linked-family-controlled**, not repository-disjoint (`docs/evidence/overlap_repo.csv`).
- Labels derive from MegaVul-Java fix commits; claims are strictly relative (with vs. without `D1–D4`) on identical frozen splits.
- `CodeBERT` uses fixed `510`-token prefix truncation; multi-window chunked encoders remain a declared scope boundary.
- `D2` measures lexically scoped AST definition–use co-visibility, not full control-flow-sensitive reaching definitions.
- `D4` measures edge retention through bounded graph conversion, not absolute static-analysis soundness of Joern.
