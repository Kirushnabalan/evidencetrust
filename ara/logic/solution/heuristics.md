# Heuristics

## H01: Strictly Monotonic Platt Scaling (`a > 0`) for `pos_weight`-Trained Binary Vulnerability Detectors
- **Rationale**: Binary classifiers trained with `BCEWithLogitsLoss(pos_weight = 15)` acquire a systematic `+\ln(15) ≈ +2.71` logit intercept shift. 1-parameter temperature scaling (`z / T`) cannot move the intercept at `z = 0` and worsened R-GCN ECE (`0.3149 -> 0.3512`), whereas constrained Platt scaling (`exp(log_a) * z + b`) removes the exact prior offset (`bias = -2.7136`) while guaranteeing exact ROC-AUC / PR-AUC preservation.
- **Provenance**: ai-executed
- **Sensitivity**: low
- **Bounds**: Requires `a = exp(log_a) > 0` (`scale in [0.05, 20.0]`) and fitting strictly on `calibrate_tune` with CVE-grouped OOF validation.
- **Code ref**: [src/evidencetrust/fusion/calibration.py, scripts/calibrate_branches.py]

## H02: Single-Pass Java Lexical Scanner for Deduplication Normalisation
- **Rationale**: Separate regex passes for comments and string literals fail when an unmatched quote appears inside a `// "` line comment, swallowing subsequent executable statements. A single-pass left-to-right lexical scanner handles line comments, block comments, escaped literals, char literals, and Java text blocks (`"""`) consistently.
- **Provenance**: ai-executed
- **Sensitivity**: medium
- **Bounds**: Verified on adversarial comment-quote fixtures and all `41,949` MegaVul-Java functions (`docs/evidence/dedup_impact_audit.json`).
- **Code ref**: [src/evidencetrust/data/dedup.py, tests/test_data.py]

## H03: Union-Find Linked-Family and Shared-Commit Partition Grouping
- **Rationale**: Grouping solely by `cve_id` allows `18` cross-CVE vulnerable/fixed `code_after <-> code` pairs and shared multi-CVE commits to cross train/val/test boundaries. Deterministic Union-Find unification guarantees `0` CVE, `0` commit, `0` exact-code, and `0` `code_after` cross-split leakage.
- **Provenance**: ai-executed
- **Sensitivity**: low
- **Bounds**: Does not enforce repository disjointness (`overlap_repo.csv` disclosed explicitly).
- **Code ref**: [src/evidencetrust/data/split.py, tests/test_protocol.py]

## H04: Additive Zero-Dependency Git + SHA-256 Artifact Provenance Blocks
- **Rationale**: Embedding an additive `provenance` block (`git.commit_sha`, `working_tree_dirty`, `split_manifest_sha256`, input/output SHA-256 digests) preserves 100% backward compatibility with legacy JSON reports and avoids premature external tracking-server dependencies while enabling automated 1-byte tamper detection and honest `null` representation for unrecorded historical runs.
- **Provenance**: user-revised
- **Sensitivity**: low
- **Bounds**: Never fabricates SHA-256 digests for absent local files (e.g., Drive-hosted checkpoints); verified by `scripts/audit_provenance.py` and `tests/test_provenance.py`.
- **Code ref**: [src/evidencetrust/utils/provenance.py, scripts/audit_provenance.py, tests/test_provenance.py]
