# EvidenceTrust — Baseline Snapshot Record (`D01`)

- **Recorded before December implementation changes (Task `D01`)**
- **Student:** Kirushnabalan Vijayabalan (`20232531`)
- **Module:** `6COSC023C` — Final Year Project
- **Baseline Git Snapshot SHA:** `fa20e3fe4ade48e109cb1d251e33112be0409fc4`
- **Baseline Commit Message:** `Add Joern CPG converter, D3/D4 structural diagnostics, and structural input builder`
- **Reference Presentation:** `20232531_Kirushnabalan_FYP(1).pptx` (Slides 6–14)
- **Prior 1 Dec Engineering Audit Context:** `30.75%` weighted core completion estimate (historical judgement prior to December tracker).

## Known Defects Logged at Baseline (`fa20e3fe4ade48e109cb1d251e33112be0409fc4`)

1. `src/evidencetrust/data/dedup.py`: String literals were restored *before* whitespace normalisation (`_WS.sub`), causing distinct string literals differing only by internal whitespace (e.g., `"a  b"` vs `"a b"`) to collide.
2. `src/evidencetrust/data/split.py`: `make_groups()` converted missing fallback fields to string without null checks, risking silent `"fb_None"` collapse when both `cve_id` and `commit` were null.
3. `src/evidencetrust/diagnostics/semantic.py`: Regex call extraction matched method declarations (e.g., `void f() {}`) as call sites in `D1`.
4. `src/evidencetrust/diagnostics/semantic.py`: `D2` returned `1.0` when zero eligible identifier pairs existed rather than marking an explicit `not_applicable` state.
5. `src/evidencetrust/diagnostics/semantic.py` & `structural/cpg.py`: Multiline comment masking collapsed newlines, shifting subsequent source line numbers in `D3`.
6. `src/evidencetrust/structural/cpg.py` & `diagnostics/structural.py`: Metadata-only / 0-body Joern graphs scored `graph_missing = False` and `D4 = 1.0`.
7. `notebooks/00_setup_data_audit.ipynb`: Referenced non-existent `A.graph_exists()`.
8. `configs/data.yaml` vs PP Slide 13: Declared split policy uses `group_by: cve_id` (`0` CVE/commit overlap, non-zero repo overlap), whereas PP Slide 13 mentioned repository-disjoint splits — reconciled explicitly in `docs/evidence/split_policy.md` (`D08`).
