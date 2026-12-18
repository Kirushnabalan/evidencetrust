# Evidence Index

All verified raw tables, manifests, schemas, and audit logs live under `docs/evidence/` (tracked in Git) and `D:/FYP/dataset/artifacts/experiments/` (large parquet tables excluded from Git):

- **Dataset & Split Freeze:** `docs/evidence/raw_manifest.json`, `docs/evidence/dedup_report.json`, `docs/evidence/dedup_impact_audit.json`, `docs/evidence/data_lineage.csv`, `docs/evidence/split_manifest.json`, `docs/evidence/split_policy.md`, `docs/evidence/overlap_{code,groups,repo}.csv`, `docs/evidence/checkpoint_audit.json`
- **Diagnostic Schemas & Independent Audit (E01):** `docs/evidence/diagnostic_schema.json`, `docs/evidence/relation_policy.json`, `docs/evidence/audit_sample.csv`, `docs/evidence/reference_d1..d4.csv`, `docs/evidence/audit_metrics.csv`, `docs/evidence/diagnostic_defects.csv`, `docs/evidence/natural_diagnostics.csv`, `docs/evidence/diagnostic_audit_manifest.json`
- **Probability Calibration (E02):** `docs/evidence/semantic_calibrator.json`, `docs/evidence/structural_calibrator.json`, `docs/evidence/thresholds.json`, `docs/evidence/calibration_report.csv`
- **Provenance, Statistics & Rigor Audit:** `docs/evidence/provenance_ledger.json`, `docs/evidence/statistical_evaluation_plan.md`, `docs/evidence/research_integrity_audit.md`, `docs/evidence/pytest_report.txt`
