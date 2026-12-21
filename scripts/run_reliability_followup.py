"""Run post-hoc exploratory RQ1 follow-up, diagnostic redundancy, and branch matched-recall analyses.

Strictly preserves all frozen datasets, manifests, and pre-registered RQ1 confirmatory outputs.
Refuses locked `test` rows (`test_rows_used = 0`) and records full Git + SHA-256 provenance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from evidencetrust.fusion.reliability import SEED_DEFAULT, load_reliability_dev_frame
from evidencetrust.fusion.reliability_followup import (
    analyse_branch_matched_recall,
    analyse_confirmatory_effect_sizes_and_tost,
    analyse_diagnostic_complexity_redundancy,
    summarise_exploratory_rq1_findings,
)
from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import build_provenance_record, verify_provenance_block

ROOT = Path(__file__).resolve().parents[1]
EV_DIR = ROOT / "docs" / "evidence"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config, args.drive_root)
    P = cfg["abs"]
    exp_dir = Path(P["experiments_dir"])
    splits_dir = Path(P["splits_dir"])

    # 1. Verify frozen RQ1 outputs byte-for-byte before reading
    rq1_summary_path = EV_DIR / "reliability_study_summary.json"
    rq1_comp_path = EV_DIR / "reliability_study_comparisons.csv"
    rq1_placebo_path = EV_DIR / "reliability_study_placebo.csv"
    rq1_metrics_path = EV_DIR / "reliability_study_metrics.csv"
    thr_path = EV_DIR / "thresholds.json"

    rq1_summary = json.loads(rq1_summary_path.read_text(encoding="utf-8"))
    ok_rq1, errs_rq1 = verify_provenance_block(
        rq1_summary.get("provenance", {}),
        artifact_paths={
            "reliability_study_metrics_csv": rq1_metrics_path,
            "reliability_study_comparisons_csv": rq1_comp_path,
            "reliability_study_placebo_csv": rq1_placebo_path,
        },
        require_clean_git=False,
    )
    if not ok_rq1:
        raise ValueError("Frozen RQ1 artifact verification failed: " + "; ".join(errs_rq1))

    comparisons_df = pd.read_csv(rq1_comp_path)
    placebo_df = pd.read_csv(rq1_placebo_path)
    thresholds_payload = json.loads(thr_path.read_text(encoding="utf-8"))

    # 2. Load verified development-only tables (fusion_fit + pilot_assess) & calibrated_branches (includes calibrate_tune)
    rel_df, manifest, input_paths = load_reliability_dev_frame(cfg, ROOT)
    cal_df = pd.read_parquet(input_paths["calibrated_branches_parquet"])
    if (cal_df["split"] == "test").any() or (rel_df["split"] == "test").any():
        raise ValueError("Locked test rows detected; refusing post-hoc follow-up analysis.")

    # 3. Run all four post-hoc exploratory analyses
    primary_effects_df, secondary_precision_df, tost_assessment = analyse_confirmatory_effect_sizes_and_tost(
        comparisons_df, placebo_df, eval_role="pilot_assess",
    )
    redundancy_df = analyse_diagnostic_complexity_redundancy(rel_df, seed=args.seed)
    exploratory_df = summarise_exploratory_rq1_findings(comparisons_df, eval_role="pilot_assess")
    matched_recall_df, matched_recall_meta = analyse_branch_matched_recall(cal_df, thresholds_payload)

    # 4. Export CSV artifacts
    out_effects = EV_DIR / "reliability_followup_effect_sizes.csv"
    out_sec_prec = EV_DIR / "reliability_followup_secondary_precision.csv"
    out_redundancy = EV_DIR / "diagnostic_complexity_redundancy.csv"
    out_exploratory = EV_DIR / "reliability_exploratory_summary.csv"
    out_recall = EV_DIR / "branch_matched_recall.csv"
    out_summary = EV_DIR / "reliability_followup_summary.json"

    primary_effects_df.to_csv(out_effects, index=False)
    secondary_precision_df.to_csv(out_sec_prec, index=False)
    redundancy_df.to_csv(out_redundancy, index=False)
    exploratory_df.to_csv(out_exploratory, index=False)
    matched_recall_df.to_csv(out_recall, index=False)

    # 5. Build structured JSON summary with provenance
    rev_red = redundancy_df[redundancy_df["diagnostic_group"] == "revised"]
    leg_red = redundancy_df[redundancy_df["diagnostic_group"] == "legacy"]
    e2_highlights = exploratory_df[
        (exploratory_df["comparison"] == "E2_vs_E1") & (exploratory_df["cve_ci_excludes_zero_favorable"])
    ].to_dict(orient="records")

    elapsed = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "study": "Post-Hoc Exploratory Follow-Up on RQ1 Incremental Reliability and Branch Complementarity",
        "analysis_classification": "post_hoc_and_exploratory_only",
        "preserves_preregistered_rq1_confirmatory_verdict": True,
        "preregistered_rq1_passed_cells": int(rq1_summary["confirmatory_gate_counts"]["cells_passing_both_preregistered_criteria"]),
        "preregistered_rq1_total_cells": int(rq1_summary["confirmatory_gate_counts"]["total_primary_cells"]),
        "manifest_version": str(manifest.get("manifest_version", "v2.0")),
        "test_rows_used": 0,
        "runtime_seconds": elapsed,
        "cohorts": {
            "calibrate_tune_n": int((cal_df["dev_role"] == "calibrate_tune").sum()),
            "fusion_fit_n": int((rel_df["dev_role"] == "fusion_fit").sum()),
            "pilot_assess_n": int((rel_df["dev_role"] == "pilot_assess").sum()),
            "pilot_assess_vul": int(rel_df.loc[rel_df["dev_role"] == "pilot_assess", "label"].sum()),
        },
        "effect_size_and_equivalence_assessment": tost_assessment,
        "redundancy_summary": {
            "revised_diagnostics_median_pilot_r2_nonlinear_complexity": round(
                float(rev_red["pilot_r2_nonlinear_complexity"].dropna().median()), 4
            ),
            "revised_diagnostics_max_pilot_r2_nonlinear_complexity": round(
                float(rev_red["pilot_r2_nonlinear_complexity"].dropna().max()), 4
            ),
            "revised_diagnostics_min_pilot_r2_nonlinear_complexity": round(
                float(rev_red["pilot_r2_nonlinear_complexity"].dropna().min()), 4
            ),
            "legacy_diagnostics_median_pilot_r2_nonlinear_complexity": round(
                float(leg_red["pilot_r2_nonlinear_complexity"].dropna().median()), 4
            ),
            "revised_diagnostics_median_pct_at_ceiling": round(
                float(rev_red["pilot_pct_at_ceiling"].dropna().median()), 2
            ),
            "per_diagnostic_pilot_r2_nonlinear_complexity": {
                str(r["diagnostic"]): (
                    None if pd.isna(r["pilot_r2_nonlinear_complexity"]) else float(r["pilot_r2_nonlinear_complexity"])
                )
                for _, r in redundancy_df.iterrows()
            },
        },
        "exploratory_e2_disagreement_favorable_ci_highlights": e2_highlights,
        "branch_matched_recall_summary": matched_recall_meta,
        "limitations": [
            "All analyses in this follow-up are post-hoc and exploratory; they do not revise the pre-registered 0/16 RQ1 confirmatory outcome.",
            "No Smallest Effect Size of Interest (SESOI) was pre-registered for RQ1, so TOST outputs are sensitivity/precision bounds rather than confirmatory equivalence proofs.",
            "Base detector logits come from single-seed (seed=42) CodeBERT and R-GCN checkpoints; multi-seed R-GCN variance remains pending.",
            "Development evaluation on pilot_assess contains 85 vulnerable functions across 30 CVE clusters, yielding tight precision for N=1,523 RMSE targets but wide uncertainty for rare-event binary false-negative AUPRC.",
            "Natural-data diagnostic redundancy reflects confounding between truncation, function length, and vulnerability prevalence; controlled equal-volume degradation is required to isolate evidence relevance.",
            "The primary split is CVE-grouped and linked-family-controlled rather than repository-disjoint (repository overlap disclosed), and historical v1 checkpoint exposure remains documented.",
            "Locked test evaluation (6,125 functions) has not been executed and remains strictly untouched.",
        ],
        "provenance": build_provenance_record(
            script="scripts/run_reliability_followup.py",
            repo_root=ROOT,
            manifest_version=str(manifest.get("manifest_version", "v2.0")),
            split_manifest_path=splits_dir / "split_manifest.json",
            inputs={
                **input_paths,
                "reliability_study_summary_json": rq1_summary_path,
                "reliability_study_metrics_csv": rq1_metrics_path,
                "reliability_study_comparisons_csv": rq1_comp_path,
                "reliability_study_placebo_csv": rq1_placebo_path,
                "code_reliability_followup": ROOT / "src" / "evidencetrust" / "fusion" / "reliability_followup.py",
                "code_run_reliability_followup": Path(__file__),
            },
            outputs={
                "reliability_followup_effect_sizes_csv": out_effects,
                "reliability_followup_secondary_precision_csv": out_sec_prec,
                "diagnostic_complexity_redundancy_csv": out_redundancy,
                "reliability_exploratory_summary_csv": out_exploratory,
                "branch_matched_recall_csv": out_recall,
            },
            seed=args.seed,
        ),
    }
    _write_json(out_summary, summary)
    # Also mirror summary JSON into external experiments directory for parity
    if exp_dir.is_dir():
        _write_json(exp_dir / "reliability_followup_summary.json", summary)

    print(f"Post-hoc exploratory follow-up complete in {elapsed:.2f}s -> {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
