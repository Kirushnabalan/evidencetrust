from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evidencetrust.fusion.reliability import (
    SEED_DEFAULT,
    build_error_targets,
    build_feature_frame,
    evaluate_tier_cv_and_transfer,
    holm_bonferroni,
    load_reliability_dev_frame,
    make_cve_folds,
    metric_callable,
    paired_cluster_bootstrap,
    run_placebo_permutations,
)
from evidencetrust.utils.config import load_config
from evidencetrust.utils.provenance import build_provenance_record

BRANCHES: tuple[str, ...] = ("semantic", "structural")
FAMILIES: tuple[str, ...] = ("linear", "nonlinear")
CORE_TIERS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5")
ABLATION_TIERS: tuple[str, ...] = (
    "E7_add_D1", "E7_add_D2", "E7_add_D3", "E7_add_D4",
    "E7_drop_D1", "E7_drop_D2", "E7_drop_D3", "E7_drop_D4",
)

# (comparison_name, tier_a, tier_b, study_role_if_primary_target)
CONTRAST_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("E5_vs_E3", "E3", "E5", "confirmatory"),
    ("E5_vs_E4", "E4", "E5", "confirmatory"),
    ("E4_vs_E3", "E3", "E4", "exploratory"),
    ("E2_vs_E1", "E1", "E2", "exploratory"),
    ("E3_vs_E2", "E2", "E3", "exploratory"),
    ("E7_add_D1_vs_E3", "E3", "E7_add_D1", "exploratory"),
    ("E7_add_D2_vs_E3", "E3", "E7_add_D2", "exploratory"),
    ("E7_add_D3_vs_E3", "E3", "E7_add_D3", "exploratory"),
    ("E7_add_D4_vs_E3", "E3", "E7_add_D4", "exploratory"),
    ("E5_vs_drop_D1", "E7_drop_D1", "E5", "exploratory"),
    ("E5_vs_drop_D2", "E7_drop_D2", "E5", "exploratory"),
    ("E5_vs_drop_D3", "E7_drop_D3", "E5", "exploratory"),
    ("E5_vs_drop_D4", "E7_drop_D4", "E5", "exploratory"),
)


def _format_param(param: Any) -> str:
    if isinstance(param, dict):
        return json.dumps(param, sort_keys=True)
    return str(param)


def _is_favorable_delta(delta: float, higher_is_better: bool) -> bool:
    return bool(delta > 0.0) if higher_is_better else bool(delta < 0.0)


def _ci_strictly_favorable(lo: float, hi: float, higher_is_better: bool) -> bool:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    return bool(lo > 0.0) if higher_is_better else bool(hi < 0.0)


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Run pre-registered Controlled Incremental Reliability Study (E1-E7 & E6).")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=1, help="worker processes for E6 permutations (1 avoids Windows spawn/pickle overhead)")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    repo_root = Path(__file__).resolve().parents[1]
    ev_dir = repo_root / "docs" / "evidence"
    exp_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))
    ev_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    df_all, manifest, input_paths = load_reliability_dev_frame(cfg, repo_root)
    thresholds_payload = json.loads(input_paths["thresholds_json"].read_text(encoding="utf-8"))

    fit_mask = (df_all["dev_role"] == "fusion_fit").to_numpy()
    ass_mask = (df_all["dev_role"] == "pilot_assess").to_numpy()
    df_fit = df_all.loc[fit_mask].reset_index(drop=True)
    df_ass = df_all.loc[ass_mask].reset_index(drop=True)

    assert len(df_fit) == 1521 and len(df_ass) == 1523, f"Unexpected role sizes: {len(df_fit)}, {len(df_ass)}"
    assert not (df_fit["split"] == "test").any() and not (df_ass["split"] == "test").any()

    labels_fit = df_fit["label"].to_numpy(dtype=np.int64)
    cves_fit = df_fit["cve_id"].to_numpy()
    repos_fit = df_fit["repo"].to_numpy()
    cves_ass = df_ass["cve_id"].to_numpy()
    repos_ass = df_ass["repo"].to_numpy()
    outer_folds = make_cve_folds(labels_fit, cves_fit, n_splits=5)

    print(
        f"Incremental Reliability Pre-Registered Study: fusion_fit={len(df_fit)} (vul={int(labels_fit.sum())}, "
        f"CVEs={df_fit['cve_id'].nunique()}, repos={df_fit['repo'].nunique()}) | "
        f"pilot_assess={len(df_ass)} (vul={int(df_ass['label'].sum())}, "
        f"CVEs={df_ass['cve_id'].nunique()}, repos={df_ass['repo'].nunique()}) | "
        f"test_rows=0 | n_boot={a.n_boot} | n_perm={a.n_perm}",
        flush=True,
    )

    metric_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    placebo_rows: list[dict[str, Any]] = []

    all_tiers = (*CORE_TIERS, *ABLATION_TIERS)

    for branch in BRANCHES:
        feat_fit, tiers = build_feature_frame(df_fit, branch=branch)
        feat_ass, _ = build_feature_frame(df_ass, branch=branch)
        targets_fit = build_error_targets(df_fit, branch=branch, thresholds_payload=thresholds_payload)
        targets_ass = build_error_targets(df_ass, branch=branch, thresholds_payload=thresholds_payload)

        for target_name, tmeta in targets_fit.items():
            kind = tmeta["kind"]
            priority = tmeta["priority"]
            primary_metric = tmeta["primary_metric"]
            higher_is_better = bool(tmeta["higher_is_better"])
            y_fit = tmeta["values"]
            y_ass = targets_ass[target_name]["values"]
            top10_cut = float(np.quantile(y_fit, 0.90)) if kind == "continuous" else None

            for family in FAMILIES:
                t_cell = time.perf_counter()
                tier_results: dict[str, dict[str, Any]] = {}
                e3_outer_params: list[Any] | None = None
                e3_transfer_param: Any | None = None

                for tier in all_tiers:
                    cols = tiers[tier]
                    X_fit = feat_fit.loc[:, list(cols)].to_numpy(dtype=np.float64)
                    X_ass = feat_ass.loc[:, list(cols)].to_numpy(dtype=np.float64)
                    # For nonlinear HGB tiers beyond E3 (E4, E5, E7), reuse E3's strictly leak-free
                    # per-fold inner-CV `outer_params` and `transfer_param` (fit without any D1-D4
                    # features) so E3, E4, E5, E7, and all 200 E6 permutations share exact capacity
                    # and strict finite-sample permutation exchangeability with zero outer-fold leakage.
                    use_e3_lock = family == "nonlinear" and tier not in ("E1", "E2", "E3")
                    res = evaluate_tier_cv_and_transfer(
                        X_fit, y_fit, labels_fit, cves_fit,
                        X_ass, y_ass,
                        family=family, kind=kind,
                        outer_folds=outer_folds,
                        fixed_outer_params=e3_outer_params if use_e3_lock else None,
                        fixed_transfer_param=e3_transfer_param if use_e3_lock else None,
                        seed=a.seed,
                    )
                    tier_results[tier] = res
                    if tier == "E3":
                        e3_outer_params = list(res["outer_params"])
                        e3_transfer_param = res["transfer_param"]

                    for eval_role, mdict, n_rows in [
                        ("fusion_fit_oof", res["oof_metrics"], len(df_fit)),
                        ("pilot_assess", res["assess_metrics"], len(df_ass)),
                    ]:
                        metric_rows.append({
                            "branch": branch,
                            "target": target_name,
                            "target_priority": priority,
                            "target_kind": kind,
                            "family": family,
                            "eval_role": eval_role,
                            "tier": tier,
                            "n_features": len(cols),
                            "n_rows": n_rows,
                            "primary_metric_name": primary_metric,
                            "primary_metric_value": round(float(mdict[primary_metric]), 6),
                            "rmse": round(float(mdict["rmse"]), 6) if "rmse" in mdict else np.nan,
                            "mae": round(float(mdict["mae"]), 6) if "mae" in mdict else np.nan,
                            "r2": round(float(mdict["r2"]), 6) if "r2" in mdict else np.nan,
                            "spearman_rho": round(float(mdict["spearman_rho"]), 6) if "spearman_rho" in mdict else np.nan,
                            "top10_auprc": round(float(mdict["top10_auprc"]), 6) if "top10_auprc" in mdict else np.nan,
                            "auprc": round(float(mdict["auprc"]), 6) if "auprc" in mdict else np.nan,
                            "auroc": round(float(mdict["auroc"]), 6) if "auroc" in mdict else np.nan,
                            "brier": round(float(mdict["brier"]), 6) if "brier" in mdict else np.nan,
                            "selected_param": _format_param(res["transfer_param"]),
                        })

                # Run 200-permutation E6 placebo on primary proper targets AND best_f1 binary targets
                run_e6 = target_name in ("brier_err", "nll_err", "y_err_best_f1", "y_fn_best_f1")
                placebo_res: dict[str, Any] | None = None
                if run_e6:
                    placebo_res = run_placebo_permutations(
                        feat_fit, y_fit, labels_fit, cves_fit,
                        feat_ass, y_ass,
                        e5_cols=tiers["E5"],
                        e5_res=tier_results["E5"],
                        family=family,
                        kind=kind,
                        primary_metric=primary_metric,
                        higher_is_better=higher_is_better,
                        outer_folds=outer_folds,
                        n_permutations=a.n_perm,
                        seed=a.seed,
                        n_jobs=a.n_jobs,
                        fixed_outer_params=e3_outer_params if family == "nonlinear" else None,
                        fixed_transfer_param=e3_transfer_param if family == "nonlinear" else None,
                    )
                    for eval_role in ("fusion_fit_oof", "pilot_assess"):
                        ps = placebo_res[eval_role]
                        study_role = "confirmatory" if priority == "primary" else "exploratory"
                        placebo_rows.append({
                            "branch": branch,
                            "target": target_name,
                            "target_priority": priority,
                            "family": family,
                            "eval_role": eval_role,
                            "study_role": study_role,
                            "metric": primary_metric,
                            "higher_is_better": higher_is_better,
                            "n_permutations": a.n_perm,
                            "e5_obs": round(ps["e5_obs"], 6),
                            "e6_mean": round(ps["e6_mean"], 6),
                            "e6_sd": round(ps["e6_sd"], 6),
                            "e6_ci95_lo": round(ps["e6_ci95_lo"], 6),
                            "e6_ci95_hi": round(ps["e6_ci95_hi"], 6),
                            "delta_e5_minus_e6_mean": round(ps["delta_e5_minus_e6_mean"], 6),
                            "favorable_direction": _is_favorable_delta(ps["delta_e5_minus_e6_mean"], higher_is_better),
                            "pct_placebo_beaten": round(ps["pct_placebo_beaten"], 4),
                            "p_two_sided": round(ps["p_two_sided"], 6),
                        })

                # Paired CVE-cluster + repository-cluster bootstrap comparisons
                metrics_to_compare = [primary_metric]
                if kind == "continuous":
                    metrics_to_compare.extend(["top10_auprc", "spearman_rho"])

                for eval_role, y_ev, cves_ev, repos_ev, pred_key in [
                    ("fusion_fit_oof", y_fit, cves_fit, repos_fit, "oof_pred"),
                    ("pilot_assess", y_ass, cves_ass, repos_ass, "assess_pred"),
                ]:
                    for cname, tier_a, tier_b, base_role in CONTRAST_SPECS:
                        for mname in metrics_to_compare:
                            # Secondary metrics on exploratory contrasts are skipped to keep output focused
                            if mname != primary_metric and cname not in ("E5_vs_E3", "E5_vs_E4", "E4_vs_E3"):
                                continue
                            m_higher = False if mname in ("rmse", "brier") else True
                            mfn = metric_callable(mname, top10_cutoff=top10_cut)
                            pa = tier_results[tier_a][pred_key]
                            pb = tier_results[tier_b][pred_key]

                            boot_cve = paired_cluster_bootstrap(
                                y_ev, pa, pb, cves_ev, metric_fn=mfn, n_boot=a.n_boot, seed=a.seed,
                                metric_name=mname, top10_cutoff=top10_cut,
                            )
                            is_primary_contrast = (
                                base_role == "confirmatory" and priority == "primary" and mname == primary_metric
                            )
                            # Repo-cluster sensitivity bootstrap on all core contrasts (E5 vs E3/E4, E4 vs E3)
                            if cname in ("E5_vs_E3", "E5_vs_E4", "E4_vs_E3"):
                                boot_repo = paired_cluster_bootstrap(
                                    y_ev, pa, pb, repos_ev, metric_fn=mfn, n_boot=a.n_boot, seed=a.seed + 1,
                                    metric_name=mname, top10_cutoff=top10_cut,
                                )
                            else:
                                boot_repo = {
                                    "ci95_lo": float("nan"),
                                    "ci95_hi": float("nan"),
                                    "p_two_sided": float("nan"),
                                    "n_clusters": int(len(np.unique(repos_ev))),
                                }

                            comp_rows.append({
                                "branch": branch,
                                "target": target_name,
                                "target_priority": priority,
                                "family": family,
                                "eval_role": eval_role,
                                "comparison": cname,
                                "tier_a": tier_a,
                                "tier_b": tier_b,
                                "metric": mname,
                                "higher_is_better": m_higher,
                                "study_role": "confirmatory" if is_primary_contrast else "exploratory",
                                "metric_a": round(boot_cve["metric_a"], 6),
                                "metric_b": round(boot_cve["metric_b"], 6),
                                "delta_b_minus_a": round(boot_cve["delta"], 6),
                                "favorable_direction": _is_favorable_delta(boot_cve["delta"], m_higher),
                                "cve_ci95_lo": round(boot_cve["ci95_lo"], 6),
                                "cve_ci95_hi": round(boot_cve["ci95_hi"], 6),
                                "cve_ci_excludes_zero_favorable": _ci_strictly_favorable(boot_cve["ci95_lo"], boot_cve["ci95_hi"], m_higher),
                                "cve_p_two_sided": round(boot_cve["p_two_sided"], 6),
                                "cve_n_clusters": boot_cve["n_clusters"],
                                "repo_ci95_lo": round(boot_repo["ci95_lo"], 6) if np.isfinite(boot_repo["ci95_lo"]) else np.nan,
                                "repo_ci95_hi": round(boot_repo["ci95_hi"], 6) if np.isfinite(boot_repo["ci95_hi"]) else np.nan,
                                "repo_p_two_sided": round(boot_repo["p_two_sided"], 6) if np.isfinite(boot_repo["p_two_sided"]) else np.nan,
                                "repo_n_clusters": boot_repo["n_clusters"],
                            })

                print(
                    f"  done [{branch:10s} | {target_name:20s} | {family:9s}] in {time.perf_counter() - t_cell:.1f}s "
                    f"(pilot E3={tier_results['E3']['assess_metrics'][primary_metric]:.4f}, "
                    f"E4={tier_results['E4']['assess_metrics'][primary_metric]:.4f}, "
                    f"E5={tier_results['E5']['assess_metrics'][primary_metric]:.4f})",
                    flush=True,
                )

    metrics_df = pd.DataFrame(metric_rows)
    comp_df = pd.DataFrame(comp_rows)
    placebo_df = pd.DataFrame(placebo_rows)

    # Apply Holm-Bonferroni correction cleanly across the pre-registered confirmatory RQ1 family:
    # For each (eval_role, family), the confirmatory family consists of all 12 primary contrasts:
    # 2 branches x 2 primary proper targets (brier_err, nll_err) x 3 contrasts (E5 vs E3, E5 vs E4, E5 vs E6).
    # We also report within-cell Holm across the 3 contrasts {E5 vs E3, E5 vs E4, E5 vs E6}.
    comp_df["p_holm_within_cell"] = np.nan
    comp_df["p_holm_primary_family"] = np.nan
    placebo_df["p_holm_within_cell"] = np.nan
    placebo_df["p_holm_primary_family"] = np.nan

    for eval_role in ("fusion_fit_oof", "pilot_assess"):
        for family in FAMILIES:
            # 1. Within-cell Holm across {E5_vs_E3, E5_vs_E4, E5_vs_E6}
            for branch in BRANCHES:
                for target_name in ("brier_err", "nll_err", "y_err_best_f1", "y_fn_best_f1"):
                    c_mask = (
                        (comp_df["eval_role"] == eval_role)
                        & (comp_df["family"] == family)
                        & (comp_df["branch"] == branch)
                        & (comp_df["target"] == target_name)
                        & (comp_df["comparison"].isin(["E5_vs_E3", "E5_vs_E4"]))
                        & (comp_df["metric"].isin(["rmse", "auprc"]))
                    )
                    p_mask = (
                        (placebo_df["eval_role"] == eval_role)
                        & (placebo_df["family"] == family)
                        & (placebo_df["branch"] == branch)
                        & (placebo_df["target"] == target_name)
                    )
                    c_idx = comp_df.index[c_mask].tolist()
                    p_idx = placebo_df.index[p_mask].tolist()
                    raw_ps = [float(comp_df.at[i, "cve_p_two_sided"]) for i in c_idx] + [
                        float(placebo_df.at[i, "p_two_sided"]) for i in p_idx
                    ]
                    if raw_ps:
                        adj_ps = holm_bonferroni(raw_ps)
                        for i, apv in zip(c_idx, adj_ps[: len(c_idx)]):
                            comp_df.at[i, "p_holm_within_cell"] = round(apv, 6)
                        for i, apv in zip(p_idx, adj_ps[len(c_idx) :]):
                            placebo_df.at[i, "p_holm_within_cell"] = round(apv, 6)

            # 2. Primary family-wide Holm across all 12 confirmatory primary contrasts
            fam_c_mask = (
                (comp_df["eval_role"] == eval_role)
                & (comp_df["family"] == family)
                & (comp_df["study_role"] == "confirmatory")
            )
            fam_p_mask = (
                (placebo_df["eval_role"] == eval_role)
                & (placebo_df["family"] == family)
                & (placebo_df["study_role"] == "confirmatory")
            )
            fc_idx = comp_df.index[fam_c_mask].tolist()
            fp_idx = placebo_df.index[fam_p_mask].tolist()
            fam_raw_ps = [float(comp_df.at[i, "cve_p_two_sided"]) for i in fc_idx] + [
                float(placebo_df.at[i, "p_two_sided"]) for i in fp_idx
            ]
            if fam_raw_ps:
                fam_adj = holm_bonferroni(fam_raw_ps)
                for i, apv in zip(fc_idx, fam_adj[: len(fc_idx)]):
                    comp_df.at[i, "p_holm_primary_family"] = round(apv, 6)
                for i, apv in zip(fp_idx, fam_adj[len(fc_idx) :]):
                    placebo_df.at[i, "p_holm_primary_family"] = round(apv, 6)

    # Save CSV artifacts to docs/evidence/ and experiments_dir
    m_ev, c_ev, p_ev = (
        ev_dir / "reliability_study_metrics.csv",
        ev_dir / "reliability_study_comparisons.csv",
        ev_dir / "reliability_study_placebo.csv",
    )
    metrics_df.to_csv(m_ev, index=False)
    comp_df.to_csv(c_ev, index=False)
    placebo_df.to_csv(p_ev, index=False)
    metrics_df.to_csv(exp_dir / m_ev.name, index=False)
    comp_df.to_csv(exp_dir / c_ev.name, index=False)
    placebo_df.to_csv(exp_dir / p_ev.name, index=False)

    # Evaluate pre-registered RQ1 falsification rule automatically (no post-hoc edits!)
    conf_e5_e3 = comp_df[(comp_df["study_role"] == "confirmatory") & (comp_df["comparison"] == "E5_vs_E3")]
    conf_e5_e6 = placebo_df[placebo_df["study_role"] == "confirmatory"]
    n_primary_cells = int(len(conf_e5_e3))
    n_e5_beats_e3_ci = int(conf_e5_e3["cve_ci_excludes_zero_favorable"].sum())
    n_e5_beats_e3_holm = int(
        (conf_e5_e3["favorable_direction"] & (conf_e5_e3["p_holm_primary_family"] < 0.05)).sum()
    )
    n_e5_beats_e6_holm = int(
        (conf_e5_e6["favorable_direction"] & (conf_e5_e6["p_holm_primary_family"] < 0.05)).sum()
    )

    # Count cells passing BOTH pre-registered RQ1 criteria: (E5 > E3 with 95% CI excluding 0) AND (E5 > E6 Holm p < 0.05)
    merged_pass = conf_e5_e3.merge(
        conf_e5_e6[["branch", "target", "family", "eval_role", "favorable_direction", "p_holm_primary_family", "p_holm_within_cell"]],
        on=["branch", "target", "family", "eval_role"],
        suffixes=("_e3", "_e6"),
    )
    passed_strict = merged_pass[
        merged_pass["cve_ci_excludes_zero_favorable"]
        & merged_pass["favorable_direction_e6"]
        & (merged_pass["p_holm_primary_family_e6"] < 0.05)
    ]

    summary_payload: dict[str, Any] = {
        "study": "Controlled Incremental Reliability Study (RQ1)",
        "protocol_reference": "docs/evidence/statistical_evaluation_plan.md",
        "manifest_version": manifest["manifest_version"],
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "test_rows_used": 0,
        "excluded_dev_roles": ["base_train", "select", "calibrate_tune"],
        "cohorts": {
            "fusion_fit": {
                "n": int(len(df_fit)),
                "vul": int(labels_fit.sum()),
                "n_cves": int(df_fit["cve_id"].nunique()),
                "n_repos": int(df_fit["repo"].nunique()),
            },
            "pilot_assess": {
                "n": int(len(df_ass)),
                "vul": int(df_ass["label"].sum()),
                "n_cves": int(df_ass["cve_id"].nunique()),
                "n_repos": int(df_ass["repo"].nunique()),
            },
        },
        "inference_config": {
            "cv_folds": 5,
            "n_boot": int(a.n_boot),
            "n_perm_placebo": int(a.n_perm),
            "bootstrap_p_sidedness": "two_sided_locked",
            "multiple_testing": "holm_bonferroni",
            "seed": int(a.seed),
        },
        "confirmatory_gate_counts": {
            "total_primary_cells": n_primary_cells,
            "e5_vs_e3_cve_ci_favorable": n_e5_beats_e3_ci,
            "e5_vs_e3_holm_family_sig": n_e5_beats_e3_holm,
            "e5_vs_e6_holm_family_sig": n_e5_beats_e6_holm,
            "cells_passing_both_preregistered_criteria": int(len(passed_strict)),
            "passed_cells": passed_strict[["branch", "target", "family", "eval_role"]].to_dict(orient="records"),
        },
    }

    prov = build_provenance_record(
        script="scripts/run_reliability_study.py",
        repo_root=repo_root,
        manifest_version=manifest["manifest_version"],
        split_manifest_path=Path(P["splits_dir"]) / "split_manifest.json",
        inputs=input_paths,
        outputs={
            "reliability_study_metrics_csv": m_ev,
            "reliability_study_comparisons_csv": c_ev,
            "reliability_study_placebo_csv": p_ev,
        },
        seed=int(a.seed),
    )
    summary_payload["provenance"] = prov

    s_ev = ev_dir / "reliability_study_summary.json"
    s_ev.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (exp_dir / s_ev.name).write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"\nIncremental Reliability Study COMPLETE in {summary_payload['runtime_seconds']:.2f}s!", flush=True)
    print(json.dumps(summary_payload["confirmatory_gate_counts"], indent=2), flush=True)
    print(f"saved -> {m_ev.name}, {c_ev.name}, {p_ev.name}, {s_ev.name}", flush=True)


if __name__ == "__main__":
    main()
