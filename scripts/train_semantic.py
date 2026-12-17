"""Train CodeBERT semantic detector on the frozen base_train split and export evaluation artifacts.

Protocol (test set stays locked; uses group-separated development roles):
  base_train      -> fit CodeBERT
  select          -> choose best epoch checkpoint (PR-AUC)
  calibrate_tune  -> choose operating threshold (best F1)
  pilot_assess    -> held-out development assessment metrics (never touched by fitting/tuning)
  test            -> never loaded for inference before final evaluation
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.data.split import assign_val_parts, exclude_locked
from evidencetrust.semantic.model import best_f1_threshold, eval_metrics, predict_batches, train_codebert
from evidencetrust.utils.cache import verify_frozen_manifest
from evidencetrust.utils.config import load_config, set_seed


def _subgroup_rows(frame: pd.DataFrame, thr: float, scope_name: str) -> list[dict]:
    rows = []
    for sub_name, sub in [
        ("all", frame),
        ("non_truncated", frame[~frame["truncated"]]),
        ("truncated", frame[frame["truncated"]]),
    ]:
        if len(sub) == 0:
            continue
        m = eval_metrics(sub["label"].to_numpy(), sub["prob_sem"].to_numpy(), threshold=thr)["all"]
        c = m["confusion"]
        n_err = c["fp"] + c["fn"]
        rows.append({
            "scope": scope_name,
            "subgroup": sub_name,
            "n": m["n"],
            "vul": m["vul"],
            "prevalence": round(m["vul"] / max(1, m["n"]), 4),
            "threshold": thr,
            "tp": c["tp"],
            "fp": c["fp"],
            "tn": c["tn"],
            "fn": c["fn"],
            "n_errors": n_err,
            "error_rate": round(n_err / max(1, m["n"]), 4),
            "pr_auc": m["pr_auc"],
            "roc_auc": m["roc_auc"],
            "mcc": m["mcc"],
            "f1": m["f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "brier": m["brier"],
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    sc = cfg["semantic"]
    set_seed(sc["seed"])
    epochs = int(a.epochs or sc["epochs"])
    bs = int(a.batch_size or sc["batch_size"])

    experiments_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))
    experiments_dir.mkdir(parents=True, exist_ok=True)

    df = exclude_locked(pd.read_parquet(P["semantic_inputs"]))
    meta = pd.read_parquet(P["clean"], columns=["uid", "cve_id", "commit", "repo"])
    df = df.merge(meta, on="uid", how="left", validate="one_to_one")

    # Strict manifest enforcement: refuse to train if frozen manifest or cohort file is missing/mismatched
    pilot_path = experiments_dir / "pilot_cohort.csv"
    manifest = verify_frozen_manifest(
        P["splits_dir"],
        required_files={
            "clean_parquet": P["clean"],
            "semantic_inputs_parquet": P["semantic_inputs"],
            "pilot_cohort_csv": pilot_path,
        },
    )
    pilot = pd.read_csv(pilot_path, usecols=["uid", "split", "label", "dev_role"])
    df = df.merge(pilot[["uid", "dev_role"]], on="uid", how="inner", validate="one_to_one")
    cohort_source = f"{pilot_path.name} ({manifest['manifest_version']})"

    assert not (df["split"] == "test").any(), "test rows must never enter semantic training"

    tr = df[df["dev_role"] == "base_train"].reset_index(drop=True)
    va_sel = df[df["dev_role"] == "select"].reset_index(drop=True)
    va_cal = df[df["dev_role"] == "calibrate_tune"].reset_index(drop=True)
    va_ass = df[df["dev_role"] == "pilot_assess"].reset_index(drop=True)
    print(
        f"training CodeBERT ({cohort_source}) on {len(tr)} base_train fns "
        f"(select={len(va_sel)}, calibrate_tune={len(va_cal)}, pilot_assess={len(va_ass)}, test locked)...",
        flush=True,
    )

    model, history = train_codebert(
        tr,
        va_sel,
        ckpt_path=P["semantic_ckpt"],
        model_name=sc["model"],
        max_tokens=sc["max_tokens"],
        batch_size=bs,
        lr=float(sc["lr"]),
        weight_decay=float(sc["weight_decay"]),
        epochs=epochs,
        patience=sc["patience"],
    )

    print("extracting semantic logits & 768-dim [CLS] embeddings for dev cohort only (test locked)...", flush=True)
    logits, probs, embs = predict_batches(
        model,
        [list(x) for x in df["input_ids"]],
        batch_size=bs * 2,
        max_tokens=sc["max_tokens"],
    )
    assert np.isfinite(logits).all(), "non-finite semantic logits detected"
    assert np.isfinite(embs).all(), "non-finite semantic embeddings detected"

    keep_cols = [
        c for c in [
            "uid", "split", "dev_role", "label", "n_tokens", "truncated",
            "d1_raw", "d1", "d1_call_complete", "d1_sink_complete", "d2", "d2_defuse", "n_sensitive_calls",
        ]
        if c in df.columns
    ]
    preds = df[keep_cols].copy()
    preds["logit_sem"] = logits
    preds["prob_sem"] = probs
    preds["sem_available"] = True

    # Also attach val_part for backward compatibility with analyse_semantic.py
    va_only = df[df["split"] == "val"].reset_index(drop=True)
    va_only["val_part"] = assign_val_parts(va_only, seed=cfg["split"]["seed"]).values
    preds = preds.merge(va_only[["uid", "val_part"]], on="uid", how="left", sort=False)
    assert (preds["uid"].to_numpy() == df["uid"].to_numpy()).all()
    assert not (preds["split"] == "test").any(), "test predictions must not be written before the final freeze"

    # Backward-compatible semantic.parquet + semantic_embs.npz
    sem_preds_path = Path(P["semantic_preds"])
    sem_preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(sem_preds_path, index=False)
    np.savez_compressed(
        sem_preds_path.with_name("semantic_embs.npz"),
        uid=preds["uid"].to_numpy(dtype=str),
        split=preds["split"].to_numpy(dtype=str),
        dev_role=preds["dev_role"].to_numpy(dtype=str),
        emb=embs.astype(np.float16),
    )

    # Export semantic training history, logits, embeddings, report, and truncation subgroups
    (experiments_dir / "train_history.json").write_text(
        json.dumps({"branch": "semantic", "cohort_source": cohort_source, "history": history}, indent=2),
        encoding="utf-8",
    )
    preds[["uid", "split", "dev_role", "label", "logit_sem", "prob_sem", "sem_available"]].to_parquet(
        experiments_dir / "semantic_logits.parquet", index=False
    )
    emb_df = pd.DataFrame({
        "uid": preds["uid"].to_numpy(),
        "split": preds["split"].to_numpy(),
        "dev_role": preds["dev_role"].to_numpy(),
        "sem_available": True,
        "emb": [row.astype(np.float32).tolist() for row in embs],
    })
    emb_df.to_parquet(experiments_dir / "semantic_embeddings.parquet", index=False)

    # Metrics: threshold chosen strictly on calibrate_tune; reported on pilot_assess & val_non_select
    cal = preds[preds["dev_role"] == "calibrate_tune"]
    ass = preds[preds["dev_role"] == "pilot_assess"]
    non_sel = preds[(preds["split"] == "val") & (preds["dev_role"] != "select")]
    sel = preds[preds["dev_role"] == "select"]
    thr = best_f1_threshold(cal["label"].to_numpy(), cal["prob_sem"].to_numpy())

    report = {
        "branch": "semantic",
        "cohort_source": cohort_source,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "config": {**sc, "epochs": epochs, "batch_size": bs},
        "protocol": "epoch chosen on dev_role='select'; threshold on 'calibrate_tune'; headline reported on 'pilot_assess'; test locked",
        "threshold_from_calibrate_tune": thr,
        "history": history,
        "dev_select": eval_metrics(sel["label"].to_numpy(), sel["prob_sem"].to_numpy(), truncated=sel["truncated"].to_numpy(), threshold=thr),
        "dev_calibrate_tune": eval_metrics(cal["label"].to_numpy(), cal["prob_sem"].to_numpy(), truncated=cal["truncated"].to_numpy(), threshold=thr),
        "dev_pilot_assess": eval_metrics(ass["label"].to_numpy(), ass["prob_sem"].to_numpy(), truncated=ass["truncated"].to_numpy(), threshold=thr),
        "dev_val_non_select": eval_metrics(non_sel["label"].to_numpy(), non_sel["prob_sem"].to_numpy(), truncated=non_sel["truncated"].to_numpy(), threshold=thr),
    }
    Path(P["semantic_report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(P["semantic_report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (experiments_dir / "semantic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Subgroup error breakdown by token truncation
    sub_rows = _subgroup_rows(ass, thr, "pilot_assess") + _subgroup_rows(non_sel, thr, "val_non_select")
    pd.DataFrame(sub_rows).to_csv(experiments_dir / "semantic_subgroups.csv", index=False)

    print(json.dumps(report["dev_pilot_assess"], indent=2), flush=True)
    print("saved ->", sem_preds_path, "and semantic experiment artifacts in", experiments_dir, flush=True)


if __name__ == "__main__":
    main()
