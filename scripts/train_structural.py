"""Train Multi-Relational R-GCN structural detector on the frozen base_train split and export evaluation artifacts.

Protocol (test set stays locked; uses group-separated development roles):
  base_train      -> fit MultiRelationalRGCN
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
from evidencetrust.semantic.model import best_f1_threshold, eval_metrics
from evidencetrust.structural.model import extract_graph_records, predict_batches, train_rgcn
from evidencetrust.utils.cache import verify_frozen_manifest
from evidencetrust.utils.config import load_config, set_seed
from evidencetrust.utils.provenance import build_provenance_record

KEEP_PRED_COLS = [
    "uid",
    "split",
    "dev_role",
    "label",
    "graph_missing",
    "graph_valid",
    "graph_state",
    "n_nodes_ref",
    "n_nodes_kept",
    "node_truncated",
    "n_edges_ref",
    "n_edges_kept",
    "n_critical_edges_ref",
    "n_critical_edges_kept",
    "d3_raw",
    "d3",
    "d3_sink",
    "d3_extract",
    "d3_convert",
    "d3_stmt_state",
    "d3_sink_stmt",
    "d3_sink_state",
    "d4",
    "d4_state",
    "d4_critical",
    "d4_critical_state",
    "n_unmapped_sinks",
]


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--hidden-dim", type=int, default=None)
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="override random seed for multi-seed reproducibility")
    ap.add_argument("--run-tag", default="", help="optional subfolder tag under experiments/runs/ for multi-seed runs")
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    sc = cfg["structural"]
    seed = int(a.seed if a.seed is not None else sc["seed"])
    set_seed(seed)

    epochs = int(a.epochs or sc["epochs"])
    bs = int(a.batch_size or sc["batch_size"])
    hidden_dim = int(a.hidden_dim or sc["hidden_dim"])
    num_layers = int(a.num_layers or sc["num_layers"])
    dropout = float(a.dropout if a.dropout is not None else sc["dropout"])
    lr = float(a.lr or sc["lr"])
    weight_decay = float(sc["weight_decay"])
    patience = int(a.patience or sc["patience"])

    repo_root = Path(__file__).resolve().parents[1]
    base_experiments_dir = Path(P.get("experiments_dir", Path(cfg["drive_root"]) / "artifacts" / "experiments"))
    experiments_dir = base_experiments_dir / "runs" / a.run_tag if a.run_tag else base_experiments_dir
    experiments_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = (
        Path(P["structural_ckpt"]).with_name(f"rgcn_{a.run_tag}.pt")
        if a.run_tag
        else Path(P["structural_ckpt"])
    )

    df = exclude_locked(pd.read_parquet(P["structural_inputs"]))
    meta = pd.read_parquet(P["clean"], columns=["uid", "cve_id", "commit", "repo"])
    df = df.merge(meta, on="uid", how="left", validate="one_to_one")

    # Strict manifest enforcement: refuse to train if frozen manifest or cohort file is missing/mismatched
    pilot_path = base_experiments_dir / "pilot_cohort.csv"
    manifest = verify_frozen_manifest(
        P["splits_dir"],
        required_files={
            "clean_parquet": P["clean"],
            "structural_inputs_parquet": P["structural_inputs"],
            "pilot_cohort_csv": pilot_path,
        },
    )
    pilot = pd.read_csv(pilot_path, usecols=["uid", "split", "label", "dev_role"])
    df = df.merge(pilot[["uid", "dev_role"]], on="uid", how="inner", validate="one_to_one")
    cohort_source = f"{pilot_path.name} ({manifest['manifest_version']})"

    assert not (df["split"] == "test").any(), "test rows must never enter structural training"

    tr = df[(df["dev_role"] == "base_train") & (df["graph_valid"])].reset_index(drop=True)
    va_sel = df[(df["dev_role"] == "select") & (df["graph_valid"])].reset_index(drop=True)
    va_cal = df[df["dev_role"] == "calibrate_tune"].reset_index(drop=True)
    va_ass = df[df["dev_role"] == "pilot_assess"].reset_index(drop=True)
    print(
        f"training MultiRelationalRGCN ({cohort_source}, hidden={hidden_dim}, layers={num_layers}, dropout={dropout}) "
        f"on {len(tr)} valid base_train graphs (select={len(va_sel)}, calibrate_tune={len(va_cal)}, pilot_assess={len(va_ass)}, test locked)...",
        flush=True,
    )

    model, history = train_rgcn(
        tr,
        va_sel,
        ckpt_path=str(ckpt_path),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        batch_size=bs,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        patience=patience,
        seed=seed,
    )

    print("extracting structural logits & 128-dim graph embeddings for dev cohort only (test locked)...", flush=True)
    all_records = extract_graph_records(df)
    logits, probs, embs = predict_batches(model, all_records, batch_size=bs * 2)
    assert np.isfinite(logits).all(), "non-finite structural logits detected"
    assert np.isfinite(embs).all(), "non-finite structural embeddings detected"

    keep_cols = [c for c in KEEP_PRED_COLS if c in df.columns]
    preds = df[keep_cols].copy()
    preds["str_available"] = preds["graph_valid"].astype(bool)
    preds["logit_str"] = np.where(preds["str_available"], logits, np.nan).astype(np.float32)
    preds["prob_str"] = np.where(preds["str_available"], probs, np.nan).astype(np.float32)

    va_only = df[df["split"] == "val"].reset_index(drop=True)
    va_only["val_part"] = assign_val_parts(va_only, seed=cfg["split"]["seed"]).values
    preds = preds.merge(va_only[["uid", "val_part"]], on="uid", how="left", sort=False)
    assert (preds["uid"].to_numpy() == df["uid"].to_numpy()).all(), "uid order mismatch between preds and embeddings"
    assert not (preds["split"] == "test").any(), "test predictions must not be written before the final freeze"

    # Backward-compatible primary structural.parquet + structural_embs.npz (skipped for tagged secondary seed runs)
    preds_path = Path(P["structural_preds"])
    emb_npz = preds_path.with_name("structural_embs.npz")
    if not a.run_tag:
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(preds_path, index=False)
        np.savez_compressed(
            emb_npz,
            uid=preds["uid"].to_numpy(dtype=str),
            split=preds["split"].to_numpy(dtype=str),
            dev_role=preds["dev_role"].to_numpy(dtype=str),
            str_available=preds["str_available"].to_numpy(dtype=bool),
            emb=embs.astype(np.float16),
        )

    # Export structural training history, logits, embeddings, and evaluation report
    logits_path = experiments_dir / "structural_logits.parquet"
    preds[["uid", "split", "dev_role", "label", "graph_valid", "str_available", "logit_str", "prob_str"]].to_parquet(
        logits_path, index=False
    )
    emb_df = pd.DataFrame({
        "uid": preds["uid"].to_numpy(),
        "split": preds["split"].to_numpy(),
        "dev_role": preds["dev_role"].to_numpy(),
        "str_available": preds["str_available"].to_numpy(dtype=bool),
        "emb": [row.astype(np.float32).tolist() if ok else None for row, ok in zip(embs, preds["str_available"])],
    })
    emb_parquet_path = experiments_dir / "structural_embeddings.parquet"
    emb_df.to_parquet(emb_parquet_path, index=False)

    prov = build_provenance_record(
        script="scripts/train_structural.py",
        repo_root=repo_root,
        manifest_version=manifest["manifest_version"],
        split_manifest_path=Path(P["splits_dir"]) / "split_manifest.json",
        inputs={
            "clean_parquet": P["clean"],
            "structural_inputs_parquet": P["structural_inputs"],
            "pilot_cohort_csv": pilot_path,
        },
        outputs={
            "structural_checkpoint": ckpt_path,
            "structural_logits_parquet": logits_path,
            "structural_embeddings_parquet": emb_parquet_path,
        },
        seed=seed,
        extra={"run_tag": a.run_tag or "primary"},
    )

    (experiments_dir / "training_history.json").write_text(
        json.dumps({"branch": "structural", "cohort_source": cohort_source, "seed": seed, "history": history, "provenance": prov}, indent=2),
        encoding="utf-8",
    )

    # Metrics on available graphs: threshold chosen on calibrate_tune; reported on pilot_assess & val_non_select
    avail = preds[preds["str_available"]]
    cal = avail[avail["dev_role"] == "calibrate_tune"]
    ass = avail[avail["dev_role"] == "pilot_assess"]
    non_sel = avail[(avail["split"] == "val") & (avail["dev_role"] != "select")]
    sel = avail[avail["dev_role"] == "select"]
    thr = best_f1_threshold(cal["label"].to_numpy(), cal["prob_str"].to_numpy())

    report = {
        "branch": "structural",
        "cohort_source": cohort_source,
        "seed": seed,
        "run_tag": a.run_tag or "primary",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "config": {
            **sc,
            "epochs": epochs,
            "batch_size": bs,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "patience": patience,
            "seed": seed,
            "bidirectional": True,
        },
        "protocol": "epoch chosen on dev_role='select'; threshold on 'calibrate_tune'; headline reported on 'pilot_assess'; test locked",
        "threshold_from_calibrate_tune": thr,
        "history": history,
        "dev_select": eval_metrics(sel["label"].to_numpy(), sel["prob_str"].to_numpy(), truncated=sel["node_truncated"].to_numpy(), threshold=thr),
        "dev_calibrate_tune": eval_metrics(cal["label"].to_numpy(), cal["prob_str"].to_numpy(), truncated=cal["node_truncated"].to_numpy(), threshold=thr),
        "dev_pilot_assess": eval_metrics(ass["label"].to_numpy(), ass["prob_str"].to_numpy(), truncated=ass["node_truncated"].to_numpy(), threshold=thr),
        "dev_val_non_select": eval_metrics(non_sel["label"].to_numpy(), non_sel["prob_str"].to_numpy(), truncated=non_sel["node_truncated"].to_numpy(), threshold=thr),
        "provenance": prov,
    }

    if not a.run_tag:
        rep_path = Path(P["structural_report"])
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (experiments_dir / "structural_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["dev_pilot_assess"], indent=2), flush=True)
    print("saved ->", preds_path, ",", emb_npz, "and structural experiment artifacts in", experiments_dir, flush=True)


if __name__ == "__main__":
    main()
