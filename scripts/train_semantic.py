"""Train CodeBERT semantic detector on the frozen train split and save predictions + report.

Protocol (test set stays locked):
  train          -> fit CodeBERT
  val / select   -> choose best epoch (PR-AUC) and decision threshold (best F1)
  val / report   -> report preliminary metrics with those choices fixed
  test           -> never loaded for inference before the final freeze
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evidencetrust.data.split import assign_val_parts, exclude_locked
from evidencetrust.semantic.model import best_f1_threshold, eval_metrics, predict_batches, train_codebert
from evidencetrust.utils.config import load_config, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root); P = cfg["abs"]; sc = cfg["semantic"]
    set_seed(sc["seed"])
    epochs = a.epochs or sc["epochs"]
    bs = a.batch_size or sc["batch_size"]

    df = exclude_locked(pd.read_parquet(P["semantic_inputs"]))
    meta = pd.read_parquet(P["clean"], columns=["uid", "cve_id", "commit", "repo"])
    df = df.merge(meta, on="uid", how="left", validate="one_to_one")

    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    va["val_part"] = assign_val_parts(va, seed=cfg["split"]["seed"]).values
    va_sel = va[va.val_part == "select"].reset_index(drop=True)
    va_rep = va[va.val_part == "report"].reset_index(drop=True)
    print(f"training CodeBERT on {len(tr)} train fns "
          f"(val select={len(va_sel)}, val report={len(va_rep)}, test locked)...")

    model, history = train_codebert(
        tr, va_sel, ckpt_path=P["semantic_ckpt"], model_name=sc["model"],
        max_tokens=sc["max_tokens"], batch_size=bs, lr=float(sc["lr"]),
        weight_decay=float(sc["weight_decay"]), epochs=epochs, patience=sc["patience"],
    )

    print("extracting predictions for train + val only (test locked)...")
    logits, probs, _ = predict_batches(model, [list(x) for x in df["input_ids"]], batch_size=bs * 2,
                                       max_tokens=sc["max_tokens"])
    preds = df[["uid", "split", "label", "n_tokens", "truncated", "d1_raw", "d1", "d2", "n_sensitive_calls"]].copy()
    preds["logit_sem"] = logits
    preds["prob_sem"] = probs
    preds = preds.merge(va[["uid", "val_part"]], on="uid", how="left")
    assert not (preds.split == "test").any(), "test predictions must not be written before the final freeze"

    Path(P["semantic_preds"]).parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(P["semantic_preds"], index=False)

    sel = preds[preds.val_part == "select"]
    rep = preds[preds.val_part == "report"]
    thr = best_f1_threshold(sel["label"].to_numpy(), sel["prob_sem"].to_numpy())
    report = {
        "config": {**sc, "epochs": epochs, "batch_size": bs},
        "protocol": "epoch + threshold chosen on val/select; metrics reported on val/report; test locked",
        "history": history,
        "val_select": eval_metrics(sel["label"].to_numpy(), sel["prob_sem"].to_numpy(),
                                   truncated=sel["truncated"].to_numpy(), threshold=thr),
        "val_report": eval_metrics(rep["label"].to_numpy(), rep["prob_sem"].to_numpy(),
                                   truncated=rep["truncated"].to_numpy(), threshold=thr),
    }

    Path(P["semantic_report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(P["semantic_report"]).write_text(json.dumps(report, indent=2))
    print(json.dumps(report["val_report"], indent=2))
    print("saved ->", P["semantic_preds"], "and", P["semantic_report"])


if __name__ == "__main__":
    main()
