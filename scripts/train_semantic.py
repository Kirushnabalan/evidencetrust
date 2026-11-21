"""Train CodeBERT semantic detector on the frozen train split and save predictions + report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evidencetrust.semantic.model import eval_metrics, predict_batches, train_codebert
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

    df = pd.read_parquet(P["semantic_inputs"])
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    print(f"training CodeBERT on {len(tr)} train fns (val={len(va)}, test locked)...")

    model, history = train_codebert(
        tr, va, ckpt_path=P["semantic_ckpt"], model_name=sc["model"],
        max_tokens=sc["max_tokens"], batch_size=bs, lr=float(sc["lr"]),
        weight_decay=float(sc["weight_decay"]), epochs=epochs, patience=sc["patience"],
    )

    print("extracting predictions for all splits...")
    logits, probs, _ = predict_batches(model, [list(x) for x in df["input_ids"]], batch_size=bs * 2, max_tokens=sc["max_tokens"])
    preds = df[["uid", "split", "label", "n_tokens", "truncated", "d1_raw", "d1", "d2", "n_sensitive_calls"]].copy()
    preds["logit_sem"] = logits
    preds["prob_sem"] = probs

    Path(P["semantic_preds"]).parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(P["semantic_preds"], index=False)

    val_p = preds[preds.split == "val"]
    val_eval = eval_metrics(val_p["label"].to_numpy(), val_p["prob_sem"].to_numpy(), truncated=val_p["truncated"].to_numpy())
    report = {"config": {**sc, "epochs": epochs, "batch_size": bs}, "history": history, "val": val_eval}

    Path(P["semantic_report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(P["semantic_report"]).write_text(json.dumps(report, indent=2))
    print(json.dumps(val_eval, indent=2))
    print("saved ->", P["semantic_preds"], "and", P["semantic_report"])


if __name__ == "__main__":
    main()
