"""Extract frozen CodeBERT [CLS] embeddings for train + val only (test locked).

Saves `artifacts/preds/semantic_embs.npz` (float16, ~50 MB) alongside `semantic.parquet`
so downstream multimodal fusion baselines (CodeBERT [CLS] + R-GCN graph embeddings) can train
without re-running CodeBERT.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evidencetrust.data.split import exclude_locked
from evidencetrust.semantic.model import load_trained_model, predict_batches
from evidencetrust.utils.config import load_config


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()

    cfg = load_config(a.config, a.drive_root)
    P = cfg["abs"]
    sc = cfg["semantic"]

    df = exclude_locked(pd.read_parquet(P["semantic_inputs"], columns=["uid", "split", "input_ids"]))
    assert not (df.split == "test").any(), "test embeddings must not be extracted before final freeze"
    print(f"Loading frozen CodeBERT checkpoint {P['semantic_ckpt']} for {len(df)} dev functions...", flush=True)

    model = load_trained_model(P["semantic_ckpt"], model_name=sc["model"])
    _, probs, embs = predict_batches(
        model,
        [list(x) for x in df["input_ids"]],
        batch_size=a.batch_size,
        max_tokens=sc["max_tokens"],
    )

    sem_preds_path = Path(P["semantic_preds"])
    if sem_preds_path.exists():
        saved = exclude_locked(pd.read_parquet(sem_preds_path, columns=["uid", "split", "prob_sem"]))
        merged = df[["uid"]].merge(saved[["uid", "prob_sem"]], on="uid", how="inner", validate="one_to_one")
        max_diff = float(np.abs(probs - merged["prob_sem"].to_numpy()).max()) if len(merged) == len(df) else -1.0
        print(f"Alignment check vs semantic.parquet: n={len(merged)}, max |prob diff|={max_diff:.6f}", flush=True)

    emb_path = sem_preds_path.with_name("semantic_embs.npz")
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        emb_path,
        uid=df["uid"].to_numpy(dtype=str),
        split=df["split"].to_numpy(dtype=str),
        emb=embs.astype(np.float16),
    )
    print(f"saved -> {emb_path} (shape={embs.shape}, runtime={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
