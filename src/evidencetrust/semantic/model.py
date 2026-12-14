"""CodeBERT semantic vulnerability detector (512-token window)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from evidencetrust.semantic.tokenize import CODEBERT, MAX_TOKENS, encode_one, get_tokenizer

CLS_ID, PAD_ID, SEP_ID = 0, 1, 2  # RoBERTa / CodeBERT special token IDs


def pad_batch(id_lists: list[list[int]], max_tokens: int = MAX_TOKENS) -> tuple[np.ndarray, np.ndarray]:
    """Wrap truncated token IDs with [CLS]=0 and [SEP]=2 and right-pad with [PAD]=1 to <= 512."""
    seqs = [[CLS_ID] + list(ids[:max_tokens]) + [SEP_ID] for ids in id_lists]
    width = max((len(s) for s in seqs), default=2)
    input_ids = np.full((len(seqs), width), PAD_ID, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for i, s in enumerate(seqs):
        input_ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    return input_ids, mask


def best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    # 0.01 floor: with pos_weight≈15 the best threshold can sit well below 0.05
    for t in np.linspace(0.01, 0.90, 90):
        f1 = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = float(f1), float(t)
    return round(best_t, 4)


def _metrics_block(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    has_both = len(np.unique(y)) > 1
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    mcc = float(matthews_corrcoef(y, pred)) if (has_both and len(np.unique(pred)) > 1) else 0.0
    return {
        "n": int(len(y)),
        "vul": int(y.sum()),
        "pr_auc": round(float(average_precision_score(y, p)), 4) if has_both else 0.0,
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if has_both else 0.5,
        "mcc": round(mcc, 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y, np.clip(p, 0.0, 1.0))), 4),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def eval_metrics(y_true: np.ndarray, probs: np.ndarray, truncated: np.ndarray | None = None,
                 threshold: float | None = None) -> dict:
    """Compute overall metrics and separate breakdown on non-truncated vs truncated (>510 tokens) functions."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    thr = best_f1_threshold(y_true, probs) if threshold is None else float(threshold)
    out = {"threshold": thr, "all": _metrics_block(y_true, probs, thr)}
    if truncated is not None:
        tr = np.asarray(truncated, dtype=bool)
        if (~tr).any():
            out["non_truncated"] = _metrics_block(y_true[~tr], probs[~tr], thr)
        if tr.any():
            out["truncated"] = _metrics_block(y_true[tr], probs[tr], thr)
    return out


def build_model(model_name: str = CODEBERT, dropout: float = 0.1):
    import torch.nn as nn
    from transformers import AutoModel

    class CodeBERTDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            hidden = self.encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls = out.last_hidden_state[:, 0, :]
            logit = self.head(self.drop(cls)).squeeze(-1)
            return logit, cls

    return CodeBERTDetector()


def load_trained_model(ckpt_path: str | Path, model_name: str = CODEBERT, device: str | None = None):
    import torch
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(model_name).to(dev)
    model.load_state_dict(torch.load(ckpt_path, map_location=dev))
    model.eval()
    return model


def predict_batches(model, id_lists: list[list[int]], batch_size: int = 32,
                    max_tokens: int = MAX_TOKENS, device: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (logits, probs, cls_embeddings) for a list of token-id sequences."""
    import torch
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    logits_all, embs_all = [], []
    with torch.no_grad():
        for i in range(0, len(id_lists), batch_size):
            ids_np, mask_np = pad_batch(id_lists[i:i + batch_size], max_tokens)
            ids_t = torch.from_numpy(ids_np).to(dev)
            mask_t = torch.from_numpy(mask_np).to(dev)
            logits, cls = model(ids_t, mask_t)
            logits_all.append(np.atleast_1d(logits.detach().cpu().numpy()))
            embs_all.append(cls.detach().cpu().numpy())
    logits_arr = np.concatenate(logits_all, axis=0).astype(np.float32)
    probs_arr = (1.0 / (1.0 + np.exp(-np.clip(logits_arr, -20.0, 20.0)))).astype(np.float32)
    embs_arr = np.concatenate(embs_all, axis=0).astype(np.float32)
    return logits_arr, probs_arr, embs_arr


def predict_one(code: str, model=None, tokenizer=None, max_tokens: int = MAX_TOKENS,
                device: str | None = None) -> dict:
    """Single-function semantic prediction + D1/D2 diagnostics for the real-time pipeline & demo.

    Can accept a HuggingFace tokenizer (or pre-computed (offsets, ids) tuple for offline unit tests)
    and a trained model (if model is None, returns diagnostics only).
    """
    if isinstance(tokenizer, tuple) and len(tokenizer) == 2:
        offs, ids = tokenizer
    else:
        tok = tokenizer or get_tokenizer()
        enc = tok(code, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]

    diag = encode_one(code, offs, ids, max_tokens=max_tokens)
    logit_val, prob_val = None, None
    if model is not None:
        logits, probs, _ = predict_batches(model, [diag["input_ids"]], batch_size=1, max_tokens=max_tokens, device=device)
        logit_val = round(float(logits[0]), 6)
        prob_val = round(float(probs[0]), 6)

    return {
        "prob_sem": prob_val,
        "logit_sem": logit_val,
        "d1": diag["d1"],
        "d1_raw": diag["d1_raw"],
        "d2": diag["d2"],
        "truncated": diag["truncated"],
        "n_tokens": diag["n_tokens"],
        "n_visible_tokens": diag["n_visible_tokens"],
        "visible_char_end": diag["visible_char_end"],
        "visible_lines": diag["visible_lines"],
        "total_lines": diag["total_lines"],
        "n_sensitive_calls": diag["n_sensitive_calls"],
    }


def train_codebert(train_df, val_df, ckpt_path: str | Path, model_name: str = CODEBERT,
                   max_tokens: int = MAX_TOKENS, batch_size: int = 16, lr: float = 2e-5,
                   weight_decay: float = 0.01, epochs: int = 4, patience: int = 2) -> tuple[object, list[dict]]:
    """Fine-tune CodeBERT on train_df (selecting best checkpoint by validation PR-AUC)."""
    import torch
    import torch.nn as nn

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name).to(dev)

    y_tr = train_df["label"].to_numpy(dtype=np.float32)
    n_pos = max(1.0, float(y_tr.sum()))
    pos_weight = torch.tensor([min(15.0, float(len(y_tr) - n_pos) / n_pos)], device=dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = Path(ckpt_path); ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_ap, wait, history = -1.0, 0, []
    tr_ids = [list(x) for x in train_df["input_ids"]]
    va_ids = [list(x) for x in val_df["input_ids"]]
    y_va = val_df["label"].to_numpy(dtype=int)
    trunc_va = val_df["truncated"].to_numpy(dtype=bool)

    rng = np.random.default_rng(42)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_ids))
        total_loss, steps = 0.0, 0
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            ids_np, mask_np = pad_batch([tr_ids[k] for k in idx], max_tokens)
            ids_t = torch.from_numpy(ids_np).to(dev)
            mask_t = torch.from_numpy(mask_np).to(dev)
            yb = torch.from_numpy(y_tr[idx]).to(dev)

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(ids_t, mask_t)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item()); steps += 1

        _, val_probs, _ = predict_batches(model, va_ids, batch_size=batch_size * 2, max_tokens=max_tokens, device=str(dev))
        m = eval_metrics(y_va, val_probs, truncated=trunc_va)
        ap = m["all"]["pr_auc"]
        row = {"epoch": ep, "train_loss": round(total_loss / max(1, steps), 4), **m}
        history.append(row)
        print(f"epoch {ep}/{epochs}  loss={row['train_loss']}  val_pr_auc={ap}  val_f1={m['all']['f1']}")

        if ap > best_ap:
            best_ap, wait = ap, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"early stopping at epoch {ep} (best val PR-AUC = {best_ap})")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=dev))
    return model, history
