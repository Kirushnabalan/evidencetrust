"""Multi-relational R-GCN vulnerability detector over bounded Joern CPG graphs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from evidencetrust.diagnostics.structural import compute_structural_diagnostics
from evidencetrust.semantic.model import best_f1_threshold, eval_metrics
from evidencetrust.structural.cpg import (
    LABEL_TO_ID,
    MAX_NODES,
    NODE_LABELS,
    REL_TYPES,
    TOKEN_BUCKETS,
    convert_joern_dict,
    load_joern_graph,
)

NUM_NODE_TYPES = len(NODE_LABELS)
NUM_RELATIONS = len(REL_TYPES)
UNKNOWN_LABEL_ID = LABEL_TO_ID["UNKNOWN"]


def _as_int_list(vals) -> list[int]:
    if vals is None:
        return []
    return [int(x) for x in vals]


def _as_float_list(vals) -> list[float]:
    if vals is None:
        return []
    return [float(x) for x in vals]


def extract_graph_records(df) -> list[dict[str, np.ndarray]]:
    """Pre-convert a structural_inputs DataFrame into compact NumPy graph dicts for fast epoch iteration."""
    records: list[dict[str, np.ndarray]] = []
    cols = ("node_type_ids", "node_token_hash", "node_is_sink", "node_rel_line", "edge_src", "edge_dst", "edge_rel")
    for nt, th, ns, rl, es, ed, er in zip(*(df[c].tolist() for c in cols)):
        n_nodes = len(nt) if nt is not None else 0
        if n_nodes == 0:
            records.append({
                "node_type_ids": np.array([UNKNOWN_LABEL_ID], dtype=np.int64),
                "node_token_hash": np.array([0], dtype=np.int64),
                "node_is_sink": np.array([0.0], dtype=np.float32),
                "node_rel_line": np.array([0.0], dtype=np.float32),
                "edge_src": np.empty(0, dtype=np.int64),
                "edge_dst": np.empty(0, dtype=np.int64),
                "edge_rel": np.empty(0, dtype=np.int64),
            })
            continue
        records.append({
            "node_type_ids": np.clip(np.asarray(nt, dtype=np.int64), 0, NUM_NODE_TYPES - 1),
            "node_token_hash": np.clip(np.asarray(th, dtype=np.int64), 0, TOKEN_BUCKETS - 1),
            "node_is_sink": np.asarray(ns, dtype=np.float32),
            "node_rel_line": np.asarray(rl, dtype=np.float32),
            "edge_src": np.asarray(es, dtype=np.int64) if es is not None and len(es) else np.empty(0, dtype=np.int64),
            "edge_dst": np.asarray(ed, dtype=np.int64) if ed is not None and len(ed) else np.empty(0, dtype=np.int64),
            "edge_rel": np.asarray(er, dtype=np.int64) if er is not None and len(er) else np.empty(0, dtype=np.int64),
        })
    return records


def collate_graphs(records: Sequence[Mapping]) -> dict[str, np.ndarray]:
    """Pack a batch of variable-size CPG graphs into a disjoint-union batch (NumPy arrays).

    Handles empty edge sets and defensively guards 0-node inputs by inserting one UNKNOWN node.
    """
    node_types_list: list[np.ndarray] = []
    token_hash_list: list[np.ndarray] = []
    is_sink_list: list[np.ndarray] = []
    rel_line_list: list[np.ndarray] = []
    graph_idx_list: list[np.ndarray] = []
    graph_sizes: list[int] = []

    edge_src_list: list[np.ndarray] = []
    edge_dst_list: list[np.ndarray] = []
    edge_rel_list: list[np.ndarray] = []

    offset = 0
    for g_idx, rec in enumerate(records):
        nt = np.asarray(rec.get("node_type_ids", ()), dtype=np.int64)
        n_nodes = int(len(nt))
        if n_nodes == 0:
            nt = np.array([UNKNOWN_LABEL_ID], dtype=np.int64)
            th = np.array([0], dtype=np.int64)
            ns = np.array([0.0], dtype=np.float32)
            rl = np.array([0.0], dtype=np.float32)
            es = np.empty(0, dtype=np.int64)
            ed = np.empty(0, dtype=np.int64)
            er = np.empty(0, dtype=np.int64)
            n_nodes = 1
        else:
            nt = np.clip(nt, 0, NUM_NODE_TYPES - 1)
            th = np.clip(np.asarray(rec.get("node_token_hash", np.zeros(n_nodes)), dtype=np.int64), 0, TOKEN_BUCKETS - 1)
            ns = np.asarray(rec.get("node_is_sink", np.zeros(n_nodes)), dtype=np.float32)
            rl = np.asarray(rec.get("node_rel_line", np.zeros(n_nodes)), dtype=np.float32)
            es = np.asarray(rec.get("edge_src", ()), dtype=np.int64)
            ed = np.asarray(rec.get("edge_dst", ()), dtype=np.int64)
            er = np.asarray(rec.get("edge_rel", ()), dtype=np.int64)
            if len(es):
                valid = (es >= 0) & (es < n_nodes) & (ed >= 0) & (ed < n_nodes) & (er >= 0) & (er < NUM_RELATIONS)
                es = es[valid] + offset
                ed = ed[valid] + offset
                er = er[valid]

        node_types_list.append(nt)
        token_hash_list.append(th)
        is_sink_list.append(ns)
        rel_line_list.append(rl)
        graph_idx_list.append(np.full(n_nodes, g_idx, dtype=np.int64))
        graph_sizes.append(n_nodes)

        if len(es):
            edge_src_list.append(es)
            edge_dst_list.append(ed)
            edge_rel_list.append(er)

        offset += n_nodes

    if not graph_sizes:
        return {
            "node_type_ids": np.empty(0, dtype=np.int64),
            "node_token_hash": np.empty(0, dtype=np.int64),
            "node_scalar": np.empty((0, 2), dtype=np.float32),
            "edge_src": np.empty(0, dtype=np.int64),
            "edge_dst": np.empty(0, dtype=np.int64),
            "edge_rel": np.empty(0, dtype=np.int64),
            "graph_idx": np.empty(0, dtype=np.int64),
            "graph_sizes": np.empty(0, dtype=np.int64),
            "num_graphs": 0,
        }

    is_sink_cat = np.concatenate(is_sink_list, axis=0)
    rel_line_cat = np.concatenate(rel_line_list, axis=0)
    node_scalar = np.stack([is_sink_cat, rel_line_cat], axis=-1).astype(np.float32)

    return {
        "node_type_ids": np.concatenate(node_types_list, axis=0),
        "node_token_hash": np.concatenate(token_hash_list, axis=0),
        "node_scalar": node_scalar,
        "edge_src": np.concatenate(edge_src_list, axis=0) if edge_src_list else np.empty(0, dtype=np.int64),
        "edge_dst": np.concatenate(edge_dst_list, axis=0) if edge_dst_list else np.empty(0, dtype=np.int64),
        "edge_rel": np.concatenate(edge_rel_list, axis=0) if edge_rel_list else np.empty(0, dtype=np.int64),
        "graph_idx": np.concatenate(graph_idx_list, axis=0),
        "graph_sizes": np.asarray(graph_sizes, dtype=np.int64),
        "num_graphs": len(graph_sizes),
    }


def build_rgcn_model(
    num_node_types: int = NUM_NODE_TYPES,
    token_buckets: int = TOKEN_BUCKETS,
    num_relations: int = NUM_RELATIONS,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.2,
    bidirectional: bool = True,
):
    """Build a pure-PyTorch multi-relational R-GCN vulnerability classifier."""
    import torch
    import torch.nn as nn

    class RelationalConvLayer(nn.Module):
        """Schlichtkrull-style per-relation degree-normalized message passing + residual LayerNorm."""

        def __init__(self, dim: int, n_directed_rels: int, drop: float):
            super().__init__()
            self.n_directed_rels = n_directed_rels
            self.self_lin = nn.Linear(dim, dim)
            self.rel_lins = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_directed_rels)])
            self.norm = nn.LayerNorm(dim)
            self.act = nn.GELU()
            self.drop = nn.Dropout(drop)

        def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
            out = self.self_lin(h)
            if src.numel() > 0:
                n_nodes = h.size(0)
                for r in range(self.n_directed_rels):
                    mask = rel == r
                    if not mask.any():
                        continue
                    s_r = src[mask]
                    d_r = dst[mask]
                    msg = self.rel_lins[r](h.index_select(0, s_r))
                    agg = torch.zeros_like(out)
                    agg.index_add_(0, d_r, msg.to(agg.dtype))
                    deg = torch.zeros(n_nodes, device=h.device, dtype=out.dtype)
                    deg.index_add_(0, d_r, torch.ones(d_r.size(0), device=h.device, dtype=out.dtype))
                    out = out + agg / deg.clamp(min=1.0).unsqueeze(-1)
            return self.norm(h + self.drop(self.act(out)))

    class MultiRelationalRGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_config = {
                "num_node_types": int(num_node_types),
                "token_buckets": int(token_buckets),
                "num_relations": int(num_relations),
                "hidden_dim": int(hidden_dim),
                "num_layers": int(num_layers),
                "dropout": float(dropout),
                "bidirectional": bool(bidirectional),
            }
            self.num_relations = num_relations
            self.bidirectional = bidirectional
            n_dir_rels = num_relations * 2 if bidirectional else num_relations

            type_dim = 32
            tok_dim = 64
            self.type_emb = nn.Embedding(num_node_types, type_dim)
            self.tok_emb = nn.Embedding(token_buckets, tok_dim, padding_idx=0)
            self.in_proj = nn.Sequential(
                nn.Linear(type_dim + tok_dim + 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.layers = nn.ModuleList([
                RelationalConvLayer(hidden_dim, n_dir_rels, dropout) for _ in range(num_layers)
            ])
            self.attn_gate = nn.Linear(hidden_dim, 1)
            self.readout = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Linear(hidden_dim, 1)

        def forward(
            self,
            node_type_ids: torch.Tensor,
            node_token_hash: torch.Tensor,
            node_scalar: torch.Tensor,
            edge_src: torch.Tensor,
            edge_dst: torch.Tensor,
            edge_rel: torch.Tensor,
            graph_idx: torch.Tensor,
            graph_sizes: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = torch.cat([self.type_emb(node_type_ids), self.tok_emb(node_token_hash), node_scalar], dim=-1)
            h = self.in_proj(x)

            if self.bidirectional and edge_src.numel() > 0:
                src = torch.cat([edge_src, edge_dst], dim=0)
                dst = torch.cat([edge_dst, edge_src], dim=0)
                rel = torch.cat([edge_rel, edge_rel + self.num_relations], dim=0)
            else:
                src, dst, rel = edge_src, edge_dst, edge_rel

            for layer in self.layers:
                h = layer(h, src, dst, rel)

            num_graphs = int(graph_sizes.size(0))
            # Mean pool across nodes in each graph
            mean_pool = torch.zeros((num_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
            mean_pool.index_add_(0, graph_idx, h)
            mean_pool = mean_pool / graph_sizes.to(h.dtype).clamp(min=1.0).unsqueeze(-1)

            # Bounded attention pool across nodes in each graph (numerically stable without scatter_reduce)
            attn_score = torch.tanh(self.attn_gate(h).squeeze(-1)) * 5.0
            attn_exp = torch.exp(attn_score)
            attn_denom = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
            attn_denom.index_add_(0, graph_idx, attn_exp.to(h.dtype))
            alpha = attn_exp.to(h.dtype) / attn_denom.index_select(0, graph_idx).clamp(min=1e-8)

            attn_pool = torch.zeros((num_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
            attn_pool.index_add_(0, graph_idx, h * alpha.unsqueeze(-1))

            graph_emb = self.readout(torch.cat([mean_pool, attn_pool], dim=-1))
            logit = self.head(graph_emb).squeeze(-1)
            return logit, graph_emb

    return MultiRelationalRGCN()


def _batch_to_tensors(batch: dict[str, np.ndarray], device):
    import torch

    return (
        torch.from_numpy(batch["node_type_ids"]).to(device),
        torch.from_numpy(batch["node_token_hash"]).to(device),
        torch.from_numpy(batch["node_scalar"]).to(device),
        torch.from_numpy(batch["edge_src"]).to(device),
        torch.from_numpy(batch["edge_dst"]).to(device),
        torch.from_numpy(batch["edge_rel"]).to(device),
        torch.from_numpy(batch["graph_idx"]).to(device),
        torch.from_numpy(batch["graph_sizes"]).to(device),
    )


def save_checkpoint(model, ckpt_path: str | Path) -> None:
    import torch

    p = Path(ckpt_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "model_config": getattr(model, "model_config", {}),
    }
    torch.save(payload, p)


def load_trained_rgcn(ckpt_path: str | Path, device: str | None = None, **override_kwargs):
    """Load a trained MultiRelationalRGCN checkpoint (supports wrapped dict or raw state_dict)."""
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    raw = torch.load(ckpt_path, map_location=dev, weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw:
        cfg = {**raw.get("model_config", {}), **override_kwargs}
        state_dict = raw["state_dict"]
    else:
        cfg = dict(override_kwargs)
        state_dict = raw
    model = build_rgcn_model(**cfg).to(dev)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_batches(
    model,
    records: Sequence[Mapping],
    batch_size: int = 128,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(logits, probs, graph_embeddings)` for a sequence of CPG graph dicts."""
    import torch

    if len(records) == 0:
        hidden_dim = getattr(model, "model_config", {}).get("hidden_dim", 128)
        return (
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty((0, hidden_dim), dtype=np.float32),
        )

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    logits_all, embs_all = [], []
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            batch = collate_graphs(records[i:i + batch_size])
            tensors = _batch_to_tensors(batch, dev)
            logits, emb = model(*tensors)
            logits_all.append(np.atleast_1d(logits.detach().cpu().numpy()))
            embs_all.append(emb.detach().cpu().numpy())

    logits_arr = np.concatenate(logits_all, axis=0).astype(np.float32)
    probs_arr = (1.0 / (1.0 + np.exp(-np.clip(logits_arr, -20.0, 20.0)))).astype(np.float32)
    embs_arr = np.concatenate(embs_all, axis=0).astype(np.float32)
    return logits_arr, probs_arr, embs_arr


def predict_one_graph(
    code: str,
    joern_source: dict | str | Path | None,
    model=None,
    max_nodes: int = MAX_NODES,
    device: str | None = None,
) -> dict:
    """Single-function structural prediction + D3/D4 diagnostics for live inference & audit UI.

    Accepts either an in-memory Joern dict (`nodes`, `edges`) or a path to a Joern JSON file.
    If `model` is None, returns structural diagnostics only (runs without PyTorch).
    """
    if isinstance(joern_source, dict):
        rec = convert_joern_dict(joern_source, code=code, max_nodes=max_nodes)
    else:
        rec = load_joern_graph(joern_source, code=code, max_nodes=max_nodes)

    diag = compute_structural_diagnostics(rec)
    logit_val, prob_val = None, None
    if model is not None:
        logits, probs, _ = predict_batches(model, [rec], batch_size=1, device=device)
        logit_val = round(float(logits[0]), 6)
        prob_val = round(float(probs[0]), 6)

    return {
        "prob_str": prob_val,
        "logit_str": logit_val,
        "graph_missing": bool(diag["graph_missing"]),
        "graph_valid": bool(diag["graph_valid"]),
        "graph_state": str(diag["graph_state"]),
        "node_truncated": bool(diag["node_truncated"]),
        "n_nodes_ref": int(diag["n_nodes_ref"]),
        "n_nodes_kept": int(diag["n_nodes_kept"]),
        "n_edges_ref": int(diag["n_edges_ref"]),
        "n_edges_kept": int(diag["n_edges_kept"]),
        "d3_raw": float(diag["d3_raw"]),
        "d3": float(diag["d3"]),
        "d3_sink": float(diag["d3_sink"]),
        "d3_extract": diag["d3_extract"],
        "d3_convert": diag["d3_convert"],
        "d3_stmt_state": str(diag["d3_stmt_state"]),
        "d3_sink_stmt": diag["d3_sink_stmt"],
        "d3_sink_state": str(diag["d3_sink_state"]),
        "d4": float(diag["d4"]),
        "d4_state": str(diag["d4_state"]),
        "d4_critical": diag["d4_critical"],
        "d4_critical_state": str(diag["d4_critical_state"]),
        "n_unmapped_sinks": int(diag["n_unmapped_sinks"]),
    }


def train_rgcn(
    train_df,
    val_df,
    ckpt_path: str | Path,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.2,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
) -> tuple[object, list[dict]]:
    """Train MultiRelationalRGCN on train_df, selecting best checkpoint by val_df PR-AUC."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_rgcn_model(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=True,
    ).to(dev)

    tr_records = extract_graph_records(train_df)
    va_records = extract_graph_records(val_df)
    y_tr = train_df["label"].to_numpy(dtype=np.float32)
    y_va = val_df["label"].to_numpy(dtype=int)
    trunc_va = val_df["node_truncated"].to_numpy(dtype=bool)

    n_pos = max(1.0, float(y_tr.sum()))
    pos_weight = torch.tensor([min(15.0, float(len(y_tr) - n_pos) / n_pos)], device=dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best_ap, wait, history = -1.0, 0, []
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_records))
        total_loss, steps = 0.0, 0

        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            batch = collate_graphs([tr_records[k] for k in idx])
            tensors = _batch_to_tensors(batch, dev)
            yb = torch.from_numpy(y_tr[idx]).to(dev)

            opt.zero_grad()
            logits, _ = model(*tensors)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        _, val_probs, _ = predict_batches(model, va_records, batch_size=batch_size * 2, device=str(dev))
        m = eval_metrics(y_va, val_probs, truncated=trunc_va)
        ap = m["all"]["pr_auc"]
        row = {
            "epoch": ep,
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "train_loss": round(total_loss / max(1, steps), 4),
            **m,
        }
        history.append(row)
        print(
            f"epoch {ep:02d}/{epochs}  loss={row['train_loss']:.4f}  "
            f"val_pr_auc={ap:.4f}  val_roc_auc={m['all']['roc_auc']:.4f}  val_f1={m['all']['f1']:.4f}",
            flush=True,
        )

        if ap > best_ap:
            best_ap, wait = ap, 0
            save_checkpoint(model, ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"early stopping at epoch {ep} (best val PR-AUC = {best_ap:.4f})", flush=True)
                break

    model = load_trained_rgcn(ckpt_path, device=str(dev))
    return model, history
