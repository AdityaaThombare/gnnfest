"""Past-only temporal graph neural network for transaction-level AML scoring.

Accounts are graph nodes and transactions are directed, timestamped edges. A
transaction is scored from its own attributes and the source/destination account
memories built from earlier time blocks. Edges in the current hour are scored
before any of them update account memory, preventing within-block leakage.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EventBlock:
    """A same-hour, same-split transaction group, kept atomic during scoring."""

    start: int
    stop: int
    hour: int
    split: int  # 0=train, 1=validation, 2=test


@dataclass
class TemporalEvents:
    """Compact arrays for a chronologically sorted transaction multigraph."""

    tx_ids: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    continuous: np.ndarray
    categories: np.ndarray
    labels: np.ndarray
    split: np.ndarray
    blocks: List[EventBlock]
    account_count: int
    category_vocab: Dict[str, List[str]]
    continuous_columns: List[str]
    continuous_mean: List[float]
    continuous_std: List[float]
    split_stats: Dict[str, Dict[str, Any]]


def _fit_categories(df: pd.DataFrame, train_mask: np.ndarray) -> Tuple[np.ndarray, Dict[str, List[str]]]:
    """Use train-only vocabularies; category 0 is reserved for unseen values."""
    names = ["from_bank", "to_bank", "payment_currency", "receiving_currency", "payment_format"]
    encoded = np.empty((len(df), len(names)), dtype=np.int64)
    vocab: Dict[str, List[str]] = {}
    for column_idx, name in enumerate(names):
        values = df[name].astype(str)
        categories = pd.unique(values.iloc[np.flatnonzero(train_mask)]).tolist()
        categories = [str(value) for value in categories]
        lookup = {value: index + 1 for index, value in enumerate(categories)}
        encoded[:, column_idx] = values.map(lookup).fillna(0).to_numpy(dtype=np.int64)
        vocab[name] = categories
    return encoded, vocab


def build_temporal_events(
    df: pd.DataFrame,
    split_stats: Dict[str, Dict[str, Any]],
    extra_features: Optional[pd.DataFrame] = None,
) -> TemporalEvents:
    """Prepare node IDs and transaction edge features using train-only scaling."""
    if df.empty:
        raise ValueError("Cannot construct a transaction graph from an empty dataframe")
    required = {
        "sender_id", "receiver_id", "from_bank", "to_bank", "timestamp", "ts_sec",
        "amount_paid", "amount_received", "payment_currency", "receiving_currency",
        "payment_format", "label", "split", "tx_id",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Transaction dataframe is missing graph fields: {sorted(missing)}")

    train_mask = df["split"].to_numpy() == "train"
    if not train_mask.any():
        raise ValueError("The chronological training split is empty")

    # Factorize both endpoints with one vocabulary so a bank-account node has a
    # single identity regardless of whether it appears as sender or receiver.
    n = len(df)
    endpoints = pd.concat((df["sender_id"], df["receiver_id"]), ignore_index=True)
    endpoint_codes, endpoint_values = pd.factorize(endpoints, sort=False)
    del endpoints, endpoint_values
    src = endpoint_codes[:n].astype(np.int64, copy=True)
    dst = endpoint_codes[n:].astype(np.int64, copy=True)
    account_count = int(endpoint_codes.max()) + 1
    del endpoint_codes

    amount_paid = np.maximum(df["amount_paid"].to_numpy(dtype=np.float64), 0.0)
    amount_received = np.maximum(df["amount_received"].to_numpy(dtype=np.float64), 0.0)
    ratio = amount_received / np.maximum(amount_paid, 1e-6)
    ts = df["timestamp"]
    hour_of_day = ts.dt.hour.to_numpy(dtype=np.float32)
    day_of_week = ts.dt.day_of_week.to_numpy(dtype=np.float32)
    base_columns = [
        "log_amount_paid", "log_amount_received", "log_amount_ratio", "same_bank",
        "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    ]
    continuous_parts = [
        np.column_stack(
            (
                np.log1p(amount_paid),
                np.log1p(amount_received),
                np.log1p(np.clip(ratio, 0.0, 1000.0)),
                df["same_bank"].to_numpy(dtype=np.float32),
                np.sin(2.0 * math.pi * hour_of_day / 24.0),
                np.cos(2.0 * math.pi * hour_of_day / 24.0),
                np.sin(2.0 * math.pi * day_of_week / 7.0),
                np.cos(2.0 * math.pi * day_of_week / 7.0),
            )
        ).astype(np.float32)
    ]
    continuous_columns = list(base_columns)
    if extra_features is not None:
        if len(extra_features) != n:
            raise ValueError("extra_features row count must match the transaction dataframe")
        extra = extra_features.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(extra).all():
            raise ValueError("extra graph features contain missing or non-finite values")
        # Compress heavy-tailed counts, sums, and recency values while retaining
        # the -1 sentinel used by the past-only history builder.
        extra = np.sign(extra) * np.log1p(np.abs(extra))
        continuous_parts.append(extra)
        continuous_columns.extend([str(column) for column in extra_features.columns])
    continuous = np.column_stack(continuous_parts).astype(np.float32, copy=False)
    mean = continuous[train_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = continuous[train_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    continuous = np.clip((continuous - mean) / std, -10.0, 10.0).astype(np.float32)

    categories, category_vocab = _fit_categories(df, train_mask)
    labels = df["label"].to_numpy(dtype=np.int8, copy=True)
    split_names = df["split"].astype(str).to_numpy()
    split_lookup = {"train": 0, "val": 1, "validation": 1, "test": 2}
    split = np.fromiter((split_lookup.get(value, -1) for value in split_names), dtype=np.int8, count=n)
    if (split < 0).any():
        raise ValueError(f"Unknown split values: {sorted(set(split_names[split < 0]))}")

    hour_ids = (df["ts_sec"].to_numpy(dtype=np.int64) // 3600)
    hour_ids = (hour_ids - int(hour_ids[0])).astype(np.int32)
    change = np.flatnonzero((hour_ids[1:] != hour_ids[:-1]) | (split[1:] != split[:-1])) + 1
    boundaries = np.concatenate(([0], change, [n]))
    blocks = [
        EventBlock(
            start=int(start),
            stop=int(stop),
            hour=int(hour_ids[start]),
            split=int(split[start]),
        )
        for start, stop in zip(boundaries[:-1], boundaries[1:])
    ]

    return TemporalEvents(
        tx_ids=df["tx_id"].to_numpy(copy=True),
        src=src,
        dst=dst,
        continuous=continuous,
        categories=categories,
        labels=labels,
        split=split,
        blocks=blocks,
        account_count=account_count,
        category_vocab=category_vocab,
        continuous_columns=continuous_columns,
        continuous_mean=mean.astype(float).tolist(),
        continuous_std=std.astype(float).tolist(),
        split_stats=split_stats,
    )


class TemporalTransactionGNN(nn.Module):
    """Temporal message passing over account nodes with transaction edge scoring."""

    def __init__(
        self,
        category_sizes: Sequence[int],
        hidden_dim: int = 32,
        continuous_dim: int = 8,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.category_embeddings = nn.ModuleList(
            [nn.Embedding(int(size) + 1, 6, padding_idx=0) for size in category_sizes]
        )
        event_input = int(continuous_dim) + 2 + 2 + 6 * len(category_sizes)
        self.event_encoder = nn.Sequential(
            nn.Linear(event_input, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.to_sender = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.to_receiver = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.memory_update = nn.GRUCell(hidden_dim * 2, hidden_dim)

    def encode_events(
        self,
        continuous: torch.Tensor,
        categories: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        memory: torch.Tensor,
        last_seen: torch.Tensor,
        hour: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        last_src = last_seen[src]
        last_dst = last_seen[dst]
        seen_src = last_src >= 0
        seen_dst = last_dst >= 0
        delta_src = torch.where(seen_src, hour - last_src, torch.zeros_like(last_src)).to(continuous.dtype)
        delta_dst = torch.where(seen_dst, hour - last_dst, torch.zeros_like(last_dst)).to(continuous.dtype)
        temporal = torch.stack((torch.log1p(delta_src), torch.log1p(delta_dst), seen_src.float(), seen_dst.float()), dim=1)
        category_x = [embedding(categories[:, idx]) for idx, embedding in enumerate(self.category_embeddings)]
        edge_input = torch.cat((continuous, temporal, *category_x), dim=1)
        return self.event_encoder(edge_input), delta_src, delta_dst

    def score_edges(self, edge_x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        src_mem = memory[src]
        dst_mem = memory[dst]
        edge_repr = torch.cat((src_mem, dst_mem, edge_x, torch.abs(src_mem - dst_mem), src_mem * dst_mem), dim=1)
        return self.edge_classifier(edge_repr).squeeze(1)

    def update_memory(
        self,
        memory: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_x: torch.Tensor,
        hour: int,
        last_seen: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate directed messages per account, then apply a GRU update."""
        src_mem = memory[src]
        dst_mem = memory[dst]
        msg_sender = self.to_sender(torch.cat((edge_x, dst_mem), dim=1))
        msg_receiver = self.to_receiver(torch.cat((edge_x, src_mem), dim=1))

        node_ids, inverse = torch.unique(torch.cat((src, dst)), sorted=False, return_inverse=True)
        n_edges = len(src)
        src_slot, dst_slot = inverse[:n_edges], inverse[n_edges:]
        aggregate = edge_x.new_zeros((len(node_ids), self.hidden_dim * 2))
        counts = edge_x.new_zeros((len(node_ids), 2))
        aggregate[:, : self.hidden_dim].index_add_(0, src_slot, msg_sender)
        aggregate[:, self.hidden_dim :].index_add_(0, dst_slot, msg_receiver)
        counts[:, 0].index_add_(0, src_slot, torch.ones_like(src_slot, dtype=edge_x.dtype))
        counts[:, 1].index_add_(0, dst_slot, torch.ones_like(dst_slot, dtype=edge_x.dtype))
        aggregate[:, : self.hidden_dim] /= counts[:, :1].clamp_min(1.0)
        aggregate[:, self.hidden_dim :] /= counts[:, 1:].clamp_min(1.0)

        updated = self.memory_update(aggregate, memory[node_ids])
        next_memory = memory.index_copy(0, node_ids, updated)
        next_seen = last_seen.clone()
        next_seen[node_ids] = int(hour)
        return next_memory, next_seen


def _block_tensors(
    events: TemporalEvents,
    block: EventBlock,
    device: torch.device,
    *,
    include_labels: bool = True,
) -> Dict[str, torch.Tensor]:
    s, e = block.start, block.stop
    tensors = {
        "src": torch.as_tensor(events.src[s:e], dtype=torch.long, device=device),
        "dst": torch.as_tensor(events.dst[s:e], dtype=torch.long, device=device),
        "continuous": torch.as_tensor(events.continuous[s:e], dtype=torch.float32, device=device),
        "categories": torch.as_tensor(events.categories[s:e], dtype=torch.long, device=device),
    }
    if include_labels:
        tensors["labels"] = torch.as_tensor(events.labels[s:e], dtype=torch.float32, device=device)
    return tensors


def _class_balanced_loss(logits: torch.Tensor, labels: torch.Tensor) -> Optional[torch.Tensor]:
    positive = labels >= 0.5
    negative = ~positive
    if not positive.any() or not negative.any():
        return None
    pos_loss = F.binary_cross_entropy_with_logits(logits[positive], labels[positive])
    neg_loss = F.binary_cross_entropy_with_logits(logits[negative], labels[negative])
    return 0.5 * (pos_loss + neg_loss)


def _train_target_indices(labels: torch.Tensor, ratio: int, rng: np.random.Generator) -> torch.Tensor:
    y = labels.detach().cpu().numpy().astype(np.int8, copy=False)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return torch.empty(0, dtype=torch.long, device=labels.device)
    keep = min(len(neg), max(1, int(ratio)) * len(pos))
    chosen_neg = rng.choice(neg, size=keep, replace=False) if keep < len(neg) else neg
    chosen = np.sort(np.concatenate((pos, chosen_neg)))
    return torch.as_tensor(chosen, dtype=torch.long, device=labels.device)


def _predict_probability(logits: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32, copy=False)


def _validation_metrics(labels: np.ndarray, probability: np.ndarray) -> Dict[str, float]:
    if len(labels) == 0 or np.unique(labels).size < 2:
        return {"pr_auc": 0.0, "roc_auc": 0.0, "threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    precision, recall, thresholds = precision_recall_curve(labels, probability)
    f1 = 2.0 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = int(np.argmax(f1)) if len(f1) else 0
    threshold = float(thresholds[best]) if len(thresholds) else 0.5
    pred = probability >= threshold
    return {
        "pr_auc": float(average_precision_score(labels, probability)),
        "roc_auc": float(roc_auc_score(labels, probability)),
        "threshold": threshold,
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
    }


def _fixed_threshold_metrics(labels: np.ndarray, probability: np.ndarray, threshold: float) -> Dict[str, float]:
    """Evaluate a held-out split without selecting any operating point on it."""
    if len(labels) == 0 or np.unique(labels).size < 2:
        return {
            "pr_auc": 0.0, "roc_auc": 0.0, "threshold": float(threshold),
            "f1": 0.0, "precision": 0.0, "recall": 0.0,
            "recall_at_0_1pct": 0.0, "recall_at_1_0pct": 0.0,
        }
    pred = probability >= float(threshold)
    positives = max(1, int(labels.sum()))
    top_recall: Dict[str, float] = {}
    for fraction, key in ((0.001, "recall_at_0_1pct"), (0.01, "recall_at_1_0pct")):
        count = max(1, int(math.ceil(len(probability) * fraction)))
        top = np.argpartition(probability, -count)[-count:]
        top_recall[key] = float(labels[top].sum() / positives)
    return {
        "pr_auc": float(average_precision_score(labels, probability)),
        "roc_auc": float(roc_auc_score(labels, probability)),
        "threshold": float(threshold),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        **top_recall,
    }


def _rollout(
    model: TemporalTransactionGNN,
    events: TemporalEvents,
    device: torch.device,
    collect: Iterable[int] = (1, 2),
) -> Tuple[Dict[int, np.ndarray], torch.Tensor, torch.Tensor]:
    """Score each block before admitting its transactions into graph memory."""
    model.eval()
    memory = torch.zeros((events.account_count, model.hidden_dim), dtype=torch.float32, device=device)
    last_seen = torch.full((events.account_count,), -1, dtype=torch.long, device=device)
    wanted = set(collect)
    predictions: Dict[int, List[np.ndarray]] = {}
    with torch.no_grad():
        for block in events.blocks:
            batch = _block_tensors(events, block, device, include_labels=False)
            edge_x, _, _ = model.encode_events(
                batch["continuous"], batch["categories"], batch["src"], batch["dst"], memory, last_seen, block.hour
            )
            if block.split in wanted:
                logits = model.score_edges(edge_x, batch["src"], batch["dst"], memory)
                predictions.setdefault(block.split, []).append(_predict_probability(logits))
            memory, last_seen = model.update_memory(memory, batch["src"], batch["dst"], edge_x, block.hour, last_seen)
    return {split: np.concatenate(parts) if parts else np.empty(0, dtype=np.float32) for split, parts in predictions.items()}, memory, last_seen


def train_temporal_gnn(
    events: TemporalEvents,
    *,
    seed: int = 42,
    epochs: int = 8,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
    negative_ratio: int = 20,
    bptt_hours: int = 6,
    patience: int = 3,
    device: str = "cpu",
    verbose: bool = True,
    evaluate_test: bool = True,
) -> Tuple[TemporalTransactionGNN, Dict[str, Any], np.ndarray, np.ndarray]:
    """Train on train labels, select on validation, and optionally evaluate test once.

    Set ``evaluate_test=False`` during feature/model selection so held-out test
    labels are not read while comparing candidate configurations.
    """
    if bptt_hours < 1 or negative_ratio < 1:
        raise ValueError("bptt_hours and negative_ratio must be positive")
    device_obj = torch.device(device)
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    category_sizes = [len(events.category_vocab[name]) for name in events.category_vocab]
    model = TemporalTransactionGNN(
        category_sizes, hidden_dim=hidden_dim, continuous_dim=events.continuous.shape[1]
    ).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    train_blocks = [block for block in events.blocks if block.split == 0]
    val_mask = events.split == 1
    val_labels = events.labels[val_mask]
    if not train_blocks or not val_mask.any():
        raise ValueError("Training requires non-empty train and validation splits")

    best_ap = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    best_val_probability = np.empty(0, dtype=np.float32)
    no_improve = 0
    epoch_logs: List[Dict[str, Any]] = []

    for epoch in range(1, int(epochs) + 1):
        t0 = time.perf_counter()
        model.train()
        memory = torch.zeros((events.account_count, hidden_dim), dtype=torch.float32, device=device_obj)
        last_seen = torch.full((events.account_count,), -1, dtype=torch.long, device=device_obj)
        train_loss_values: List[float] = []

        for chunk_start in range(0, len(train_blocks), bptt_hours):
            chunk = train_blocks[chunk_start : chunk_start + bptt_hours]
            optimizer.zero_grad(set_to_none=True)
            chunk_losses: List[torch.Tensor] = []
            for block in chunk:
                batch = _block_tensors(events, block, device_obj)
                edge_x, _, _ = model.encode_events(
                    batch["continuous"], batch["categories"], batch["src"], batch["dst"], memory, last_seen, block.hour
                )
                target_idx = _train_target_indices(batch["labels"], negative_ratio, np_rng)
                if len(target_idx):
                    logits = model.score_edges(
                        edge_x[target_idx], batch["src"][target_idx], batch["dst"][target_idx], memory
                    )
                    loss = _class_balanced_loss(logits, batch["labels"][target_idx])
                    if loss is not None:
                        chunk_losses.append(loss)
                        train_loss_values.append(float(loss.detach().cpu()))
                memory, last_seen = model.update_memory(memory, batch["src"], batch["dst"], edge_x, block.hour, last_seen)

            if chunk_losses:
                total_loss = torch.stack(chunk_losses).mean()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            # Truncated BPTT: preserve learned state values, release the old graph.
            memory = memory.detach()
            last_seen = last_seen.detach()

        val_predictions, _, _ = _rollout(model, events, device_obj, collect=(1,))
        val_probability = val_predictions.get(1, np.empty(0, dtype=np.float32))
        val_result = _validation_metrics(val_labels, val_probability)
        epoch_log = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_loss_values)) if train_loss_values else 0.0,
            "val_pr_auc": val_result["pr_auc"],
            "val_roc_auc": val_result["roc_auc"],
            "seconds": time.perf_counter() - t0,
        }
        epoch_logs.append(epoch_log)
        if verbose:
            print(
                f"Temporal GNN epoch {epoch}/{epochs}: "
                f"loss={epoch_log['train_loss']:.5f} val_PR-AUC={val_result['pr_auc']:.5f} "
                f"val_ROC-AUC={val_result['roc_auc']:.5f} ({epoch_log['seconds']:.1f}s)",
                flush=True,
            )

        if val_result["pr_auc"] > best_ap:
            best_ap = val_result["pr_auc"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val_probability = val_probability.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    if best_state is None:
        raise RuntimeError("No GNN checkpoint was selected; validation PR-AUC could not be computed")
    model.load_state_dict(best_state)
    final_predictions, _, _ = _rollout(
        model, events, device_obj, collect=(1, 2) if evaluate_test else (1,)
    )
    val_probability = final_predictions.get(1, best_val_probability)
    test_probability = final_predictions.get(2, np.empty(0, dtype=np.float32))
    val_metrics = _validation_metrics(val_labels, val_probability)
    test_metrics = None
    if evaluate_test:
        test_labels = events.labels[events.split == 2]
        test_metrics = _fixed_threshold_metrics(
            test_labels, test_probability, val_metrics["threshold"]
        )
    report = {
        "model": "M3_temporal_account_gnn",
        "architecture": "Temporal transaction-edge classifier with directed account memory updates",
        "evaluation_protocol": "chronological; each hour scored before that hour updates account memory",
        "context_policy": "training, then earlier unlabeled validation/test transactions update memory sequentially",
        "train_label_policy": "training labels used only for supervised loss; labels never enter message passing",
        "seed": int(seed),
        "hidden_dim": int(hidden_dim),
        "negative_ratio": int(negative_ratio),
        "bptt_hours": int(bptt_hours),
        "best_epoch": int(best_epoch),
        "epochs_run": len(epoch_logs),
        "best_validation": val_metrics,
        "test": test_metrics,
        "epoch_log": epoch_logs,
        "split_stats": events.split_stats,
        "account_nodes": int(events.account_count),
        "transaction_edges": int(len(events.labels)),
        "hour_blocks": int(len(events.blocks)),
        "device": str(device_obj),
    }
    return model, report, val_probability, test_probability


def write_gnn_outputs(
    model: TemporalTransactionGNN,
    report: Dict[str, Any],
    events: TemporalEvents,
    val_probability: np.ndarray,
    test_probability: np.ndarray,
    output_dir: str | Path = "results",
) -> None:
    """Persist compact review artifacts; model checkpoint is separate from raw data."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "temporal_gnn_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model_payload = {
        "state_dict": model.cpu().state_dict(),
        "hidden_dim": model.hidden_dim,
        "continuous_columns": events.continuous_columns,
        "category_vocab": events.category_vocab,
        "continuous_mean": events.continuous_mean,
        "continuous_std": events.continuous_std,
        "architecture": report["architecture"],
        "evaluation_protocol": report["evaluation_protocol"],
    }
    torch.save(model_payload, out / "temporal_gnn.pt")

    val_mask = events.split == 1
    test_mask = events.split == 2
    predictions = pd.DataFrame(
        {
            "tx_id": np.concatenate((events.tx_ids[val_mask], events.tx_ids[test_mask])),
            "split": np.concatenate((np.full(val_mask.sum(), "val"), np.full(test_mask.sum(), "test"))),
            "label": np.concatenate((events.labels[val_mask], events.labels[test_mask])),
            "temporal_gnn_score": np.concatenate((val_probability, test_probability)),
        }
    )
    predictions.to_csv(out / "temporal_gnn_predictions.csv", index=False)
