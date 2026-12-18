from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.temporal_gnn import build_temporal_events, train_temporal_gnn


def _tiny_transactions() -> tuple[pd.DataFrame, dict]:
    rows = []
    tx_id = 1
    for hour in range(10):
        split = "train" if hour < 6 else "val" if hour < 8 else "test"
        for offset, label in enumerate((0, 1)):
            rows.append(
                {
                    "sender_id": f"bank_{offset}_{hour % 3}",
                    "receiver_id": f"bank_{(offset + 1) % 3}_{(hour + offset) % 4}",
                    "from_bank": f"bank_{offset}",
                    "to_bank": f"bank_{(offset + 1) % 3}",
                    "timestamp": pd.Timestamp("2022-09-03") + pd.Timedelta(hours=hour, minutes=offset),
                    "ts_sec": int((pd.Timestamp("2022-09-03") + pd.Timedelta(hours=hour, minutes=offset)).timestamp()),
                    "amount_paid": float(100 + 50 * label + hour),
                    "amount_received": float(98 + 50 * label + hour),
                    "same_bank": int(offset == 0),
                    "payment_currency": "USD" if offset == 0 else "INR",
                    "receiving_currency": "USD" if offset == 0 else "INR",
                    "payment_format": "ACH" if offset == 0 else "Wire",
                    "label": label,
                    "split": split,
                    "tx_id": tx_id,
                }
            )
            tx_id += 1
    frame = pd.DataFrame(rows)
    counts = frame.groupby("split").agg(rows=("label", "size"), positives=("label", "sum"))
    split_stats = {
        split: {
            "rows": int(counts.loc[split, "rows"]),
            "positives": int(counts.loc[split, "positives"]),
            "positive_rate": float(counts.loc[split, "positives"] / counts.loc[split, "rows"]),
        }
        for split in ("train", "val", "test")
    }
    return frame, split_stats


def test_temporal_graph_uses_account_nodes_and_atomic_time_blocks():
    frame, stats = _tiny_transactions()
    events = build_temporal_events(frame, stats)

    assert events.account_count > 0
    assert len(events.labels) == len(frame)
    assert [block.split for block in events.blocks] == [0] * 6 + [1] * 2 + [2] * 2
    assert all(block.stop - block.start == 2 for block in events.blocks)
    assert events.continuous.shape == (len(frame), 8)
    assert events.categories.shape == (len(frame), 5)


def test_future_test_events_do_not_change_validation_scores():
    frame, stats = _tiny_transactions()
    changed_future = frame.copy()
    future = changed_future["split"] == "test"
    changed_future.loc[future, "amount_paid"] *= 100
    changed_future.loc[future, "amount_received"] *= 80
    changed_future.loc[future, "payment_format"] = "FUTURE_ONLY_FORMAT"
    changed_future.loc[future, "label"] = 1 - changed_future.loc[future, "label"]

    torch.use_deterministic_algorithms(True)
    first = build_temporal_events(frame, stats)
    second = build_temporal_events(changed_future, stats)
    _, report_a, val_a, _ = train_temporal_gnn(first, epochs=1, patience=1, bptt_hours=2, hidden_dim=8, verbose=False)
    _, report_b, val_b, _ = train_temporal_gnn(second, epochs=1, patience=1, bptt_hours=2, hidden_dim=8, verbose=False)

    np.testing.assert_allclose(val_a, val_b, rtol=0.0, atol=1e-7)
    assert report_a["evaluation_protocol"] == report_b["evaluation_protocol"]
    assert report_a["test"]["threshold"] == report_a["best_validation"]["threshold"]
    assert len(val_a) == int((frame["split"] == "val").sum())
