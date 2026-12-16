"""Reproducibility and end-to-end smoke test with fixed random seeds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.run_pipeline import run_pipeline


def _write_tiny_dataset(csv_path: Path, n_rows: int = 360) -> None:
    rng = np.random.default_rng(123)
    base = pd.Timestamp("2022-09-01 00:00:00")
    accounts = [f"A{i}" for i in range(18)]
    rows = []
    for i in range(n_rows):
        ts = base + pd.Timedelta(minutes=10 * i)
        # Inject recurring 3-cycles and rapid pass-throughs labeled as laundering
        if i % 30 == 10 and i + 2 < n_rows:
            rows.append((ts, "01", "M1", "01", "M2", 900.0, 900.0, "USD", "USD", "ACH", 1))
        elif i % 30 == 11 and i + 1 < n_rows:
            rows.append((ts, "01", "M2", "01", "M3", 890.0, 890.0, "USD", "USD", "ACH", 1))
        elif i % 30 == 12:
            rows.append((ts, "01", "M3", "01", "M1", 880.0, 880.0, "USD", "USD", "ACH", 1))
        else:
            u = accounts[int(rng.integers(0, len(accounts)))]
            v = accounts[(accounts.index(u) + int(rng.integers(1, 5))) % len(accounts)]
            amt = float(np.round(rng.uniform(20.0, 400.0), 2))
            rows.append((ts, "01", u, "02", v, amt, amt, "USD", "USD", "Wire", 0))

    df = pd.DataFrame(
        rows,
        columns=[
            "Timestamp",
            "From Bank",
            "Account",
            "To Bank",
            "Account.1",
            "Amount Paid",
            "Amount Received",
            "Payment Currency",
            "Receiving Currency",
            "Payment Format",
            "Is Laundering",
        ],
    )
    df["Timestamp"] = df["Timestamp"].dt.strftime("%Y/%m/%d %H:%M")
    df.to_csv(csv_path, index=False)


def test_same_seed_gives_identical_metrics(tmp_path: Path) -> None:
    csv_path = tmp_path / "tiny.csv"
    _write_tiny_dataset(csv_path)

    def _make_cfg(out_dir: Path) -> dict:
        return {
            "data": {
                "transactions_file": str(csv_path),
                "patterns_file": str(tmp_path / "nonexistent_patterns.txt"),
                "sample_rows": None,
                "train_ratio": 0.6,
                "val_ratio": 0.2,
                "test_ratio": 0.2,
            },
            "seeds": [42, 123, 2024],
            "graph": {
                "community_method": "louvain",
                "snapshot_interval_hours": 12.0,
                "min_snapshot_edges": 5,
                "community_flagging": {
                    "min_size": 2,
                    "min_density": 0.1,
                    "min_internal_flow_ratio": 0.2,
                    "min_rule_alert_share": 0.05,
                },
            },
            "rules": {
                "cycle": {"max_length": 4, "window_hours": 24},
                "rapid_pass_through": {
                    "window_hours": 6,
                    "min_ratio": 0.8,
                    "min_received_amount": 50.0,
                },
                "fan_in_fan_out_hub": {
                    "window_hours": 24,
                    "min_distinct_senders": 2,
                    "min_distinct_receivers": 2,
                },
                "layering_chain": {"min_hops": 3, "max_gap_minutes": 60, "max_depth_cap": 10},
            },
            "features": {"windows_hours": [1, 24, 168], "include_g5_communities": True},
            "propagation": {
                "decay_factor": 0.5,
                "max_hops": 3,
                "window_hours": 168,
                "seed_weight": 1.0,
            },
            "models": {
                "combiner_mode": "xgboost",
                "xgboost": {
                    "n_estimators": 30,
                    "early_stopping_rounds": 10,
                    "param_grid": [
                        {
                            "max_depth": 3,
                            "learning_rate": 0.1,
                            "subsample": 0.8,
                            "colsample_bytree": 0.8,
                        }
                    ],
                },
                "multi_gnn": {"enabled": False},
            },
            "evaluation": {"top_k_fractions": [0.001, 0.01], "num_alert_explanations": 5},
            "output_dir": str(out_dir),
        }

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    res1 = run_pipeline(_make_cfg(out1), mode="full", skip_m3=True)
    res2 = run_pipeline(_make_cfg(out2), mode="full", skip_m3=True)

    pd.testing.assert_frame_equal(res1["metrics"], res2["metrics"])
    pd.testing.assert_frame_equal(res1["ablation"], res2["ablation"])
    assert (out1 / "pr_curves.png").exists()
    assert (out1 / "report.md").exists()
    assert (out1 / "cycles.csv").exists()
    assert (out1 / "chains.csv").exists()
