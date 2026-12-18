"""Strict no-leakage truncation tests across all feature groups G1..G6 and splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import load_and_prepare_dataframe, time_based_split
from src.features import (
    assemble_feature_groups,
    build_g1_raw_features,
    build_g2_account_history_features,
)
from src.graph import compute_rolling_past_communities
from src.graph import evaluate_and_flag_communities
from src.propagation import compute_past_only_risk_propagation
from src.rules import run_rule_engine_and_structural_stats


def _build_synthetic_timeline(n_rows: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2022-09-01 00:00:00")
    accounts = [f"ACC_{i}" for i in range(25)]
    rows = []
    for i in range(n_rows):
        ts = base + pd.Timedelta(minutes=15 * i)
        u = accounts[int(rng.integers(0, len(accounts)))]
        v = accounts[int(rng.integers(0, len(accounts)))]
        if u == v:
            v = accounts[(accounts.index(u) + 1) % len(accounts)]
        amt = float(np.round(rng.uniform(50.0, 2500.0), 2))
        lbl = int(i % 23 == 0)
        rows.append(
            (
                ts.strftime("%Y/%m/%d %H:%M"),
                "01",
                u,
                "01" if i % 2 == 0 else "02",
                v,
                amt,
                amt,
                "USD",
                "USD",
                "ACH" if i % 3 else "Wire",
                lbl,
            )
        )
    raw = pd.DataFrame(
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
    return load_and_prepare_dataframe(raw)


def _compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    cfg_rules = {
        "cycle": {"max_length": 4, "window_hours": 24},
        "rapid_pass_through": {"window_hours": 6, "min_ratio": 0.80, "min_received_amount": 10.0},
        "fan_in_fan_out_hub": {
            "window_hours": 24,
            "min_distinct_senders": 2,
            "min_distinct_receivers": 2,
        },
        "layering_chain": {"min_hops": 3, "max_gap_minutes": 120, "max_depth_cap": 10},
    }
    rules_df, _ = run_rule_engine_and_structural_stats(df, cfg_rules)
    comm_df, _ = compute_rolling_past_communities(
        df, snapshot_interval_hours=6.0, min_snapshot_edges=5, seed=42
    )
    g1_df = build_g1_raw_features(df)
    g2_df = build_g2_account_history_features(df, windows_hours=[1, 24, 168])
    g6_df = compute_past_only_risk_propagation(
        df,
        rule_any_mask=rules_df["rule_ANY"].to_numpy(),
        decay_factor=0.5,
        max_hops=3,
        window_hours=168.0,
        seed_weight=1.0,
    )
    full_X, _ = assemble_feature_groups(g1_df, g2_df, rules_df, comm_df, g6_df, include_g5=True)
    return full_X


def test_no_future_leakage_on_truncation() -> None:
    df_full = _build_synthetic_timeline(240)
    # Truncate strictly before t_cut
    t_cut = int(df_full["ts_sec"].iloc[160])
    df_trunc = df_full[df_full["ts_sec"] < t_cut].copy().reset_index(drop=True)
    assert 50 < len(df_trunc) < len(df_full)

    X_full = _compute_all_features(df_full)
    X_trunc = _compute_all_features(df_trunc)

    n_pre = len(df_trunc)
    X_full_pre = X_full.iloc[:n_pre].reset_index(drop=True)

    assert list(X_full_pre.columns) == list(X_trunc.columns)
    for col in X_trunc.columns:
        assert np.allclose(
            X_full_pre[col].to_numpy(dtype=np.float64),
            X_trunc[col].to_numpy(dtype=np.float64),
            atol=1e-7,
        ), f"Leakage detected in feature column '{col}'!"


def test_time_split_is_strictly_chronological() -> None:
    df = _build_synthetic_timeline(100)
    time_based_split(df, 0.6, 0.2, 0.2)
    tr = df[df["split"] == "train"]["ts_sec"]
    va = df[df["split"] == "val"]["ts_sec"]
    te = df[df["split"] == "test"]["ts_sec"]
    assert tr.max() < va.min()
    assert va.max() < te.min()


def test_community_flags_use_only_prior_timestamps_and_not_test_labels() -> None:
    df = pd.DataFrame(
        {
            "ts_sec": [1, 2, 3, 3, 4],
            "split": ["train", "val", "test", "test", "test"],
            "sender_id": ["a", "a", "a", "b", "a"],
            "receiver_id": ["b", "b", "b", "a", "b"],
            "amount_paid": [10.0] * 5,
            "label": [0, 0, 1, 0, 1],
        }
    )
    comm = pd.DataFrame(
        {
            "sender_comm_id": ["s1_c0"] * 5,
            "receiver_comm_id": ["s1_c0"] * 5,
            "sender_comm_size": [2] * 5,
            "receiver_comm_size": [2] * 5,
            "sender_comm_density": [1.0] * 5,
            "receiver_comm_density": [1.0] * 5,
        }
    )
    rules = np.array([True, True, False, False, False])
    cfg = {
        "min_size": 2,
        "min_density": 0.0,
        "min_internal_flow_ratio": 0.0,
        "min_rule_alert_share": 0.1,
    }
    report_a, _ = evaluate_and_flag_communities(df, comm, rules, cfg, split_filter="test")
    altered = df.copy()
    altered.loc[altered["split"] == "test", "label"] = 0
    report_b, _ = evaluate_and_flag_communities(altered, comm, rules, cfg, split_filter="test")
    assert report_a["flagged"].tolist() == report_b["flagged"].tolist()
    assert report_a["flagged"].tolist() == [1]
