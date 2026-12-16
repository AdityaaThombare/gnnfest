"""Planted-pattern unit tests on a tiny hand-made dataset."""

from __future__ import annotations

import pandas as pd

from src.data import load_and_prepare_dataframe, read_transactions_csv_preserving_ids
from src.rules import run_rule_engine_and_structural_stats


def test_csv_preserves_leading_zeros_and_hex_ids(tmp_path) -> None:
    p = tmp_path / "ids.csv"
    p.write_text(
        "Timestamp,From Bank,Account,To Bank,Account.1,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
        "2022/09/01 00:00,00124,8000EBD30,020,00001234,100.0,USD,100.0,USD,ACH,1\n",
        encoding="utf-8",
    )
    raw = read_transactions_csv_preserving_ids(p)
    assert raw["From Bank"].iloc[0] == "00124"
    assert raw["Account"].iloc[0] == "8000EBD30"
    assert raw["To Bank"].iloc[0] == "020"
    assert raw["Account.1"].iloc[0] == "00001234"
    df = load_and_prepare_dataframe(raw)
    assert df["sender_id"].iloc[0] == "00124_8000EBD30"
    assert df["receiver_id"].iloc[0] == "020_00001234"


def _make_tx_df(rows: list[tuple[str, str, str, str, str, float, int]]) -> pd.DataFrame:
    raw = pd.DataFrame(
        rows,
        columns=[
            "Timestamp",
            "From Bank",
            "Account",
            "To Bank",
            "Account.1",
            "Amount Paid",
            "Is Laundering",
        ],
    )
    raw["Amount Received"] = raw["Amount Paid"]
    raw["Payment Currency"] = "USD"
    raw["Receiving Currency"] = "USD"
    raw["Payment Format"] = "ACH"
    return load_and_prepare_dataframe(raw)


def test_planted_patterns_and_normal_accounts() -> None:
    rows = [
        # --- Normal accounts (must NOT be flagged) ---
        ("2022/09/01 00:00", "01", "NORM_A", "02", "NORM_B", 200.0, 0),
        ("2022/09/01 02:00", "03", "NORM_C", "04", "NORM_D", 350.0, 0),
        ("2022/09/01 05:00", "05", "NORM_E", "06", "NORM_F", 120.0, 0),

        # --- Planted 3-account cycle: C1 -> C2 -> C3 -> C1 ---
        ("2022/09/01 06:00", "10", "C1", "10", "C2", 500.0, 1),
        ("2022/09/01 06:20", "10", "C2", "10", "C3", 480.0, 1),
        ("2022/09/01 06:40", "10", "C3", "10", "C1", 470.0, 1),

        # --- Planted 5-hop rapid chain: L0 -> L1 -> L2 -> L3 -> L4 -> L5 (10 min apart) ---
        ("2022/09/01 10:00", "20", "L0", "20", "L1", 1000.0, 1),
        ("2022/09/01 10:10", "20", "L1", "20", "L2", 980.0, 1),
        ("2022/09/01 10:20", "20", "L2", "20", "L3", 960.0, 1),
        ("2022/09/01 10:30", "20", "L3", "20", "L4", 940.0, 1),
        ("2022/09/01 10:40", "20", "L4", "20", "L5", 920.0, 1),

        # --- Planted fan-in/fan-out hub: 3 senders -> HUB -> 3 receivers ---
        ("2022/09/01 14:00", "30", "S1", "30", "HUB", 400.0, 1),
        ("2022/09/01 14:05", "30", "S2", "30", "HUB", 400.0, 1),
        ("2022/09/01 14:10", "30", "S3", "30", "HUB", 400.0, 1),
        ("2022/09/01 14:15", "30", "HUB", "30", "R1", 390.0, 1),
        ("2022/09/01 14:20", "30", "HUB", "30", "R2", 390.0, 1),
        ("2022/09/01 14:25", "30", "HUB", "30", "R3", 390.0, 1),
    ]
    df = _make_tx_df(rows)
    cfg_rules = {
        "cycle": {"max_length": 4, "window_hours": 24},
        "rapid_pass_through": {"window_hours": 6, "min_ratio": 0.80, "min_received_amount": 100.0},
        "fan_in_fan_out_hub": {
            "window_hours": 24,
            "min_distinct_senders": 3,
            "min_distinct_receivers": 3,
        },
        "layering_chain": {"min_hops": 3, "max_gap_minutes": 60, "max_depth_cap": 12},
    }

    rules_df, struct_info = run_rule_engine_and_structural_stats(df, cfg_rules)

    # 1. Normal accounts must NOT be flagged by any rule
    norm_mask = df["sender_id"].str.contains("NORM_")
    assert not rules_df.loc[norm_mask, "rule_ANY"].any(), "Normal accounts should not be flagged"

    # 2. 3-account cycle detected on C3 -> C1
    cyc_mask = (df["sender_id"] == "10_C3") & (df["receiver_id"] == "10_C1")
    assert rules_df.loc[cyc_mask, "rule_CYCLE"].iloc[0]
    assert rules_df.loc[cyc_mask, "g4_cycle_length"].iloc[0] == 3
    assert "CYCLE" in rules_df.loc[cyc_mask, "rule_reason"].iloc[0]
    assert any(c["hop_count"] == 3 for c in struct_info["cycles"])

    # 3. 5-hop rapid chain detected on L4 -> L5 with depth 5
    ch_mask = (df["sender_id"] == "20_L4") & (df["receiver_id"] == "20_L5")
    assert rules_df.loc[ch_mask, "rule_LAYERING_CHAIN"].iloc[0]
    assert rules_df.loc[ch_mask, "g3_chain_depth"].iloc[0] == 5
    assert any(c["hop_count"] == 5 for c in struct_info["chains"])

    # 4. Rapid pass-through triggers on L1 -> L2 (passed 980 / 1000 = 98% within 10 min)
    pt_mask = (df["sender_id"] == "20_L1") & (df["receiver_id"] == "20_L2")
    assert rules_df.loc[pt_mask, "rule_RAPID_PASS_THROUGH"].iloc[0]

    # 5. Fan-in/fan-out hub triggers on HUB -> R3
    hub_mask = (df["sender_id"] == "30_HUB") & (df["receiver_id"] == "30_R3")
    assert rules_df.loc[hub_mask, "rule_FAN_IN_FAN_OUT_HUB"].iloc[0]
    assert "FAN_IN_FAN_OUT_HUB" in rules_df.loc[hub_mask, "rule_reason"].iloc[0]
