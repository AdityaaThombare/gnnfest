"""Parity test verifying JS Live Sandbox rule engine matches Python src/rules.py on all 3 presets."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from src.data import load_and_prepare_dataframe
from src.rules import run_rule_engine_and_structural_stats


def _run_js_presets(cfg_rules: dict) -> dict:
    script = (
        "const eng = require('./dashboard/sandbox_engine.js');"
        f"const cfg = {json.dumps(cfg_rules)};"
        "const out = {};"
        "for (const [k, p] of Object.entries(eng.PRESETS)) {"
        "  out[k] = eng.evaluateTransactions(p.transfers, cfg).results;"
        "}"
        "console.log(JSON.stringify(out));"
    )
    res = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(res.stdout)


def test_js_sandbox_matches_python_rules_on_presets() -> None:
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    # Use the sandbox's default rule parameters (with accessible hub=3 & pass-through=0.80)
    # so both Python src/rules.py and JS sandbox_engine.js run with identical parameters.
    cfg_rules = {
        "cycle": {"max_length": 6, "window_hours": 72},
        "rapid_pass_through": {"window_hours": 6, "min_ratio": 0.80, "min_received_amount": 100.0},
        "fan_in_fan_out_hub": {"window_hours": 24, "min_distinct_senders": 3, "min_distinct_receivers": 3},
        "layering_chain": {"min_hops": 3, "max_gap_minutes": 4320, "max_depth_cap": 12, "amount_tolerance": 0.1},
    }
    js_out = _run_js_presets(cfg_rules)

    # Load preset transfers via node so both use the exact same input
    preset_res = subprocess.run(
        ["node", "-e", "console.log(JSON.stringify(require('./dashboard/sandbox_engine.js').PRESETS))"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    presets = json.loads(preset_res.stdout)

    for preset_name, preset in presets.items():
        rows = [
            (
                tx["timestamp"],
                "01",
                tx["sender"],
                "01",
                tx["receiver"],
                tx["amount"],
                tx["amount"],
                "USD",
                "USD",
                "ACH",
                1,
            )
            for tx in preset["transfers"]
        ]
        raw_df = pd.DataFrame(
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
        df = load_and_prepare_dataframe(raw_df)
        py_rules, _ = run_rule_engine_and_structural_stats(df, cfg_rules)
        js_rows = js_out[preset_name]

        assert len(py_rules) == len(js_rows), f"Row count mismatch on {preset_name}"
        for i in range(len(js_rows)):
            for col in (
                "rule_CYCLE",
                "rule_RAPID_PASS_THROUGH",
                "rule_FAN_IN_FAN_OUT_HUB",
                "rule_LAYERING_CHAIN",
                "rule_ANY",
            ):
                assert bool(py_rules[col].iloc[i]) == bool(js_rows[i][col]), (
                    f"{preset_name} row {i} mismatch on {col}: "
                    f"py={py_rules[col].iloc[i]} vs js={js_rows[i][col]}"
                )

    # Also verify each preset triggers its intended primary rule at least once
    assert any(r["rule_CYCLE"] for r in js_out["circular_flow"])
    assert any(r["rule_LAYERING_CHAIN"] for r in js_out["layering_chain"])
    assert any(r["rule_FAN_IN_FAN_OUT_HUB"] for r in js_out["mule_hub"])
