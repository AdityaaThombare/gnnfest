"""Time-boxed, train/validation-only rule parameter sweep; never scores test rows."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import load_dataset_from_config
from src.rules import run_rule_engine_and_structural_stats


CASES = {
    "base": {},
    "cycle_72h_len6": {"cycle": {"window_hours": 72, "max_length": 6}},
    "rapid_medium": {"rapid_pass_through": {"min_ratio": 1.0, "min_received_amount": 1000.0}},
    "rapid_strict": {"rapid_pass_through": {"min_ratio": 1.5, "min_received_amount": 10000.0}},
    "hub_min5": {"fan_in_fan_out_hub": {"min_distinct_senders": 5, "min_distinct_receivers": 5}},
    "hub_min10": {"fan_in_fan_out_hub": {"min_distinct_senders": 10, "min_distinct_receivers": 10}},
    "chain_72h_tol10": {"layering_chain": {"max_gap_minutes": 4320, "amount_tolerance": 0.10}},
}
TARGET_RULE = {
    "base": "ANY_RULE", "cycle_72h_len6": "CYCLE",
    "rapid_medium": "RAPID_PASS_THROUGH", "rapid_strict": "RAPID_PASS_THROUGH",
    "hub_min5": "FAN_IN_FAN_OUT_HUB", "hub_min10": "FAN_IN_FAN_OUT_HUB",
    "chain_72h_tol10": "LAYERING_CHAIN",
}
COLS = {
    "CYCLE": "rule_CYCLE", "RAPID_PASS_THROUGH": "rule_RAPID_PASS_THROUGH",
    "FAN_IN_FAN_OUT_HUB": "rule_FAN_IN_FAN_OUT_HUB",
    "LAYERING_CHAIN": "rule_LAYERING_CHAIN", "ANY_RULE": "rule_ANY",
}


def metrics_for(y: np.ndarray, pred: np.ndarray, base_rate: float) -> dict:
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    alerts = int(pred.sum())
    precision = tp / max(1, alerts)
    recall = tp / max(1, tp + fn)
    return {"alerts": alerts, "tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "lift": precision / max(base_rate, 1e-12),
            "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def main():
    cfg_path = Path("config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    df, split_stats = load_dataset_from_config(cfg, mode="sample")
    tv = df[df["split"].isin(["train", "val"])].copy().reset_index(drop=True)
    val = tv["split"].to_numpy() == "val"
    y = tv.loc[val, "label"].to_numpy(dtype=np.int8)
    base_rate = float(y.mean())
    alert_cap = max(1000, int(np.ceil(0.01 * len(y))))
    print(f"TRAIN+VALIDATION ONLY: {len(tv):,} rows; validation={len(y):,}, positives={int(y.sum()):,}, base_rate={base_rate:.6%}; per-rule alert cap={alert_cap:,}", flush=True)
    rows = []
    outputs = {}
    for case, changes in CASES.items():
        rule_cfg = copy.deepcopy(cfg.get("rules", {}))
        for section, values in changes.items():
            rule_cfg.setdefault(section, {}).update(values)
        t0 = time.perf_counter()
        rules, _ = run_rule_engine_and_structural_stats(
            tv, rule_cfg, max_exported_cycles=0, max_exported_chains=0, include_reasons=False
        )
        sec = time.perf_counter() - t0
        outputs[case] = rules
        target = TARGET_RULE[case]
        stats = metrics_for(y, rules.loc[val, COLS[target]].to_numpy(dtype=bool), base_rate)
        rows.append({"case": case, "target_rule": target, **changes.get(target.lower(), {}), **stats, "runtime_sec": sec})
        # Also retain the validation metrics for every rule to inspect interactions.
        for rule, col in COLS.items():
            if rule == target:
                continue
            st = metrics_for(y, rules.loc[val, col].to_numpy(dtype=bool), base_rate)
            rows.append({"case": case, "target_rule": rule, "alerts": st["alerts"], "tp": st["tp"],
                         "fp": st["fp"], "fn": st["fn"], "precision": st["precision"],
                         "recall": st["recall"], "lift": st["lift"], "f1": st["f1"], "runtime_sec": sec})
        print(f"Completed {case}: validation {target} alerts={stats['alerts']:,} P={stats['precision']:.4%} lift={stats['lift']:.2f} R={stats['recall']:.4%} runtime={sec/60:.1f} min", flush=True)

    result = pd.DataFrame(rows)
    out_dir = Path(cfg.get("output_dir", "results")); out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "rule_tuning_validation.csv", index=False)

    # Choose each rule's alternative by validation F1 subject to an alert cap.
    # The combined configuration is then checked once on validation before full-window build.
    selected = copy.deepcopy(cfg.get("rules", {}))
    selectors = {
        "cycle": ("cycle_72h_len6", "CYCLE"),
        "rapid_pass_through": ("rapid_medium", "RAPID_PASS_THROUGH"),
        "fan_in_fan_out_hub": ("hub_min5", "FAN_IN_FAN_OUT_HUB"),
        "layering_chain": ("chain_72h_tol10", "LAYERING_CHAIN"),
    }
    candidate_names = {
        "cycle": ["base", "cycle_72h_len6"],
        "rapid_pass_through": ["base", "rapid_medium", "rapid_strict"],
        "fan_in_fan_out_hub": ["base", "hub_min5", "hub_min10"],
        "layering_chain": ["base", "chain_72h_tol10"],
    }
    case_change_section = {
        "cycle_72h_len6": "cycle", "rapid_medium": "rapid_pass_through", "rapid_strict": "rapid_pass_through",
        "hub_min5": "fan_in_fan_out_hub", "hub_min10": "fan_in_fan_out_hub", "chain_72h_tol10": "layering_chain",
    }
    target_by_section = {"cycle": "CYCLE", "rapid_pass_through": "RAPID_PASS_THROUGH",
                         "fan_in_fan_out_hub": "FAN_IN_FAN_OUT_HUB", "layering_chain": "LAYERING_CHAIN"}
    for section, cases in candidate_names.items():
        rule = target_by_section[section]
        metric_rows = result[(result.case.isin(cases)) & (result.target_rule == rule)].copy()
        capped = metric_rows[metric_rows.alerts <= alert_cap]
        pool = capped if not capped.empty else metric_rows
        best = pool.sort_values(["f1", "recall"], ascending=False).iloc[0]
        chosen_case = str(best.case)
        if chosen_case != "base":
            update = CASES[chosen_case][section]
            selected.setdefault(section, {}).update(update)

    combined, _ = run_rule_engine_and_structural_stats(
        tv, selected, max_exported_cycles=0, max_exported_chains=0, include_reasons=False
    )
    combined_stats = [metrics_for(y, combined.loc[val, col].to_numpy(dtype=bool), base_rate) | {"rule": rule}
                      for rule, col in COLS.items()]
    pd.DataFrame(combined_stats).to_csv(out_dir / "rule_tuning_combined_validation.csv", index=False)
    cfg["rules"] = selected
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out_dir / "selected_rules.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print("\nSELECTED RULE CONFIG (written to config.yaml):", json.dumps(selected, indent=2), flush=True)
    print("COMBINED VALIDATION METRICS:")
    print(pd.DataFrame(combined_stats).to_string(index=False), flush=True)
    print("\nNo test rows were passed to any tuning run.", flush=True)


if __name__ == "__main__":
    main()
