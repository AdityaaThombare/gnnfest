"""Second, stricter validation-only threshold pass to cap rule alerts."""
from __future__ import annotations
import copy, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.data import load_dataset_from_config
from src.rules import run_rule_engine_and_structural_stats

CASES = {
    "rapid_ratio_3": {"rapid_pass_through": {"min_ratio": 3.0, "min_received_amount": 10000.0}},
    "rapid_ratio_4": {"rapid_pass_through": {"min_ratio": 4.0, "min_received_amount": 10000.0}},
    "hub_min20": {"fan_in_fan_out_hub": {"min_distinct_senders": 20, "min_distinct_receivers": 20}},
    "hub_min50": {"fan_in_fan_out_hub": {"min_distinct_senders": 50, "min_distinct_receivers": 50}},
}
COL = {"RAPID_PASS_THROUGH": "rule_RAPID_PASS_THROUGH", "FAN_IN_FAN_OUT_HUB": "rule_FAN_IN_FAN_OUT_HUB", "ANY_RULE": "rule_ANY"}

def stats(y, pred):
    tp = int(((y == 1) & pred).sum()); fp = int(((y == 0) & pred).sum()); fn = int(((y == 1) & ~pred).sum())
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return {"alerts": int(pred.sum()), "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "lift": p / max(float(y.mean()), 1e-12), "f1": 2*p*r/max(p+r, 1e-12)}

def main():
    cp = Path("config.yaml"); cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
    df, _ = load_dataset_from_config(cfg, mode="sample")
    tv = df[df.split.isin(["train", "val"])].copy().reset_index(drop=True)
    mask = tv.split.to_numpy() == "val"; y = tv.loc[mask, "label"].to_numpy(dtype=np.int8)
    base_rate = float(y.mean()); cap = max(1000, int(np.ceil(.01 * len(y))))
    rows = []; output = {}
    for name, changes in CASES.items():
        rules_cfg = copy.deepcopy(cfg["rules"])
        for section, vals in changes.items(): rules_cfg[section].update(vals)
        t0 = time.perf_counter()
        pred, _ = run_rule_engine_and_structural_stats(tv, rules_cfg, 0, 0, include_reasons=False)
        elapsed = time.perf_counter()-t0; output[name]=pred
        target = "RAPID_PASS_THROUGH" if name.startswith("rapid") else "FAN_IN_FAN_OUT_HUB"
        sm = stats(y, pred.loc[mask, COL[target]].to_numpy(dtype=bool))
        sm_any = stats(y, pred.loc[mask, COL["ANY_RULE"]].to_numpy(dtype=bool))
        rows.append({"case": name, "rule": target, **sm, "any_alerts": sm_any["alerts"], "runtime_sec": elapsed})
        print(f"{name}: alerts={sm['alerts']:,} P={sm['precision']:.4%} lift={sm['lift']:.2f} R={sm['recall']:.4%} F1={sm['f1']:.5f}; ANY={sm_any['alerts']:,}; {elapsed/60:.1f} min", flush=True)
    out = pd.DataFrame(rows); out.to_csv(Path(cfg.get("output_dir", "results")) / "rule_tuning_validation_extra.csv", index=False)
    for section, names in (("rapid_pass_through", [n for n in CASES if n.startswith("rapid")]),
                           ("fan_in_fan_out_hub", [n for n in CASES if n.startswith("hub")])):
        rule = "RAPID_PASS_THROUGH" if section == "rapid_pass_through" else "FAN_IN_FAN_OUT_HUB"
        subset = out[out.case.isin(names)].copy()
        subset["within_cap"] = subset.alerts <= cap
        capped = subset[subset.within_cap]
        if not capped.empty:
            pick = capped.sort_values(["f1", "recall"], ascending=False).iloc[0]
        else:
            best_f1 = subset.f1.max()
            near_best = subset[subset.f1 >= .8 * best_f1]
            pick = near_best.sort_values(["alerts", "f1"], ascending=[True, False]).iloc[0]
        cfg["rules"][section].update(CASES[str(pick.case)][section])
        print(f"selected {section}: {pick.case} (validation alerts {int(pick.alerts):,}, cap {cap:,})", flush=True)
    cp.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("Final validation-tuned rules:", cfg["rules"], flush=True)

if __name__ == "__main__": main()
