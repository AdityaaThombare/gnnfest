"""Rule-only metrics for the configured sample time window; never trains models."""
from __future__ import annotations

import time
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml

from src.data import inspect_and_map_columns, parse_patterns_file, load_and_prepare_dataframe
from src.rules import run_rule_engine_and_structural_stats


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    tx_path = Path(dcfg["transactions_file"])
    header = pd.read_csv(tx_path, nrows=0)
    col = inspect_and_map_columns(list(header.columns))
    keys = ["timestamp", "from_bank", "from_account", "to_bank", "to_account",
            "payment_currency", "receiving_currency", "payment_format"]
    dtype = {col[k]: str for k in keys if col.get(k)}
    start = pd.Timestamp(dcfg["time_window"]["start_day"])
    end = pd.Timestamp(dcfg["time_window"]["end_day"]) + pd.Timedelta(days=1)
    chunks = []
    for chunk in pd.read_csv(tx_path, dtype=dtype, low_memory=False, chunksize=250_000):
        ts = pd.to_datetime(chunk[col["timestamp"]], errors="coerce")
        mask = (ts >= start) & (ts < end)
        if mask.any():
            chunks.append(chunk.loc[mask].copy())
    raw = pd.concat(chunks, ignore_index=True)
    del chunks
    patterns = parse_patterns_file(Path(dcfg["patterns_file"]))
    df = load_and_prepare_dataframe(raw, patterns_df=patterns)
    del raw
    epoch = pd.Timestamp("1970-01-01")
    start_sec = int((start - epoch) // pd.Timedelta(seconds=1))
    end_sec = int((end - epoch) // pd.Timedelta(seconds=1))
    spans = patterns.groupby("pattern_attempt_id").ts_sec.agg(["min", "max"])
    complete_ids = set(spans.index[(spans["min"] >= start_sec) & (spans["max"] < end_sec)])
    touched_ids = set(df.loc[df.pattern_attempt_id >= 0, "pattern_attempt_id"].unique())
    print(f"Window={start.date()}..{(end-pd.Timedelta(days=1)).date()} rows={len(df):,} positives={int(df.label.sum()):,} pattern_rows={(df.pattern_type != 'NONE').sum():,}", flush=True)
    print(f"Pattern attempts: fully_inside={len(complete_ids)}/{len(spans)} all attempts; touched={len(touched_ids)}", flush=True)

    needed = ["tx_id", "ts_sec", "timestamp", "sender_id", "receiver_id", "amount_paid",
              "amount_received", "label", "pattern_type", "pattern_attempt_id"]
    df = df[needed].copy()
    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = [base]
    stop = threading.Event()
    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            stop.wait(.02)
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    t0 = time.perf_counter()
    rules, _ = run_rule_engine_and_structural_stats(
        df, cfg.get("rules", {}), max_exported_cycles=0, max_exported_chains=0
    )
    elapsed = time.perf_counter() - t0
    peak[0] = max(peak[0], proc.memory_info().rss); stop.set(); thread.join()
    print(f"Rule engine runtime={elapsed:.2f}s; peak RSS increase={(peak[0]-base)/2**20:.1f} MiB", flush=True)

    cols = [("CYCLE", "rule_CYCLE"), ("RAPID_PASS_THROUGH", "rule_RAPID_PASS_THROUGH"),
            ("FAN_IN_FAN_OUT_HUB", "rule_FAN_IN_FAN_OUT_HUB"),
            ("LAYERING_CHAIN", "rule_LAYERING_CHAIN"), ("ANY_RULE", "rule_ANY")]
    y = df.label.to_numpy(dtype=np.int8)
    overall = []
    for name, c in cols:
        p = rules[c].to_numpy(dtype=np.int8)
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        overall.append((name, int(p.sum()), tp, fp, fn,
                        tp / max(1, tp + fp), tp / max(1, tp + fn)))
    print("\nOVERALL (all window transactions)\nrule alerts TP FP FN precision recall")
    for row in overall:
        print(f"{row[0]:24s} {row[1]:8d} {row[2]:7d} {row[3]:8d} {row[4]:6d} {row[5]:.6f} {row[6]:.6f}")

    print("\nPATTERN ROW RECALL by type (pattern file rows matched to transactions)")
    print("pattern_type rule all_rows hits_all recall_all complete_attempt_rows hits_complete recall_complete")
    pats = sorted(set(df.pattern_type) - {"NONE"})
    pids = df.pattern_attempt_id.to_numpy()
    ptypes = df.pattern_type.to_numpy()
    for pat in pats:
        all_mask = (ptypes == pat) & (pids >= 0)
        complete_mask = all_mask & np.isin(pids, list(complete_ids))
        for name, c in cols:
            pred = rules[c].to_numpy(dtype=np.int8)
            n_all = int(all_mask.sum()); n_complete = int(complete_mask.sum())
            hits_all = int((all_mask & (pred == 1)).sum())
            hits_complete = int((complete_mask & (pred == 1)).sum())
            print(f"{pat:18s} {name:24s} {n_all:8d} {hits_all:9d} {hits_all/max(n_all,1):.6f} {n_complete:20d} {hits_complete:13d} {hits_complete/max(n_complete,1):.6f}")


if __name__ == "__main__":
    main()
