"""Read-only data/window audit and 200k-row stage scaling probe. Uses project .venv."""
from __future__ import annotations

import time
import threading
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml

from src.data import load_and_prepare_dataframe, parse_patterns_file, read_transactions_csv_preserving_ids
from src.features import build_g1_raw_features, build_g2_account_history_features
from src.graph import compute_rolling_past_communities
from src.propagation import compute_past_only_risk_propagation
from src.rules import run_rule_engine_and_structural_stats


def timed(name, fn):
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    peak = [baseline]
    stop = threading.Event()
    def sample_rss():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            stop.wait(0.02)
    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    peak[0] = max(peak[0], proc.memory_info().rss)
    stop.set()
    sampler.join()
    return result, elapsed, max(0, peak[0] - baseline) / 2**20


def split(df):
    n = len(df)
    ts = df.ts_sec.to_numpy()
    _, starts = np.unique(ts, return_index=True)
    cuts = starts[1:]
    i1 = int(cuts[np.argmin(np.abs(cuts - n * .6))])
    c2 = cuts[cuts > i1]
    i2 = int(c2[np.argmin(np.abs(c2 - n * .8))])
    labels = np.where(np.arange(n) < i1, "train", np.where(np.arange(n) < i2, "val", "test"))
    # Fail closed if a ratio boundary cannot be placed between distinct timestamps.
    assert labels[0] == "train" and len(set(labels)) == 3
    assert df.loc[labels == "train", "ts_sec"].max() < df.loc[labels == "val", "ts_sec"].min()
    assert df.loc[labels == "val", "ts_sec"].max() < df.loc[labels == "test", "ts_sec"].min()
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--probe-date", default=None, help="Choose first contiguous 200k rows on this date")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    raw = read_transactions_csv_preserving_ids(Path(dcfg["transactions_file"]))
    patterns = parse_patterns_file(Path(dcfg["patterns_file"]))
    df = load_and_prepare_dataframe(raw, patterns_df=patterns)
    df["day"] = df.timestamp.dt.strftime("%Y-%m-%d")
    daily = df.groupby("day", sort=True).agg(rows=("label", "size"), positives=("label", "sum"))
    daily["rate_pct"] = daily.positives / daily.rows * 100
    daily["cumulative_positives"] = daily.positives.cumsum()
    print("FULL DATA BY DAY\n" + daily.to_string(float_format=lambda x: f"{x:.4f}"))
    d0 = df.timestamp.min().floor("h")
    first48 = df[df.timestamp < d0 + pd.Timedelta(hours=48)].groupby(df.timestamp.dt.floor("h")).size()
    first48 = first48.reindex(pd.date_range(d0, periods=48, freq="h"), fill_value=0)
    print("\nROWS PER HOUR (FIRST 48 HOURS)\n" + first48.to_string())

    attempt_spans = patterns.groupby("pattern_attempt_id").ts_sec.agg(["min", "max"]) if len(patterns) else pd.DataFrame()
    dates = list(daily.index)
    candidates = [(dates[0], dates[7]), (dates[1], dates[8]), (dates[2], dates[9])]
    # Report three temporal blocks only; selection is left to the user.
    candidate_rows = {}
    for start_day, end_day in candidates:
        lo, hi = pd.Timestamp(start_day), pd.Timestamp(end_day) + pd.Timedelta(days=1)
        w = df[(df.timestamp >= lo) & (df.timestamp < hi)].copy().reset_index(drop=True)
        labs = split(w)
        w["split"] = labs
        interval = int(pd.Timedelta(hours=6).total_seconds())
        t0 = int(w.ts_sec.min())
        w["snap_bin"] = ((w.ts_sec - t0) // interval).astype(np.int32)
        distinct_edges = w.drop_duplicates(["sender_id", "receiver_id"])
        new_edges = distinct_edges.groupby("snap_bin").size().sort_index()
        cumulative = new_edges.cumsum()
        last_count = 0
        snapshot_ts = []
        for k in range(1, int((w.ts_sec.max() - t0) // interval) + 1):
            edge_count = int(new_edges.loc[new_edges.index < k].sum())
            if edge_count >= 5 and edge_count > last_count:
                snapshot_ts.append(t0 + k * interval)
                last_count = edge_count
        snap_rows = []
        candidate_rows[f"{start_day}..{end_day}"] = len(w)
        for s in ("train", "val", "test"):
            part = w[w.split == s]
            a, b = part.ts_sec.min(), part.ts_sec.max()
            n_snap = sum(a < int(x) <= b for x in snapshot_ts)
            positives = int(part.label.sum())
            snap_rows.append((s, len(part), positives, positives / max(len(part), 1) * 100, n_snap))
        complete = 0
        touched = set(w.loc[w.pattern_attempt_id >= 0, "pattern_attempt_id"])
        if len(attempt_spans):
            complete = int(((attempt_spans["min"] >= w.ts_sec.min()) & (attempt_spans["max"] <= w.ts_sec.max())).sum())
        print(f"\nCANDIDATE {start_day}..{end_day} | pattern attempts fully inside window {complete}/{len(attempt_spans)} ({100*complete/max(len(attempt_spans),1):.2f}% of all attempts; {100*complete/max(len(touched),1):.2f}% of touched)")
        print("split rows positives rate_pct snapshots")
        for row in snap_rows:
            print(f"{row[0]:5s} {row[1]:8d} {row[2]:9d} {row[3]:8.4f} {row[4]:9d}")

    if args.tables_only:
        return
    # Stage probe on first contiguous 200k sorted transactions.
    # Pick a fixed contiguous slice with the longest temporal span among coarse
    # 100k-row offsets, avoiding an uninformative all-same-timestamp prefix.
    if args.probe_date:
        day_start = pd.Timestamp(args.probe_date)
        day_rows = np.flatnonzero((df.timestamp >= day_start) & (df.timestamp < day_start + pd.Timedelta(days=1)))
        if len(day_rows) < 200_000:
            raise ValueError(f"Only {len(day_rows)} rows available on {args.probe_date}")
        start_idx = int(day_rows[0])
    else:
        starts = range(0, len(df) - 200_000, 100_000)
        start_idx = max(starts, key=lambda i: int(df.ts_sec.iloc[i + 199_999]) - int(df.ts_sec.iloc[i]))
    probe = df.iloc[start_idx:start_idx + 200_000].drop(columns="day").copy().reset_index(drop=True)
    print(f"\nProbe slice: sorted rows {start_idx}..{start_idx+199_999}, {probe.timestamp.min()} .. {probe.timestamp.max()}")
    probe["tx_id"] = np.arange(len(probe), dtype=np.int64)
    results = []
    (rules, _), sec, mem = timed("rules", lambda: run_rule_engine_and_structural_stats(probe, cfg["rules"]))
    results.append(("rule engine", sec, mem))
    (_, snaps), sec, mem = timed("communities", lambda: compute_rolling_past_communities(probe, 6, 5, 42))
    results.append((f"rolling communities ({len(snaps)} snapshots)", sec, mem))
    (_, g2), sec, mem = timed("features", lambda: (build_g1_raw_features(probe), build_g2_account_history_features(probe)))
    results.append(("G1+G2 features", sec, mem))
    _, sec, mem = timed("propagation", lambda: compute_past_only_risk_propagation(probe, rules.rule_ANY.to_numpy()))
    results.append(("G6 propagation", sec, mem))
    print("\nSCALING PROBE (200k contiguous rows; RSS delta sampled after stage; linear extrapolation only)")
    for name, sec, mem in results:
        all_rows = 5_078_345
        print(f"{name:35s} probe {sec:8.2f}s {mem:8.1f}MB | full 5.08M {sec*all_rows/200_000:.0f}s/{mem*all_rows/200_000:.0f}MB")
        for window_name, nrows in candidate_rows.items():
            print(f"  {window_name:24s} {nrows/1e6:.2f}M rows -> {sec*nrows/200_000:.0f}s/{mem*nrows/200_000:.0f}MB")


if __name__ == "__main__":
    main()
