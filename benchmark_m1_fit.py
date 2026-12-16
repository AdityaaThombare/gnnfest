"""One isolated 1M-row M1 XGBoost fit benchmark; no test data or scoring."""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
import yaml

from src.data import (
    inspect_and_map_columns,
    parse_patterns_file,
    read_transactions_csv_preserving_ids,
    load_and_prepare_dataframe,
    time_based_split,
)
from src.features import (
    assemble_feature_groups,
    build_g1_raw_features,
    build_g2_account_history_features,
)
from src.graph import compute_rolling_past_communities
from src.rules import run_rule_engine_and_structural_stats


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    tx_path = Path(dcfg["transactions_file"])
    header = pd.read_csv(tx_path, nrows=0)
    col = inspect_and_map_columns(list(header.columns))
    string_keys = ["timestamp", "from_bank", "from_account", "to_bank", "to_account",
                   "payment_currency", "receiving_currency", "payment_format"]
    dtype = {col[k]: str for k in string_keys if col.get(k)}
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
    del raw, patterns
    gc.collect()
    time_based_split(df, float(dcfg.get("train_ratio", .6)), float(dcfg.get("val_ratio", .2)), float(dcfg.get("test_ratio", .2)))
    train = df[df.split == "train"].iloc[:1_000_000].copy().reset_index(drop=True)
    if len(train) != 1_000_000:
        raise RuntimeError(f"Expected 1M training rows, found {len(train)}")
    print(f"Fit rows: {len(train):,}; time range {train.timestamp.min()} .. {train.timestamp.max()}; labels={int(train.label.sum()):,}", flush=True)

    rules, _ = run_rule_engine_and_structural_stats(train, cfg.get("rules", {}))
    comm, snap = compute_rolling_past_communities(
        train,
        float(cfg.get("graph", {}).get("snapshot_interval_hours", 6)),
        int(cfg.get("graph", {}).get("min_snapshot_edges", 5)),
        int(cfg.get("seeds", [42])[0]),
    )
    g1 = build_g1_raw_features(train)
    g2 = build_g2_account_history_features(train, cfg.get("features", {}).get("windows_hours", [1, 24, 168]))
    dummy_g6 = pd.DataFrame({"g6_benchmark_placeholder": np.zeros(len(train), dtype=np.float32)})
    full_x, groups = assemble_feature_groups(g1, g2, rules, comm, dummy_g6, include_g5=True)
    cols = [c for grp in ("G1", "G2", "G3", "G4", "G5") for c in groups[grp]]
    X = full_x.loc[:, cols].astype(np.float32, copy=False)
    y = train.label.to_numpy(dtype=np.int8)
    del df, train, rules, comm, g1, g2, dummy_g6, full_x, groups
    gc.collect()
    print(f"M1 fit matrix: {X.shape[0]:,} rows x {X.shape[1]} float32 features; snapshots={len(snap)}; X={X.memory_usage(index=True, deep=True).sum()/2**20:.1f} MiB", flush=True)

    xcfg = cfg.get("models", {}).get("xgboost", {})
    params = xcfg.get("param_grid", [{}])[0]
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    model = xgb.XGBClassifier(
        n_estimators=int(xcfg.get("n_estimators", 250)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", .08)),
        subsample=float(params.get("subsample", .8)),
        colsample_bytree=float(params.get("colsample_bytree", .8)),
        scale_pos_weight=n_neg / max(1, n_pos),
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
        random_state=42, n_jobs=4,
    )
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
    model.fit(X, y, verbose=False)
    seconds = time.perf_counter() - t0
    peak[0] = max(peak[0], proc.memory_info().rss); stop.set(); thread.join()
    print(f"SINGLE_FIT_SECONDS={seconds:.2f}; PEAK_RSS_DELTA_MIB={(peak[0]-base)/2**20:.1f}; TREES={model.get_booster().num_boosted_rounds()}; THREADS=4", flush=True)
    for label, count, rows in (("original 8 variants x 3 seeds x 3 configs", 72, 1_924_876),
                               ("proposed 3 core x 3 seeds + 5 ablations x 1 seed, 3 configs", 42, 1_924_876)):
        projected = seconds * count * rows / 1_000_000
        print(f"{label}: {count} fits x {rows:,}/1M row-scale = {projected/3600:.2f} hours", flush=True)


if __name__ == "__main__":
    main()
