"""Convert XBlock Ethereum Phishing MulDiGraph.pkl into a gnnfest-compatible CSV slice."""
from __future__ import annotations

import csv
import gc
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PKL_PATH = Path(
    r"E:\Hackathons\TechFiesta'27\.kagglehub_cache\datasets\xblock"
    r"\ethereum-phishing-transaction-network\versions\1"
    r"\Ethereum Phishing Transaction Network\MulDiGraph.pkl"
)
OUT_CSV = Path("data/eth_phishing_slice.csv")
TARGET_EDGES = 1_500_000


def main() -> None:
    if not PKL_PATH.exists():
        raise FileNotFoundError(f"Missing {PKL_PATH}")

    print(f"Loading {PKL_PATH} ({PKL_PATH.stat().st_size / 1e6:.1f} MB)...", flush=True)
    with PKL_PATH.open("rb") as f:
        G = pickle.load(f)

    # Extract node labels (isp == 1 -> phishing node)
    node_dict = getattr(G, "_node", None) or dict(G.nodes(data=True))
    phishing_nodes = {str(n) for n, attrs in node_dict.items() if int(attrs.get("isp", 0)) == 1}
    print(f"Nodes={len(node_dict):,}; Phishing nodes={len(phishing_nodes):,}", flush=True)

    # Extract edges into compact arrays
    u_list: list[str] = []
    v_list: list[str] = []
    amt_list: list[float] = []
    ts_list: list[int] = []
    lbl_list: list[int] = []

    print("Extracting edges...", flush=True)
    for u, v, data in G.edges(data=True):
        us = str(u)
        vs = str(v)
        ts = int(data.get("timestamp", 0))
        amt = float(data.get("amount", 0.0))
        lbl = 1 if (us in phishing_nodes or vs in phishing_nodes) else 0
        u_list.append(us)
        v_list.append(vs)
        amt_list.append(amt)
        ts_list.append(ts)
        lbl_list.append(lbl)

    del G, node_dict
    gc.collect()

    n_total = len(ts_list)
    print(f"Extracted {n_total:,} edges ({sum(lbl_list):,} endpoint-labeled positives, rate={sum(lbl_list)/n_total:.4%})", flush=True)

    ts_arr = np.asarray(ts_list, dtype=np.int64)
    order = np.argsort(ts_arr, kind="mergesort")

    # Find the contiguous window of TARGET_EDGES with a realistic active period (scan 10% steps from 20% to 85%)
    best_start = 0
    best_score = -1
    if n_total > TARGET_EDGES:
        step = max(1, (n_total - TARGET_EDGES) // 12)
        lbl_arr = np.asarray(lbl_list, dtype=np.int8)
        for s in range(0, n_total - TARGET_EDGES + 1, step):
            idx = order[s : s + TARGET_EDGES]
            pos = int(lbl_arr[idx].sum())
            rate = pos / TARGET_EDGES
            t0 = datetime.fromtimestamp(int(ts_arr[idx[0]]), tz=timezone.utc).strftime("%Y-%m-%d")
            t1 = datetime.fromtimestamp(int(ts_arr[idx[-1]]), tz=timezone.utc).strftime("%Y-%m-%d")
            print(f"  Candidate [{s:,}:{s+TARGET_EDGES:,}] {t0}..{t1} | pos={pos:,} ({rate:.3%})", flush=True)
            # Pick a window in the middle/later period with strong positive count (avoiding empty early ETH)
            if pos > best_score and s >= int(n_total * 0.2):
                best_score = pos
                best_start = s
        chosen = order[best_start : best_start + TARGET_EDGES]
    else:
        chosen = order

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(chosen):,} sorted edges to {OUT_CSV}...", flush=True)
    pos_out = 0
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Timestamp",
            "From Bank",
            "Account",
            "To Bank",
            "Account.1",
            "Amount Received",
            "Receiving Currency",
            "Amount Paid",
            "Payment Currency",
            "Payment Format",
            "Is Laundering",
        ])
        for i in chosen:
            ts_str = datetime.fromtimestamp(int(ts_list[i]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            amt_str = f"{amt_list[i]:.8f}"
            lbl = lbl_list[i]
            pos_out += lbl
            w.writerow([
                ts_str,
                "ETH",
                u_list[i],
                "ETH",
                v_list[i],
                amt_str,
                "ETH",
                amt_str,
                "ETH",
                "Transfer",
                lbl,
            ])

    t_lo = datetime.fromtimestamp(int(ts_list[chosen[0]]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    t_hi = datetime.fromtimestamp(int(ts_list[chosen[-1]]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    size_mb = OUT_CSV.stat().st_size / 1e6
    print(f"DONE: {OUT_CSV} | rows={len(chosen):,} | pos={pos_out:,} ({pos_out/len(chosen):.3%}) | {t_lo} .. {t_hi} | {size_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
