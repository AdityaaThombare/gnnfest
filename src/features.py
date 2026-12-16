"""Strict past-only feature builder grouped into G1..G5 (G6 added by propagation.py)."""

from __future__ import annotations

import logging
import time
import zlib
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _stable_hash_code(series: pd.Series, mod: int = 10000) -> np.ndarray:
    """Stateless, leakage-free deterministic integer encoding for categorical strings."""
    cache: Dict[str, int] = {}
    out = np.empty(len(series), dtype=np.int32)
    vals = series.astype(str).to_numpy()
    for i, s in enumerate(vals):
        code = cache.get(s)
        if code is None:
            code = int(zlib.crc32(s.encode("utf-8")) % mod)
            cache[s] = code
        out[i] = code
    return out


def build_g1_raw_features(df: pd.DataFrame, include_day_of_week: bool = False) -> pd.DataFrame:
    """G1 raw features: amount, currencies, payment format, same-bank flag, time of day."""
    amt_paid = df["amount_paid"].to_numpy(dtype=np.float32)
    amt_recv = df["amount_received"].to_numpy(dtype=np.float32)
    ts_dt = df["timestamp"]

    g1 = pd.DataFrame(
        {
            "g1_amount_paid": amt_paid,
            "g1_log_amount_paid": np.log1p(np.maximum(amt_paid, 0.0)).astype(np.float32),
            "g1_amount_received": amt_recv,
            "g1_amount_ratio": (amt_recv / (amt_paid + 1e-6)).astype(np.float32),
            "g1_same_bank": df["same_bank"].to_numpy(dtype=np.int8),
            "g1_same_currency": (
                df["payment_currency"].to_numpy() == df["receiving_currency"].to_numpy()
            ).astype(np.int8),
            "g1_hour_of_day": ts_dt.dt.hour.to_numpy(dtype=np.int8),
            "g1_payment_format_code": _stable_hash_code(df["payment_format"]),
            "g1_payment_currency_code": _stable_hash_code(df["payment_currency"]),
            "g1_receiving_currency_code": _stable_hash_code(df["receiving_currency"]),
        }
    )
    if include_day_of_week:
        g1["g1_day_of_week"] = ts_dt.dt.dayofweek.to_numpy(dtype=np.int8)
    return g1


def build_g2_account_history_features(
    df: pd.DataFrame, windows_hours: List[float] | None = None
) -> pd.DataFrame:
    """
    G2 account history features (strictly past-only: ts < ts[i]):
    - cumulative in/out degree
    - in/out counts and amounts in windows (default 1h, 24h, 7d)
    - unique past counterparties (in and out)
    - time since last receive / send (seconds, -1 if no prior event)
    """
    t0 = time.perf_counter()
    if windows_hours is None:
        windows_hours = [1.0, 24.0, 168.0]
    w_secs = [int(round(h * 3600)) for h in windows_hours]
    w_names = ["1h", "24h", "7d"] if len(w_secs) == 3 else [f"{int(h)}h" for h in windows_hours]

    n = len(df)
    ts_arr = df["ts_sec"].to_numpy()
    senders = df["sender_id"].to_numpy()
    receivers = df["receiver_id"].to_numpy()
    amt_paid = df["amount_paid"].to_numpy()
    amt_recv = df["amount_received"].to_numpy()

    # Output columns
    cols: Dict[str, np.ndarray] = {
        "g2_sender_past_out_deg": np.zeros(n, dtype=np.int32),
        "g2_sender_past_in_deg": np.zeros(n, dtype=np.int32),
        "g2_receiver_past_out_deg": np.zeros(n, dtype=np.int32),
        "g2_receiver_past_in_deg": np.zeros(n, dtype=np.int32),
        "g2_sender_unique_out": np.zeros(n, dtype=np.int32),
        "g2_sender_unique_in": np.zeros(n, dtype=np.int32),
        "g2_receiver_unique_out": np.zeros(n, dtype=np.int32),
        "g2_receiver_unique_in": np.zeros(n, dtype=np.int32),
        "g2_sender_sec_since_send": np.full(n, -1.0, dtype=np.float32),
        "g2_sender_sec_since_recv": np.full(n, -1.0, dtype=np.float32),
        "g2_receiver_sec_since_send": np.full(n, -1.0, dtype=np.float32),
        "g2_receiver_sec_since_recv": np.full(n, -1.0, dtype=np.float32),
    }
    for wn in w_names:
        for role in ("sender", "receiver"):
            for d in ("in", "out"):
                cols[f"g2_{role}_{d}_cnt_{wn}"] = np.zeros(n, dtype=np.int32)
                cols[f"g2_{role}_{d}_amt_{wn}"] = np.zeros(n, dtype=np.float32)

    # Cumulative states
    cum_out_deg: Dict[str, int] = defaultdict(int)
    cum_in_deg: Dict[str, int] = defaultdict(int)
    uniq_out: Dict[str, Set[str]] = defaultdict(set)
    uniq_in: Dict[str, Set[str]] = defaultdict(set)
    last_send_ts: Dict[str, int] = {}
    last_recv_ts: Dict[str, int] = {}

    # Sliding window deques per window index w_idx -> account -> deque[(ts, amt)] and running sum
    num_w = len(w_secs)
    out_q: List[Dict[str, Deque[Tuple[int, float]]]] = [defaultdict(deque) for _ in range(num_w)]
    out_s: List[Dict[str, float]] = [defaultdict(float) for _ in range(num_w)]
    in_q: List[Dict[str, Deque[Tuple[int, float]]]] = [defaultdict(deque) for _ in range(num_w)]
    in_s: List[Dict[str, float]] = [defaultdict(float) for _ in range(num_w)]

    def _flush(j: int) -> None:
        tj = int(ts_arr[j])
        uj = senders[j]
        vj = receivers[j]
        ap = float(amt_paid[j])
        ar = float(amt_recv[j])

        cum_out_deg[uj] += 1
        cum_in_deg[vj] += 1
        uniq_out[uj].add(vj)
        uniq_in[vj].add(uj)
        last_send_ts[uj] = tj
        last_recv_ts[vj] = tj

        for wi in range(num_w):
            out_q[wi][uj].append((tj, ap))
            out_s[wi][uj] += ap
            in_q[wi][vj].append((tj, ar))
            in_s[wi][vj] += ar

    def _prune_and_read(
        q_dict: Dict[str, Deque[Tuple[int, float]]],
        s_dict: Dict[str, float],
        acc: str,
        min_t: int,
    ) -> Tuple[int, float]:
        if acc not in q_dict:
            return 0, 0.0
        q = q_dict[acc]
        tot = s_dict[acc]
        while q and q[0][0] < min_t:
            _, a = q.popleft()
            tot -= a
        tot = max(0.0, tot)
        s_dict[acc] = tot
        return len(q), tot

    flush_idx = 0
    for i in range(n):
        t = int(ts_arr[i])
        while flush_idx < i and int(ts_arr[flush_idx]) < t:
            _flush(flush_idx)
            flush_idx += 1

        u = senders[i]
        v = receivers[i]

        cols["g2_sender_past_out_deg"][i] = cum_out_deg.get(u, 0)
        cols["g2_sender_past_in_deg"][i] = cum_in_deg.get(u, 0)
        cols["g2_receiver_past_out_deg"][i] = cum_out_deg.get(v, 0)
        cols["g2_receiver_past_in_deg"][i] = cum_in_deg.get(v, 0)

        cols["g2_sender_unique_out"][i] = len(uniq_out[u]) if u in uniq_out else 0
        cols["g2_sender_unique_in"][i] = len(uniq_in[u]) if u in uniq_in else 0
        cols["g2_receiver_unique_out"][i] = len(uniq_out[v]) if v in uniq_out else 0
        cols["g2_receiver_unique_in"][i] = len(uniq_in[v]) if v in uniq_in else 0

        if u in last_send_ts:
            cols["g2_sender_sec_since_send"][i] = float(t - last_send_ts[u])
        if u in last_recv_ts:
            cols["g2_sender_sec_since_recv"][i] = float(t - last_recv_ts[u])
        if v in last_send_ts:
            cols["g2_receiver_sec_since_send"][i] = float(t - last_send_ts[v])
        if v in last_recv_ts:
            cols["g2_receiver_sec_since_recv"][i] = float(t - last_recv_ts[v])

        for wi, (w_sec, wn) in enumerate(zip(w_secs, w_names)):
            min_t = t - w_sec
            c, s = _prune_and_read(out_q[wi], out_s[wi], u, min_t)
            cols[f"g2_sender_out_cnt_{wn}"][i] = c
            cols[f"g2_sender_out_amt_{wn}"][i] = np.float32(s)

            c, s = _prune_and_read(in_q[wi], in_s[wi], u, min_t)
            cols[f"g2_sender_in_cnt_{wn}"][i] = c
            cols[f"g2_sender_in_amt_{wn}"][i] = np.float32(s)

            c, s = _prune_and_read(out_q[wi], out_s[wi], v, min_t)
            cols[f"g2_receiver_out_cnt_{wn}"][i] = c
            cols[f"g2_receiver_out_amt_{wn}"][i] = np.float32(s)

            c, s = _prune_and_read(in_q[wi], in_s[wi], v, min_t)
            cols[f"g2_receiver_in_cnt_{wn}"][i] = c
            cols[f"g2_receiver_in_amt_{wn}"][i] = np.float32(s)

    elapsed = time.perf_counter() - t0
    logger.info("Built G2 account history features for %d rows in %.2fs.", n, elapsed)
    return pd.DataFrame(cols)


def assemble_feature_groups(
    g1_df: pd.DataFrame,
    g2_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    comm_df: pd.DataFrame,
    g6_df: pd.DataFrame,
    include_g5: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Combine G1..G6 into a single feature matrix and return column lists per group."""
    g3_cols = [
        "g3_pass_through_ratio",
        "g3_sender_fan_in",
        "g3_sender_fan_out",
        "g3_receiver_fan_in",
        "g3_receiver_fan_out",
        "g3_chain_depth",
    ]
    g4_cols = ["g4_cycle_flag", "g4_cycle_length"]

    g5_df = pd.DataFrame(
        {
            "g5_sender_comm_size": comm_df["sender_comm_size"].to_numpy(dtype=np.float32),
            "g5_sender_comm_density": comm_df["sender_comm_density"].to_numpy(dtype=np.float32),
            "g5_receiver_comm_size": comm_df["receiver_comm_size"].to_numpy(dtype=np.float32),
            "g5_receiver_comm_density": comm_df["receiver_comm_density"].to_numpy(dtype=np.float32),
            "g5_same_community": comm_df["same_community"].to_numpy(dtype=np.float32),
            "g5_sender_has_community": comm_df["sender_has_community"].to_numpy(dtype=np.float32),
            "g5_receiver_has_community": comm_df["receiver_has_community"].to_numpy(dtype=np.float32),
        }
    )

    parts = [g1_df, g2_df, rules_df[g3_cols + g4_cols]]
    if include_g5:
        parts.append(g5_df)
    parts.append(g6_df)

    full_X = pd.concat(parts, axis=1)
    groups = {
        "G1": list(g1_df.columns),
        "G2": list(g2_df.columns),
        "G3": g3_cols,
        "G4": g4_cols,
        "G5": list(g5_df.columns) if include_g5 else [],
        "G6": list(g6_df.columns),
    }
    return full_X, groups
