"""Directed temporal graph utilities and rolling past-only Louvain communities."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_collapsed_directed_graph(
    senders: np.ndarray,
    receivers: np.ndarray,
    amounts: np.ndarray,
) -> nx.DiGraph:
    """Build a directed graph with repeated (u, v) transfers collapsed into weight & amount_sum."""
    edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    edge_amounts: Dict[Tuple[str, str], float] = defaultdict(float)

    for u, v, amt in zip(senders, receivers, amounts):
        key = (u, v)
        edge_counts[key] += 1
        edge_amounts[key] += float(amt)

    g = nx.DiGraph()
    for (u, v) in sorted(edge_counts.keys()):
        g.add_edge(u, v, weight=edge_counts[(u, v)], amount_sum=edge_amounts[(u, v)])
    return g


def _run_louvain_on_edge_dict(
    edge_counts: Dict[Tuple[str, str], int],
    seed: int = 42,
) -> Tuple[Dict[str, str], Dict[str, Tuple[int, float]], nx.DiGraph]:
    """Run Louvain on an undirected weighted projection of strictly past edges."""
    g_dir = nx.DiGraph()
    g_undir = nx.Graph()

    for (u, v) in sorted(edge_counts.keys()):
        w = edge_counts[(u, v)]
        g_dir.add_edge(u, v, weight=w)
        if u == v:
            continue
        if g_undir.has_edge(u, v):
            g_undir[u][v]["weight"] += w
        else:
            g_undir.add_edge(u, v, weight=w)

    if g_undir.number_of_edges() == 0:
        return {}, {}, g_dir

    communities = nx.community.louvain_communities(g_undir, weight="weight", seed=seed)
    # Sort communities deterministically by smallest member ID
    sorted_comms = sorted((sorted(c) for c in communities), key=lambda c: c[0])

    acc_to_comm: Dict[str, str] = {}
    comm_stats: Dict[str, Tuple[int, float]] = {}

    for idx, members in enumerate(sorted_comms):
        cid = f"c{idx}"
        size = len(members)
        if size > 1:
            sub = g_dir.subgraph(members)
            density = float(nx.density(sub))
        else:
            density = 0.0
        comm_stats[cid] = (size, density)
        for m in members:
            acc_to_comm[m] = cid

    return acc_to_comm, comm_stats, g_dir


def compute_rolling_past_communities(
    df: pd.DataFrame,
    snapshot_interval_hours: float = 24.0,
    min_snapshot_edges: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Compute rolling past-only community features (G5) at fixed snapshot boundaries.

    Boundary B_k = t_0 + k * interval_sec.
    Transactions in [B_k, B_{k+1}) only observe communities built from transactions strictly < B_k.
    Accounts not present in any snapshot (or before B_1) are assigned community_id='none',
    size=0, density=0.0.
    """
    t_start = time.perf_counter()
    n = len(df)
    if n == 0:
        return pd.DataFrame(
            {
                "sender_comm_id": pd.Series(dtype=object),
                "receiver_comm_id": pd.Series(dtype=object),
                "sender_comm_size": pd.Series(dtype=np.int32),
                "sender_comm_density": pd.Series(dtype=np.float32),
                "receiver_comm_size": pd.Series(dtype=np.int32),
                "receiver_comm_density": pd.Series(dtype=np.float32),
                "same_community": pd.Series(dtype=np.int8),
                "sender_has_community": pd.Series(dtype=np.int8),
                "receiver_has_community": pd.Series(dtype=np.int8),
            }
        ), []

    ts = df["ts_sec"].to_numpy()
    senders = df["sender_id"].to_numpy()
    receivers = df["receiver_id"].to_numpy()

    interval_sec = max(1, int(round(snapshot_interval_hours * 3600.0)))
    t0 = int(ts[0])

    sender_comm_id = np.full(n, "none", dtype=object)
    receiver_comm_id = np.full(n, "none", dtype=object)
    sender_comm_size = np.zeros(n, dtype=np.int32)
    sender_comm_density = np.zeros(n, dtype=np.float32)
    receiver_comm_size = np.zeros(n, dtype=np.int32)
    receiver_comm_density = np.zeros(n, dtype=np.float32)
    same_community = np.zeros(n, dtype=np.int8)
    sender_has_comm = np.zeros(n, dtype=np.int8)
    receiver_has_comm = np.zeros(n, dtype=np.int8)

    edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    acc_to_comm: Dict[str, str] = {}
    comm_stats: Dict[str, Tuple[int, float]] = {}
    snapshot_records: List[Dict[str, Any]] = []

    current_k = 0
    next_boundary = t0 + interval_sec
    last_computed_edge_count = 0

    # Work a whole time bucket at once.  The former per-transaction Python loop
    # did millions of dictionary lookups; batching preserves the same boundary
    # semantics while making full-window runs practical.
    bucket_ids = ((ts - t0) // interval_sec).astype(np.int64)
    bucket_starts = np.searchsorted(bucket_ids, np.arange(int(bucket_ids[-1]) + 2), side="left")
    for current_k in range(int(bucket_ids[-1]) + 1):
        start, end = int(bucket_starts[current_k]), int(bucket_starts[current_k + 1])
        next_boundary = t0 + (current_k + 1) * interval_sec

        if current_k > 0 and len(edge_counts) >= min_snapshot_edges and len(edge_counts) > last_computed_edge_count:
            acc_to_comm, comm_stats, _ = _run_louvain_on_edge_dict(edge_counts, seed=seed)
            acc_to_comm = {acc: f"s{current_k}_{cid}" for acc, cid in acc_to_comm.items()}
            comm_stats = {f"s{current_k}_{cid}": st for cid, st in comm_stats.items()}
            last_computed_edge_count = len(edge_counts)
            snapshot_records.append({"snapshot_idx": current_k, "boundary_ts_sec": next_boundary,
                                     "num_edges": len(edge_counts), "num_communities": len(comm_stats)})

        if end > start:
            su = pd.Series(senders[start:end], copy=False).map(acc_to_comm).astype(object).where(
                lambda s: s.notna(), "none"
            ).to_numpy(dtype=object)
            rv = pd.Series(receivers[start:end], copy=False).map(acc_to_comm).astype(object).where(
                lambda s: s.notna(), "none"
            ).to_numpy(dtype=object)
            sender_comm_id[start:end] = su
            receiver_comm_id[start:end] = rv
            same_community[start:end] = ((su != "none") & (su == rv)).astype(np.int8)
            for ids, sizes, densities, has in ((su, sender_comm_size, sender_comm_density, sender_has_comm),
                                               (rv, receiver_comm_size, receiver_comm_density, receiver_has_comm)):
                present = ids != "none"
                if present.any():
                    sizes[start:end][present] = np.fromiter((comm_stats[c][0] for c in ids[present]), dtype=np.int32, count=int(present.sum()))
                    densities[start:end][present] = np.fromiter((comm_stats[c][1] for c in ids[present]), dtype=np.float32, count=int(present.sum()))
                    has[start:end][present] = 1

            # Aggregate this bucket's edges only after assigning its past state.
            bucket_edges = pd.DataFrame({"u": senders[start:end], "v": receivers[start:end]}).groupby(["u", "v"], sort=False).size()
            for (u, v), count in bucket_edges.items():
                edge_counts[(u, v)] += int(count)

    elapsed = time.perf_counter() - t_start
    logger.info(
        "Computed rolling past-only communities: %d snapshots in %.2fs.",
        len(snapshot_records),
        elapsed,
    )

    out = pd.DataFrame(
        {
            "sender_comm_id": sender_comm_id,
            "receiver_comm_id": receiver_comm_id,
            "sender_comm_size": sender_comm_size,
            "sender_comm_density": sender_comm_density,
            "receiver_comm_size": receiver_comm_size,
            "receiver_comm_density": receiver_comm_density,
            "same_community": same_community,
            "sender_has_community": sender_has_comm,
            "receiver_has_community": receiver_has_comm,
        }
    )
    return out, snapshot_records


def evaluate_and_flag_communities(
    df: pd.DataFrame,
    comm_df: pd.DataFrame,
    rule_any_mask: np.ndarray,
    cfg_flag: Dict[str, Any],
    split_filter: str = "test",
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate community flags prospectively using rolling past-only assignments.

    A transaction is scored before its timestamp group updates community history.
    Its community assignment/size/density comes from ``compute_rolling_past_communities``;
    rule-hit and internal-flow rates come only from earlier transaction groups. Labels
    are read only after flags are fixed, for retrospective metric calculation.
    """
    if len(df) != len(comm_df) or len(df) != len(rule_any_mask):
        raise ValueError("df, comm_df, and rule_any_mask must have equal lengths")
    if "ts_sec" not in df or "split" not in df or "label" not in df:
        raise ValueError("df must contain ts_sec, split, and label columns")

    min_size = int(cfg_flag.get("min_size", 3))
    min_density = float(cfg_flag.get("min_density", 0.20))
    min_int_ratio = float(cfg_flag.get("min_internal_flow_ratio", 0.50))
    min_rule_share = float(cfg_flag.get("min_rule_alert_share", 0.10))
    n = len(df)
    ts = df["ts_sec"].to_numpy()
    splits = df["split"].to_numpy()
    labels = df["label"].to_numpy(dtype=np.int8)
    rules = np.asarray(rule_any_mask, dtype=bool)
    senders = df["sender_id"].to_numpy()
    receivers = df["receiver_id"].to_numpy()
    amounts = df["amount_paid"].to_numpy(dtype=np.float64)
    sc = comm_df["sender_comm_id"].to_numpy()
    rc = comm_df["receiver_comm_id"].to_numpy()
    ss = comm_df["sender_comm_size"].to_numpy()
    rs = comm_df["receiver_comm_size"].to_numpy()
    sd = comm_df["sender_comm_density"].to_numpy()
    rd = comm_df["receiver_comm_density"].to_numpy()
    target = splits == split_filter

    # State keyed by snapshot-specific community ID. Each entry tracks prior endpoint
    # activity, prior rule hits, and prior within-community volume (labels never enter).
    hist: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    flagged_tx = np.zeros(n, dtype=bool)
    flagged_seen: Dict[str, Dict[str, float]] = {}
    i = 0
    while i < n:
        j = i + 1
        while j < n and ts[j] == ts[i]:
            j += 1
        # Score the entire timestamp group from strictly earlier state.
        for k in range(i, j):
            cids = set()
            if sc[k] != "none": cids.add(str(sc[k]))
            if rc[k] != "none": cids.add(str(rc[k]))
            for cid in cids:
                cnt, hits, internal, total = hist[cid]
                ratio = internal / total if total else 0.0
                share = hits / cnt if cnt else 0.0
                if (cnt > 0 and ratio >= min_int_ratio and share >= min_rule_share
                        and ((cid == str(sc[k]) and ss[k] >= min_size and sd[k] >= min_density)
                             or (cid == str(rc[k]) and rs[k] >= min_size and rd[k] >= min_density))):
                    if target[k]:
                        flagged_tx[k] = True
                    rec = flagged_seen.setdefault(cid, {"size": 0.0, "density": 0.0, "n": 0.0})
                    rec["size"] = max(rec["size"], float(ss[k] if cid == str(sc[k]) else rs[k]))
                    rec["density"] = max(rec["density"], float(sd[k] if cid == str(sc[k]) else rd[k]))
                    rec["n"] += float(target[k])
        # Only after scoring the timestamp, update history from its transactions.
        for k in range(i, j):
            cu, cv = str(sc[k]), str(rc[k])
            cids = {c for c in (cu, cv) if c != "none"}
            for cid in cids:
                h = hist[cid]
                h[0] += 1.0
                h[1] += float(rules[k])
                h[3] += float(amounts[k])
                if cu == cv == cid:
                    h[2] += float(amounts[k])
        i = j

    # Metrics are computed on target rows only, after their predictions are fixed.
    stats: Dict[str, Dict[str, float]] = defaultdict(lambda: {"n": 0.0, "positives": 0.0, "flagged": 0.0})
    for k in np.flatnonzero(target):
        for cid in {str(sc[k]), str(rc[k])} - {"none"}:
            row = stats[cid]
            row["n"] += 1
            row["positives"] += float(labels[k] == 1)
            row["flagged"] += float(flagged_tx[k])
    rows = []
    for cid, st in stats.items():
        seen = flagged_seen.get(cid, {})
        rows.append({"community_id": cid, "size": int(seen.get("size", 0)),
                     "density": round(seen.get("density", 0.0), 6),
                     "tx_count": int(st["n"]), "illicit_tx_count": int(st["positives"]),
                     "flagged_test_transactions": int(st["flagged"]),
                     "flagged": int(cid in flagged_seen)})
    report = pd.DataFrame(rows)
    y = labels[target]
    pred = flagged_tx[target]
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    summary = {"split": split_filter, "evaluation_method": "strictly_past_only_timestamp_grouped",
               "num_communities_evaluated": int(len(report)), "num_flagged": int(pred.sum()),
               "true_positives": tp, "false_positives": fp, "false_negatives": fn,
               "transaction_precision": round(precision, 6), "transaction_recall": round(recall, 6),
               "total_test_transactions": int(target.sum()), "total_illicit_tx": int((y == 1).sum())}
    return report, summary
