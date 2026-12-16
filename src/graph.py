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
            su = pd.Series(senders[start:end], copy=False).map(acc_to_comm).fillna("none").to_numpy(dtype=object)
            rv = pd.Series(receivers[start:end], copy=False).map(acc_to_comm).fillna("none").to_numpy(dtype=object)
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
    """
    Step 3b: Build communities on past/train+val graph or snapshot assignments,
    compute size, density, internal vs external flow, share of rule alerts,
    flag suspicious communities, and evaluate flagged communities against labels.
    """
    sub_mask = (df["split"] == split_filter).to_numpy()
    if not sub_mask.any():
        sub_mask = np.ones(len(df), dtype=bool)

    sub_df = df[sub_mask].reset_index(drop=True)
    sub_rules = rule_any_mask[sub_mask]

    # Build collapsed directed graph for the evaluated slice to partition accounts cleanly
    edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for u, v in zip(sub_df["sender_id"].to_numpy(), sub_df["receiver_id"].to_numpy()):
        edge_counts[(u, v)] += 1

    acc_to_comm, comm_stats, _ = _run_louvain_on_edge_dict(edge_counts, seed=seed)
    if not acc_to_comm:
        return pd.DataFrame(), {"num_communities": 0, "num_flagged": 0}

    # Aggregate internal/external flow, rule alerts, and ground-truth laundering counts per community
    internal_flow: Dict[str, float] = defaultdict(float)
    external_flow: Dict[str, float] = defaultdict(float)
    tx_count: Dict[str, int] = defaultdict(int)
    rule_hits: Dict[str, int] = defaultdict(int)
    illicit_tx: Dict[str, int] = defaultdict(int)

    senders = sub_df["sender_id"].to_numpy()
    receivers = sub_df["receiver_id"].to_numpy()
    amounts = sub_df["amount_paid"].to_numpy()
    labels = sub_df["label"].to_numpy()

    for i in range(len(sub_df)):
        u = senders[i]
        v = receivers[i]
        amt = float(amounts[i])
        hit = int(sub_rules[i])
        lbl = int(labels[i])

        cu = acc_to_comm.get(u, "none")
        cv = acc_to_comm.get(v, "none")
        if cu == cv and cu != "none":
            internal_flow[cu] += amt
            tx_count[cu] += 1
            rule_hits[cu] += hit
            illicit_tx[cu] += lbl
        else:
            if cu != "none":
                external_flow[cu] += amt
                tx_count[cu] += 1
                rule_hits[cu] += hit
                illicit_tx[cu] += lbl
            if cv != "none":
                external_flow[cv] += amt
                tx_count[cv] += 1
                rule_hits[cv] += hit
                illicit_tx[cv] += lbl

    min_size = int(cfg_flag.get("min_size", 3))
    min_density = float(cfg_flag.get("min_density", 0.20))
    min_int_ratio = float(cfg_flag.get("min_internal_flow_ratio", 0.50))
    min_rule_share = float(cfg_flag.get("min_rule_alert_share", 0.10))

    rows = []
    for cid, (sz, den) in comm_stats.items():
        if sz < 2:
            continue
        inf = internal_flow[cid]
        exf = external_flow[cid]
        tot_f = inf + exf
        int_ratio = inf / tot_f if tot_f > 0 else 0.0
        n_tx = tx_count[cid]
        r_share = rule_hits[cid] / n_tx if n_tx > 0 else 0.0
        il_cnt = illicit_tx[cid]
        flagged = int(
            (sz >= min_size)
            and (den >= min_density)
            and (int_ratio >= min_int_ratio)
            and (r_share >= min_rule_share)
        )
        rows.append(
            {
                "community_id": cid,
                "size": sz,
                "density": round(den, 6),
                "internal_flow": round(inf, 2),
                "external_flow": round(exf, 2),
                "internal_flow_ratio": round(int_ratio, 6),
                "tx_count": n_tx,
                "rule_alert_count": rule_hits[cid],
                "rule_alert_share": round(r_share, 6),
                "illicit_tx_count": il_cnt,
                "is_illicit_community": int(il_cnt > 0),
                "flagged": flagged,
            }
        )

    comm_report_df = pd.DataFrame(rows)
    if comm_report_df.empty:
        return comm_report_df, {"num_communities": 0, "num_flagged": 0}

    y_true = comm_report_df["is_illicit_community"].to_numpy()
    y_pred = comm_report_df["flagged"].to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Also compute fraction of illicit transactions touching flagged communities
    flagged_cids = set(comm_report_df[comm_report_df["flagged"] == 1]["community_id"])
    flagged_accounts = {acc for acc, cid in acc_to_comm.items() if cid in flagged_cids}
    il_mask = labels == 1
    total_illicit_tx = int(il_mask.sum())
    captured_illicit_tx = int(
        sum(
            1
            for i in np.where(il_mask)[0]
            if senders[i] in flagged_accounts or receivers[i] in flagged_accounts
        )
    )

    summary = {
        "split": split_filter,
        "num_communities": int(len(comm_report_df)),
        "num_flagged": int(y_pred.sum()),
        "num_illicit_communities": int(y_true.sum()),
        "community_precision": round(prec, 6),
        "community_recall": round(rec, 6),
        "community_f1": round(f1, 6),
        "illicit_tx_captured_by_flagged_communities": captured_illicit_tx,
        "total_illicit_tx": total_illicit_tx,
        "illicit_tx_capture_rate": round(
            captured_illicit_tx / total_illicit_tx if total_illicit_tx > 0 else 0.0, 6
        ),
    }
    return comm_report_df, summary
