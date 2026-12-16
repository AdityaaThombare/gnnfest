"""Label-free past-only risk propagation (G6) seeded by rule triggers."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_past_only_risk_propagation(
    df: pd.DataFrame,
    rule_any_mask: np.ndarray,
    decay_factor: float = 0.5,
    max_hops: int = 3,
    window_hours: float = 168.0,
    seed_weight: float = 1.0,
    max_push_visited: int = 250,
) -> pd.DataFrame:
    """
    Compute G6 propagated risk features using ONLY strictly earlier transactions (ts < ts[i]).

    Seeds are accounts participating in transactions that triggered any rule (label-free).
    When a past transaction j (ts_j < ts_i) is flushed:
      - Past undirected adjacency within window_hours is updated.
      - If rule_any_mask[j] is True, both endpoints u_j and v_j receive direct seed risk,
        which spreads up to max_hops across already-flushed past edges with decay_factor^hop.
      - Additionally, if u_j or v_j already carries risk in the window, one-hop propagation
        carries risk across the new edge (u_j <-> v_j) at hop k+1 <= max_hops.
    """
    t0 = time.perf_counter()
    n = len(df)
    if n == 0:
        return pd.DataFrame(
            {
                "g6_sender_direct_seed": pd.Series(dtype=np.float32),
                "g6_receiver_direct_seed": pd.Series(dtype=np.float32),
                "g6_sender_propagated_risk": pd.Series(dtype=np.float32),
                "g6_receiver_propagated_risk": pd.Series(dtype=np.float32),
                "g6_max_propagated_risk": pd.Series(dtype=np.float32),
            }
        )

    ts_arr = df["ts_sec"].to_numpy()
    senders = df["sender_id"].to_numpy()
    receivers = df["receiver_id"].to_numpy()
    win_sec = int(round(window_hours * 3600))

    s_direct = np.zeros(n, dtype=np.float32)
    r_direct = np.zeros(n, dtype=np.float32)
    s_prop = np.zeros(n, dtype=np.float32)
    r_prop = np.zeros(n, dtype=np.float32)

    # Undirected sliding-window adjacency of past edges
    edge_events: Deque[Tuple[int, str, str]] = deque()
    edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    nbrs: Dict[str, Set[str]] = defaultdict(set)

    # Hop-level risk deques: hop_q[h][acc] = deque[(ts, val)], hop_sum[h][acc] = float
    hop_q = [defaultdict(deque) for _ in range(max_hops + 1)]
    hop_sum = [defaultdict(float) for _ in range(max_hops + 1)]

    def _expire_edges(min_t: int) -> None:
        while edge_events and edge_events[0][0] < min_t:
            _, a, b = edge_events.popleft()
            key = (a, b) if a <= b else (b, a)
            c = edge_counts[key] - 1
            if c <= 0:
                del edge_counts[key]
                nbrs[a].discard(b)
                if not nbrs[a]:
                    nbrs.pop(a, None)
                nbrs[b].discard(a)
                if not nbrs[b]:
                    nbrs.pop(b, None)
            else:
                edge_counts[key] = c

    def _prune_and_read_hop(h: int, acc: str, min_t: int) -> float:
        q_dict = hop_q[h]
        if acc not in q_dict:
            return 0.0
        q = q_dict[acc]
        tot = hop_sum[h][acc]
        while q and q[0][0] < min_t:
            _, val = q.popleft()
            tot -= val
        tot = max(0.0, tot)
        hop_sum[h][acc] = tot
        return tot

    def _add_risk(h: int, acc: str, ts: int, val: float) -> None:
        if val <= 1e-6 or h > max_hops:
            return
        hop_q[h][acc].append((ts, val))
        hop_sum[h][acc] += val

    def _read_total_risk(acc: str, min_t: int) -> Tuple[float, float]:
        d0 = _prune_and_read_hop(0, acc, min_t)
        total = d0
        for h in range(1, max_hops + 1):
            total += _prune_and_read_hop(h, acc, min_t)
        return d0, total

    def _spread_from_seed(seed_acc: str, ts: int) -> None:
        _add_risk(0, seed_acc, ts, seed_weight)
        if max_hops < 1 or decay_factor <= 0:
            return
        visited = {seed_acc}
        frontier: Deque[Tuple[str, int]] = deque([(seed_acc, 0)])
        while frontier:
            curr, depth = frontier.popleft()
            if depth >= max_hops:
                continue
            nxt_depth = depth + 1
            val = seed_weight * (decay_factor ** nxt_depth)
            for nb in nbrs.get(curr, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                _add_risk(nxt_depth, nb, ts, val)
                if len(visited) >= max_push_visited:
                    return
                frontier.append((nb, nxt_depth))

    def _flush_tx(j: int) -> None:
        tj = int(ts_arr[j])
        uj = senders[j]
        vj = receivers[j]
        min_t = tj - win_sec
        _expire_edges(min_t)

        # Propagate existing risk across the newly observed edge (uj <-> vj)
        if uj != vj and max_hops >= 1 and decay_factor > 0:
            for src, dst in ((uj, vj), (vj, uj)):
                for h in range(max_hops):
                    r_h = _prune_and_read_hop(h, src, min_t)
                    if r_h > 1e-6:
                        # Cap incremental edge-transfer impulse to avoid compounding blow-up
                        impulse = min(r_h, seed_weight) * decay_factor
                        _add_risk(h + 1, dst, tj, impulse)

        # Add edge to undirected past graph
        if uj != vj:
            key = (uj, vj) if uj <= vj else (vj, uj)
            edge_events.append((tj, uj, vj))
            edge_counts[key] += 1
            nbrs[uj].add(vj)
            nbrs[vj].add(uj)

        # If tx j triggered a rule, spread seed risk to past neighbors
        if rule_any_mask[j]:
            _spread_from_seed(uj, tj)
            if vj != uj:
                _spread_from_seed(vj, tj)

    flush_idx = 0
    for i in range(n):
        t = int(ts_arr[i])
        while flush_idx < i and int(ts_arr[flush_idx]) < t:
            _flush_tx(flush_idx)
            flush_idx += 1

        min_t = t - win_sec
        u = senders[i]
        v = receivers[i]

        du, pu = _read_total_risk(u, min_t)
        dv, pv = _read_total_risk(v, min_t)

        # log1p-compressed propagated score keeps values bounded while preserving ordering
        s_direct[i] = np.float32(np.log1p(du))
        r_direct[i] = np.float32(np.log1p(dv))
        s_prop[i] = np.float32(np.log1p(pu))
        r_prop[i] = np.float32(np.log1p(pv))

    elapsed = time.perf_counter() - t0
    logger.info("Computed G6 past-only propagated risk for %d rows in %.2fs.", n, elapsed)

    return pd.DataFrame(
        {
            "g6_sender_direct_seed": s_direct,
            "g6_receiver_direct_seed": r_direct,
            "g6_sender_propagated_risk": s_prop,
            "g6_receiver_propagated_risk": r_prop,
            "g6_max_propagated_risk": np.maximum(s_prop, r_prop),
        }
    )
