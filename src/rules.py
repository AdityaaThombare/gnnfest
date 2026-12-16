"""Explainable past-only rule engine, G3/G4 structural stats, and cycle/chain export."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class _WindowAdj:
    """Sliding time-window directed adjacency supporting O(1) amortized expiration."""

    def __init__(self, window_sec: int) -> None:
        self.window_sec = window_sec
        self.edge_events: Deque[Tuple[int, str, str]] = deque()
        self.edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.out_adj: Dict[str, Set[str]] = defaultdict(set)
        self.in_adj: Dict[str, Set[str]] = defaultdict(set)
        # Store most recent edge (ts, amt) per directed pair for cycle reconstruction
        self.last_edge_info: Dict[Tuple[str, str], Tuple[int, float]] = {}

    def expire_before(self, min_ts: int) -> None:
        while self.edge_events and self.edge_events[0][0] < min_ts:
            _, u, v = self.edge_events.popleft()
            key = (u, v)
            cnt = self.edge_counts[key] - 1
            if cnt <= 0:
                del self.edge_counts[key]
                self.out_adj[u].discard(v)
                if not self.out_adj[u]:
                    self.out_adj.pop(u, None)
                self.in_adj[v].discard(u)
                if not self.in_adj[v]:
                    self.in_adj.pop(v, None)
                self.last_edge_info.pop(key, None)
            else:
                self.edge_counts[key] = cnt

    def add_edge(self, ts: int, u: str, v: str, amt: float) -> None:
        self.edge_events.append((ts, u, v))
        self.edge_counts[(u, v)] += 1
        self.out_adj[u].add(v)
        self.in_adj[v].add(u)
        self.last_edge_info[(u, v)] = (ts, amt)

    def find_shortest_path(
        self, start: str, target: str, max_hops: int, max_visited: int = 2000
    ) -> Optional[List[str]]:
        """
        Bounded shortest-path search from start to target up to max_hops edges.

        Complexity:
        - max_hops == 1: O(1)
        - max_hops == 2: O(min(|N+(start)|, |N-(target)|))
        - max_hops == 3: O(min(|N+(start)| * avg_deg, |N-(target)| * avg_deg)), meet-in-the-middle
        - max_hops >= 4: bounded BFS capped at max_visited nodes.
        """
        if max_hops < 1:
            return None
        out_start = self.out_adj.get(start)
        in_target = self.in_adj.get(target)
        if not out_start or not in_target:
            return None

        # Depth 1
        if target in out_start:
            return [start, target]
        if max_hops == 1:
            return None

        # Depth 2: start -> w -> target
        if len(out_start) <= len(in_target):
            for w in out_start:
                if w != start and w != target and w in in_target:
                    return [start, w, target]
        else:
            for w in in_target:
                if w != start and w != target and w in out_start:
                    return [start, w, target]
        if max_hops == 2:
            return None

        # Depth 3: start -> w1 -> w2 -> target (meet-in-the-middle)
        if max_hops == 3:
            visited = 0
            for w1 in out_start:
                if w1 == start or w1 == target:
                    continue
                n_w1 = self.out_adj.get(w1)
                if not n_w1:
                    continue
                for w2 in n_w1:
                    visited += 1
                    if visited > max_visited:
                        return None
                    if w2 != start and w2 != target and w2 != w1 and w2 in in_target:
                        return [start, w1, w2, target]
            return None

        # General bounded BFS for max_hops >= 4
        q: Deque[Tuple[str, List[str]]] = deque([(start, [start])])
        seen = {start}
        while q:
            curr, path = q.popleft()
            if len(path) - 1 >= max_hops:
                continue
            for nxt in self.out_adj.get(curr, ()):
                if nxt == target:
                    return path + [target]
                if nxt not in seen:
                    seen.add(nxt)
                    if len(seen) > max_visited:
                        return None
                    q.append((nxt, path + [nxt]))
        return None


def _lazy_prune_sum_deque(q: Deque[Tuple[int, float]], total: float, min_ts: int) -> float:
    while q and q[0][0] < min_ts:
        _, amt = q.popleft()
        total -= amt
    return max(0.0, total)


def _lazy_prune_counter_deque(
    q: Deque[Tuple[int, str]], counts: Dict[str, int], min_ts: int
) -> None:
    while q and q[0][0] < min_ts:
        _, peer = q.popleft()
        c = counts[peer] - 1
        if c <= 0:
            del counts[peer]
        else:
            counts[peer] = c


def run_rule_engine_and_structural_stats(
    df: pd.DataFrame,
    cfg_rules: Dict[str, Any],
    max_exported_cycles: int = 50000,
    max_exported_chains: int = 50000,
    include_reasons: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate all 4 explainable rules strictly chronologically (past-only: ts < ts_i)
    and also return G3/G4 structural columns plus exported cycles and chains records.
    """
    t0 = time.perf_counter()
    n = len(df)
    if n == 0:
        empty_df = pd.DataFrame()
        return empty_df, {"cycles": [], "chains": []}

    # Unpack rule parameters
    cyc_cfg = cfg_rules.get("cycle", {})
    max_cycle_len = int(cyc_cfg.get("max_length", 4))
    cycle_win_h = float(cyc_cfg.get("window_hours", 24))
    cycle_win_sec = int(round(cycle_win_h * 3600))

    pt_cfg = cfg_rules.get("rapid_pass_through", {})
    pt_win_h = float(pt_cfg.get("window_hours", 6))
    pt_win_sec = int(round(pt_win_h * 3600))
    pt_min_ratio = float(pt_cfg.get("min_ratio", 0.80))
    pt_min_recv = float(pt_cfg.get("min_received_amount", 1.0))

    hub_cfg = cfg_rules.get("fan_in_fan_out_hub", {})
    hub_win_h = float(hub_cfg.get("window_hours", 24))
    hub_win_sec = int(round(hub_win_h * 3600))
    hub_min_senders = int(hub_cfg.get("min_distinct_senders", 3))
    hub_min_receivers = int(hub_cfg.get("min_distinct_receivers", 3))

    ch_cfg = cfg_rules.get("layering_chain", {})
    chain_min_hops = int(ch_cfg.get("min_hops", 3))
    chain_max_gap_min = float(ch_cfg.get("max_gap_minutes", 60))
    chain_max_gap_sec = int(round(chain_max_gap_min * 60))
    chain_amount_tolerance = float(ch_cfg.get("amount_tolerance", 1.0))
    chain_depth_cap = int(ch_cfg.get("max_depth_cap", 12))

    # Arrays from df
    tx_ids = df["tx_id"].to_numpy()
    ts_arr = df["ts_sec"].to_numpy()
    senders = df["sender_id"].to_numpy()
    receivers = df["receiver_id"].to_numpy()
    amt_paid = df["amount_paid"].to_numpy()
    amt_recv = df["amount_received"].to_numpy()

    # Output arrays
    rule_cycle = np.zeros(n, dtype=bool)
    rule_pt = np.zeros(n, dtype=bool)
    rule_hub = np.zeros(n, dtype=bool)
    rule_chain = np.zeros(n, dtype=bool)

    reason_cycle = np.full(n, "", dtype=object)
    reason_pt = np.full(n, "", dtype=object)
    reason_hub = np.full(n, "", dtype=object)
    reason_chain = np.full(n, "", dtype=object)

    # G3 & G4 numeric features
    g3_pass_through_ratio = np.zeros(n, dtype=np.float32)
    g3_sender_fan_in = np.zeros(n, dtype=np.int32)
    g3_sender_fan_out = np.zeros(n, dtype=np.int32)
    g3_receiver_fan_in = np.zeros(n, dtype=np.int32)
    g3_receiver_fan_out = np.zeros(n, dtype=np.int32)
    g3_chain_depth = np.ones(n, dtype=np.int32)
    g4_cycle_flag = np.zeros(n, dtype=np.int8)
    g4_cycle_length = np.zeros(n, dtype=np.int32)

    # State structures (strictly populated only from ts < ts[i])
    cycle_adj = _WindowAdj(cycle_win_sec)

    pt_in_q: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
    pt_in_sum: Dict[str, float] = defaultdict(float)
    pt_out_q: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
    pt_out_sum: Dict[str, float] = defaultdict(float)

    hub_in_q: Dict[str, Deque[Tuple[int, str]]] = defaultdict(deque)
    hub_in_cnt: Dict[str, Dict[str, int]] = defaultdict(dict)
    hub_out_q: Dict[str, Deque[Tuple[int, str]]] = defaultdict(deque)
    hub_out_cnt: Dict[str, Dict[str, int]] = defaultdict(dict)

    # Chain DP: per account, deque of (ts, from_acc, incoming amount, depth, tx_idx)
    chain_in_q: Dict[str, Deque[Tuple[int, str, float, int, int]]] = defaultdict(deque)
    # Backpointer & metadata per tx_idx for chain reconstruction
    tx_prev_idx = np.full(n, -1, dtype=np.int64)
    tx_depth = np.ones(n, dtype=np.int32)

    exported_cycles: List[Dict[str, Any]] = []
    exported_chains: List[Dict[str, Any]] = []

    def _flush_tx(j: int) -> None:
        tj = int(ts_arr[j])
        uj = senders[j]
        vj = receivers[j]
        ap = float(amt_paid[j])
        ar = float(amt_recv[j])

        # 1. Cycle graph
        if uj != vj:
            cycle_adj.add_edge(tj, uj, vj, ap)

        # 2. Rapid pass-through deques
        pt_in_q[vj].append((tj, ar))
        pt_in_sum[vj] += ar
        pt_out_q[uj].append((tj, ap))
        pt_out_sum[uj] += ap

        # 3. Hub deques
        hub_in_q[vj].append((tj, uj))
        hub_in_cnt[vj][uj] = hub_in_cnt[vj].get(uj, 0) + 1
        hub_out_q[uj].append((tj, vj))
        hub_out_cnt[uj][vj] = hub_out_cnt[uj].get(vj, 0) + 1

        # 4. Chain DP queue
        chain_in_q[vj].append((tj, uj, ar, int(tx_depth[j]), j))

    flush_idx = 0
    for i in range(n):
        t = int(ts_arr[i])
        # Strictly past-only: flush only transactions with ts < t
        while flush_idx < i and int(ts_arr[flush_idx]) < t:
            _flush_tx(flush_idx)
            flush_idx += 1

        u = senders[i]
        v = receivers[i]
        ap = float(amt_paid[i])

        # --- Rule 1: CYCLE ---
        cycle_adj.expire_before(t - cycle_win_sec)
        if u != v and max_cycle_len >= 2:
            path = cycle_adj.find_shortest_path(v, u, max_hops=max_cycle_len - 1)
            if path is not None:
                c_len = len(path)  # v -> ... -> u has len(path)-1 edges; + (u->v) = len(path)
                rule_cycle[i] = True
                g4_cycle_flag[i] = 1
                g4_cycle_length[i] = c_len
                need_cycle_path = include_reasons or len(exported_cycles) < max_exported_cycles
                full_cycle_nodes = [u] + path if need_cycle_path else []
                if include_reasons:
                    reason_cycle[i] = (
                        f"CYCLE(len={c_len}, window={cycle_win_h}h, "
                        f"path={'->'.join(full_cycle_nodes)})"
                    )
                if len(exported_cycles) < max_exported_cycles:
                    c_ts = []
                    c_amts = []
                    for a, b in zip(path[:-1], path[1:]):
                        ets, eamt = cycle_adj.last_edge_info.get((a, b), (t, 0.0))
                        c_ts.append(str(ets))
                        c_amts.append(f"{eamt:.2f}")
                    c_ts.append(str(t))
                    c_amts.append(f"{ap:.2f}")
                    exported_cycles.append(
                        {
                            "tx_id": int(tx_ids[i]),
                            "timestamp": str(df["timestamp"].iloc[i]),
                            "accounts": "->".join(full_cycle_nodes),
                            "timestamps": "|".join(c_ts),
                            "amounts": "|".join(c_amts),
                            "hop_count": c_len,
                        }
                    )

        # --- Rule 2: RAPID_PASS_THROUGH ---
        pt_min_t = t - pt_win_sec
        if u in pt_in_q:
            pt_in_sum[u] = _lazy_prune_sum_deque(pt_in_q[u], pt_in_sum[u], pt_min_t)
        if u in pt_out_q:
            pt_out_sum[u] = _lazy_prune_sum_deque(pt_out_q[u], pt_out_sum[u], pt_min_t)

        recv_u = pt_in_sum[u]
        sent_u_past = pt_out_sum[u]
        if recv_u >= pt_min_recv:
            ratio = (sent_u_past + ap) / recv_u
            g3_pass_through_ratio[i] = np.float32(min(ratio, 100.0))
            if ratio >= pt_min_ratio:
                rule_pt[i] = True
                if include_reasons:
                    reason_pt[i] = (
                        f"RAPID_PASS_THROUGH(sender={u}, ratio={ratio:.2f}, "
                        f"recv={recv_u:.2f}, sent_incl_cur={sent_u_past + ap:.2f}, "
                        f"window={pt_win_h}h)"
                    )

        # --- Rule 3: FAN_IN_FAN_OUT_HUB ---
        hub_min_t = t - hub_win_sec
        for acc in (u, v):
            if acc in hub_in_q:
                _lazy_prune_counter_deque(hub_in_q[acc], hub_in_cnt[acc], hub_min_t)
            if acc in hub_out_q:
                _lazy_prune_counter_deque(hub_out_q[acc], hub_out_cnt[acc], hub_min_t)

        u_in = len(hub_in_cnt[u])
        u_out = len(hub_out_cnt[u]) + (0 if v in hub_out_cnt[u] else 1)
        v_in = len(hub_in_cnt[v]) + (0 if u in hub_in_cnt[v] else 1)
        v_out = len(hub_out_cnt[v])

        g3_sender_fan_in[i] = u_in
        g3_sender_fan_out[i] = u_out
        g3_receiver_fan_in[i] = v_in
        g3_receiver_fan_out[i] = v_out

        u_is_hub = (u_in >= hub_min_senders) and (u_out >= hub_min_receivers)
        v_is_hub = (v_in >= hub_min_senders) and (v_out >= hub_min_receivers)
        if u_is_hub or v_is_hub:
            rule_hub[i] = True
            if include_reasons:
                parts = []
                if u_is_hub:
                    parts.append(f"sender={u}(in={u_in},out={u_out})")
                if v_is_hub:
                    parts.append(f"receiver={v}(in={v_in},out={v_out})")
                reason_hub[i] = f"FAN_IN_FAN_OUT_HUB({', '.join(parts)}, window={hub_win_h}h)"

        # --- Rule 4: LAYERING_CHAIN ---
        ch_min_t = t - chain_max_gap_sec
        best_depth = 1
        best_prev = -1
        if u in chain_in_q:
            q_u = chain_in_q[u]
            while q_u and q_u[0][0] < ch_min_t:
                q_u.popleft()
            for _, prev_from, prev_received, d_in, prev_idx in q_u:
                if prev_from != v and prev_from != u:
                    amt_tol = chain_amount_tolerance * max(abs(prev_received), 1e-6)
                    if abs(ap - prev_received) > amt_tol:
                        continue
                    cand = min(d_in + 1, chain_depth_cap)
                    if cand > best_depth:
                        best_depth = cand
                        best_prev = prev_idx

        tx_depth[i] = best_depth
        tx_prev_idx[i] = best_prev
        g3_chain_depth[i] = best_depth

        if best_depth >= chain_min_hops:
            rule_chain[i] = True
            if not include_reasons and len(exported_chains) >= max_exported_chains:
                continue
            # Reconstruct chain path
            chain_indices = [i]
            cur = best_prev
            seen_idx = {i}
            while cur != -1 and cur not in seen_idx and len(chain_indices) < chain_depth_cap:
                chain_indices.append(int(cur))
                seen_idx.add(int(cur))
                cur = int(tx_prev_idx[cur])
            chain_indices.reverse()

            ch_accounts = [senders[chain_indices[0]]] + [receivers[idx] for idx in chain_indices]
            ch_ts = [str(ts_arr[idx]) for idx in chain_indices]
            ch_amts = [f"{amt_paid[idx]:.2f}" for idx in chain_indices]

            if include_reasons:
                reason_chain[i] = (
                    f"LAYERING_CHAIN(hops={best_depth}, max_gap={chain_max_gap_min}m, "
                    f"path={'->'.join(ch_accounts)})"
                )
            if len(exported_chains) < max_exported_chains:
                exported_chains.append(
                    {
                        "tx_id": int(tx_ids[i]),
                        "timestamp": str(df["timestamp"].iloc[i]),
                        "accounts": "->".join(ch_accounts),
                        "timestamps": "|".join(ch_ts),
                        "amounts": "|".join(ch_amts),
                        "hop_count": best_depth,
                    }
                )

    any_rule = rule_cycle | rule_pt | rule_hub | rule_chain
    reasons = np.full(n, "", dtype=object)
    if include_reasons:
        for i in range(n):
            if any_rule[i]:
                r_list = []
                if rule_cycle[i]:
                    r_list.append(reason_cycle[i])
                if rule_pt[i]:
                    r_list.append(reason_pt[i])
                if rule_hub[i]:
                    r_list.append(reason_hub[i])
                if rule_chain[i]:
                    r_list.append(reason_chain[i])
                reasons[i] = " | ".join(r_list)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Rule engine completed in %.2fs (CYCLE=%d, RAPID_PT=%d, HUB=%d, CHAIN=%d, ANY=%d).",
        elapsed,
        int(rule_cycle.sum()),
        int(rule_pt.sum()),
        int(rule_hub.sum()),
        int(rule_chain.sum()),
        int(any_rule.sum()),
    )

    out = pd.DataFrame(
        {
            "rule_CYCLE": rule_cycle,
            "rule_RAPID_PASS_THROUGH": rule_pt,
            "rule_FAN_IN_FAN_OUT_HUB": rule_hub,
            "rule_LAYERING_CHAIN": rule_chain,
            "rule_ANY": any_rule,
            "rule_reason": reasons,
            "g3_pass_through_ratio": g3_pass_through_ratio,
            "g3_sender_fan_in": g3_sender_fan_in,
            "g3_sender_fan_out": g3_sender_fan_out,
            "g3_receiver_fan_in": g3_receiver_fan_in,
            "g3_receiver_fan_out": g3_receiver_fan_out,
            "g3_chain_depth": g3_chain_depth,
            "g4_cycle_flag": g4_cycle_flag,
            "g4_cycle_length": g4_cycle_length,
        }
    )
    return out, {"cycles": exported_cycles, "chains": exported_chains, "runtime_sec": elapsed}


def evaluate_rules_on_test(
    df: pd.DataFrame, rules_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate precision and recall of each rule alone (and ANY) on the test split + per pattern type."""
    test_mask = (df["split"] == "test").to_numpy()
    if not test_mask.any():
        test_mask = np.ones(len(df), dtype=bool)

    y_true = df["label"].to_numpy()[test_mask]
    patterns = df["pattern_type"].to_numpy()[test_mask]

    rule_cols = [
        ("CYCLE", "rule_CYCLE"),
        ("RAPID_PASS_THROUGH", "rule_RAPID_PASS_THROUGH"),
        ("FAN_IN_FAN_OUT_HUB", "rule_FAN_IN_FAN_OUT_HUB"),
        ("LAYERING_CHAIN", "rule_LAYERING_CHAIN"),
        ("ANY_RULE", "rule_ANY"),
    ]

    overall_rows = []
    for name, col in rule_cols:
        y_pred = rules_df[col].to_numpy()[test_mask].astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        overall_rows.append(
            {
                "rule": name,
                "alerts": int(y_pred.sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
            }
        )

    pattern_rows = []
    unique_pats = sorted(set(patterns) - {"NONE"})
    for pat in unique_pats:
        pat_pos_mask = (y_true == 1) & (patterns == pat)
        total_pat = int(pat_pos_mask.sum())
        if total_pat == 0:
            continue
        for name, col in rule_cols:
            y_pred = rules_df[col].to_numpy()[test_mask].astype(int)
            hits = int((pat_pos_mask & (y_pred == 1)).sum())
            pattern_rows.append(
                {
                    "pattern_type": pat,
                    "rule": name,
                    "pattern_positives": total_pat,
                    "hits": hits,
                    "recall": round(hits / total_pat, 6),
                }
            )

    return pd.DataFrame(overall_rows), pd.DataFrame(pattern_rows)
