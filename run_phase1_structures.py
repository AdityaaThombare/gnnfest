"""Phase 1d: Past-only community flagging evaluation + cycles.csv & chains.csv exports."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

from src.data import load_dataset_from_config
from src.graph import compute_rolling_past_communities
from src.rules import run_rule_engine_and_structural_stats
from src.run_pipeline import verify_g5_no_leakage


def evaluate_past_only_snapshot_communities(
    df: pd.DataFrame,
    comm_df: pd.DataFrame,
    rule_any_mask: np.ndarray,
    cfg_flag: Dict[str, Any],
    split_filter: str = "test",
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate communities formed strictly from past-only rolling snapshots (G5)
    against test-split labels without using future test edges for community detection.
    """
    sub_mask = (df["split"] == split_filter).to_numpy()
    sub_df = df[sub_mask].reset_index(drop=True)
    sub_comm = comm_df[sub_mask].reset_index(drop=True)
    sub_rules = rule_any_mask[sub_mask]

    internal_flow: Dict[str, float] = defaultdict(float)
    external_flow: Dict[str, float] = defaultdict(float)
    tx_count: Dict[str, int] = defaultdict(int)
    rule_hits: Dict[str, int] = defaultdict(int)
    illicit_tx: Dict[str, int] = defaultdict(int)
    comm_meta: Dict[str, tuple[int, float]] = {}

    cu_arr = sub_comm["sender_comm_id"].to_numpy()
    cv_arr = sub_comm["receiver_comm_id"].to_numpy()
    su_sz = sub_comm["sender_comm_size"].to_numpy()
    su_dn = sub_comm["sender_comm_density"].to_numpy()
    rv_sz = sub_comm["receiver_comm_size"].to_numpy()
    rv_dn = sub_comm["receiver_comm_density"].to_numpy()
    amts = sub_df["amount_paid"].to_numpy()
    labels = sub_df["label"].to_numpy()

    for i in range(len(sub_df)):
        cu = str(cu_arr[i])
        cv = str(cv_arr[i])
        amt = float(amts[i])
        hit = int(sub_rules[i])
        lbl = int(labels[i])

        if cu != "none":
            comm_meta[cu] = (int(su_sz[i]), float(su_dn[i]))
        if cv != "none":
            comm_meta[cv] = (int(rv_sz[i]), float(rv_dn[i]))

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
    for cid, (sz, den) in comm_meta.items():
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
        return comm_report_df, {"split": split_filter, "num_communities": 0, "num_flagged": 0}

    y_true = comm_report_df["is_illicit_community"].to_numpy()
    y_pred = comm_report_df["flagged"].to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    flagged_cids = set(comm_report_df.loc[comm_report_df["flagged"] == 1, "community_id"])
    il_mask = labels == 1
    total_illicit_tx = int(il_mask.sum())
    captured_illicit_tx = int(
        sum(
            1
            for i in np.flatnonzero(il_mask)
            if str(cu_arr[i]) in flagged_cids or str(cv_arr[i]) in flagged_cids
        )
    )

    summary = {
        "split": split_filter,
        "past_only_snapshots": True,
        "num_communities_evaluated": int(len(comm_report_df)),
        "num_flagged": int(y_pred.sum()),
        "num_illicit_communities": int(y_true.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "community_precision": round(prec, 6),
        "community_recall": round(rec, 6),
        "community_f1": round(f1, 6),
        "illicit_tx_captured_by_flagged_communities": captured_illicit_tx,
        "total_illicit_tx": total_illicit_tx,
        "illicit_tx_capture_rate": round(
            captured_illicit_tx / total_illicit_tx if total_illicit_tx > 0 else 0.0, 6
        ),
    }
    return comm_report_df.sort_values(
        ["flagged", "rule_alert_share", "size"], ascending=[False, False, False]
    ), summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1d: Past-only community flagging & cycle/chain exports")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test on first 50k rows")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out_dir = Path(cfg.get("output_dir", "results"))
    if args.smoke:
        out_dir = out_dir / "smoke_phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    cycles_out = out_dir / "cycles.csv"
    chains_out = out_dir / "chains.csv"
    comm_out = out_dir / "communities_flagged.csv"
    comm_sum_out = out_dir / "community_flagging_summary.json"

    print("============================================================", flush=True)
    print("PROTOCOL AUDIT (run_phase1_structures.py)", flush=True)
    print(f"  Smoke mode: {args.smoke}", flush=True)
    print("  Window: config.yaml sample_mode=time_window (2022-09-03..2022-09-10)", flush=True)
    print("  Rules & communities: strictly past-only (ts < t, rolling 6h snapshots)", flush=True)
    print("  Community evaluation: test-split labels used ONLY for final reporting", flush=True)
    print("============================================================", flush=True)

    if (
        not args.force
        and cycles_out.exists()
        and chains_out.exists()
        and comm_out.exists()
        and comm_sum_out.exists()
    ):
        print("[SKIP] All Phase 1d structure exports already exist.", flush=True)
        return

    df, split_stats = load_dataset_from_config(cfg, mode="sample")
    if args.smoke:
        df = df.iloc[:50000].copy().reset_index(drop=True)
        n = len(df)
        i1, i2 = int(0.6 * n), int(0.8 * n)
        df["split"] = np.where(np.arange(n) < i1, "train", np.where(np.arange(n) < i2, "val", "test"))
    print(f"Loaded {len(df):,} rows ({df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}).", flush=True)

    ev_cfg = cfg.get("evaluation", {})
    r_cfg = cfg.get("rules", {})
    print("Running past-only rule engine for cycle & chain exports...", flush=True)
    rules_df, struct_info = run_rule_engine_and_structural_stats(
        df,
        cfg_rules=r_cfg,
        max_exported_cycles=int(ev_cfg.get("max_exported_cycles", 50000)),
        max_exported_chains=int(ev_cfg.get("max_exported_chains", 50000)),
        include_reasons=True,
    )

    cycles_df = pd.DataFrame(
        struct_info["cycles"],
        columns=["tx_id", "timestamp", "accounts", "timestamps", "amounts", "hop_count"],
    )
    chains_df = pd.DataFrame(
        struct_info["chains"],
        columns=["tx_id", "timestamp", "accounts", "timestamps", "amounts", "hop_count"],
    )
    cycles_df.to_csv(cycles_out, index=False)
    chains_df.to_csv(chains_out, index=False)
    print(f"Exported {len(cycles_df):,} cycles -> {cycles_out} and {len(chains_df):,} chains -> {chains_out}", flush=True)

    g_cfg = cfg.get("graph", {})
    snap_h = float(g_cfg.get("snapshot_interval_hours", 6.0))
    min_edges = int(g_cfg.get("min_snapshot_edges", 5))
    seed = int(cfg.get("seeds", [42])[0])

    print(f"Computing rolling past-only communities ({snap_h}h snapshots)...", flush=True)
    comm_df, snapshots = compute_rolling_past_communities(
        df, snapshot_interval_hours=snap_h, min_snapshot_edges=min_edges, seed=seed
    )
    g5_ok = verify_g5_no_leakage(df, comm_df, snap_h, min_edges, seed)
    assert g5_ok, "G5 rolling communities failed prefix-truncation leakage check!"
    print(f"Computed {len(snapshots)} past-only snapshots (G5 leakage check passed={g5_ok}).", flush=True)

    comm_flag_df, comm_summary = evaluate_past_only_snapshot_communities(
        df=df,
        comm_df=comm_df,
        rule_any_mask=rules_df["rule_ANY"].to_numpy(),
        cfg_flag=g_cfg.get("community_flagging", {}),
        split_filter="test",
    )
    comm_flag_df.to_csv(comm_out, index=False)
    comm_sum_out.write_text(json.dumps(comm_summary, indent=2), encoding="utf-8")
    print(f"Community flagging summary (test split): {comm_summary}", flush=True)
    print(f"run_phase1_structures.py completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
