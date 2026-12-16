"""End-to-end orchestrator for FT-04 Money-Mule / Layered Transaction Tester Pipeline."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from src.data import inspect_dataset_from_config, load_dataset_from_config
from src.evaluate import (
    aggregate_seed_metrics,
    compute_account_level_metrics,
    compute_classification_metrics,
    explain_flagged_alerts,
    plot_pr_curves,
    write_markdown_report,
)
from src.features import (
    assemble_feature_groups,
    build_g1_raw_features,
    build_g2_account_history_features,
)
from src.graph import compute_rolling_past_communities, evaluate_and_flag_communities
from src.models import attempt_multi_gnn_m3, combine_predictions, train_and_tune_xgboost
from src.propagation import compute_past_only_risk_propagation
from src.rules import evaluate_rules_on_test, run_rule_engine_and_structural_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pipeline")


def _get_peak_rss_mb() -> float:
    """Return peak resident memory in MB (Windows ctypes or POSIX resource)."""
    if os.name == "nt":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0
        return 0.0
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def verify_g5_no_leakage(
    df: pd.DataFrame,
    comm_df: pd.DataFrame,
    snapshot_interval_hours: float,
    min_snapshot_edges: int,
    seed: int,
) -> bool:
    """Verify rolling G5 communities on prefix df[ts < T] match the full-data prefix."""
    if len(df) < 10:
        return True
    # Check a prefix truncation around 70% of rows (or max 25,000 rows for speed)
    check_df = df.iloc[: min(len(df), 25000)].copy().reset_index(drop=True)
    cut_idx = int(len(check_df) * 0.7)
    t_cut = int(check_df["ts_sec"].iloc[cut_idx])
    trunc_df = check_df[check_df["ts_sec"] < t_cut].copy().reset_index(drop=True)
    if len(trunc_df) < 5:
        return True

    full_sub_comm, _ = compute_rolling_past_communities(
        check_df,
        snapshot_interval_hours=snapshot_interval_hours,
        min_snapshot_edges=min_snapshot_edges,
        seed=seed,
    )
    trunc_comm, _ = compute_rolling_past_communities(
        trunc_df,
        snapshot_interval_hours=snapshot_interval_hours,
        min_snapshot_edges=min_snapshot_edges,
        seed=seed,
    )
    n_t = len(trunc_df)
    num_cols = [
        "sender_comm_size",
        "sender_comm_density",
        "receiver_comm_size",
        "receiver_comm_density",
        "same_community",
    ]
    a = full_sub_comm[num_cols].iloc[:n_t].reset_index(drop=True)
    b = trunc_comm[num_cols].reset_index(drop=True)
    return bool(np.allclose(a.to_numpy(dtype=np.float64), b.to_numpy(dtype=np.float64)))


def run_pipeline(
    cfg: Dict[str, Any], mode: str = "sample", skip_m3: bool = False, inspect_only: bool = False
) -> Dict[str, Any]:
    t_total = time.perf_counter()
    runtimes: Dict[str, float] = {}
    out_dir = Path(cfg.get("output_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds: List[int] = [int(s) for s in cfg.get("seeds", [42, 123, 2024])]
    _set_global_seed(seeds[0])

    if inspect_only:
        info = inspect_dataset_from_config(cfg, mode=mode)
        print("\n=== INSPECT-ONLY DATA CHECKS ===")
        print(f"Files in data/: {info['files_in_data']}")
        print(f"Ignored *Large* files: {info['ignored_large_files']}")
        print(f"Selected transactions file: {info['selected_tx_file']}")
        print(f"Selected patterns file: {info['selected_patterns_file']}")
        print(f"Column mapping: {info['column_mapping']}")
        print(f"Bank/account dtypes: {info['bank_account_dtypes']}")
        print(f"Full transactions rows:       {info['full_tx_rows']}")
        print(f"Full transactions date range: {info['full_tx_date_range'][0]} -> {info['full_tx_date_range'][1]}")
        print(f"Patterns file date range:     {info['patterns_date_range'][0]} -> {info['patterns_date_range'][1]}")
        print(
            f"Patterns match rate to tx: {info['patterns_match_rate_to_tx']:.4%} "
            f"({info['patterns_total_unique_rows']} unique pattern rows)"
        )
        print(
            f"Laundering (label=1) coverage by patterns (full): "
            f"{info['full_positives_covered_by_patterns']}/{info['full_positives']} "
            f"({info['full_positive_coverage_rate']:.4%})"
        )
        print(
            f"Sample ({mode}): rows={info['sample_rows']}, "
            f"distinct_accounts={info['sample_distinct_accounts']}, "
            f"date_range={info['sample_date_range'][0]} -> {info['sample_date_range'][1]}, "
            f"sample_positives={info['sample_positives']}, "
            f"covered_by_patterns={info['sample_positives_covered_by_patterns']}"
        )
        print(
            f"Sample positives in patterns partly outside sample window: "
            f"{info['sample_positives_in_partial_patterns']}/{info['sample_positives']} "
            f"({info['sample_positives_partial_fraction_all']:.4%} of all sample positives; "
            f"{info['sample_positives_partial_fraction_covered']:.4%} of pattern-covered sample positives; "
            f"{info['sample_partial_pattern_attempts']}/{info['sample_total_pattern_attempts']} pattern attempts truncated)"
        )
        for sname in ("train", "val", "test"):
            st = info["split_stats"][sname]
            flag = "  [FLAG: < 100 POSITIVES]" if st["positives"] < 100 else ""
            print(
                f"  {sname:5s}: rows={st['rows']}, positives={st['positives']} "
                f"(rate={st['positive_rate']:.6f}), range=[{st['start']} .. {st['end']}]{flag}"
            )
        print("================================\n")
        return info

    # 1. Load & Split
    t0 = time.perf_counter()
    df, split_stats = load_dataset_from_config(cfg, mode=mode)
    runtimes["1_load_and_split"] = time.perf_counter() - t0

    distinct_accounts = len(set(df["sender_id"]).union(set(df["receiver_id"])))
    print("\n=== PRE-MODEL SAMPLE INSPECTION ===")
    print(f"Mode: {mode} | Rows: {len(df)} | Distinct accounts: {distinct_accounts}")
    print(f"Timestamp range: {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}")
    for sname in ("train", "val", "test"):
        st = split_stats[sname]
        flag = "  [FLAG: < 100 POSITIVES]" if st["positives"] < 100 else ""
        print(
            f"  {sname:5s}: rows={st['rows']}, positives={st['positives']} "
            f"({st['positive_rate']:.6f}), range=[{st['start']} .. {st['end']}]{flag}"
        )
    print("===================================\n")

    # 2. Rule engine + G3/G4 + cycles/chains export
    t0 = time.perf_counter()
    ev_cfg = cfg.get("evaluation", {})
    rules_df, struct_info = run_rule_engine_and_structural_stats(
        df,
        cfg_rules=cfg.get("rules", {}),
        max_exported_cycles=int(ev_cfg.get("max_exported_cycles", 50000)),
        max_exported_chains=int(ev_cfg.get("max_exported_chains", 50000)),
    )
    runtimes["2_rule_engine"] = time.perf_counter() - t0

    cycles_df = pd.DataFrame(
        struct_info["cycles"],
        columns=["tx_id", "timestamp", "accounts", "timestamps", "amounts", "hop_count"],
    )
    chains_df = pd.DataFrame(
        struct_info["chains"],
        columns=["tx_id", "timestamp", "accounts", "timestamps", "amounts", "hop_count"],
    )
    cycles_df.to_csv(out_dir / "cycles.csv", index=False)
    chains_df.to_csv(out_dir / "chains.csv", index=False)

    rule_metrics, pattern_metrics = evaluate_rules_on_test(df, rules_df)
    rule_metrics.to_csv(out_dir / "rules_metrics.csv", index=False)
    pattern_metrics.to_csv(out_dir / "rules_by_pattern.csv", index=False)

    # 3. Rolling past-only communities (G5) + leakage self-check + Step 3b community flagging
    t0 = time.perf_counter()
    g_cfg = cfg.get("graph", {})
    snap_h = float(
        g_cfg.get("full_run_snapshot_interval_hours", 24.0)
        if mode == "full"
        else g_cfg.get("snapshot_interval_hours", 6.0)
    )
    min_edges = int(g_cfg.get("min_snapshot_edges", 5))
    comm_df, snap_records = compute_rolling_past_communities(
        df,
        snapshot_interval_hours=snap_h,
        min_snapshot_edges=min_edges,
        seed=seeds[0],
    )
    include_g5_cfg = bool(cfg.get("features", {}).get("include_g5_communities", True))
    g5_leakage_ok = verify_g5_no_leakage(df, comm_df, snap_h, min_edges, seeds[0])
    include_g5 = include_g5_cfg and g5_leakage_ok
    if not g5_leakage_ok:
        logger.warning("G5 failed leakage check; excluding G5 from models.")
    runtimes["3_rolling_communities"] = time.perf_counter() - t0

    comm_flag_df, comm_summary = evaluate_and_flag_communities(
        df=df,
        comm_df=comm_df,
        rule_any_mask=rules_df["rule_ANY"].to_numpy(),
        cfg_flag=g_cfg.get("community_flagging", {}),
        split_filter="test",
        seed=seeds[0],
    )
    comm_flag_df.to_csv(out_dir / "communities_flagged.csv", index=False)

    # 4. Features (G1, G2) & Risk Propagation (G6)
    t0 = time.perf_counter()
    g1_df = build_g1_raw_features(df)
    g2_df = build_g2_account_history_features(
        df, windows_hours=cfg.get("features", {}).get("windows_hours", [1, 24, 168])
    )
    runtimes["4_features_g1_g2"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    prop_cfg = cfg.get("propagation", {})
    g6_df = compute_past_only_risk_propagation(
        df,
        rule_any_mask=rules_df["rule_ANY"].to_numpy(),
        decay_factor=float(prop_cfg.get("decay_factor", 0.5)),
        max_hops=int(prop_cfg.get("max_hops", 3)),
        window_hours=float(prop_cfg.get("window_hours", 168.0)),
        seed_weight=float(prop_cfg.get("seed_weight", 1.0)),
    )
    runtimes["5_propagation_g6"] = time.perf_counter() - t0

    full_X, group_cols = assemble_feature_groups(
        g1_df, g2_df, rules_df, comm_df, g6_df, include_g5=include_g5
    )

    # Splits
    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    y_all = df["label"].to_numpy()
    y_train, y_val, y_test = y_all[train_mask], y_all[val_mask], y_all[test_mask]
    test_df = df[test_mask].reset_index(drop=True)
    test_rules_df = rules_df[test_mask].reset_index(drop=True)

    # 5. Optional M3 Multi-GNN (time-boxed in separate venv)
    m_cfg = cfg.get("models", {})
    if skip_m3:
        m3_status = {"available": False, "reason": "Skipped via --skip-m3 CLI flag."}
    else:
        t0 = time.perf_counter()
        m3_status = attempt_multi_gnn_m3(df, m_cfg.get("multi_gnn", {}), seed=seeds[0])
        runtimes["6_m3_multi_gnn_probe"] = time.perf_counter() - t0

    # Define variants to run across 3 seeds
    m1_groups = ["G1", "G2", "G3", "G4"] + (["G5"] if include_g5 else [])
    m2_groups = m1_groups + ["G6"]

    variants = [
        ("M0", "M0", ["G1"]),
        ("M1", "M1", m1_groups),
        ("M2", "M2", m2_groups),
        ("Ablation", "M2_minus_G2", [g for g in m2_groups if g != "G2"]),
        ("Ablation", "M2_minus_G3", [g for g in m2_groups if g != "G3"]),
        ("Ablation", "M2_minus_G4", [g for g in m2_groups if g != "G4"]),
    ]
    if include_g5:
        variants.append(("Ablation", "M2_minus_G5", [g for g in m2_groups if g != "G5"]))
    variants.append(("Ablation", "M2_minus_G6", [g for g in m2_groups if g != "G6"]))

    top_k_fracs = [float(x) for x in ev_cfg.get("top_k_fractions", [0.001, 0.01])]
    xgb_cfg = m_cfg.get("xgboost", {})
    combiner_mode = str(m_cfg.get("combiner_mode", "xgboost"))

    per_seed_tx_records: List[Dict[str, Any]] = []
    per_seed_acc_records: List[Dict[str, Any]] = []
    pr_plot_probs: Dict[str, np.ndarray] = {}

    last_m2_model = None
    last_m2_X_test = None
    last_m2_prob = None
    last_m2_thresh = 0.5

    t0 = time.perf_counter()
    for seed in seeds:
        _set_global_seed(seed)
        for model_tag, variant_name, grp_list in variants:
            cols = [c for g in grp_list for c in group_cols[g]]
            X_tr = full_X.loc[train_mask, cols]
            X_va = full_X.loc[val_mask, cols]
            X_te = full_X.loc[test_mask, cols]

            model, _, _ = train_and_tune_xgboost(
                X_tr, y_train, X_va, y_val, cfg_xgb=xgb_cfg, seed=seed
            )
            val_prob = model.predict_proba(X_va)[:, 1]
            test_prob = model.predict_proba(X_te)[:, 1]

            _, comb_test_prob, thresh, eff_mode, _ = combine_predictions(
                val_prob,
                test_prob,
                y_val,
                combiner_mode=combiner_mode if variant_name == "M2" else "xgboost",
                gnn_result=m3_status if variant_name == "M2" else None,
            )

            tx_m = compute_classification_metrics(
                y_test, comb_test_prob, thresh, top_k_fractions=top_k_fracs
            )
            per_seed_tx_records.append(
                {
                    "model": model_tag,
                    "variant": variant_name,
                    "features": "+".join(grp_list),
                    "seed": seed,
                    "effective_mode": eff_mode,
                    **tx_m,
                }
            )

            if variant_name in ("M0", "M1", "M2"):
                acc_m = compute_account_level_metrics(test_df, comb_test_prob, thresh)
                per_seed_acc_records.append(
                    {
                        "model": model_tag,
                        "variant": variant_name,
                        "features": "+".join(grp_list),
                        "seed": seed,
                        **acc_m,
                    }
                )
                if seed == seeds[0]:
                    pr_plot_probs[variant_name] = comb_test_prob

            if variant_name == "M2" and seed == seeds[0]:
                last_m2_model = model
                last_m2_X_test = X_te
                last_m2_prob = comb_test_prob
                last_m2_thresh = thresh

    runtimes["7_models_3seeds"] = time.perf_counter() - t0

    # Aggregate results
    all_agg = aggregate_seed_metrics(per_seed_tx_records)
    metrics_agg = all_agg[all_agg["model"].isin(["M0", "M1", "M2"])].copy().reset_index(drop=True)
    ablation_agg = all_agg.copy().reset_index(drop=True)

    # Add deltas relative to M2
    m2_ref = ablation_agg[ablation_agg["variant"] == "M2"]
    if not m2_ref.empty:
        m2_ap = float(m2_ref["pr_auc_mean"].iloc[0])
        m2_f1 = float(m2_ref["f1_mean"].iloc[0])
        ablation_agg["delta_pr_auc_vs_M2"] = (ablation_agg["pr_auc_mean"] - m2_ap).round(6)
        ablation_agg["delta_f1_vs_M2"] = (ablation_agg["f1_mean"] - m2_f1).round(6)

    account_agg = aggregate_seed_metrics(per_seed_acc_records)

    metrics_agg.to_csv(out_dir / "metrics.csv", index=False)
    ablation_agg.to_csv(out_dir / "ablation.csv", index=False)
    account_agg.to_csv(out_dir / "account_metrics.csv", index=False)

    # PR curves plot
    plot_pr_curves(y_test, pr_plot_probs, rule_metrics, out_dir / "pr_curves.png")

    # Per-alert explanation on M2
    alerts_df = pd.DataFrame()
    explain_method = "none"
    if last_m2_model is not None and last_m2_X_test is not None and last_m2_prob is not None:
        alerts_df, explain_method = explain_flagged_alerts(
            test_df=test_df,
            test_rules_df=test_rules_df,
            X_test=last_m2_X_test,
            model=last_m2_model,
            test_prob=last_m2_prob,
            threshold=last_m2_thresh,
            num_alerts=int(ev_cfg.get("num_alert_explanations", 15)),
        )
    alerts_df.to_csv(out_dir / "flagged_alerts.csv", index=False)

    runtimes["total_pipeline"] = time.perf_counter() - t_total
    peak_mem_mb = _get_peak_rss_mb()

    write_markdown_report(
        out_path=out_dir / "report.md",
        mode=mode,
        split_stats=split_stats,
        runtimes=runtimes,
        peak_mem_mb=peak_mem_mb,
        g5_leakage_ok=g5_leakage_ok,
        rule_metrics=rule_metrics,
        pattern_metrics=pattern_metrics,
        comm_summary=comm_summary,
        n_cycles=len(cycles_df),
        n_chains=len(chains_df),
        metrics_agg=metrics_agg,
        ablation_agg=ablation_agg,
        account_agg=account_agg,
        m3_status=m3_status,
        alerts_df=alerts_df,
        explain_method=explain_method,
        snapshot_count=len(snap_records),
    )

    logger.info(
        "Pipeline (%s) finished in %.2fs | Peak RSS: %.1f MB | Outputs written to %s/",
        mode,
        runtimes["total_pipeline"],
        peak_mem_mb,
        out_dir,
    )
    return {
        "split_stats": split_stats,
        "runtimes": runtimes,
        "peak_mem_mb": peak_mem_mb,
        "metrics": metrics_agg,
        "ablation": ablation_agg,
        "comm_summary": comm_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FT-04 Money-Mule Tester Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--skip-m3", action="store_true", help="Skip optional Multi-GNN probe")
    parser.add_argument("--inspect-only", action="store_true", help="Print sample split stats and exit")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_pipeline(cfg, mode=args.mode, skip_m3=args.skip_m3, inspect_only=args.inspect_only)


if __name__ == "__main__":
    main()
