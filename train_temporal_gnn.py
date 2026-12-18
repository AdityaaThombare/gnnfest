"""Train the optional M3 temporal graph model on the configured AML window."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import load_dataset_from_config
from src.features import build_g2_account_history_features
from src.temporal_gnn import (
    _fixed_threshold_metrics,
    _validation_metrics,
    build_temporal_events,
    train_temporal_gnn,
    write_gnn_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=("sample", "full"), default="sample")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--all-seeds", action="store_true", help="Run every seed configured in config.yaml")
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--negative-ratio", type=int, default=None)
    parser.add_argument("--bptt-hours", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="Training device (default: CUDA when available, otherwise CPU)",
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    gnn_config = config.get("models", {}).get("temporal_gnn", {})
    args.epochs = args.epochs or int(gnn_config.get("epochs", 8))
    configured_seeds = [int(seed) for seed in config.get("seeds", [42])]
    seeds = configured_seeds if args.all_seeds else [
        args.seed if args.seed is not None else configured_seeds[0]
    ]
    args.seed = seeds[0]
    args.hidden_dim = args.hidden_dim or int(gnn_config.get("hidden_dim", 32))
    args.learning_rate = args.learning_rate or float(gnn_config.get("learning_rate", 1e-3))
    args.negative_ratio = args.negative_ratio or int(gnn_config.get("negative_ratio", 20))
    args.bptt_hours = args.bptt_hours or int(gnn_config.get("bptt_hours", 6))
    args.patience = args.patience or int(gnn_config.get("patience", 3))
    args.threads = args.threads or int(gnn_config.get("threads", min(8, os.cpu_count() or 1)))
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this Python environment")
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    start = time.perf_counter()
    (frame, split_stats) = load_dataset_from_config(config, mode=args.mode)
    print(
        f"Loaded {len(frame):,} transactions; chronological split rows: "
        f"train={split_stats['train']['rows']:,}, "
        f"val={split_stats['val']['rows']:,}, test={split_stats['test']['rows']:,}",
        flush=True,
    )
    extra_features = None
    if gnn_config.get("use_past_account_history", True):
        t_features = time.perf_counter()
        print("Building past-only G2 account-history inputs...", flush=True)
        extra_features = build_g2_account_history_features(
            frame,
            windows_hours=config.get("features", {}).get("windows_hours", [1, 24, 168]),
        )
        print(f"Built {extra_features.shape[1]} G2 columns in {time.perf_counter() - t_features:.1f}s", flush=True)
    events = build_temporal_events(frame, split_stats, extra_features=extra_features)
    del extra_features
    gc.collect()
    del frame
    print(
        f"Temporal graph: {events.account_count:,} account nodes, "
        f"{len(events.labels):,} transaction edges, {len(events.blocks):,} atomic hourly blocks, "
        f"{events.continuous.shape[1]} edge features; "
        f"device={device}, threads={args.threads}",
        flush=True,
    )
    output_dir = Path(args.output_dir or config.get("output_dir", "results"))
    seed_reports = []
    val_predictions = []
    test_predictions = []
    for seed in seeds:
        model, report, val_probability, test_probability = train_temporal_gnn(
            events,
            seed=seed,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            learning_rate=args.learning_rate,
            negative_ratio=args.negative_ratio,
            bptt_hours=args.bptt_hours,
            patience=args.patience,
            device=device,
            verbose=True,
        )
        report["mode"] = args.mode
        report["train_command"] = "python train_temporal_gnn.py --config config.yaml --mode sample"
        seed_dir = output_dir / f"temporal_gnn_seed_{seed}"
        write_gnn_outputs(model, report, events, val_probability, test_probability, seed_dir)
        seed_reports.append(report)
        val_predictions.append(val_probability)
        test_predictions.append(test_probability)
        print(f"Seed {seed} validation: {report['best_validation']}", flush=True)
        print(f"Seed {seed} held-out test: {report['test']}", flush=True)
        del model
        gc.collect()

    mean_std = {}
    for split_name in ("best_validation", "test"):
        metric_names = ["pr_auc", "roc_auc", "f1", "precision", "recall"]
        if split_name == "test":
            metric_names += ["recall_at_0_1pct", "recall_at_1_0pct"]
        mean_std[split_name] = {
            name: {
                "mean": float(np.mean([row[split_name][name] for row in seed_reports])),
                "std": float(np.std([row[split_name][name] for row in seed_reports], ddof=0)),
            }
            for name in metric_names
        }
    summary = {
        "model": "M3_temporal_account_gnn",
        "architecture": seed_reports[0]["architecture"],
        "evaluation_protocol": seed_reports[0]["evaluation_protocol"],
        "context_policy": seed_reports[0]["context_policy"],
        "train_label_policy": seed_reports[0]["train_label_policy"],
        "seeds": seeds,
        "seed_mean_std": mean_std,
        "seed_results": seed_reports,
        "split_stats": events.split_stats,
        "account_nodes": int(events.account_count),
        "transaction_edges": int(len(events.labels)),
        "hour_blocks": int(len(events.blocks)),
        "device": device,
        "mode": args.mode,
        "total_seconds": round(time.perf_counter() - start, 2),
        "prediction_note": "Root predictions use the first configured seed; report metrics are means and standard deviations across configured seeds. Each seed has separate predictions and checkpoint.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "temporal_gnn_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    val_mask = events.split == 1
    test_mask = events.split == 2
    pd.DataFrame(
        {
            "tx_id": np.concatenate((events.tx_ids[val_mask], events.tx_ids[test_mask])),
            "split": np.concatenate((np.full(val_mask.sum(), "val"), np.full(test_mask.sum(), "test"))),
            "label": np.concatenate((events.labels[val_mask], events.labels[test_mask])),
            "temporal_gnn_score": np.concatenate((val_predictions[0], test_predictions[0])),
        }
    ).to_csv(output_dir / "temporal_gnn_predictions.csv", index=False)

    # Put the existing three-seed baselines and each GNN seed on one comparison table.
    baseline_path = output_dir / "metrics_by_seed.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        wanted = ["M0", "M1", "M2"]
        baseline = baseline.loc[baseline["model"].isin(wanted)].copy()
        baseline = baseline.rename(columns={
            "pr_auc": "test_pr_auc", "roc_auc": "test_roc_auc", "f1": "test_f1",
            "precision": "test_precision", "recall": "test_recall",
            "recall_at_1_0pct": "test_recall_at_top_1pct",
        })
        gnn_rows = []
        for row in seed_reports:
            gnn_rows.append({
                "model": "M3_temporal_account_gnn", "seed": row["seed"],
                "test_pr_auc": row["test"]["pr_auc"], "test_roc_auc": row["test"]["roc_auc"],
                "test_f1": row["test"]["f1"], "test_precision": row["test"]["precision"],
                "test_recall": row["test"]["recall"],
                "test_recall_at_0_1pct": row["test"]["recall_at_0_1pct"],
                "test_recall_at_top_1pct": row["test"]["recall_at_1_0pct"],
            })
        pd.concat((baseline, pd.DataFrame(gnn_rows)), ignore_index=True, sort=False).to_csv(
            output_dir / "temporal_gnn_comparison_by_seed.csv", index=False
        )

    print(f"\nMean test metrics across seeds: {mean_std['test']}", flush=True)
    print(f"Comparison: {output_dir / 'temporal_gnn_comparison_by_seed.csv'}", flush=True)
    print(f"Artifacts: {output_dir / 'temporal_gnn_metrics.json'}", flush=True)
    print(f"Predictions: {output_dir / 'temporal_gnn_predictions.csv'}", flush=True)
    print(f"Elapsed: {summary['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
