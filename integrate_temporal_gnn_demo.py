"""Merge temporal-GNN metrics and explainable demo cases into dashboard data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import load_dataset_from_config


def _mean(metric: dict) -> float:
    return float(metric["mean"])


def _std(metric: dict) -> float:
    return float(metric["std"])


def _build_cases(predictions: pd.DataFrame, transactions: pd.DataFrame, limit: int = 24) -> list[dict]:
    test = predictions.loc[predictions["split"] == "test"].nlargest(limit, "temporal_gnn_score")
    indexed = transactions.set_index("tx_id", drop=False)
    cases: list[dict] = []
    for rank, prediction in enumerate(test.itertuples(index=False), start=1):
        tx_id = int(prediction.tx_id)
        if tx_id not in indexed.index:
            continue
        row = indexed.loc[tx_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        sender, receiver = str(row.sender_id), str(row.receiver_id)
        current_hour = int(row.ts_sec) // 3600
        prior = transactions.loc[
            (transactions["ts_sec"] // 3600 < current_hour)
            & (transactions["ts_sec"] >= (current_hour - 24) * 3600)
            & (
                transactions["sender_id"].isin((sender, receiver))
                | transactions["receiver_id"].isin((sender, receiver))
            )
        ].tail(12)
        context = [
            {
                "tx_id": int(event.tx_id),
                "source": str(event.sender_id),
                "target": str(event.receiver_id),
                "timestamp": str(event.timestamp),
                "amount": round(float(event.amount_paid), 2),
            }
            for event in prior.itertuples(index=False)
        ]
        cases.append(
            {
                "rank": rank,
                "tx_id": tx_id,
                "timestamp": str(row.timestamp),
                "sender_id": sender,
                "receiver_id": receiver,
                "amount_paid": float(row.amount_paid),
                "payment_format": str(row.payment_format),
                "label": int(row.label),
                "score": float(prediction.temporal_gnn_score),
                "validation_threshold_seed42": None,
                "prior_context": context,
            }
        )
    return cases


def main() -> None:
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out = Path(cfg.get("output_dir", "results"))
    gnn_path = out / "temporal_gnn_metrics.json"
    predictions_path = out / "temporal_gnn_predictions.csv"
    demo_path = out / "demo_data.json"
    if not all(path.exists() for path in (gnn_path, predictions_path, demo_path)):
        raise FileNotFoundError("Run train_temporal_gnn.py and export_demo_data.py first")

    summary = json.loads(gnn_path.read_text(encoding="utf-8"))
    reports = summary.get("seed_results", [])
    if not reports:
        raise ValueError("Temporal GNN report has no per-seed results")

    # Ensure the root prediction file and cases correspond to a real, saved
    # checkpoint rather than the optional mean-probability diagnostic ensemble.
    first_seed = int(summary["seeds"][0])
    seed_dir = out / f"temporal_gnn_seed_{first_seed}"
    seed_metrics = json.loads((seed_dir / "temporal_gnn_metrics.json").read_text(encoding="utf-8"))
    seed_predictions_path = seed_dir / "temporal_gnn_predictions.csv"
    if not seed_predictions_path.exists():
        seed_predictions_path = predictions_path
    seed_predictions = pd.read_csv(seed_predictions_path)
    seed_predictions.to_csv(predictions_path, index=False)
    summary["prediction_seed"] = first_seed
    summary.pop("ensemble_validation", None)
    summary.pop("ensemble_test", None)
    summary["prediction_note"] = (
        f"Dashboard cases use the saved seed {first_seed} checkpoint; reported test metrics are means and standard deviations across all configured seeds."
    )

    report_fields = ("pr_auc", "roc_auc", "f1", "precision", "recall")
    summary["seed_mean_std"] = {}
    for split_name in ("best_validation", "test"):
        fields = list(report_fields)
        if split_name == "test":
            fields.extend(("recall_at_0_1pct", "recall_at_1_0pct"))
        summary["seed_mean_std"][split_name] = {
            field: {
                "mean": float(np.mean([record[split_name][field] for record in reports])),
                "std": float(np.std([record[split_name][field] for record in reports], ddof=0)),
            }
            for field in fields
        }

    transactions, _ = load_dataset_from_config(cfg, mode="sample")
    cases = _build_cases(seed_predictions, transactions)
    for case in cases:
        case["validation_threshold_seed42"] = float(seed_metrics["best_validation"]["threshold"])
    del transactions

    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    existing = [record for record in payload.get("model_metrics", []) if record.get("model") != "M3 (Temporal GNN)"]
    test_stats = summary["seed_mean_std"]["test"]
    metric_record = {
        "model": "M3 (Temporal GNN)",
        "n_seeds": len(reports),
        "pr_auc_mean": _mean(test_stats["pr_auc"]),
        "pr_auc_std": _std(test_stats["pr_auc"]),
        "roc_auc_mean": _mean(test_stats["roc_auc"]),
        "roc_auc_std": _std(test_stats["roc_auc"]),
        "minority_f1_mean": _mean(test_stats["f1"]),
        "minority_f1_std": _std(test_stats["f1"]),
        "precision_mean": _mean(test_stats["precision"]),
        "precision_std": _std(test_stats["precision"]),
        "recall_mean": _mean(test_stats["recall"]),
        "recall_std": _std(test_stats["recall"]),
        "recall_at_0_1pct_mean": _mean(test_stats["recall_at_0_1pct"]),
        "recall_at_0_1pct_std": _std(test_stats["recall_at_0_1pct"]),
        "recall_at_1_0pct_mean": _mean(test_stats["recall_at_1_0pct"]),
        "recall_at_1_0pct_std": _std(test_stats["recall_at_1_0pct"]),
    }
    existing.append(metric_record)
    payload["model_metrics"] = existing
    payload["temporal_gnn"] = {
        "architecture": summary["architecture"],
        "evaluation_protocol": summary["evaluation_protocol"],
        "context_policy": summary["context_policy"],
        "train_label_policy": summary["train_label_policy"],
        "account_nodes": int(summary["account_nodes"]),
        "transaction_edges": int(summary["transaction_edges"]),
        "hour_blocks": int(summary["hour_blocks"]),
        "metrics": metric_record,
        "selected_prediction_seed": first_seed,
        "selected_prediction_threshold": float(seed_metrics["best_validation"]["threshold"]),
        "cases_note": "The prior edges shown are a small previous-24-hour context excerpt; model memory includes all earlier observed transfers. Dataset labels are synthetic benchmark labels.",
        "cases": cases,
    }
    demo_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "demo_data.js").write_text("window.DEMO_DATA = " + json.dumps(payload) + ";\n", encoding="utf-8")
    gnn_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Added M3 metrics and {len(cases)} graph cases to dashboard data. Seed {first_seed} is used for displayed alerts.")


if __name__ == "__main__":
    main()
