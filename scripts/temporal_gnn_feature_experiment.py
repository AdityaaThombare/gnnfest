"""Compare temporal-GNN structural feature inputs and evaluate a selected setup."""

from __future__ import annotations

import gc
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_dataset_from_config
from src.features import build_g2_account_history_features
from src.graph import compute_rolling_past_communities
from src.rules import run_rule_engine_and_structural_stats
from src.run_pipeline import verify_g5_no_leakage
from src.temporal_gnn import build_temporal_events, train_temporal_gnn, write_gnn_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", choices=("all", "g2_g34", "g2_g34_g5"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate held-out test after model selection")
    parser.add_argument("--cache-features", action="store_true", help="Save the selected feature matrix for reuse")
    parser.add_argument("--reuse-feature-cache", default=None, help="Load a previously leakage-checked extra-feature NPZ")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    root = ROOT
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    output = root / "work" / "gnn_trials"
    output.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in config.get("seeds", [42, 123, 2024])]
    torch.set_num_threads(int(config["models"]["temporal_gnn"].get("threads", 8)))
    torch.use_deterministic_algorithms(True)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this Python environment")
    print(f"GNN trial device: {device}", flush=True)

    start = time.perf_counter()
    frame, split_stats = load_dataset_from_config(config, mode="sample")
    print(f"Loaded {len(frame):,} chronological transactions.", flush=True)
    txid_digest = hashlib.sha256(
        pd.util.hash_pandas_object(frame["tx_id"], index=False).values.tobytes()
    ).hexdigest()

    trials = []
    snapshots = []
    if args.reuse_feature_cache:
        cache_path = Path(args.reuse_feature_cache)
        metadata_path = cache_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata.get("leakage_check_passed"):
            raise RuntimeError("Feature cache is missing a passed G5 leakage check")
        if int(metadata.get("rows", -1)) != len(frame):
            raise RuntimeError("Cached feature row count does not match the loaded dataset")
        if metadata.get("transaction_id_sha256") != txid_digest:
            raise RuntimeError("Cached feature rows do not match this transaction ordering")
        with np.load(cache_path, allow_pickle=False) as cached:
            feature_matrix = cached["feature_matrix"]
            columns = cached["columns"].astype(str).tolist()
        if feature_matrix.shape != (len(frame), len(columns)):
            raise RuntimeError("Cached feature matrix shape does not match its metadata")
        feature_sets = {str(metadata["feature_set"]): [pd.DataFrame(feature_matrix, columns=columns)]}
        snapshot_count = int(metadata.get("g5_snapshot_count", 0))
        print(f"Loaded leakage-checked feature cache: {cache_path}", flush=True)
    else:
        g2 = build_g2_account_history_features(
            frame, windows_hours=config.get("features", {}).get("windows_hours", [1, 24, 168])
        )
        rules, _ = run_rule_engine_and_structural_stats(
            frame,
            config.get("rules", {}),
            max_exported_cycles=0,
            max_exported_chains=0,
            include_reasons=False,
        )
        g34_columns = [
            "g3_pass_through_ratio", "g3_sender_fan_in", "g3_sender_fan_out",
            "g3_receiver_fan_in", "g3_receiver_fan_out", "g3_chain_depth",
            "g4_cycle_flag", "g4_cycle_length",
        ]
        g34 = rules[g34_columns].astype(np.float32)
        g5, snapshots = compute_rolling_past_communities(
            frame,
            float(config.get("graph", {}).get("snapshot_interval_hours", 6)),
            int(config.get("graph", {}).get("min_snapshot_edges", 5)),
            seeds[0],
        )
        if not verify_g5_no_leakage(
            frame,
            g5,
            float(config.get("graph", {}).get("snapshot_interval_hours", 6)),
            int(config.get("graph", {}).get("min_snapshot_edges", 5)),
            seeds[0],
        ):
            raise RuntimeError("G5 prefix-leakage check failed; refusing to use communities")
        g5_features = pd.DataFrame(
            {
                "g5_sender_comm_size": g5["sender_comm_size"].to_numpy(dtype=np.float32),
                "g5_sender_comm_density": g5["sender_comm_density"].to_numpy(dtype=np.float32),
                "g5_receiver_comm_size": g5["receiver_comm_size"].to_numpy(dtype=np.float32),
                "g5_receiver_comm_density": g5["receiver_comm_density"].to_numpy(dtype=np.float32),
                "g5_same_community": g5["same_community"].to_numpy(dtype=np.float32),
                "g5_sender_has_community": g5["sender_has_community"].to_numpy(dtype=np.float32),
                "g5_receiver_has_community": g5["receiver_has_community"].to_numpy(dtype=np.float32),
            }
        )
        snapshot_count = len(snapshots)
        print(f"Built G2/G3/G4 and {snapshot_count} rolling G5 snapshots; leakage check passed.", flush=True)
        feature_sets = {
            "G2+G3+G4": [g2, g34],
            "G2+G3+G4+G5": [g2, g34, g5_features],
        }
        if args.feature_set == "g2_g34":
            feature_sets = {"G2+G3+G4": feature_sets["G2+G3+G4"]}
        elif args.feature_set == "g2_g34_g5":
            feature_sets = {"G2+G3+G4+G5": feature_sets["G2+G3+G4+G5"]}
    gnn = config["models"]["temporal_gnn"]
    for name, parts in feature_sets.items():
        features = pd.concat(parts, axis=1)
        events = build_temporal_events(frame, split_stats, extra_features=features)
        print(f"\n{name}: {features.shape[1]} strictly past-only extra inputs.", flush=True)
        if args.cache_features:
            cache_path = output / "selected_g2_g5_features.npz"
            np.savez_compressed(
                cache_path,
                feature_matrix=features.to_numpy(dtype=np.float32, copy=False),
                columns=np.asarray(features.columns, dtype=str),
            )
            cache_metadata = {
                "feature_set": name,
                "rows": len(features),
                "columns": list(features.columns),
                "g5_snapshot_count": snapshot_count,
                "feature_source": "past-only G2, G3/G4 rules, and G5 rolling communities",
                "leakage_check_passed": True,
                "transaction_id_sha256": txid_digest,
                "split_stats": split_stats,
            }
            (output / "selected_g2_g5_features.json").write_text(
                json.dumps(cache_metadata, indent=2), encoding="utf-8"
            )
            print(f"Cached selected extra features to {cache_path}", flush=True)
        for seed in seeds:
            model, report, val_probability, test_probability = train_temporal_gnn(
                events,
                seed=seed,
                epochs=int(gnn.get("epochs", 8)),
                hidden_dim=int(gnn.get("hidden_dim", 32)),
                learning_rate=float(gnn.get("learning_rate", 1e-3)),
                negative_ratio=int(gnn.get("negative_ratio", 20)),
                bptt_hours=int(gnn.get("bptt_hours", 6)),
                patience=int(gnn.get("patience", 3)),
                device=device,
                verbose=True,
                evaluate_test=args.evaluate_test,
            )
            seed_output = output / f"selected_g2_g5_seed_{seed}"
            write_gnn_outputs(model, report, events, val_probability, test_probability, seed_output)
            val = report["best_validation"]
            trials.append(
                {
                    "features": name,
                    "seed": seed,
                    "validation_pr_auc": val["pr_auc"],
                    "validation_roc_auc": val["roc_auc"],
                    "validation_f1": val["f1"],
                    "best_epoch": report["best_epoch"],
                    "test_evaluated": report["test"] is not None,
                    "test": report["test"],
                }
            )
            print(f"{name} seed={seed}: validation={val}", flush=True)
            del model
            gc.collect()
        del features, events
        gc.collect()

    result = {
        "protocol": (
            "Feature/model choices use validation labels only; the held-out test split is evaluated after selection."
            if args.evaluate_test else
            "Validation-only comparison: held-out test labels are not loaded or evaluated."
        ),
        "seeds": seeds,
        "g5_snapshot_count": snapshot_count,
        "trials": trials,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    result_path = Path(args.output_json) if args.output_json else output / "structural_feature_validation.json"
    result_path.write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print("\nVALIDATION SUMMARY", flush=True)
    print(pd.DataFrame(trials).groupby("features")[
        ["validation_pr_auc", "validation_roc_auc", "validation_f1"]
    ].agg(["mean", "std"]).to_string(), flush=True)
    print(f"Saved {result_path}", flush=True)


if __name__ == "__main__":
    main()
