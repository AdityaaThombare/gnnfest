"""Data loading, header inspection, time-based splitting, and patterns parsing."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def inspect_and_map_columns(raw_columns: list[str]) -> Dict[str, str]:
    """Inspect CSV columns and map them to canonical pipeline names without assuming fixed names."""
    norm_to_raw = {_normalize_col(c): c for c in raw_columns}

    def pick(candidates: list[str], required: bool = True) -> Optional[str]:
        for cand in candidates:
            if cand in norm_to_raw:
                return norm_to_raw[cand]
        if required:
            raise ValueError(
                f"Could not find any of {candidates} in CSV headers: {raw_columns}"
            )
        return None

    # IBM AML raw CSVs often have duplicate 'Account' headers, which pandas reads as 'Account' and 'Account.1'.
    col_map: Dict[str, str] = {
        "timestamp": pick(["timestamp", "time", "date", "tx_time"]),
        "from_bank": pick(["from_bank", "sender_bank", "src_bank"]),
        "from_account": pick(["from_account", "account", "sender_account", "src_account"]),
        "to_bank": pick(["to_bank", "receiver_bank", "dst_bank"]),
        "to_account": pick(["to_account", "account_1", "receiver_account", "dst_account"]),
        "amount_paid": pick(["amount_paid", "amount", "tx_amount", "amount_received"]),
        "payment_currency": pick(
            ["payment_currency", "currency", "receiving_currency"], required=False
        )
        or "",
        "receiving_currency": pick(
            ["receiving_currency", "payment_currency", "currency"], required=False
        )
        or "",
        "amount_received": pick(
            ["amount_received", "amount_paid", "amount", "tx_amount"], required=False
        )
        or "",
        "payment_format": pick(["payment_format", "format", "type"], required=False) or "",
        "label": pick(["is_laundering", "label", "fraud", "illicit"], required=False) or "",
    }
    return col_map


def resolve_input_files(
    transactions_file: Optional[str],
    patterns_file: Optional[str],
    data_dir: str = "data",
) -> Tuple[Path, Optional[Path]]:
    """Resolve transactions CSV and optional patterns file in data/, ignoring *Large* files."""
    data_root = Path(data_dir)
    all_files = sorted(p for p in data_root.iterdir() if p.is_file()) if data_root.exists() else []
    ignored_large = [p.name for p in all_files if "large" in p.name.lower()]
    if ignored_large:
        logger.warning("Ignoring files containing 'Large' in name: %s", ignored_large)

    tx_path = Path(transactions_file) if transactions_file else None
    if tx_path is not None and "large" in tx_path.name.lower():
        tx_path = None
    if tx_path is None or not tx_path.exists():
        candidates = [
            p
            for p in sorted(data_root.glob("*.csv"))
            if "large" not in p.name.lower()
        ]
        # Prefer HI-Small if multiple CSVs exist
        hi_small = [p for p in candidates if "hi-small" in p.name.lower()]
        if hi_small:
            candidates = hi_small
        if not candidates:
            raise FileNotFoundError(
                f"No non-Large transactions CSV found at '{transactions_file}' or inside '{data_dir}/'. "
                f"Files present in '{data_dir}/': {[p.name for p in all_files]}"
            )
        tx_path = candidates[0]
        logger.info("Auto-detected transactions CSV: %s", tx_path)

    pat_path: Optional[Path] = Path(patterns_file) if patterns_file else None
    if pat_path is not None and "large" in pat_path.name.lower():
        pat_path = None
    if pat_path is None or not pat_path.exists():
        pat_candidates = [
            p
            for p in sorted(data_root.glob("*[Pp]attern*.txt"))
            if "large" not in p.name.lower()
        ]
        hi_small_pat = [p for p in pat_candidates if "hi-small" in p.name.lower()]
        if hi_small_pat:
            pat_candidates = hi_small_pat
        pat_path = pat_candidates[0] if pat_candidates else None
        if pat_path is not None:
            logger.info("Auto-detected patterns file: %s", pat_path)
    return tx_path, pat_path


def parse_patterns_file(patterns_path: Optional[Path]) -> pd.DataFrame:
    """Parse IBM AML Patterns.txt into a DataFrame keyed by transaction fields + pattern_type + attempt ID."""
    empty_cols = [
        "timestamp_str",
        "sender_id",
        "receiver_id",
        "amount_paid",
        "pattern_type",
        "pattern_attempt_id",
    ]
    if patterns_path is None or not patterns_path.exists():
        return pd.DataFrame(columns=empty_cols)

    rows = []
    current_pattern: Optional[str] = None
    attempt_id = -1
    begin_re = re.compile(r"BEGIN LAUNDERING ATTEMPT\s*-\s*([^:\r\n]+)", re.IGNORECASE)
    end_re = re.compile(r"END LAUNDERING ATTEMPT", re.IGNORECASE)

    with patterns_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            m_begin = begin_re.search(s)
            if m_begin:
                current_pattern = m_begin.group(1).strip().upper()
                attempt_id += 1
                continue
            if end_re.search(s):
                current_pattern = None
                continue
            if current_pattern is None:
                continue
            parts = [p.strip() for p in s.split(",")]
            if len(parts) < 8:
                continue
            ts_str = parts[0]
            sender_id = f"{parts[1]}_{parts[2]}"
            receiver_id = f"{parts[3]}_{parts[4]}"
            try:
                amt_paid = float(parts[7])
            except ValueError:
                try:
                    amt_paid = float(parts[5])
                except ValueError:
                    continue
            rows.append((ts_str, sender_id, receiver_id, amt_paid, current_pattern, attempt_id))

    if not rows:
        return pd.DataFrame(columns=empty_cols)

    pat_df = pd.DataFrame(rows, columns=empty_cols)
    pat_ts = pd.to_datetime(pat_df["timestamp_str"], errors="coerce")
    pat_df["ts_sec"] = ((pat_ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).astype(
        np.int64
    )
    pat_df = pat_df.drop_duplicates(subset=["ts_sec", "sender_id", "receiver_id", "amount_paid"])
    logger.info(
        "Parsed %d pattern-tagged transactions across %d pattern types (%d attempts).",
        len(pat_df),
        pat_df["pattern_type"].nunique(),
        pat_df["pattern_attempt_id"].nunique(),
    )
    return pat_df


def load_and_prepare_dataframe(
    df_raw: pd.DataFrame,
    patterns_df: Optional[pd.DataFrame] = None,
    sample_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Clean, construct account IDs, sort chronologically, optionally take contiguous time sample."""
    col_map = inspect_and_map_columns(list(df_raw.columns))
    logger.info("Discovered CSV column mapping: %s", col_map)
    print(f"Detected CSV column mapping: {col_map}")

    out = pd.DataFrame(index=df_raw.index)
    out["timestamp_raw"] = df_raw[col_map["timestamp"]].astype(str).str.strip()
    out["timestamp"] = pd.to_datetime(out["timestamp_raw"], errors="coerce")
    out["from_bank"] = df_raw[col_map["from_bank"]].astype(str).str.strip()
    out["from_account"] = df_raw[col_map["from_account"]].astype(str).str.strip()
    out["to_bank"] = df_raw[col_map["to_bank"]].astype(str).str.strip()
    out["to_account"] = df_raw[col_map["to_account"]].astype(str).str.strip()

    out["sender_id"] = out["from_bank"] + "_" + out["from_account"]
    out["receiver_id"] = out["to_bank"] + "_" + out["to_account"]
    out["same_bank"] = (out["from_bank"] == out["to_bank"]).astype(np.int8)

    out["amount_paid"] = pd.to_numeric(df_raw[col_map["amount_paid"]], errors="coerce")
    if col_map["amount_received"]:
        out["amount_received"] = pd.to_numeric(
            df_raw[col_map["amount_received"]], errors="coerce"
        ).fillna(out["amount_paid"])
    else:
        out["amount_received"] = out["amount_paid"]

    out["payment_currency"] = (
        df_raw[col_map["payment_currency"]].astype(str).str.strip()
        if col_map["payment_currency"]
        else "UNKNOWN"
    )
    out["receiving_currency"] = (
        df_raw[col_map["receiving_currency"]].astype(str).str.strip()
        if col_map["receiving_currency"]
        else out["payment_currency"]
    )
    out["payment_format"] = (
        df_raw[col_map["payment_format"]].astype(str).str.strip()
        if col_map["payment_format"]
        else "UNKNOWN"
    )
    if col_map["label"]:
        out["label"] = (
            pd.to_numeric(df_raw[col_map["label"]], errors="coerce").fillna(0).astype(np.int8)
        )
    else:
        out["label"] = np.int8(0)

    # Drop invalid timestamps or negative/NaN amounts
    before = len(out)
    out = out.dropna(subset=["timestamp", "amount_paid"]).copy()
    out = out[out["amount_paid"] >= 0].copy()
    if len(out) < before:
        logger.info("Dropped %d rows with invalid timestamp or amount.", before - len(out))

    # Strict chronological sort (stable mergesort preserves original order on equal timestamps)
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    out["ts_sec"] = (
        (out["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    ).astype(np.int64)

    # Contiguous time-ordered sampling (never random)
    if sample_rows is not None and sample_rows > 0 and len(out) > sample_rows:
        out = out.iloc[:sample_rows].copy().reset_index(drop=True)
        logger.info(
            "Applied contiguous time sample: %d rows (%s to %s).",
            len(out),
            out["timestamp"].iloc[0],
            out["timestamp"].iloc[-1],
        )

    out["tx_id"] = np.arange(len(out), dtype=np.int64)

    # Merge optional pattern type and attempt ID
    if patterns_df is not None and not patterns_df.empty:
        out["amount_round"] = out["amount_paid"].round(4)
        pat_merge = patterns_df.copy()
        pat_merge["amount_round"] = pat_merge["amount_paid"].round(4)
        merge_cols = ["ts_sec", "sender_id", "receiver_id", "amount_round", "pattern_type"]
        if "pattern_attempt_id" in pat_merge.columns:
            merge_cols.append("pattern_attempt_id")
        pat_merge = pat_merge[merge_cols].drop_duplicates(
            subset=["ts_sec", "sender_id", "receiver_id", "amount_round"]
        )
        out = out.merge(
            pat_merge,
            on=["ts_sec", "sender_id", "receiver_id", "amount_round"],
            how="left",
        )
        out = out.drop(columns=["amount_round"])
        out["pattern_type"] = out["pattern_type"].fillna("NONE")
        if "pattern_attempt_id" in out.columns:
            out["pattern_attempt_id"] = out["pattern_attempt_id"].fillna(-1).astype(np.int64)
        else:
            out["pattern_attempt_id"] = np.int64(-1)
    else:
        out["pattern_type"] = "NONE"
        out["pattern_attempt_id"] = np.int64(-1)

    return out


def select_time_window(df: pd.DataFrame, start_day: str, end_day: str) -> pd.DataFrame:
    """Select a contiguous calendar-day window, inclusive of end_day."""
    start = pd.Timestamp(start_day).normalize()
    end = pd.Timestamp(end_day).normalize() + pd.Timedelta(days=1)
    if end <= start:
        raise ValueError("time_window.end_day must be on or after start_day")
    out = df[(df["timestamp"] >= start) & (df["timestamp"] < end)].copy().reset_index(drop=True)
    if out.empty:
        raise ValueError(f"Configured time window {start_day}..{end_day} contains no transactions")
    out["tx_id"] = np.arange(len(out), dtype=np.int64)
    return out


def time_based_split(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
) -> Dict[str, Any]:
    """Split time-sorted transactions strictly by time into train / val / test."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
    n = len(df)
    if n < 3:
        raise ValueError(f"Need at least 3 rows for train/val/test split, got {n}")

    ts = df["ts_sec"].to_numpy()
    if not np.all(ts[:-1] <= ts[1:]):
        raise ValueError("DataFrame must be sorted chronologically before splitting.")

    unique_ts, group_starts = np.unique(ts, return_index=True)
    if len(unique_ts) < 3:
        raise ValueError("Cannot create three non-empty splits with boundaries between distinct timestamps")
    # Candidate cut indices are the starts of distinct timestamp groups. Choose
    # the pair nearest the requested row ratios while preserving all three splits.
    candidates = group_starts[1:]
    target_train = n * train_ratio
    target_val = n * (train_ratio + val_ratio)
    i_train = int(candidates[np.argmin(np.abs(candidates - target_train))])
    val_candidates = candidates[candidates > i_train]
    if len(val_candidates) == 0:
        raise ValueError("Cannot place validation/test boundary between distinct timestamps")
    i_val = int(val_candidates[np.argmin(np.abs(val_candidates - target_val))])
    split = np.where(np.arange(n) < i_train, "train", np.where(np.arange(n) < i_val, "val", "test"))

    df["split"] = split
    stats = {}
    for name in ("train", "val", "test"):
        sub = df[df["split"] == name]
        stats[name] = {
            "rows": int(len(sub)),
            "positives": int(sub["label"].sum()),
            "positive_rate": float(sub["label"].mean()) if len(sub) > 0 else 0.0,
            "start": str(sub["timestamp"].iloc[0]) if len(sub) > 0 else "",
            "end": str(sub["timestamp"].iloc[-1]) if len(sub) > 0 else "",
        }
    logger.info("Time-based split stats: %s", stats)
    return stats


def derive_account_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Derive account-level illicit label (1 if endpoint of any laundering transaction in df)."""
    illicit_tx = df[df["label"] == 1]
    illicit_accounts = set(illicit_tx["sender_id"]).union(set(illicit_tx["receiver_id"]))
    all_accounts = sorted(set(df["sender_id"]).union(set(df["receiver_id"])))
    acc_df = pd.DataFrame({"account_id": all_accounts})
    acc_df["is_illicit"] = acc_df["account_id"].isin(illicit_accounts).astype(np.int8)
    return acc_df


def read_transactions_csv_preserving_ids(tx_path: Path) -> pd.DataFrame:
    """Inspect CSV header first, then read with bank/account/string columns forced to dtype=str."""
    header_df = pd.read_csv(tx_path, nrows=0)
    raw_cols = list(header_df.columns)
    col_map = inspect_and_map_columns(raw_cols)
    str_keys = [
        "timestamp",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "payment_currency",
        "receiving_currency",
        "payment_format",
    ]
    dtype_map = {col_map[k]: str for k in str_keys if col_map.get(k)}
    return pd.read_csv(tx_path, dtype=dtype_map, low_memory=False)


def read_time_window_transactions(
    tx_path: Path, start_day: str, end_day: str, chunksize: int = 250_000
) -> pd.DataFrame:
    """Read only inclusive calendar days from a CSV while preserving identifier strings."""
    header = pd.read_csv(tx_path, nrows=0)
    col_map = inspect_and_map_columns(list(header.columns))
    str_keys = [
        "timestamp", "from_bank", "from_account", "to_bank", "to_account",
        "payment_currency", "receiving_currency", "payment_format",
    ]
    dtype_map = {col_map[k]: str for k in str_keys if col_map.get(k)}
    start = pd.Timestamp(start_day).normalize()
    end = pd.Timestamp(end_day).normalize() + pd.Timedelta(days=1)
    selected = []
    for chunk in pd.read_csv(tx_path, dtype=dtype_map, low_memory=False, chunksize=chunksize):
        ts = pd.to_datetime(chunk[col_map["timestamp"]], errors="coerce")
        mask = (ts >= start) & (ts < end)
        if mask.any():
            selected.append(chunk.loc[mask].copy())
    if not selected:
        raise ValueError(f"Configured time window {start_day}..{end_day} contains no transactions")
    return pd.concat(selected, ignore_index=True)


def load_dataset_from_config(cfg: Dict[str, Any], mode: str = "sample") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load CSV + optional patterns from config, preprocess, and split by time."""
    dcfg = cfg["data"]
    tx_path, pat_path = resolve_input_files(
        dcfg.get("transactions_file"), dcfg.get("patterns_file"), data_dir="data"
    )
    window = dcfg.get("time_window", {})
    use_window = mode == "sample" and dcfg.get("sample_mode", "time_window") == "time_window"
    if use_window:
        if not window.get("start_day") or not window.get("end_day"):
            raise ValueError("Choose time_window.start_day and end_day before sample mode")
        if not window.get("contiguous", True):
            raise ValueError("Sample time_window must be contiguous; random/non-contiguous sampling is unsupported")
        logger.info("Reading configured time window from transactions CSV: %s", tx_path)
        df_raw = read_time_window_transactions(tx_path, str(window["start_day"]), str(window["end_day"]))
    else:
        logger.info("Reading transactions CSV (with dtype=str for bank/account IDs): %s", tx_path)
        df_raw = read_transactions_csv_preserving_ids(tx_path)
    patterns_df = parse_patterns_file(pat_path)

    df = load_and_prepare_dataframe(df_raw, patterns_df=patterns_df, sample_rows=None)
    if mode == "sample" and dcfg.get("sample_mode", "time_window") == "time_window":
        # CSV chunks were already filtered to this exact contiguous calendar interval.
        df = df.reset_index(drop=True)
    elif mode == "sample" and dcfg.get("sample_mode") == "sample_rows":
        sample_rows = dcfg.get("sample_rows")
        if sample_rows:
            df = df.iloc[:int(sample_rows)].copy().reset_index(drop=True)
    split_stats = time_based_split(
        df,
        train_ratio=float(dcfg.get("train_ratio", 0.60)),
        val_ratio=float(dcfg.get("val_ratio", 0.20)),
        test_ratio=float(dcfg.get("test_ratio", 0.20)),
    )
    return df, split_stats


def inspect_dataset_from_config(cfg: Dict[str, Any], mode: str = "sample") -> Dict[str, Any]:
    """Run all pre-training data checks without training any models."""
    dcfg = cfg["data"]
    data_root = Path("data")
    all_files = sorted(p.name for p in data_root.iterdir() if p.is_file()) if data_root.exists() else []
    ignored_large = [n for n in all_files if "large" in n.lower()]
    tx_path, pat_path = resolve_input_files(
        dcfg.get("transactions_file"), dcfg.get("patterns_file"), data_dir="data"
    )

    df_raw = read_transactions_csv_preserving_ids(tx_path)
    col_map = inspect_and_map_columns(list(df_raw.columns))
    dtype_check = {
        k: str(df_raw[col_map[k]].dtype)
        for k in ("from_bank", "from_account", "to_bank", "to_account")
    }

    patterns_df = parse_patterns_file(pat_path)
    full_df = load_and_prepare_dataframe(df_raw, patterns_df=patterns_df, sample_rows=None)

    pat_range = ("N/A", "N/A")
    pat_match_rate = 0.0
    if not patterns_df.empty:
        pat_ts = pd.to_datetime(patterns_df["timestamp_str"], errors="coerce").dropna()
        if not pat_ts.empty:
            pat_range = (str(pat_ts.min()), str(pat_ts.max()))
        pat_keys = set(
            zip(
                patterns_df["ts_sec"],
                patterns_df["sender_id"],
                patterns_df["receiver_id"],
                patterns_df["amount_paid"].round(4),
            )
        )
        full_keys = set(
            zip(
                full_df["ts_sec"],
                full_df["sender_id"],
                full_df["receiver_id"],
                full_df["amount_paid"].round(4),
            )
        )
        matched_pat = len(pat_keys.intersection(full_keys))
        pat_match_rate = matched_pat / max(1, len(pat_keys))

    full_pos = int((full_df["label"] == 1).sum())
    full_covered = int(((full_df["label"] == 1) & (full_df["pattern_type"] != "NONE")).sum())
    full_coverage_rate = full_covered / max(1, full_pos)

    if mode == "sample" and dcfg.get("sample_mode", "time_window") == "time_window":
        window = dcfg.get("time_window", {})
        configured_window = bool(window.get("start_day") and window.get("end_day"))
        if configured_window and not window.get("contiguous", True):
            raise ValueError("Sample time_window must be contiguous; random/non-contiguous sampling is unsupported")
        if configured_window:
            sample_df = select_time_window(full_df, str(window["start_day"]), str(window["end_day"]))
            start = pd.Timestamp(str(window["start_day"])).normalize()
            end = pd.Timestamp(str(window["end_day"])).normalize() + pd.Timedelta(days=1)
            in_window = (full_df["timestamp"] >= start) & (full_df["timestamp"] < end)
            outside_df = full_df.loc[~in_window]
        else:
            sample_df = full_df
            outside_df = full_df.iloc[0:0]
    elif mode == "sample" and dcfg.get("sample_mode") == "sample_rows":
        sample_rows = dcfg.get("sample_rows")
        if sample_rows is not None and sample_rows > 0 and len(full_df) > sample_rows:
            sample_df = full_df.iloc[:sample_rows].copy().reset_index(drop=True)
            outside_df = full_df.iloc[sample_rows:]
        else:
            sample_df = full_df
            outside_df = full_df.iloc[0:0]
    else:
        sample_rows = None
        sample_df = full_df
        outside_df = full_df.iloc[0:0]

    split_stats = time_based_split(
        sample_df,
        train_ratio=float(dcfg.get("train_ratio", 0.60)),
        val_ratio=float(dcfg.get("val_ratio", 0.20)),
        test_ratio=float(dcfg.get("test_ratio", 0.20)),
    )
    distinct_accounts = len(set(sample_df["sender_id"]).union(set(sample_df["receiver_id"])))
    sample_pos = int((sample_df["label"] == 1).sum())
    sample_covered = int(((sample_df["label"] == 1) & (sample_df["pattern_type"] != "NONE")).sum())

    in_sample_pids = set(
        sample_df.loc[sample_df["pattern_attempt_id"] >= 0, "pattern_attempt_id"].tolist()
    )
    outside_pids = set(
        outside_df.loc[outside_df["pattern_attempt_id"] >= 0, "pattern_attempt_id"].tolist()
    )
    if not patterns_df.empty and "pattern_attempt_id" in patterns_df.columns:
        max_sample_ts = int(sample_df["ts_sec"].max())
        outside_pids = outside_pids.union(
            set(
                patterns_df.loc[
                    patterns_df["ts_sec"] > max_sample_ts, "pattern_attempt_id"
                ].tolist()
            )
        )
    partial_pids = in_sample_pids.intersection(outside_pids)
    sample_pos_partial = int(
        ((sample_df["label"] == 1) & (sample_df["pattern_attempt_id"].isin(partial_pids))).sum()
    )

    return {
        "files_in_data": all_files,
        "ignored_large_files": ignored_large,
        "selected_tx_file": str(tx_path),
        "selected_patterns_file": str(pat_path) if pat_path else None,
        "column_mapping": col_map,
        "bank_account_dtypes": dtype_check,
        "full_tx_rows": int(len(full_df)),
        "full_tx_date_range": (str(full_df["timestamp"].iloc[0]), str(full_df["timestamp"].iloc[-1])),
        "patterns_date_range": pat_range,
        "patterns_total_unique_rows": int(len(patterns_df)),
        "patterns_match_rate_to_tx": pat_match_rate,
        "full_positives": full_pos,
        "full_positives_covered_by_patterns": full_covered,
        "full_positive_coverage_rate": full_coverage_rate,
        "sample_rows": int(len(sample_df)),
        "sample_distinct_accounts": distinct_accounts,
        "sample_date_range": (str(sample_df["timestamp"].iloc[0]), str(sample_df["timestamp"].iloc[-1])),
        "sample_positives": sample_pos,
        "sample_positives_covered_by_patterns": sample_covered,
        "sample_partial_pattern_attempts": int(len(partial_pids)),
        "sample_total_pattern_attempts": int(len(in_sample_pids)),
        "sample_positives_in_partial_patterns": sample_pos_partial,
        "sample_positives_partial_fraction_all": float(sample_pos_partial / max(1, sample_pos)),
        "sample_positives_partial_fraction_covered": float(
            sample_pos_partial / max(1, sample_covered)
        ),
        "split_stats": split_stats,
    }
