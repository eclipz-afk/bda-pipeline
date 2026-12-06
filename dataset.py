import json
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "events_count_30d",
    "active_days_30d",
    "recency_days",
    "traffic_gib_30d",
    "voice_minutes_30d",
    "charge_sum_30d",
    "tickets_count_30d",
    "quality_tickets_share_30d",
    "traffic_change_ratio_30d",
    "node_error_rate_mean_30d",
]
TARGET_COLUMN = "churn"


def load_dataset(input_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(input_path, engine="pyarrow")
    logger.info("Read %d rows from %s", len(df), input_path)
    return df


def check_target_window(input_path: Path, target: dict, split: dict) -> dict:
    metadata = pq.read_schema(input_path).metadata or {}
    provenance = json.loads(metadata.get(b"churn_provenance", b"{}"))
    if target["definition"] == "cdr_inactivity" and target["horizon_days"] == 14 and not provenance:
        return provenance

    if target["definition"] != "dated_churn" or target["horizon_days"] != 30:
        raise ValueError("Expected the dated 30-day churn target or the legacy Homework07 configuration")
    if provenance.get("target") != target:
        raise ValueError("Parquet target metadata does not match the configured 30-day churn target")

    train_cutoff = date.fromisoformat(split["train_cutoff"])
    test_cutoff = date.fromisoformat(split["test_cutoff"])
    horizon = timedelta(days=target["horizon_days"])
    lookback = timedelta(days=target["lookback_days"])
    if train_cutoff + horizon > test_cutoff:
        raise ValueError("Training label window must end on or before the test cutoff")
    if train_cutoff - lookback < date.fromisoformat(provenance["period_start"]):
        raise ValueError("The source period does not cover the full training feature window")
    if test_cutoff + horizon > date.fromisoformat(provenance["period_end_exclusive"]):
        raise ValueError("The source period does not cover the full test label window")
    return provenance


def prepare_splits(
    df: pd.DataFrame,
    train_cutoff: str,
    test_cutoff: str,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_columns = ["subscriber_key", "sample", "cutoff", TARGET_COLUMN, *FEATURE_COLUMNS]
    missing_columns = set(model_columns).difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing Parquet columns: {', '.join(sorted(missing_columns))}")

    if df["subscriber_key"].isna().any() or not df["subscriber_key"].is_unique:
        raise ValueError("subscriber_key must be non-null and unique across both cutoffs")
    if set(df["sample"].unique()) != {"train", "test"}:
        raise ValueError("sample must contain train and test only")
    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{TARGET_COLUMN} must contain only 0 and 1")
    if pd.Timestamp(train_cutoff) >= pd.Timestamp(test_cutoff):
        raise ValueError("train_cutoff must be earlier than test_cutoff")

    expected_cutoffs = df["sample"].map({"train": train_cutoff, "test": test_cutoff})
    if not pd.to_datetime(df["cutoff"]).dt.strftime("%Y-%m-%d").eq(expected_cutoffs).all():
        raise ValueError(f"cutoff must be {train_cutoff} for train and {test_cutoff} for test")

    df = df[model_columns].astype({**dict.fromkeys(FEATURE_COLUMNS, float), TARGET_COLUMN: int})
    if np.isinf(df[FEATURE_COLUMNS].to_numpy()).any():
        raise ValueError("Feature columns must not contain infinite values")

    ordered_df = df.sort_values("subscriber_key")
    early_df = ordered_df.loc[ordered_df["sample"].eq("train")].reset_index(drop=True)
    test_df = ordered_df.loc[ordered_df["sample"].eq("test")].reset_index(drop=True)

    train_df, validation_df = train_test_split(
        early_df,
        test_size=validation_size,
        stratify=early_df[TARGET_COLUMN],
        random_state=seed,
    )
    for name, split_df in (("train", train_df), ("validation", validation_df), ("test", test_df)):
        labels = split_df[TARGET_COLUMN]
        if labels.nunique() != 2:
            raise ValueError(f"Both target classes are required in {name}")
        logger.info(
            "%s: %d rows, %d positive labels (%.2f%%)",
            name,
            len(labels),
            labels.sum(),
            labels.mean() * 100,
        )

    return train_df, validation_df, test_df
