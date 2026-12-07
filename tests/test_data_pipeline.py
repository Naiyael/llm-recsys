"""Phase 0 tests: data schema integrity, temporal leakage checks, and segmentation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.config import get_config
from src.data.splitter import verify_no_temporal_leakage


def test_processed_files_exist_and_leak_free() -> None:
    cfg = get_config()
    p = cfg.paths.processed_dir
    for fname in ["items.parquet", "interactions.parquet", "train.parquet", "val.parquet", "test.parquet", "users.parquet", "eda_report.json"]:
        assert (p / fname).exists(), f"Missing processed file: {fname}"

    train_df = pd.read_parquet(p / "train.parquet")
    val_df = pd.read_parquet(p / "val.parquet")
    test_df = pd.read_parquet(p / "test.parquet")
    items_df = pd.read_parquet(p / "items.parquet")

    assert len(train_df) > 0
    assert len(test_df) > 0
    assert len(items_df) > 0

    # Strict temporal ordering & zero overlap
    verify_no_temporal_leakage(train_df, val_df, test_df)

    # All test/val items exist in catalog
    catalog_ids = set(items_df["item_id"])
    assert set(test_df["item_id"]).issubset(catalog_ids)
    assert set(val_df["item_id"]).issubset(catalog_ids)

    # Both warm and cold_start segments present in test set
    segments = set(test_df["user_segment"].unique())
    assert "warm" in segments
    assert "cold_start" in segments

    # Price & semantic_text populated with no NaN
    assert items_df["price"].notna().all()
    assert (items_df["price"] > 0).all()
    assert (items_df["semantic_text"].str.len() > 20).all()
