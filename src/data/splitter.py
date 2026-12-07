"""Strict leak-free temporal splitting with Warm, Cold-Start, and Cross-Domain Transfer slices."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.core.config import AppConfig, get_config


def temporal_leave_last_split(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    cfg: AppConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Per-user strict chronological split:
    - Users with >= 4 interactions: train = [:-2], val = [-2], test = [-1]
    - Cold-start users with 2..3 interactions: train = [:-1], test = [-1]
    Also tags `is_cross_domain` on test rows where test item's domain differs from user's most-recent train domain
    (or user transitioned into a new domain not seen as dominant in training).
    """
    cfg = cfg or get_config()
    df = interactions.sort_values(["user_id", "timestamp"], ascending=[True, True]).reset_index(drop=True)
    if "domain" not in df.columns:
        dom_map = items.set_index("item_id")["domain"].to_dict() if "domain" in items.columns else {}
        df["domain"] = df["item_id"].map(lambda x: dom_map.get(x, "All_Beauty"))

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, grp in df.groupby("user_id", sort=False):
        n = len(grp)
        if n < 2:
            continue
        if n >= 4:
            tr = grp.iloc[:-2]
            va = grp.iloc[-2:-1]
            te = grp.iloc[-1:].copy()
        else:
            tr = grp.iloc[:-1]
            va = None
            te = grp.iloc[-1:].copy()

        # Cross-domain transfer tag: test item domain != last training domain (or unseen in train)
        last_train_dom = str(tr["domain"].iloc[-1])
        train_doms = set(tr["domain"].astype(str).tolist())
        test_dom = str(te["domain"].iloc[0])
        te["is_cross_domain"] = bool((test_dom != last_train_dom) or (test_dom not in train_doms))
        te["is_unseen_domain"] = bool(test_dom not in train_doms)

        train_parts.append(tr)
        if va is not None:
            val_parts.append(va)
        test_parts.append(te)

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True)

    verify_no_temporal_leakage(train_df, val_df, test_df)

    out_dir = cfg.paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    # User registry with multi-domain & cross-domain metadata
    full_dom_cnt = df.groupby("user_id")["domain"].nunique().to_dict()
    train_dom_cnt = train_df.groupby("user_id")["domain"].nunique().to_dict()
    user_summary = (
        train_df.groupby("user_id")
        .agg(
            train_interactions=("item_id", "count"),
            avg_rating=("rating", "mean"),
            user_segment=("user_segment", "first"),
            last_train_ts=("timestamp", "max"),
            primary_domain=("domain", lambda s: s.mode().iloc[0] if len(s) > 0 else "All_Beauty"),
        )
        .reset_index()
    )
    user_summary["is_multi_domain"] = user_summary["user_id"].map(lambda u: full_dom_cnt.get(u, 1) >= 2)
    user_summary["train_domain_count"] = user_summary["user_id"].map(lambda u: int(train_dom_cnt.get(u, 1)))
    user_summary.to_parquet(out_dir / "users.parquet", index=False)

    eda = generate_eda_report(df, train_df, val_df, test_df, items, cfg)
    with (out_dir / "eda_report.json").open("w", encoding="utf-8") as f:
        json.dump(eda, f, ensure_ascii=False, indent=2)

    return train_df, val_df, test_df, eda


def verify_no_temporal_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_max = train_df.groupby("user_id")["timestamp"].max()
    if not val_df.empty:
        val_min = val_df.groupby("user_id")["timestamp"].min()
        common_v = train_max.index.intersection(val_min.index)
        violations_v = (train_max.loc[common_v] > val_min.loc[common_v]).sum()
        if violations_v > 0:
            raise AssertionError(f"Temporal leakage detected between train and val for {violations_v} users!")

    test_min = test_df.groupby("user_id")["timestamp"].min()
    common_t = train_max.index.intersection(test_min.index)
    violations_t = (train_max.loc[common_t] > test_min.loc[common_t]).sum()
    if violations_t > 0:
        raise AssertionError(f"Temporal leakage detected between train and test for {violations_t} users!")

    train_pairs = set(zip(train_df["user_id"], train_df["item_id"]))
    test_pairs = set(zip(test_df["user_id"], test_df["item_id"]))
    overlap = len(train_pairs & test_pairs)
    if overlap > 0:
        raise AssertionError(f"Duplicate (user, item) overlap between train and test: {overlap}")


def generate_eda_report(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    items_df: pd.DataFrame,
    cfg: AppConfig,
) -> dict[str, Any]:
    n_users = int(full_df["user_id"].nunique())
    n_items = int(items_df["item_id"].nunique())
    n_interactions = int(len(full_df))
    sparsity = 1.0 - (n_interactions / max(1, n_users * n_items))

    user_seq_lens = full_df.groupby("user_id")["item_id"].count()
    seg_counts = full_df.drop_duplicates("user_id")["user_segment"].value_counts().to_dict()
    multi_dom_users = int((full_df.groupby("user_id")["domain"].nunique() >= 2).sum())
    cross_dom_test = int(test_df["is_cross_domain"].sum()) if "is_cross_domain" in test_df.columns else 0

    ts_min = int(full_df["timestamp"].min())
    ts_max = int(full_df["timestamp"].max())

    def _ms_to_iso(ms: int) -> str:
        sec = ms / 1000.0 if ms > 1e11 else float(ms)
        return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%d")

    return {
        "dataset": f"{cfg.dataset.source}/{cfg.dataset.category}",
        "domains": cfg.dataset.categories,
        "total_users": n_users,
        "warm_users": int(seg_counts.get("warm", 0)),
        "cold_start_users": int(seg_counts.get("cold_start", 0)),
        "multi_domain_users": multi_dom_users,
        "cross_domain_test_cases": cross_dom_test,
        "total_items": n_items,
        "total_interactions": n_interactions,
        "train_interactions": int(len(train_df)),
        "val_interactions": int(len(val_df)),
        "test_interactions": int(len(test_df)),
        "matrix_sparsity": round(sparsity, 6),
        "positive_ratio": round(float(full_df["is_positive"].mean()), 4),
        "avg_rating": round(float(full_df["rating"].mean()), 3),
        "user_seq_len_quantiles": {
            "p25": float(np.percentile(user_seq_lens, 25)),
            "p50": float(np.percentile(user_seq_lens, 50)),
            "p75": float(np.percentile(user_seq_lens, 75)),
            "p95": float(np.percentile(user_seq_lens, 95)),
            "max": int(user_seq_lens.max()),
        },
        "price_stats_usd": {
            "min": round(float(items_df["price"].min()), 2),
            "median": round(float(items_df["price"].median()), 2),
            "mean": round(float(items_df["price"].mean()), 2),
            "p95": round(float(np.percentile(items_df["price"], 95)), 2),
        },
        "domain_distribution": items_df["domain"].value_counts().to_dict() if "domain" in items_df.columns else {},
        "category_distribution": items_df["category"].value_counts().to_dict(),
        "price_tier_distribution": items_df["price_tier"].value_counts().to_dict(),
        "date_range_utc": {"start": _ms_to_iso(ts_min), "end": _ms_to_iso(ts_max)},
        "temporal_leakage_verified": True,
    }
