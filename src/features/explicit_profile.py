"""Explicit behavioral & statistical user profiling (RFM, entropy, drift, radar dimensions)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.core.schemas import ExplicitUserProfile


def _normalized_entropy(counts: dict[str, float]) -> float:
    total = sum(counts.values())
    if total <= 0 or len(counts) <= 1:
        return 0.0
    probs = [v / total for v in counts.values() if v > 0]
    h = -sum(p * math.log(p) for p in probs)
    max_h = math.log(len(probs))
    return float(h / max_h) if max_h > 0 else 0.0


def _interest_drift(categories_seq: list[str]) -> float:
    """Total variation distance between early-half and recent-half category distributions."""
    n = len(categories_seq)
    if n < 4:
        return 0.0
    mid = n // 2
    early = Counter(categories_seq[:mid])
    recent = Counter(categories_seq[mid:])
    all_cats = set(early.keys()) | set(recent.keys())
    early_total = sum(early.values())
    recent_total = sum(recent.values())
    tvd = 0.5 * sum(abs(early[c] / early_total - recent[c] / recent_total) for c in all_cats)
    return float(np.clip(tvd, 0.0, 1.0))


def _price_sensitivity_label(avg_price: float) -> str:
    if avg_price < 16.0:
        return "value_driven"
    if avg_price < 34.0:
        return "balanced"
    if avg_price < 65.0:
        return "quality_first"
    return "luxury_oriented"


def compute_explicit_user_profile(
    user_id: str,
    user_events: pd.DataFrame,
    items_lookup: dict[str, dict[str, Any]],
    reference_ts: int | None = None,
    warm_threshold: int = 4,
) -> ExplicitUserProfile:
    """Compute interpretable statistical profile from a user's chronological events."""
    if user_events.empty:
        return ExplicitUserProfile(
            user_id=user_id,
            segment="cold_start",
            interaction_count=0,
            positive_rate=0.0,
            avg_rating=0.0,
            avg_price=22.0,
            price_std=0.0,
            price_sensitivity="balanced",
            radar_dimensions={
                "活跃度": 10.0,
                "探索广度": 20.0,
                "消费层级": 35.0,
                "满意倾向": 50.0,
                "品牌忠诚": 20.0,
                "兴趣演进": 15.0,
            },
        )

    ev = user_events.sort_values("timestamp")
    n = len(ev)
    segment = "warm" if n >= warm_threshold else "cold_start"
    if "user_segment" in ev.columns and pd.notna(ev["user_segment"].iloc[0]):
        seg_val = str(ev["user_segment"].iloc[0])
        if seg_val in ("warm", "cold_start"):
            segment = seg_val

    ratings = ev["rating"].astype(float).to_numpy()
    avg_rating = float(np.mean(ratings))
    positive_rate = float(np.mean(ratings >= 3.5))

    prices: list[float] = []
    cats_seq: list[str] = []
    doms_seq: list[str] = []
    brand_weights: dict[str, float] = {}

    for row in ev.itertuples(index=False):
        meta = items_lookup.get(row.item_id)
        if not meta:
            continue
        prices.append(float(meta["price"]))
        cats_seq.append(str(meta["category"]))
        doms_seq.append(str(meta.get("domain", "All_Beauty")))
        b = str(meta["brand"])
        w = max(0.2, float(row.rating) / 5.0)
        brand_weights[b] = brand_weights.get(b, 0.0) + w

    avg_price = float(np.mean(prices)) if prices else 22.0
    price_std = float(np.std(prices)) if len(prices) > 1 else 0.0

    cat_counts = Counter(cats_seq)
    total_cats = sum(cat_counts.values()) or 1
    cat_dist = {k: round(v / total_cats, 4) for k, v in cat_counts.most_common(8)}

    dom_counts = Counter(doms_seq)
    total_doms = sum(dom_counts.values()) or 1
    dom_dist = {k: round(v / total_doms, 4) for k, v in dom_counts.most_common()}
    is_multi_dom = len(dom_counts) >= 2

    # Top brand affinity
    total_bw = sum(brand_weights.values()) or 1.0
    top_brands = sorted(brand_weights.items(), key=lambda x: x[1], reverse=True)[:5]
    brand_affinity = {k: round(v / total_bw, 4) for k, v in top_brands}
    top_brand_share = top_brands[0][1] / total_bw if top_brands else 0.0

    entropy = _normalized_entropy({k: float(v) for k, v in cat_counts.items()})
    drift = _interest_drift(cats_seq)

    max_ts = int(ev["timestamp"].max())
    ref_ts = reference_ts or max_ts
    delta_ms = max(0, ref_ts - max_ts)
    recency_days = delta_ms / (1000.0 * 86400.0) if max_ts > 1e11 else delta_ms / 86400.0

    # 6-axis Radar Dimensions in [0, 100]
    radar = {
        "活跃度": round(float(min(100.0, math.log1p(n) / math.log1p(25) * 100.0)), 1),
        "探索广度": round(float(entropy * 100.0), 1),
        "消费层级": round(float(min(100.0, (avg_price / 75.0) * 100.0)), 1),
        "满意倾向": round(float((avg_rating / 5.0) * 100.0), 1),
        "品牌忠诚": round(float(min(100.0, top_brand_share * 100.0)), 1),
        "兴趣演进": round(float(drift * 100.0), 1),
    }

    return ExplicitUserProfile(
        user_id=user_id,
        segment=segment,  # type: ignore[arg-type]
        interaction_count=n,
        positive_rate=round(positive_rate, 4),
        avg_rating=round(avg_rating, 3),
        avg_price=round(avg_price, 2),
        price_std=round(price_std, 2),
        price_sensitivity=_price_sensitivity_label(avg_price),  # type: ignore[arg-type]
        category_distribution=cat_dist,
        brand_affinity=brand_affinity,
        domain_distribution=dom_dist,
        is_multi_domain=is_multi_dom,
        exploration_entropy=round(entropy, 4),
        interest_drift_score=round(drift, 4),
        recency_days=round(recency_days, 1),
        radar_dimensions=radar,
    )


def build_user_profile_table(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
) -> tuple[dict[str, ExplicitUserProfile], pd.DataFrame]:
    """Compute ExplicitUserProfile for all users and return numeric feature matrix."""
    items_lookup = items_df.set_index("item_id").to_dict(orient="index")
    ref_ts = int(train_df["timestamp"].max())

    profiles: dict[str, ExplicitUserProfile] = {}
    rows: list[dict[str, Any]] = []
    for uid, grp in train_df.groupby("user_id", sort=False):
        prof = compute_explicit_user_profile(str(uid), grp, items_lookup, reference_ts=ref_ts)
        profiles[str(uid)] = prof
        top_cat = next(iter(prof.category_distribution.keys()), "Beauty Essentials")
        rows.append(
            {
                "user_id": prof.user_id,
                "segment": prof.segment,
                "interaction_count": prof.interaction_count,
                "positive_rate": prof.positive_rate,
                "avg_rating": prof.avg_rating,
                "avg_price": prof.avg_price,
                "price_std": prof.price_std,
                "exploration_entropy": prof.exploration_entropy,
                "interest_drift_score": prof.interest_drift_score,
                "recency_days": prof.recency_days,
                "top_category": top_cat,
            }
        )
    return profiles, pd.DataFrame(rows)
