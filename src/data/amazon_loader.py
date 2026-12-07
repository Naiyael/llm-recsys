"""Multi-domain Amazon Reviews 2023 e-commerce dataset downloader & cross-domain preprocessor."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.core.config import AppConfig, get_config

SUBCATEGORY_TAXONOMY: list[tuple[str, list[str]]] = [
    ("Skincare & Serums", ["serum", "moisturizer", "cream", "cleanser", "toner", "facial", "acne", "retinol", "hyaluronic", "sunscreen", "spf", "mask", "eye cream", "lotion", "skincare", "exfoliat"]),
    ("Haircare & Styling", ["shampoo", "conditioner", "hair", "scalp", "wig", "braid", "curling", "straightener", "pomade", "keratin", "dry shampoo", "detangler", "extension"]),
    ("Makeup & Cosmetics", ["lipstick", "lip gloss", "mascara", "eyeliner", "eyeshadow", "foundation", "concealer", "blush", "bronzer", "powder", "primer", "makeup", "brow", "lash", "palette"]),
    ("Fragrance & Perfume", ["perfume", "cologne", "eau de", "fragrance", "body mist", "scent", "parfum", "essential oil"]),
    ("Nail Care & Art", ["nail", "polish", "cuticle", "manicure", "gel polish", "acrylic", "pedicure"]),
    ("Tools & Brushes", ["brush", "sponge", "tweezers", "mirror", "roller", "gua sha", "trimmer", "clipper", "dryer", "comb", "applicator", "organizer"]),
    ("Bath & Body", ["body wash", "soap", "scrub", "bath", "shower", "deodorant", "hand cream", "foot", "tanning", "body oil", "butter"]),
    ("Men's Grooming", ["beard", "shave", "shaving", "razor", "aftershave", "mustache", "men's"]),
    ("Vitamins & Supplements", ["vitamin", "supplement", "probiotic", "collagen", "magnesium", "omega", "capsule", "gummies", "zinc", "melatonin", "protein", "herbal", "turmeric", "ashwagandha", "biotin"]),
    ("Oral & Dental Care", ["toothpaste", "toothbrush", "floss", "mouthwash", "whitening", "dental", "oral", "water flosser", "retainer"]),
    ("Wellness & Relief", ["pain relief", "massage", "heating pad", "ice pack", "brace", "compression", "posture", "sleep", "humidifier", "thermometer", "blood pressure", "oximeter", "inhaler"]),
    ("Medical & First Aid", ["bandage", "gauze", "antiseptic", "ointment", "first aid", "gloves", "alcohol pad", "wound", "syringe", "pill organizer", "crutch", "cane"]),
    ("Household & Hygiene", ["tissue", "wipes", "sanitizer", "paper towel", "detergent", "cleaner", "disinfectant", "air freshener", "trash bag", "laundry", "cotton swab", "tampon", "pad"]),
]


def _parse_price(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if np.isnan(val) or val <= 0 or val > 5000:
            return None
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in {"none", "nan", "—", "-"}:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", s.replace(",", ""))
    if not m:
        return None
    price = float(m.group(1))
    return price if 0 < price <= 5000 else None


def _price_tier(price: float) -> str:
    if price < 15.0:
        return "budget"
    if price < 35.0:
        return "mid"
    if price < 80.0:
        return "premium"
    return "luxury"


def _infer_subcategory(domain: str, title: str, categories: list[str], features: str, details: dict[str, Any]) -> str:
    blob = " ".join([title, " ".join(categories), features, " ".join(f"{k} {v}" for k, v in details.items())]).lower()
    for label, keywords in SUBCATEGORY_TAXONOMY:
        if any(kw in blob for kw in keywords):
            return label
    if categories:
        cleaned = [
            c
            for c in categories
            if c and c.lower() not in {"all beauty", "beauty & personal care", "health & household", "health and personal care"}
        ]
        if cleaned:
            return cleaned[-1][:40]
    return "Wellness Essentials" if "Health" in domain else "Beauty Essentials"


def _extract_image_url(images: Any) -> str:
    if not isinstance(images, list) or not images:
        return ""
    first = images[0]
    if isinstance(first, dict):
        return str(first.get("large") or first.get("hi_res") or first.get("thumb") or "")
    return ""


def _extract_brand(meta: dict[str, Any]) -> str:
    details = meta.get("details") or {}
    if isinstance(details, dict):
        for k in ("Brand", "Manufacturer"):
            if details.get(k):
                return str(details[k]).strip()[:60]
    store = str(meta.get("store") or "").strip()
    if store:
        return store[:60]
    return "Independent Brand"


def _download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=f"Downloading {dest.name}") as pbar:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
                pbar.update(len(chunk))
    tmp.replace(dest)
    return dest


def download_amazon_categories(cfg: AppConfig | None = None) -> list[tuple[str, Path, Path]]:
    cfg = cfg or get_config()
    cats = cfg.dataset.categories or [cfg.dataset.category]
    paths: list[tuple[str, Path, Path]] = []
    for cat in cats:
        rev_url = f"{cfg.dataset.base_review_url}/{cat}.jsonl.gz"
        meta_url = f"{cfg.dataset.base_meta_url}/meta_{cat}.jsonl.gz"
        rev_path = cfg.paths.raw_dir / f"{cat}.jsonl.gz"
        meta_path = cfg.paths.raw_dir / f"meta_{cat}.jsonl.gz"
        _download_file(rev_url, rev_path)
        _download_file(meta_url, meta_path)
        paths.append((cat, rev_path, meta_path))
    return paths


def build_processed_amazon_dataset(cfg: AppConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download, fuse, enrich, and save multi-domain Amazon Reviews 2023 items & interactions."""
    cfg = cfg or get_config()
    rng = np.random.default_rng(cfg.seed)
    cat_files = download_amazon_categories(cfg)

    # Pass 1: Scan reviews across all configured domains, deduplicate (user_id, item_id) keeping latest timestamp
    dedup_events: dict[tuple[str, str], dict[str, Any]] = {}
    item_domain_map: dict[str, str] = {}
    max_scan = cfg.dataset.max_raw_reviews_scan

    for domain, rev_path, _ in cat_files:
        with gzip.open(rev_path, "rt", encoding="utf-8") as f:
            for idx, line in enumerate(tqdm(f, desc=f"Scanning {domain} reviews", total=max_scan)):
                if idx >= max_scan:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uid = row.get("user_id")
                iid = row.get("parent_asin") or row.get("asin")
                ts = row.get("timestamp")
                rating = row.get("rating")
                if not uid or not iid or ts is None or rating is None:
                    continue
                iid_s = str(iid)
                item_domain_map.setdefault(iid_s, domain)
                key = (str(uid), iid_s)
                ts_int = int(ts)
                prev = dedup_events.get(key)
                if prev is None or ts_int > prev["timestamp"]:
                    dedup_events[key] = {
                        "user_id": str(uid),
                        "item_id": iid_s,
                        "domain": domain,
                        "rating": float(rating),
                        "timestamp": ts_int,
                        "review_title": str(row.get("title") or "").strip()[:180],
                        "review_text": str(row.get("text") or "").strip()[:500],
                        "verified_purchase": bool(row.get("verified_purchase", True)),
                        "helpful_vote": int(row.get("helpful_vote") or 0),
                    }

    raw_df = pd.DataFrame(dedup_events.values())
    if raw_df.empty:
        raise RuntimeError("No valid reviews parsed from Amazon datasets.")

    # Filter items with >= min_item_interactions
    item_counts = raw_df["item_id"].value_counts()
    valid_items = set(item_counts[item_counts >= cfg.dataset.min_item_interactions].index)
    df = raw_df[raw_df["item_id"].isin(valid_items)].copy()

    # Identify multi-domain users (shopped in >= 2 domains!) to prioritize rich cross-domain coverage
    user_dom_cnt = df.groupby("user_id")["domain"].nunique()
    multi_dom_users = set(user_dom_cnt[user_dom_cnt >= 2].index)

    user_counts = df["user_id"].value_counts()
    warm_pool = user_counts[user_counts >= cfg.dataset.warm_user_min_interactions]
    cold_pool = user_counts[
        (user_counts >= cfg.dataset.cold_user_min_interactions)
        & (user_counts <= cfg.dataset.cold_user_max_interactions)
    ]

    # Prioritize multi-domain warm users first, then top dense single-domain warm users
    warm_multi = [u for u in warm_pool.index if u in multi_dom_users]
    warm_single = [u for u in warm_pool.index if u not in multi_dom_users]
    selected_warm = (warm_multi + warm_single)[: cfg.dataset.max_warm_users]

    # Prioritize multi-domain cold-start users first (amazing cross-domain cold-start benchmark!), then random cold users
    cold_multi = [u for u in cold_pool.index if u in multi_dom_users]
    cold_single = [u for u in cold_pool.index if u not in multi_dom_users]
    rem_cold = max(0, cfg.dataset.max_cold_users - len(cold_multi))
    if len(cold_single) > rem_cold:
        sampled_cold_single = rng.choice(np.array(cold_single), size=rem_cold, replace=False).tolist()
    else:
        sampled_cold_single = cold_single
    selected_cold = cold_multi[: cfg.dataset.max_cold_users] + sampled_cold_single

    selected_users = set(selected_warm) | set(selected_cold)
    df = df[df["user_id"].isin(selected_users)].copy()

    # Bound catalog size while keeping cross-domain balance
    active_items = set(df["item_id"].unique())
    if len(active_items) > cfg.dataset.max_items:
        top_items = set(df["item_id"].value_counts().head(cfg.dataset.max_items).index)
        df = df[df["item_id"].isin(top_items)].copy()
        uc2 = df["user_id"].value_counts()
        df = df[df["user_id"].isin(set(uc2[uc2 >= 2].index))].copy()
        active_items = set(df["item_id"].unique())

    # Pass 2: Load rich metadata across all domain metadata files for active_items
    meta_records: dict[str, dict[str, Any]] = {}
    for domain, _, meta_path in cat_files:
        with gzip.open(meta_path, "rt", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Loading {domain} metadata"):
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                iid = str(m.get("parent_asin") or "")
                if iid not in active_items or iid in meta_records:
                    continue
                title = str(m.get("title") or "").strip()
                if not title:
                    continue
                categories = [str(c).strip() for c in (m.get("categories") or []) if c]
                features_list = [str(x).strip() for x in (m.get("features") or []) if x]
                desc_list = [str(x).strip() for x in (m.get("description") or []) if x]
                details = m.get("details") if isinstance(m.get("details"), dict) else {}

                attr_bits = []
                for key in (
                    "Skin Type",
                    "Hair Type",
                    "Scent",
                    "Item Form",
                    "Product Benefits",
                    "Material Type Free",
                    "Finish Type",
                    "Special Feature",
                    "Target Gender",
                    "Active Ingredients",
                    "Primary Supplement Type",
                ):
                    if details.get(key):
                        attr_bits.append(f"{key}: {details[key]}")

                features_text = " | ".join((features_list[:5] + attr_bits))[:600]
                description = " ".join(desc_list)[:600]
                brand = _extract_brand(m)
                item_dom = item_domain_map.get(iid, domain)
                subcat = _infer_subcategory(item_dom, title, categories, features_text, details)
                price = _parse_price(m.get("price"))
                avg_rating = float(m.get("average_rating") or 0.0)
                rating_num = int(m.get("rating_number") or 0)
                image_url = _extract_image_url(m.get("images"))

                meta_records[iid] = {
                    "item_id": iid,
                    "title": title[:220],
                    "brand": brand,
                    "domain": item_dom,
                    "category": subcat,
                    "subcategories": categories[:4] if categories else [subcat],
                    "price": price,
                    "average_rating": avg_rating,
                    "rating_number": rating_num,
                    "description": description,
                    "features_text": features_text,
                    "image_url": image_url,
                }

    valid_meta_ids = set(meta_records.keys())
    df = df[df["item_id"].isin(valid_meta_ids)].copy()

    final_uc = df["user_id"].value_counts()
    df = df[df["user_id"].isin(set(final_uc[final_uc >= 2].index))].copy()
    final_items = set(df["item_id"].unique())

    items_df = pd.DataFrame([meta_records[iid] for iid in sorted(final_items)])

    global_median_price = float(items_df["price"].dropna().median()) if items_df["price"].notna().any() else 21.99
    cat_medians = items_df.groupby("category")["price"].median().to_dict()

    def _fill_price(row: pd.Series) -> float:
        p = row["price"]
        if pd.notna(p) and float(p) > 0:
            return round(float(p), 2)
        cm = cat_medians.get(row["category"])
        if pd.notna(cm) and float(cm) > 0:
            return round(float(cm), 2)
        return round(global_median_price, 2)

    items_df["price"] = items_df.apply(_fill_price, axis=1)
    items_df["price_tier"] = items_df["price"].apply(_price_tier)

    def _compose_semantic_text(r: pd.Series) -> str:
        dom_label = r["domain"].replace("_", " ")
        parts = [
            f"Title: {r['title']}",
            f"Domain: {dom_label}",
            f"Category: {r['category']}",
            f"Brand: {r['brand']}",
            f"Price: ${r['price']:.2f} ({r['price_tier']})",
        ]
        if r["features_text"]:
            parts.append(f"Features: {r['features_text'][:320]}")
        elif r["description"]:
            parts.append(f"Description: {r['description'][:320]}")
        return " ; ".join(parts)

    items_df["semantic_text"] = items_df.apply(_compose_semantic_text, axis=1)

    df["is_positive"] = df["rating"] >= cfg.dataset.positive_rating_threshold
    final_counts = df["user_id"].value_counts().to_dict()
    df["user_segment"] = df["user_id"].map(
        lambda u: "warm" if final_counts.get(u, 0) >= cfg.dataset.warm_user_min_interactions else "cold_start"
    )
    # Sync domain strictly from items_df
    dom_lookup = items_df.set_index("item_id")["domain"].to_dict()
    df["domain"] = df["item_id"].map(dom_lookup)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    items_df.to_parquet(cfg.paths.processed_dir / "items.parquet", index=False)
    df.to_parquet(cfg.paths.processed_dir / "interactions.parquet", index=False)

    return df, items_df
