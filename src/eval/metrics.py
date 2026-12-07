"""Rigorous offline RecSys metrics: Recall@K, NDCG@K, MRR, Coverage, ILD Diversity, Novelty, and Expected AOV across Warm/Cold/Cross-Domain slices."""

from __future__ import annotations

import math

import numpy as np


def recall_at_k(recommended: list[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in ground_truth)
    return hits / float(len(ground_truth))


def ndcg_at_k(recommended: list[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(ground_truth))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(recommended: list[str], ground_truth: set[str], k: int) -> float:
    for rank, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            return 1.0 / rank
    return 0.0


def intra_list_diversity(
    recommended: list[str],
    item_emb_lookup: dict[str, np.ndarray],
    k: int = 10,
) -> float:
    """Average pairwise cosine distance (1 - cos_sim) among top-K items."""
    vecs = [item_emb_lookup[iid] for iid in recommended[:k] if iid in item_emb_lookup]
    if len(vecs) < 2:
        return 0.0
    mat = np.vstack(vecs).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sim = mat @ mat.T
    n = len(vecs)
    tri_u = sim[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - np.clip(tri_u, -1.0, 1.0)))


def list_novelty(recommended: list[str], item_pop_prob: dict[str, float], k: int = 10) -> float:
    """Average self-information -log2(p(item)) across top-K items."""
    vals = []
    for iid in recommended[:k]:
        p = max(1e-7, float(item_pop_prob.get(iid, 1e-6)))
        vals.append(-math.log2(p))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_predictions(
    predictions: dict[str, list[str]],
    ground_truth: dict[str, set[str]],
    user_segments: dict[str, str],
    catalog_size: int,
    item_emb_lookup: dict[str, np.ndarray] | None = None,
    item_pop_prob: dict[str, float] | None = None,
    item_price_lookup: dict[str, float] | None = None,
    cross_domain_flags: dict[str, bool] | None = None,
    ks: tuple[int, ...] = (5, 10, 20),
) -> dict[str, dict[str, float]]:
    """Compute overall, warm, cold_start, and cross_domain metric dictionaries."""
    groups: dict[str, list[str]] = {"overall": [], "warm": [], "cold_start": [], "cross_domain": []}
    for uid in predictions:
        if uid not in ground_truth:
            continue
        groups["overall"].append(uid)
        seg = user_segments.get(uid, "warm")
        if seg in ("warm", "cold_start"):
            groups[seg].append(uid)
        if cross_domain_flags and cross_domain_flags.get(uid, False):
            groups["cross_domain"].append(uid)

    report: dict[str, dict[str, float]] = {}
    for grp_name, uids in groups.items():
        if not uids:
            continue
        metrics: dict[str, float] = {"num_users": float(len(uids))}
        for k in ks:
            metrics[f"recall@{k}"] = round(
                float(np.mean([recall_at_k(predictions[u], ground_truth[u], k) for u in uids])), 5
            )
            metrics[f"ndcg@{k}"] = round(
                float(np.mean([ndcg_at_k(predictions[u], ground_truth[u], k) for u in uids])), 5
            )
        metrics["mrr@10"] = round(float(np.mean([mrr_at_k(predictions[u], ground_truth[u], 10) for u in uids])), 5)

        unique_rec = {iid for u in uids for iid in predictions[u][:10]}
        metrics["coverage@10"] = round(len(unique_rec) / max(1, catalog_size), 5)

        if item_emb_lookup is not None:
            metrics["ild@10"] = round(
                float(np.mean([intra_list_diversity(predictions[u], item_emb_lookup, 10) for u in uids])), 5
            )
        if item_pop_prob is not None:
            metrics["novelty@10"] = round(
                float(np.mean([list_novelty(predictions[u], item_pop_prob, 10) for u in uids])), 4
            )
        if item_price_lookup is not None:
            aovs = [
                float(np.mean([item_price_lookup.get(iid, 20.0) for iid in predictions[u][:10]]))
                for u in uids
                if predictions[u][:10]
            ]
            metrics["expected_aov@10"] = round(float(np.mean(aovs)) if aovs else 0.0, 2)
        report[grp_name] = metrics

    return report
