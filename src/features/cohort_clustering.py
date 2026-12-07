"""Global User Cohort Clustering (Multi-Modal Fusion + Silhouette K-Means + 2D t-SNE Manifold + DeepSeek Insights)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.core.config import AppConfig, get_config
from src.core.database import LocalDatabase
from src.core.llm_client import DeepSeekClient

JOINT_COHORT_INSIGHT_PROMPT = """你是一位资深电商用户增长与消费者洞察专家。
下面给出通过无监督聚类发现的全部 K 个电商消费群落的对比统计数据。请你**横向对比所有群落的差异**（人数规模、活跃/冷启动占比、美妆 vs 健康域占比、客单价、探索熵、兴趣漂移、流失风险），一次性为每个群落生成结构化商业洞察。

严格要求：
1. 仅输出合法 JSON；
2. **严禁任何两个群落重名或名称高度雷同**！每个 `cohort_name`（6-12字中文）必须精准体现该群落区别于其他群落的独特特征（例如：「高频跨域美妆尝鲜群」「健康高敏高流失新客群」「纯美妆垂类复购群」「均衡跨品类稳态客群」「低频护肤潜客群」）；
3. 洞察必须严格基于输入统计指标，不编造数据。

JSON 格式：
{
  "cohorts": [
    {
      "cohort_id": 0,
      "cohort_name": "互斥唯一的6-12字中文商业群落名称",
      "core_mindset": "40-80字核心消费心智与行为特征总结",
      "personalization_strategy": "40-75字针对该人群的推荐与排序策略建议",
      "growth_opportunity": "30-60字留存/跨域转化运营切入点",
      "key_tags": ["标签1", "标签2", "标签3"]
    }
  ]
}"""


def build_user_cohorts(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    user_profile_df: pd.DataFrame,
    two_tower_user_vecs: np.ndarray,
    two_tower_user_to_idx: dict[str, int],
    item_emb_lookup: dict[str, np.ndarray],
    cfg: AppConfig | None = None,
    llm_client: DeepSeekClient | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Fuse Two-Tower behavioral vectors + history semantic vectors + normalized explicit stats,
    select optimal K via Silhouette Score, project to 2D via PCA->t-SNE, and generate DeepSeek cohort insights.
    """
    cfg = cfg or get_config()
    db = LocalDatabase(cfg.paths.sqlite_db)
    llm = llm_client or DeepSeekClient(cfg, db)

    items_lookup = items_df.set_index("item_id").to_dict(orient="index")
    train_groups = {str(u): g for u, g in train_df.groupby("user_id", sort=False)}
    uids = user_profile_df["user_id"].astype(str).tolist()
    n_users = len(uids)

    # 1. Build Multi-Modal User Fusion Matrix
    sem_dim = next(iter(item_emb_lookup.values())).shape[0]
    tt_dim = two_tower_user_vecs.shape[1]

    sem_mat = np.zeros((n_users, sem_dim), dtype=np.float32)
    tt_mat = np.zeros((n_users, tt_dim), dtype=np.float32)
    multi_dom_flags = np.zeros(n_users, dtype=np.float32)
    beauty_shares = np.zeros(n_users, dtype=np.float32)

    for i, uid in enumerate(uids):
        u_idx = two_tower_user_to_idx.get(uid, 0)
        if u_idx > 0 and u_idx < len(two_tower_user_vecs):
            tt_mat[i] = two_tower_user_vecs[u_idx]
        grp = train_groups.get(uid)
        if grp is not None and not grp.empty:
            vecs = [item_emb_lookup[str(iid)] for iid in grp["item_id"] if str(iid) in item_emb_lookup]
            if vecs:
                m = np.mean(vecs, axis=0)
                nrm = np.linalg.norm(m)
                sem_mat[i] = m / nrm if nrm > 0 else m
            doms = [str(items_lookup.get(str(iid), {}).get("domain", "All_Beauty")) for iid in grp["item_id"]]
            multi_dom_flags[i] = 1.0 if len(set(doms)) >= 2 else 0.0
            beauty_shares[i] = float(np.mean([1.0 if d == "All_Beauty" else 0.0 for d in doms]))

    # Explicit behavioral features scaled
    num_cols = [
        "interaction_count",
        "avg_price",
        "avg_rating",
        "exploration_entropy",
        "interest_drift_score",
        "recency_days",
    ]
    explicit_raw = user_profile_df[num_cols].fillna(0.0).to_numpy(dtype=np.float32)
    explicit_raw[:, 0] = np.log1p(explicit_raw[:, 0])
    explicit_raw[:, 1] = np.log1p(explicit_raw[:, 1])
    explicit_raw[:, 5] = np.log1p(np.maximum(0.0, explicit_raw[:, 5]))
    explicit_scaled = StandardScaler().fit_transform(explicit_raw).astype(np.float32)

    # Reduce semantic & Two-Tower via PCA to balanced dimensions before concatenation
    sem_pca_dim = min(24, sem_dim, n_users - 1)
    tt_pca_dim = min(16, tt_dim, n_users - 1)
    sem_red = PCA(n_components=sem_pca_dim, random_state=cfg.seed).fit_transform(sem_mat)
    tt_red = PCA(n_components=tt_pca_dim, random_state=cfg.seed).fit_transform(tt_mat)

    # Weight semantic + behavioral + domain mix harmoniously
    fused = np.hstack([
        sem_red * 1.4,
        tt_red * 1.0,
        explicit_scaled * 0.45,
        beauty_shares[:, None] * 1.2,
        multi_dom_flags[:, None] * 0.9,
    ]).astype(np.float32)
    norms = np.linalg.norm(fused, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    fused_norm = fused / norms

    # 2. Silhouette-Validated K-Means
    best_k = cfg.cohorts.min_k
    best_sil = -1.0
    best_labels = None
    sil_scores: dict[int, float] = {}
    sample_sil = min(2000, n_users)

    for k in range(cfg.cohorts.min_k, cfg.cohorts.max_k + 1):
        km = KMeans(n_clusters=k, n_init=12, random_state=cfg.seed)
        labels = km.fit_predict(fused_norm)
        sil = float(silhouette_score(fused_norm, labels, sample_size=sample_sil, random_state=cfg.seed))
        sil_scores[k] = round(sil, 4)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    assert best_labels is not None

    # 3. 2D Semantic Manifold Projection (PCA -> t-SNE)
    pca_pre = PCA(n_components=min(20, fused_norm.shape[1]), random_state=cfg.seed).fit_transform(fused_norm)
    perplexity = min(35, max(10, n_users // 40))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        max_iter=600,
        random_state=cfg.seed,
    )
    coords_2d = tsne.fit_transform(pca_pre)

    # Compute normalized Churn Risk Proxy [0, 1] from recency_days & low frequency
    rec_p90 = float(np.percentile(user_profile_df["recency_days"], 90)) or 365.0
    rec_norm = np.clip(user_profile_df["recency_days"].to_numpy(dtype=np.float32) / max(1.0, rec_p90), 0.0, 1.0)
    freq_inv = 1.0 - np.clip(np.log1p(user_profile_df["interaction_count"].to_numpy(dtype=np.float32)) / math.log1p(20), 0.0, 1.0)
    churn_risk = np.clip(0.62 * rec_norm + 0.38 * freq_inv, 0.0, 1.0)

    cohorts_df = user_profile_df[["user_id", "segment", "interaction_count", "avg_price", "avg_rating", "exploration_entropy", "interest_drift_score", "top_category"]].copy()
    cohorts_df["cohort_id"] = best_labels.astype(int)
    cohorts_df["x"] = np.round(coords_2d[:, 0].astype(float), 4)
    cohorts_df["y"] = np.round(coords_2d[:, 1].astype(float), 4)
    cohorts_df["is_multi_domain"] = multi_dom_flags >= 0.5
    cohorts_df["beauty_share"] = np.round(beauty_shares.astype(float), 3)
    cohorts_df["churn_risk"] = np.round(churn_risk.astype(float), 3)

    # 4. Per-Cohort Business Telemetry + Joint Contrastive DeepSeek Insight Synthesis (1 call -> guaranteed unique names!)
    raw_stats_list: list[dict[str, Any]] = []
    meta_extras: dict[int, dict[str, Any]] = {}
    for cid in range(best_k):
        sub = cohorts_df[cohorts_df["cohort_id"] == cid]
        size = int(len(sub))
        top_cats = sub["top_category"].value_counts().head(3).to_dict()
        cold_ratio = float((sub["segment"] == "cold_start").mean())
        multi_ratio = float(sub["is_multi_domain"].mean())
        beauty_ratio = float(sub["beauty_share"].mean())
        avg_p = float(sub["avg_price"].mean())
        avg_int = float(sub["interaction_count"].mean())
        avg_r = float(sub["avg_rating"].mean())
        avg_ent = float(sub["exploration_entropy"].mean())
        avg_drift = float(sub["interest_drift_score"].mean())
        avg_churn = float(sub["churn_risk"].mean())

        cx, cy = float(sub["x"].mean()), float(sub["y"].mean())
        dists = np.sqrt((sub["x"] - cx) ** 2 + (sub["y"] - cy) ** 2)
        rep_df = sub.assign(_dist=dists).sort_values("_dist").head(6)
        rep_users = [
            {
                "user_id": str(r.user_id),
                "segment": str(r.segment),
                "interaction_count": int(r.interaction_count),
                "avg_price": round(float(r.avg_price), 2),
                "top_category": str(r.top_category),
            }
            for r in rep_df.itertuples(index=False)
        ]

        raw_stats_list.append(
            {
                "cohort_id": cid,
                "user_count": size,
                "population_share": round(size / max(1, n_users), 4),
                "avg_interactions": round(avg_int, 2),
                "avg_price_usd": round(avg_p, 2),
                "avg_rating": round(avg_r, 2),
                "cold_start_ratio": round(cold_ratio, 3),
                "cross_domain_ratio": round(multi_ratio, 3),
                "beauty_domain_share": round(beauty_ratio, 3),
                "health_domain_share": round(1.0 - beauty_ratio, 3),
                "avg_exploration_entropy": round(avg_ent, 3),
                "avg_interest_drift": round(avg_drift, 3),
                "avg_churn_risk": round(avg_churn, 3),
                "top_categories": top_cats,
            }
        )
        meta_extras[cid] = {"centroid": {"x": round(cx, 3), "y": round(cy, 3)}, "representative_users": rep_users}

    insights_by_cid = _synthesize_all_cohorts_jointly(llm, raw_stats_list)
    cohort_summaries: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for stats_payload in raw_stats_list:
        cid = int(stats_payload["cohort_id"])
        ins = insights_by_cid.get(cid) or _fallback_cohort_insight(stats_payload)
        # Hard deduplication guard on cohort_name
        cname = ins["cohort_name"]
        if cname in seen_names:
            suffix = "（高流失预警）" if stats_payload["avg_churn_risk"] >= 0.55 else f"（群落{cid}）"
            cname = f"{cname}{suffix}"
            ins = {**ins, "cohort_name": cname}
        seen_names.add(cname)
        cohort_summaries.append({**stats_payload, **ins, **meta_extras[cid]})

    cohort_summaries.sort(key=lambda c: c["user_count"], reverse=True)
    report = {
        "optimal_k": best_k,
        "silhouette_score": round(best_sil, 4),
        "silhouette_by_k": sil_scores,
        "total_users": n_users,
        "projection_method": "PCA(20) -> t-SNE(2D)",
        "cohorts": cohort_summaries,
    }

    cohorts_df.to_parquet(cfg.paths.processed_dir / "user_cohorts.parquet", index=False)
    with (cfg.paths.processed_dir / "cohort_insights.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return cohorts_df, report


def _synthesize_all_cohorts_jointly(
    llm: DeepSeekClient, all_stats: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    if llm.is_configured:
        prompt = (
            f"以下是全量聚类发现的 {len(all_stats)} 个电商消费群落的对比统计数据，请一次性输出互斥且极具区分度的商业洞察 JSON：\n"
            f"{json.dumps(all_stats, ensure_ascii=False, indent=2)}"
        )
        parsed, _ = llm.complete_json(
            task_type="joint_cohort_commercial_insights",
            system_prompt=JOINT_COHORT_INSIGHT_PROMPT,
            user_prompt=prompt,
            max_tokens=1600,
        )
        if isinstance(parsed, dict) and isinstance(parsed.get("cohorts"), list):
            out: dict[int, dict[str, Any]] = {}
            for entry in parsed["cohorts"]:
                if not isinstance(entry, dict) or entry.get("cohort_id") is None:
                    continue
                cid = int(entry["cohort_id"])
                out[cid] = {
                    "cohort_name": str(entry.get("cohort_name", f"消费群落 #{cid}")).strip(),
                    "core_mindset": str(entry.get("core_mindset", "")),
                    "personalization_strategy": str(entry.get("personalization_strategy", "")),
                    "growth_opportunity": str(entry.get("growth_opportunity", "")),
                    "key_tags": [str(t) for t in (entry.get("key_tags") or [])][:4],
                    "insight_source": "deepseek",
                }
            if len(out) >= len(all_stats) // 2:
                return out
    return {}


def _fallback_cohort_insight(stats: dict[str, Any]) -> dict[str, Any]:
    top_cat = next(iter((stats.get("top_categories") or {}).keys()), "综合个护")
    dom = "跨域美妆健康" if stats["cross_domain_ratio"] >= 0.35 else ("健康护理" if stats["health_domain_share"] > 0.55 else "美妆护肤")
    tier = "高端进阶" if stats["avg_price_usd"] >= 28 else ("平价实用" if stats["avg_price_usd"] <= 16 else "中端均衡")
    return {
        "cohort_name": f"{tier}{dom}消费群#{stats['cohort_id']}",
        "core_mindset": f"该群落共 {stats['user_count']} 人，核心集中在 {top_cat}，均价 ${stats['avg_price_usd']:.1f}，平均交互 {stats['avg_interactions']:.1f} 次，跨域占比 {stats['cross_domain_ratio']*100:.0f}%。",
        "personalization_strategy": "冷启动与跨域占比较高时提升语义与跨域桥接召回权重，结合 DIN 注意力强化近期强相关单品排序。",
        "growth_opportunity": f"当前流失风险均值 {stats['avg_churn_risk']*100:.0f}%，可通过跨品类关联套装提升复购频次。",
        "key_tags": [tier, dom, top_cat.split("&")[0].strip()],
        "insight_source": "heuristic",
    }
