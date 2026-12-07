"""LightGBM LambdaRank precision ranker with multi-source feature crossing & exact TreeSHAP attribution."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.core.config import AppConfig, get_config
from src.core.schemas import ExplicitUserProfile

FEATURE_NAMES: list[str] = [
    "tt_score",
    "sasrec_score",
    "itemcf_score",
    "pop_score",
    "persona_sem_sim",
    "hist_sem_sim",
    "last_item_sem_sim",
    "semantic_neural_synergy",
    "cat_affinity",
    "brand_affinity",
    "domain_affinity",
    "is_cross_domain_item",
    "price_ratio",
    "price_abs_diff",
    "item_log_price",
    "item_avg_rating",
    "item_log_rating_num",
    "user_log_interactions",
    "user_exploration_entropy",
]

# Non-decreasing constraints (+1) on retrieval/semantic similarity signals eliminate hard-negative selection bias inversion
FEATURE_MONOTONE_CONSTRAINTS: list[int] = [
    1,  # tt_score
    1,  # sasrec_score
    1,  # itemcf_score
    0,  # pop_score
    1,  # persona_sem_sim
    1,  # hist_sem_sim
    1,  # last_item_sem_sim
    1,  # semantic_neural_synergy
    1,  # cat_affinity
    1,  # brand_affinity
    0,  # domain_affinity
    0,  # is_cross_domain_item
    0,  # price_ratio
    0,  # price_abs_diff
    0,  # item_log_price
    0,  # item_avg_rating
    0,  # item_log_rating_num
    0,  # user_log_interactions
    0,  # user_exploration_entropy
]

FEATURE_CN_LABELS: dict[str, str] = {
    "tt_score": "双塔协同匹配分",
    "sasrec_score": "SASRec 序列意图分",
    "itemcf_score": "ItemCF 协同关联分",
    "pop_score": "商品口碑热度分",
    "persona_sem_sim": "LLM 画像语义匹配",
    "hist_sem_sim": "历史偏好语义相似",
    "last_item_sem_sim": "最近交互即时相似",
    "semantic_neural_synergy": "语义×行为交叉增益",
    "cat_affinity": "用户品类历史亲和",
    "brand_affinity": "用户品牌忠诚亲和",
    "domain_affinity": "用户垂类域亲和",
    "is_cross_domain_item": "跨域探索商品标记",
    "price_ratio": "价格带契合比",
    "price_abs_diff": "客单价偏差",
    "item_log_price": "商品价格对数",
    "item_avg_rating": "商品历史均分",
    "item_log_rating_num": "商品评价规模",
    "user_log_interactions": "用户活跃度",
    "user_exploration_entropy": "用户探索熵",
}


def extract_candidate_features(
    user_profile: ExplicitUserProfile,
    candidates: list[dict[str, Any]],
    items_lookup: dict[str, dict[str, Any]],
    item_emb_lookup: dict[str, np.ndarray],
    user_hist_vec: np.ndarray | None,
    last_item_vec: np.ndarray | None,
    persona_vec: np.ndarray | None,
    include_persona_signal: bool = True,
) -> np.ndarray:
    """Build dense [N_candidates, len(FEATURE_NAMES)] matrix symmetrically for training and serving."""
    n = len(candidates)
    mat = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    u_price = max(1.0, float(user_profile.avg_price))
    u_log_cnt = math.log1p(max(0, user_profile.interaction_count))
    u_ent = float(user_profile.exploration_entropy)
    dom_dist = user_profile.domain_distribution or {}
    primary_dom = next(iter(dom_dist.keys()), "All_Beauty")

    for row_i, cand in enumerate(candidates):
        iid = str(cand["item_id"])
        meta = items_lookup.get(iid) or cand
        ch_scores = cand.get("channel_scores") or {}

        i_emb = item_emb_lookup.get(iid)
        p_sim = 0.0
        if include_persona_signal and persona_vec is not None and i_emb is not None:
            p_sim = float(np.clip(float(persona_vec @ i_emb), -1.0, 1.0))
        elif include_persona_signal and "llm_persona" in ch_scores:
            p_sim = float(ch_scores["llm_persona"])

        h_sim = float(np.clip(float(user_hist_vec @ i_emb), -1.0, 1.0)) if (user_hist_vec is not None and i_emb is not None) else 0.0
        l_sim = float(np.clip(float(last_item_vec @ i_emb), -1.0, 1.0)) if (last_item_vec is not None and i_emb is not None) else 0.0

        tt_s = float(ch_scores.get("two_tower", 0.5))
        sas_s = float(ch_scores.get("sasrec", 0.5))
        icf_s = float(ch_scores.get("itemcf", 0.0))
        pop_s = float(ch_scores.get("popularity", 0.0))
        synergy = (p_sim if include_persona_signal else h_sim) * (0.5 * tt_s + 0.5 * sas_s)

        cat = str(meta.get("category", ""))
        brand = str(meta.get("brand", ""))
        dom = str(meta.get("domain", "All_Beauty"))
        price = float(meta.get("price", 20.0))
        avg_r = float(meta.get("average_rating", 4.0))
        r_num = int(meta.get("rating_number", 0))

        mat[row_i] = [
            tt_s,
            sas_s,
            icf_s,
            pop_s,
            p_sim,
            h_sim,
            l_sim,
            synergy,
            float(user_profile.category_distribution.get(cat, 0.0)),
            float(user_profile.brand_affinity.get(brand, 0.0)),
            float(dom_dist.get(dom, 0.0)),
            1.0 if dom != primary_dom else 0.0,
            float(min(5.0, price / u_price)),
            float(abs(price - u_price)),
            math.log1p(max(0.0, price)),
            avg_r,
            math.log1p(max(0, r_num)),
            u_log_cnt,
            u_ent,
        ]
    return mat


class LGBMRanker:
    """LightGBM LambdaRank precision ranker with feature importance and per-item TreeSHAP."""

    def __init__(self, cfg: AppConfig | None = None, include_persona_signal: bool = True) -> None:
        self.cfg = cfg or get_config()
        self.include_persona_signal = include_persona_signal
        self.model: lgb.LGBMRanker | None = None
        self.feature_importances: dict[str, float] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        group_train: list[int],
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        group_val: list[int] | None = None,
    ) -> dict[str, Any]:
        lcfg = self.cfg.ranking.lightgbm
        self.model = lgb.LGBMRanker(
            objective=lcfg.objective,
            metric=lcfg.metric,
            num_leaves=lcfg.num_leaves,
            learning_rate=lcfg.learning_rate,
            n_estimators=lcfg.n_estimators,
            min_child_samples=lcfg.min_child_samples,
            subsample=lcfg.subsample,
            subsample_freq=1,
            colsample_bytree=lcfg.colsample_bytree,
            monotone_constraints=FEATURE_MONOTONE_CONSTRAINTS,
            random_state=self.cfg.seed,
            n_jobs=-1,
            verbose=-1,
        )

        fit_kwargs: dict[str, Any] = {"group": group_train}
        if X_val is not None and y_val is not None and group_val is not None and len(group_val) > 0:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_group"] = [group_val]
            fit_kwargs["eval_at"] = lcfg.ndcg_eval_at
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=30, verbose=False)]

        self.model.fit(X_train, y_train, **fit_kwargs)

        raw_imp = self.model.booster_.feature_importance(importance_type="gain")
        total_imp = float(np.sum(raw_imp)) or 1.0
        self.feature_importances = {
            name: round(float(val / total_imp), 5)
            for name, val in sorted(zip(FEATURE_NAMES, raw_imp), key=lambda x: x[1], reverse=True)
        }
        return {
            "best_iteration": int(getattr(self.model, "best_iteration_", lcfg.n_estimators) or lcfg.n_estimators),
            "feature_importances": self.feature_importances,
        }

    def score_and_explain(self, X: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]]]:
        """Return sigmoid-normalized ranking scores in (0, 1) and top-5 TreeSHAP feature contributions per item."""
        if self.model is None or len(X) == 0:
            return np.zeros(len(X), dtype=np.float32), [{} for _ in range(len(X))]

        raw_scores = self.model.predict(X)
        # Sigmoid calibration for intuitive [0, 1] display while strictly preserving rank order
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))

        contribs_list: list[dict[str, float]] = []
        try:
            shap_vals = self.model.predict(X, pred_contrib=True)  # [N, F + 1], last col is bias
            for i in range(len(X)):
                row_shap = shap_vals[i, :-1]
                top_idx = np.argsort(-np.abs(row_shap))[:5]
                contribs_list.append(
                    {FEATURE_CN_LABELS.get(FEATURE_NAMES[j], FEATURE_NAMES[j]): round(float(row_shap[j]), 4) for j in top_idx}
                )
        except Exception:
            contribs_list = [{} for _ in range(len(X))]

        return probs.astype(np.float32), contribs_list

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "include_persona_signal": self.include_persona_signal,
                    "feature_importances": self.feature_importances,
                },
                f,
            )

    def load(self, path: Path) -> "LGBMRanker":
        with path.open("rb") as f:
            d = pickle.load(f)
        self.model = d["model"]
        self.include_persona_signal = bool(d.get("include_persona_signal", True))
        self.feature_importances = d.get("feature_importances", {})
        return self
