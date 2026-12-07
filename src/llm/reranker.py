"""LLM Listwise Reranker with strict candidate whitelist grounding and MMR diversity shaping."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.core.config import AppConfig, get_config
from src.core.llm_client import DeepSeekClient, LLMCallMeta
from src.core.schemas import LLMUserPersona
from src.models.retrieval.vector_index import SemanticVectorIndex

RERANK_SYSTEM_PROMPT = """你是一位电商精排后的列表级智能重排（Listwise Reranker）专家。
给定【用户动态画像】以及精排模型产出的【Top-K 候选商品列表】，你需要综合判断：
1. 与用户长期兴趣、短期即时意图、消费档位的精准匹配度；
2. 严格规避用户的 `negative_preferences`（避雷点）；
3. 列表整体体验：避免前排出现过多同质化或同一品牌的重复商品，保持适度探索与多样性；
4. 为最终入选的 Top-N 商品分别生成 1 句简练、高说服力且**严格基于真实商品特征与用户画像证据**的中文推荐理由（25-55字），以及 1-3 个简短证据标签（如「契合近期护发意图」「符合平价预算」「高口碑 4.7★」）。

安全与防幻觉约束：
- `ranked_items` 中的每一个 `item_id` **必须**完全来自输入候选列表，严禁编造新 ID 或重复 ID。
- 仅输出合法 JSON。

JSON 格式：
{
  "ranked_items": [
    {
      "item_id": "原样候选item_id",
      "rerank_score": 0.94,
      "explanation": "基于您近期对...",
      "evidence_tags": ["标签1", "标签2"]
    }
  ]
}"""


def apply_mmr_diversity(
    candidates: list[dict[str, Any]],
    vector_index: SemanticVectorIndex,
    top_k: int = 10,
    mmr_lambda: float = 0.72,
    score_key: str = "score",
) -> list[dict[str, Any]]:
    """Maximal Marginal Relevance (MMR) balancing relevance and semantic/category diversity."""
    if not candidates or top_k <= 0:
        return []
    if len(candidates) <= 1 or mmr_lambda >= 0.99:
        return candidates[:top_k]

    # Normalize relevance scores to [0, 1]
    raw_scores = np.array([float(c.get(score_key, 0.0)) for c in candidates], dtype=np.float32)
    s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
    norm_scores = (raw_scores - s_min) / (s_max - s_min + 1e-6) if s_max > s_min else np.ones_like(raw_scores)

    embs: list[np.ndarray | None] = [vector_index.get_item_embedding(str(c["item_id"])) for c in candidates]
    selected_indices: list[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected_indices) < top_k:
        best_idx = remaining[0]
        best_val = -1e9
        for idx in remaining:
            rel = float(norm_scores[idx])
            if not selected_indices:
                div_penalty = 0.0
            else:
                e_i = embs[idx]
                max_sim = 0.0
                cat_i = candidates[idx].get("category", "")
                brand_i = candidates[idx].get("brand", "")
                for s_idx in selected_indices:
                    sim = 0.0
                    e_s = embs[s_idx]
                    if e_i is not None and e_s is not None:
                        sim = max(0.0, float(e_i @ e_s))
                    # Mild penalty for repeating identical brand/category consecutively
                    if candidates[s_idx].get("brand") == brand_i and brand_i not in ("Unknown", "Independent Brand"):
                        sim = min(1.0, sim + 0.15)
                    if candidates[s_idx].get("category") == cat_i:
                        sim = min(1.0, sim + 0.05)
                    if sim > max_sim:
                        max_sim = sim
                div_penalty = max_sim
            mmr_score = mmr_lambda * rel - (1.0 - mmr_lambda) * div_penalty
            if mmr_score > best_val:
                best_val = mmr_score
                best_idx = idx
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected_indices]


class LLMListwiseReranker:
    """Listwise reranker combining DeepSeek semantic judgment with whitelist enforcement & MMR."""

    def __init__(
        self,
        llm_client: DeepSeekClient | None = None,
        cfg: AppConfig | None = None,
    ) -> None:
        self.cfg = cfg or get_config()
        self.llm = llm_client or DeepSeekClient(self.cfg)

    def _heuristic_explanation(
        self,
        item: dict[str, Any],
        persona: LLMUserPersona,
        channels: list[str],
        query_override: str | None = None,
    ) -> tuple[str, list[str]]:
        tags: list[str] = []
        if query_override:
            tags.append("实时意图匹配")
        if "sasrec" in channels:
            tags.append("序列意图延续")
        if "llm_persona" in channels:
            tags.append("画像语义高相关")
        if "two_tower" in channels:
            tags.append("双塔协同推荐")
        if float(item.get("average_rating", 0)) >= 4.4:
            tags.append(f"高口碑 {float(item['average_rating']):.1f}★")
        if not tags:
            tags.append("多维精排优选")

        interest_str = persona.long_term_interests[0].topic if persona.long_term_interests else "个护美妆"
        if query_override:
            exp = (
                f"贴合您当前的「{query_override[:24]}」需求，精选 {item['brand']} 旗下 {item['category']} 单品"
                f"（${float(item['price']):.2f}，评分 {float(item['average_rating']):.1f}★）。"
            )
        else:
            exp = (
                f"契合您的「{persona.persona_title}」画像与 {interest_str} 长期偏好，"
                f"兼顾 ${float(item['price']):.2f} 价位带与 {float(item['average_rating']):.1f}★ 真实口碑。"
            )
        return exp, tags[:3]

    def rerank(
        self,
        persona: LLMUserPersona,
        candidates: list[dict[str, Any]],
        vector_index: SemanticVectorIndex,
        top_k: int = 10,
        mmr_lambda: float = 0.72,
        use_llm: bool = True,
        query_override: str | None = None,
    ) -> tuple[list[dict[str, Any]], bool, bool, str | None, LLMCallMeta | None]:
        """
        Returns: (reranked_candidates, llm_applied, fallback_triggered, fallback_reason, llm_meta)
        Every output dict is enriched with: rerank_score, explanation, evidence_tags.
        """
        if not candidates:
            return [], False, False, None, None

        # Always pre-shape candidate pool to top rerank_candidate_k
        pool = [dict(c) for c in candidates[: max(top_k, self.cfg.llm.rerank_candidate_k)]]

        if not use_llm:
            shaped = apply_mmr_diversity(pool, vector_index, top_k=top_k, mmr_lambda=mmr_lambda, score_key="ranking_score")
            for rank_i, c in enumerate(shaped):
                c["rerank_score"] = float(c.get("ranking_score", 0.5))
                exp, tags = self._heuristic_explanation(c, persona, c.get("channels", []), query_override)
                c["explanation"] = exp
                c["evidence_tags"] = tags
            return shaped, False, False, None, None

        if not self.llm.is_configured:
            shaped = apply_mmr_diversity(pool, vector_index, top_k=top_k, mmr_lambda=mmr_lambda, score_key="ranking_score")
            for c in shaped:
                c["rerank_score"] = float(c.get("ranking_score", 0.5))
                exp, tags = self._heuristic_explanation(c, persona, c.get("channels", []), query_override)
                c["explanation"] = exp
                c["evidence_tags"] = tags
            return shaped, False, True, "DEEPSEEK_API_KEY 未配置，已自动平滑降级为 LightGBM + MMR 多样性重排", None

        # Format compact candidate list for DeepSeek Listwise Rerank
        cand_lines = []
        cand_map = {str(c["item_id"]): c for c in pool}
        for i, c in enumerate(pool, start=1):
            cand_lines.append(
                f"{i}. id={c['item_id']} | title={c['title'][:95]} | cat={c['category']} | brand={c['brand']} "
                f"| price=${float(c['price']):.2f}({c['price_tier']}) | rating={float(c['average_rating']):.1f}({c['rating_number']}) "
                f"| lgbm_score={float(c['ranking_score']):.3f} | channels={','.join(c.get('channels', []))}"
            )

        user_prompt = (
            f"【用户动态画像】\n"
            f"- 标签: {persona.persona_title}\n"
            f"- 长期兴趣: {', '.join(f'{t.topic}({t.weight})' for t in persona.long_term_interests)}\n"
            f"- 短期意图: {', '.join(persona.short_term_intents)}\n"
            f"- 价格倾向: {persona.price_preference}\n"
            f"- 避雷点(严禁触碰): {', '.join(persona.negative_preferences) or '无'}\n"
            f"- 画像摘要: {persona.persona_summary}\n"
            + (f"- 【本轮实时指令/优先需求】: {query_override}\n" if query_override else "")
            + f"\n【精排 Top-{len(pool)} 候选池】:\n"
            + "\n".join(cand_lines)
            + f"\n\n请从中精选并重排 Top-{top_k} 商品（注意多样化，多样性强度 lambda={mmr_lambda:.2f}），输出 JSON："
        )

        parsed, meta = self.llm.complete_json(
            task_type="listwise_rerank",
            system_prompt=RERANK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=1500,
        )

        if not isinstance(parsed, dict) or not isinstance(parsed.get("ranked_items"), list):
            shaped = apply_mmr_diversity(pool, vector_index, top_k=top_k, mmr_lambda=mmr_lambda, score_key="ranking_score")
            for c in shaped:
                c["rerank_score"] = float(c.get("ranking_score", 0.5))
                exp, tags = self._heuristic_explanation(c, persona, c.get("channels", []), query_override)
                c["explanation"] = exp
                c["evidence_tags"] = tags
            return shaped, False, True, f"DeepSeek 重排异常降级：{meta.error or 'invalid JSON'}", meta

        # Strict whitelist enforcement (zero hallucinated items!)
        seen: set[str] = set()
        reranked: list[dict[str, Any]] = []
        for idx, entry in enumerate(parsed["ranked_items"]):
            if not isinstance(entry, dict):
                continue
            iid = str(entry.get("item_id", "")).strip()
            if iid not in cand_map or iid in seen:
                continue
            seen.add(iid)
            base = dict(cand_map[iid])
            try:
                rscore = float(entry.get("rerank_score", max(0.1, 1.0 - idx * 0.04)))
            except Exception:
                rscore = max(0.1, 1.0 - idx * 0.04)
            base["rerank_score"] = float(np.clip(rscore, 0.0, 1.0))
            exp = str(entry.get("explanation") or "").strip()
            tags = [str(t)[:18] for t in (entry.get("evidence_tags") or []) if t][:3]
            if not exp:
                exp, fallback_tags = self._heuristic_explanation(base, persona, base.get("channels", []), query_override)
                tags = tags or fallback_tags
            base["explanation"] = exp
            base["evidence_tags"] = tags
            reranked.append(base)

        # Backfill with remaining LightGBM candidates if LLM returned fewer than top_k
        if len(reranked) < top_k:
            for c in pool:
                if str(c["item_id"]) in seen:
                    continue
                base = dict(c)
                base["rerank_score"] = float(base.get("ranking_score", 0.5)) * 0.85
                exp, tags = self._heuristic_explanation(base, persona, base.get("channels", []), query_override)
                base["explanation"] = exp
                base["evidence_tags"] = tags
                reranked.append(base)
                seen.add(str(c["item_id"]))
                if len(reranked) >= top_k:
                    break

        # Light MMR polish when mmr_lambda < 0.85 to respect user slider
        if mmr_lambda < 0.85 and len(reranked) > top_k:
            final_list = apply_mmr_diversity(reranked, vector_index, top_k=top_k, mmr_lambda=mmr_lambda, score_key="rerank_score")
        else:
            final_list = reranked[:top_k]

        return final_list, True, False, None, meta
