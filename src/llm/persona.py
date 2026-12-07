"""DeepSeek dynamic user persona extraction, incremental reflection updates, and vectorization."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.core.config import AppConfig, get_config
from src.core.database import LocalDatabase
from src.core.llm_client import DeepSeekClient, LLMCallMeta
from src.core.schemas import InterestTag, LLMUserPersona
from src.models.retrieval.vector_index import SemanticVectorIndex

PERSONA_SYSTEM_PROMPT = """你是一位资深电商用户建模与个性化推荐算法专家。
根据用户按时间顺序排列的历史商品交互与评论记录，构建结构化、可落地检索的精准用户画像。
严格遵循以下要求：
1. 只输出合法 JSON，不要包含额外解释文本。
2. 所有画像结论必须有历史交互证据支撑，严禁臆造用户未购买过的品牌或经历；`evidence_item_ids` 只能填写输入里出现过的 `item_id`。
3. 区分【长期稳定偏好】与【近期瞬时意图】（越靠后的交互权重越高）。
4. 若存在低分评价（rating <= 3.0）或负面评论词，务必提炼到 `negative_preferences`（避雷点）。
5. `english_search_query` 必须是一段简洁精准的英文电商检索短语（15-35词），精准覆盖用户下一单最可能购买的品类、功效、风格、材质与价格档位，用于在英文 Amazon 商品向量库中进行高召回检索。

JSON 格式：
{
  "persona_title": "8-16字中文画像标签，例如：平价敏感肌功效护肤偏好者",
  "long_term_interests": [
    {"topic": "中文兴趣主题", "weight": 0.85, "evidence": "基于哪些商品/评分"}
  ],
  "short_term_intents": ["近期即时需求1", "近期即时需求2"],
  "implicit_traits": {
    "消费风格": "如：高性价比实用派 / 品质进阶型",
    "核心关注点": "如：温和无刺激、持久留香、便携包装",
    "尝鲜倾向": "如：专注复购型 / 乐于尝试新品"
  },
  "price_preference": "budget / mid / premium / luxury 中的一个及简短中文说明",
  "negative_preferences": ["避雷点1（若无明显负反馈可返回空数组）"],
  "persona_summary": "80-150字中文高精度用户画像总结，便于推荐重排与运营分析",
  "english_search_query": "concise English semantic query matching next likely Amazon beauty products",
  "evidence_item_ids": ["item_id_1", "item_id_2"],
  "confidence": 0.82
}"""

INCREMENTAL_UPDATE_PROMPT = """你是一位电商动态用户建模引擎。当前有一个用户的历史画像，以及刚刚发生的一条实时交互反馈。
请采用【增量反思更新】策略：保留合理的长期偏好，更新短期意图、避雷点、画像摘要以及 `english_search_query`，输出完整的新版 JSON 画像（结构与旧画像完全一致）。
- 若动作是 favorite / purchase / click：强化对应品类、品牌或功效在 short_term_intents 与 english_search_query 中的权重。
- 若动作是 dislike / skip：将对应商品的核心特征/痛点写入 negative_preferences，并从 short_term_intents 中剔除冲突项。
仅输出合法 JSON。"""

CONCERN_KEYWORDS = {
    "sensitive": "敏感肌温和需求",
    "organic": "天然有机成分偏好",
    "natural": "天然植物配方偏好",
    "vegan": "纯素/零残忍理念",
    "sulfate": "无硫酸盐温和配方关注",
    "fragrance free": "无香精诉求",
    "moistur": "保湿滋润核心诉求",
    "anti-aging": "抗老淡纹诉求",
    "hydrat": "补水修护诉求",
    "curly": "卷发/护发造型需求",
    "waterproof": "防水持久妆效",
    "matte": "哑光质感偏好",
    "travel": "便携旅行装偏好",
    "gift": "礼赠场景需求",
}

CAT_CN_MAP = {
    "Skincare & Serums": "功效护肤",
    "Haircare & Styling": "洗护美发",
    "Makeup & Cosmetics": "精致彩妆",
    "Fragrance & Perfume": "香氛香水",
    "Nail Care & Art": "美甲护甲",
    "Tools & Brushes": "美妆工具",
    "Bath & Body": "沐浴身体护理",
    "Men's Grooming": "男士理容",
    "Beauty Essentials": "个护美妆日常",
    "Vitamins & Supplements": "营养保健膳食",
    "Oral & Dental Care": "口腔洁齿护理",
    "Wellness & Relief": "健康理疗舒缓",
    "Medical & First Aid": "家庭常备医护",
    "Household & Hygiene": "居家清洁个护",
    "Wellness Essentials": "健康个护日常",
}


class PersonaEngine:
    """Builds, incrementally updates, caches, and vectorizes LLM-driven user personas."""

    def __init__(
        self,
        llm_client: DeepSeekClient | None = None,
        db: LocalDatabase | None = None,
        cfg: AppConfig | None = None,
    ) -> None:
        self.cfg = cfg or get_config()
        self.db = db or LocalDatabase(self.cfg.paths.sqlite_db)
        self.llm = llm_client or DeepSeekClient(self.cfg, self.db)

    def _format_history_for_prompt(
        self,
        events_df: pd.DataFrame,
        items_lookup: dict[str, dict[str, Any]],
        max_events: int = 12,
    ) -> tuple[str, list[str]]:
        ev = events_df.sort_values("timestamp").tail(max_events)
        lines: list[str] = []
        valid_ids: list[str] = []
        for idx, r in enumerate(ev.itertuples(index=False), start=1):
            iid = str(r.item_id)
            meta = items_lookup.get(iid)
            if not meta:
                continue
            valid_ids.append(iid)
            review_snippet = ""
            rt = str(getattr(r, "review_text", "") or "").strip()
            rtitle = str(getattr(r, "review_title", "") or "").strip()
            if rtitle or rt:
                review_snippet = f" | 评价: \"{rtitle} - {rt[:140]}\""
            lines.append(
                f"{idx}. [item_id={iid}] {meta['title'][:110]} | 品类={meta['category']} | 品牌={meta['brand']} "
                f"| 价格=${float(meta['price']):.2f}({meta['price_tier']}) | 用户评分={float(r.rating):.1f}/5.0{review_snippet}"
            )
        return "\n".join(lines), valid_ids

    def _build_heuristic_persona(
        self,
        user_id: str,
        events_df: pd.DataFrame,
        items_lookup: dict[str, dict[str, Any]],
    ) -> LLMUserPersona:
        """Deterministic high-signal profile extractor used when DeepSeek API key is absent or offline."""
        ev = events_df.sort_values("timestamp")
        pos_ev = ev[ev["rating"] >= 3.5]
        neg_ev = ev[ev["rating"] <= 3.0]
        use_ev = pos_ev if not pos_ev.empty else ev

        cat_counts: Counter[str] = Counter()
        brand_counts: Counter[str] = Counter()
        prices: list[float] = []
        eng_terms: list[str] = []
        detected_traits: list[str] = []
        evidence_ids: list[str] = []

        for r in use_ev.tail(12).itertuples(index=False):
            iid = str(r.item_id)
            meta = items_lookup.get(iid)
            if not meta:
                continue
            evidence_ids.append(iid)
            cat_counts[str(meta["category"])] += 1
            brand = str(meta["brand"])
            if brand not in ("Unknown", "Independent Brand"):
                brand_counts[brand] += 1
            prices.append(float(meta["price"]))
            eng_terms.append(f"{meta['category']} {meta['title'][:70]}")

            blob = f"{meta['title']} {meta.get('features_text', '')} {getattr(r, 'review_text', '')}".lower()
            for kw, cn_label in CONCERN_KEYWORDS.items():
                if kw in blob and cn_label not in detected_traits:
                    detected_traits.append(cn_label)

        top_cats = cat_counts.most_common(3)
        total_c = sum(c for _, c in top_cats) or 1
        long_term = [
            InterestTag(
                topic=CAT_CN_MAP.get(cat, cat),
                weight=round(min(0.95, max(0.35, cnt / total_c)), 2),
                evidence=f"历史正向交互 {cnt} 次 ({cat})",
            )
            for cat, cnt in top_cats
        ]
        if not long_term:
            long_term = [InterestTag(topic="个护美妆日常", weight=0.6, evidence="冷启动默认先验")]

        avg_p = float(np.mean(prices)) if prices else 22.0
        if avg_p < 15:
            price_pref = "budget（高性价比平价优先）"
            price_tag = "平价实用"
            eng_price = "affordable budget-friendly"
        elif avg_p < 35:
            price_pref = "mid（中端品质均衡）"
            price_tag = "中端均衡"
            eng_price = "mid-range quality"
        elif avg_p < 75:
            price_pref = "premium（中高端功效优选）"
            price_tag = "中高端功效"
            eng_price = "premium salon-grade"
        else:
            price_pref = "luxury（高端奢护导向）"
            price_tag = "高端奢护"
            eng_price = "luxury prestige"

        # Recent 2 positive items define short-term intent
        recent_items = [items_lookup[str(iid)] for iid in use_ev["item_id"].tail(2) if str(iid) in items_lookup]
        short_intents = [
            f"延续关注 {CAT_CN_MAP.get(m['category'], m['category'])}（参考 {m['brand']}）" for m in recent_items
        ] or ["探索高评分美妆护肤单品"]

        neg_prefs: list[str] = []
        for r in neg_ev.tail(3).itertuples(index=False):
            meta = items_lookup.get(str(r.item_id))
            if meta:
                neg_prefs.append(f"对低评分品类/单品谨慎：{meta['category']} - {meta['brand']}（曾评 {r.rating:.0f}★）")

        primary_cn = CAT_CN_MAP.get(top_cats[0][0], top_cats[0][0]) if top_cats else "美妆个护"
        persona_title = f"{price_tag}{primary_cn}偏好者"
        top_brands_str = "、".join(b for b, _ in brand_counts.most_common(3)) or "多品牌尝试"
        traits_str = "、".join(detected_traits[:3]) or "看重口碑评分与实用效果"

        summary = (
            f"该用户累计有效交互 {len(ev)} 次，核心偏好集中在{'、'.join(t.topic for t in long_term)}，"
            f"客单价均值约 ${avg_p:.1f}（{price_tag}）。常购品牌包括 {top_brands_str}，特征关注点偏向{traits_str}。"
            + (f" 近期对 {recent_items[-1]['title'][:45]} 等单品表现出明显兴趣。" if recent_items else "")
        )

        # Compact English semantic search query for Amazon catalog vector search
        top_cat_en = " ".join(c for c, _ in top_cats[:2])
        recent_title_tokens = " ".join(
            re.sub(r"[^A-Za-z0-9\s-]", " ", m["title"])[:65] for m in recent_items
        )
        top_brand_en = " ".join(b for b, _ in brand_counts.most_common(2))
        eng_query = f"{eng_price} {top_cat_en} {top_brand_en} {recent_title_tokens}".strip()

        conf = min(0.88, round(0.45 + 0.06 * min(len(ev), 7), 2))
        return LLMUserPersona(
            user_id=user_id,
            persona_title=persona_title,
            long_term_interests=long_term,
            short_term_intents=short_intents,
            implicit_traits={
                "消费风格": price_tag,
                "核心关注点": traits_str,
                "常购品牌": top_brands_str,
            },
            price_preference=price_pref,
            negative_preferences=neg_prefs,
            persona_summary=summary,
            english_search_query=eng_query[:260],
            evidence_item_ids=evidence_ids[-6:],
            confidence=conf,
            source_mode="heuristic_fallback",
        )

    def build_or_get_persona(
        self,
        user_id: str,
        events_df: pd.DataFrame,
        items_lookup: dict[str, dict[str, Any]],
        force_refresh: bool = False,
        allow_live_llm: bool = True,
    ) -> tuple[LLMUserPersona, LLMCallMeta | None]:
        """Load latest cached persona from SQLite or synthesize via DeepSeek (with safe fallback)."""
        if not force_refresh:
            existing = self.db.get_latest_persona(user_id)
            if existing is not None:
                persona = LLMUserPersona.model_validate(existing["persona"])
                # Auto-upgrade heuristic persona when DeepSeek key becomes available and live LLM is allowed
                if not (allow_live_llm and self.llm.is_configured and persona.source_mode == "heuristic_fallback"):
                    return persona, None

        history_text, valid_ids = self._format_history_for_prompt(events_df, items_lookup)
        call_meta: LLMCallMeta | None = None

        if allow_live_llm and self.llm.is_configured and history_text:
            user_prompt = (
                f"用户 ID: {user_id}\n"
                f"历史交互条数: {len(events_df)}（以下为按时间升序排列的近期交互记录）:\n{history_text}\n\n"
                "请基于以上真实记录输出结构化 JSON 用户画像："
            )
            parsed, meta = self.llm.complete_json(
                task_type="user_persona_build",
                system_prompt=PERSONA_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=950,
            )
            call_meta = meta
            if isinstance(parsed, dict):
                try:
                    parsed["user_id"] = user_id
                    # Grounding enforcement: keep only real history item_ids
                    raw_ev = parsed.get("evidence_item_ids") or []
                    valid_set = set(valid_ids)
                    grounded = [str(x) for x in raw_ev if str(x) in valid_set]
                    parsed["evidence_item_ids"] = grounded or valid_ids[-4:]
                    parsed["source_mode"] = "deepseek_cached" if meta.cached else "deepseek_live"
                    persona = LLMUserPersona.model_validate(parsed)
                    self.db.save_persona_version(
                        user_id,
                        persona.model_dump(),
                        trigger_reason="deepseek_initial_profiling" if not force_refresh else "deepseek_manual_refresh",
                    )
                    return persona, call_meta
                except Exception:
                    pass

        persona = self._build_heuristic_persona(user_id, events_df, items_lookup)
        self.db.save_persona_version(user_id, persona.model_dump(), trigger_reason="heuristic_initial_profiling")
        return persona, call_meta

    def update_persona_with_feedback(
        self,
        user_id: str,
        current_persona: LLMUserPersona,
        item_meta: dict[str, Any],
        action: str,
        note: str = "",
    ) -> tuple[LLMUserPersona, int]:
        """Incrementally reflect a real-time user action (click/favorite/purchase/dislike/skip) into the persona."""
        action_cn = {
            "click": "点击浏览",
            "favorite": "收藏加购",
            "purchase": "立即下单",
            "dislike": "明确点踩/不感兴趣",
            "skip": "快速跳过",
        }.get(action, action)

        if self.llm.is_configured:
            user_prompt = (
                f"【当前画像 JSON】:\n{current_persona.model_dump_json(indent=2)}\n\n"
                f"【新增实时反馈】:\n"
                f"- 动作: {action} ({action_cn})\n"
                f"- 商品 ID: {item_meta['item_id']}\n"
                f"- 商品标题: {item_meta['title']}\n"
                f"- 品类: {item_meta['category']} | 品牌: {item_meta['brand']} | 价格: ${float(item_meta['price']):.2f}\n"
                f"- 用户备注: {note or '无'}\n\n"
                "请输出增量更新后的完整 JSON 画像："
            )
            parsed, meta = self.llm.complete_json(
                task_type="persona_incremental_feedback",
                system_prompt=INCREMENTAL_UPDATE_PROMPT,
                user_prompt=user_prompt,
                max_tokens=950,
                use_cache=False,
            )
            if isinstance(parsed, dict):
                try:
                    parsed["user_id"] = user_id
                    parsed["source_mode"] = "deepseek_live"
                    ev_ids = list(dict.fromkeys(current_persona.evidence_item_ids + [str(item_meta["item_id"])]))
                    parsed["evidence_item_ids"] = ev_ids[-8:]
                    updated = LLMUserPersona.model_validate(parsed)
                    ver = self.db.save_persona_version(
                        user_id, updated.model_dump(), trigger_reason=f"feedback:{action}:{item_meta['item_id']}"
                    )
                    return updated, ver
                except Exception:
                    pass

        # Deterministic incremental reflection fallback
        updated = current_persona.model_copy(deep=True)
        cat_cn = CAT_CN_MAP.get(str(item_meta["category"]), str(item_meta["category"]))
        if action in ("click", "favorite", "purchase"):
            intent_str = f"实时强化兴趣：{cat_cn} - {item_meta['brand']} ({item_meta['title'][:36]})"
            updated.short_term_intents = [intent_str] + [x for x in updated.short_term_intents if x != intent_str][:3]
            updated.english_search_query = f"{item_meta['category']} {item_meta['brand']} {item_meta['title'][:55]} {updated.english_search_query}"[:280]
            updated.persona_summary = (
                f"{updated.persona_summary.split('【最新动态】')[0].strip()} "
                f"【最新动态】刚刚{action_cn}了 {item_meta['brand']} 的 {cat_cn} 商品，短期购买意向显著增强。"
            )
            if str(item_meta["item_id"]) not in updated.evidence_item_ids:
                updated.evidence_item_ids = (updated.evidence_item_ids + [str(item_meta["item_id"])])[-8:]
        elif action in ("dislike", "skip"):
            neg_str = f"避免推荐：{cat_cn} / {item_meta['brand']} ({note or item_meta['title'][:28]})"
            updated.negative_preferences = [neg_str] + [x for x in updated.negative_preferences if x != neg_str][:4]
            updated.persona_summary = (
                f"{updated.persona_summary.split('【最新动态】')[0].strip()} "
                f"【最新动态】刚刚对 {item_meta['brand']}（{cat_cn}）反馈「{action_cn}」，已将其纳入负向降权约束。"
            )

        ver = self.db.save_persona_version(
            user_id, updated.model_dump(), trigger_reason=f"feedback:{action}:{item_meta['item_id']}"
        )
        return updated, ver

    def encode_persona_vector(
        self,
        persona: LLMUserPersona,
        vector_index: SemanticVectorIndex,
        hist_item_ids: list[str] | None = None,
    ) -> np.ndarray:
        """Encode persona's cross-lingual query + summary, optionally anchored with recent history semantics for brand/series continuity."""
        query_parts = []
        if persona.english_search_query:
            query_parts.append(persona.english_search_query)
        if persona.short_term_intents:
            query_parts.append(" ".join(persona.short_term_intents[:2]))
        if persona.persona_summary:
            query_parts.append(persona.persona_summary[:180])
        text = " | ".join(query_parts) or persona.persona_title
        p_vec = vector_index.encode_queries([text])[0]

        # Anchor abstract LLM semantics with recent evidence item vectors (preserves brand/series continuity + cross-domain generalization)
        anchor_ids = (hist_item_ids[-3:] if hist_item_ids else []) or persona.evidence_item_ids[-3:]
        anchor_vecs = [vector_index.get_item_embedding(iid) for iid in anchor_ids]
        anchor_vecs_clean = [v for v in anchor_vecs if v is not None]
        if anchor_vecs_clean:
            anchor_mean = np.mean(anchor_vecs_clean, axis=0).astype(np.float32)
            blended = 0.65 * p_vec + 0.35 * anchor_mean
            nrm = np.linalg.norm(blended)
            return blended / nrm if nrm > 0 else p_vec
        return p_vec
