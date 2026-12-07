"""Conversational personalization steering agent (natural language -> structured persona update + retrieval)."""

from __future__ import annotations

import re
from typing import Any

from src.core.database import LocalDatabase
from src.core.llm_client import DeepSeekClient
from src.core.schemas import LLMUserPersona

STEER_SYSTEM_PROMPT = """你是一位电商个性化推荐系统的【对话式画像纠偏 Agent】。
用户会用中文或英文直接告诉你他的新需求、预算限制、避雷点或送礼场景（例如“最近在找适合敏感肌的平价保湿精华，预算25美元以内，不要浓香味”）。
请你解析用户意图，输出结构化 JSON，精准更新其用户画像，并给出简短友好的中文回复。

仅输出合法 JSON：
{
  "assistant_reply": "40-90字中文自然回复，告知用户你已理解了哪些约束并已为其重新检索推荐",
  "extracted_intent": {
    "target_categories": ["如 Skincare & Serums"],
    "max_price_usd": null,
    "min_price_usd": null,
    "must_have_keywords": ["sensitive", "moisturizing"],
    "avoid_keywords": ["fragrance", "strong scent"],
    "english_search_query": "concise English query for Amazon beauty catalog search"
  },
  "add_short_term_intents": ["新增短期意图1"],
  "add_negative_preferences": ["新增避雷点1（若无则空数组）"],
  "updated_price_preference": null
}"""

CN_TO_EN_STEER_HINTS = {
    "保湿": ("moisturizing hydrating hyaluronic cream", "Skincare & Serums"),
    "补水": ("hydrating moisture serum lotion", "Skincare & Serums"),
    "抗老": ("anti-aging retinol peptide firming serum", "Skincare & Serums"),
    "防晒": ("sunscreen spf uv protection", "Skincare & Serums"),
    "敏感肌": ("gentle sensitive skin fragrance-free soothing", "Skincare & Serums"),
    "精华": ("facial serum vitamin c hyaluronic", "Skincare & Serums"),
    "面霜": ("face cream moisturizer", "Skincare & Serums"),
    "洗发": ("shampoo conditioner scalp care", "Haircare & Styling"),
    "护发": ("hair oil mask keratin repair", "Haircare & Styling"),
    "口红": ("lipstick lip gloss matte", "Makeup & Cosmetics"),
    "睫毛": ("mascara eyelash serum lengthening", "Makeup & Cosmetics"),
    "粉底": ("foundation concealer primer", "Makeup & Cosmetics"),
    "香水": ("perfume eau de parfum fragrance", "Fragrance & Perfume"),
    "指甲": ("nail polish gel cuticle care", "Nail Care & Art"),
    "刷子": ("makeup brush set beauty sponge", "Tools & Brushes"),
    "沐浴": ("body wash scrub lotion bath", "Bath & Body"),
    "男士": ("men beard grooming shaving", "Men's Grooming"),
    "送礼": ("gift set luxury packaging", None),
    "平价": ("affordable budget value", None),
    "高端": ("luxury premium salon", None),
}


class ConversationalSteeringAgent:
    """Translates natural-language user steering into structured persona updates & search constraints."""

    def __init__(self, llm_client: DeepSeekClient | None = None, db: LocalDatabase | None = None) -> None:
        self.db = db or LocalDatabase()
        self.llm = llm_client or DeepSeekClient(db=self.db)

    def _heuristic_steer(self, message: str, persona: LLMUserPersona) -> dict[str, Any]:
        en_tokens: list[str] = []
        cats: list[str] = []
        avoid: list[str] = []
        max_price: float | None = None

        for cn_kw, (en_phrase, cat) in CN_TO_EN_STEER_HINTS.items():
            if cn_kw in message:
                en_tokens.append(en_phrase)
                if cat and cat not in cats:
                    cats.append(cat)

        # Parse numeric budget constraints like "预算30" / "50美元" / "under $25"
        m_price = re.search(r"(?:预算|以内|不超过|under|below|\$)\s*\$?(\d+(?:\.\d+)?)", message, flags=re.IGNORECASE)
        if m_price:
            val = float(m_price.group(1))
            # Convert RMB to USD only when user specifies RMB/CNY (avoid matching "元" inside "美元"!)
            is_usd = any(u in message.lower() for u in ("美元", "美金", "usd", "$"))
            is_rmb = (not is_usd) and any(u in message.lower() for u in ("人民币", "rmb", "块", "元"))
            max_price = round(val / 7.2, 1) if is_rmb else val

        # Parse negative hints ("不要XX", "别推XX", "无香")
        neg_match = re.findall(r"(?:不要|别推|避免|不喜欢|无)([^，。,\.\s]{1,10})", message)
        for nm in neg_match:
            avoid.append(nm)

        eng_query = " ".join(en_tokens) if en_tokens else message
        reply = (
            f"已收到您的实时偏好调整：「{message}」。我已将新需求同步至短期画像"
            + (f"（预算上限约 ${max_price:.1f}）" if max_price else "")
            + (f"，并避开「{'、'.join(avoid[:2])}」相关商品" if avoid else "")
            + "，下方为您即时重算的个性化推荐结果。"
        )
        return {
            "assistant_reply": reply,
            "extracted_intent": {
                "target_categories": cats,
                "max_price_usd": max_price,
                "min_price_usd": None,
                "must_have_keywords": en_tokens,
                "avoid_keywords": avoid,
                "english_search_query": eng_query[:220],
            },
            "add_short_term_intents": [f"对话指定需求：{message[:42]}"],
            "add_negative_preferences": [f"对话排除：{a}" for a in avoid[:3]],
            "updated_price_preference": f"budget（对话限定 <= ${max_price:.0f}）" if max_price and max_price <= 20 else None,
        }

    def steer(
        self,
        user_id: str,
        message: str,
        current_persona: LLMUserPersona,
        persist_to_persona: bool = True,
    ) -> tuple[str, dict[str, Any], dict[str, Any], LLMUserPersona]:
        """Parse user steering message, produce persona diff, persist new persona version if requested."""
        result: dict[str, Any] | None = None
        if self.llm.is_configured:
            user_prompt = (
                f"【当前用户画像】:\n{current_persona.model_dump_json(indent=2)}\n\n"
                f"【用户最新对话指令】:\n{message}\n\n"
                "请解析意图并输出 JSON："
            )
            parsed, _ = self.llm.complete_json(
                task_type="chat_steering",
                system_prompt=STEER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=700,
                use_cache=False,
            )
            if isinstance(parsed, dict) and parsed.get("assistant_reply"):
                result = parsed

        if result is None:
            result = self._heuristic_steer(message, current_persona)

        extracted = result.get("extracted_intent") or {}
        add_intents = [str(x) for x in (result.get("add_short_term_intents") or []) if x]
        add_negs = [str(x) for x in (result.get("add_negative_preferences") or []) if x]
        new_price = result.get("updated_price_preference")

        updated = current_persona.model_copy(deep=True)
        diff: dict[str, Any] = {}

        if add_intents:
            updated.short_term_intents = list(dict.fromkeys(add_intents + updated.short_term_intents))[:5]
            diff["added_short_term_intents"] = add_intents
        if add_negs:
            updated.negative_preferences = list(dict.fromkeys(add_negs + updated.negative_preferences))[:6]
            diff["added_negative_preferences"] = add_negs
        if new_price:
            diff["price_preference"] = {"before": updated.price_preference, "after": str(new_price)}
            updated.price_preference = str(new_price)

        eng_q = str(extracted.get("english_search_query") or "").strip()
        if eng_q:
            diff["english_search_query"] = {"before": updated.english_search_query, "after": eng_q}
            updated.english_search_query = eng_q

        if self.llm.is_configured and updated.source_mode == "heuristic_fallback":
            updated.source_mode = "deepseek_live"

        if persist_to_persona:
            self.db.save_persona_version(user_id, updated.model_dump(), trigger_reason=f"chat_steer:{message[:40]}")

        assistant_reply = str(result.get("assistant_reply") or "已根据您的需求更新推荐偏好。")
        self.db.add_chat_message(user_id, "user", message)
        self.db.add_chat_message(user_id, "assistant", assistant_reply, metadata={"extracted_intent": extracted, "diff": diff})

        return assistant_reply, extracted, diff, updated
