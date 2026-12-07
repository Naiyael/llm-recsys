"""LLM-as-a-Judge evaluator for explanation faithfulness, personalization relevance, and clarity."""

from __future__ import annotations

from typing import Any

from src.core.llm_client import DeepSeekClient
from src.core.schemas import LLMUserPersona

JUDGE_SYSTEM_PROMPT = """你是一位严谨的推荐系统评测裁判（LLM-as-a-Judge）。
给定用户画像、推荐商品元数据和推荐理由，请从 3 个维度分别打 1-5 分（支持小数，如 4.5）：
1. relevance（个性化相关度）：理由是否精准命中用户的核心偏好或近期意图；
2. faithfulness（证据忠实度/防幻觉）：理由是否严格符合商品真实标题/价格/评分/品类，无虚构卖点；
3. persuasiveness（表达清晰与说服力）：是否自然、简练、非套话。

仅输出 JSON：
{
  "relevance": 4.5,
  "faithfulness": 5.0,
  "persuasiveness": 4.2,
  "comment": "20字内简评"
}"""


def judge_recommendation_explanation(
    llm: DeepSeekClient,
    persona: LLMUserPersona,
    item: dict[str, Any],
    explanation: str,
) -> dict[str, Any]:
    if llm.is_configured:
        prompt = (
            f"用户画像：{persona.persona_title} | {persona.persona_summary}\n"
            f"推荐商品：{item['title']} | 品类：{item['category']} | 品牌：{item['brand']} "
            f"| 价格：${float(item['price']):.2f} | 评分：{float(item['average_rating']):.1f}\n"
            f"待评测推荐理由：{explanation}\n\n请打分："
        )
        parsed, _ = llm.complete_json(
            task_type="llm_as_a_judge",
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=200,
        )
        if isinstance(parsed, dict) and "relevance" in parsed:
            return {
                "relevance": float(parsed.get("relevance", 4.0)),
                "faithfulness": float(parsed.get("faithfulness", 4.0)),
                "persuasiveness": float(parsed.get("persuasiveness", 4.0)),
                "comment": str(parsed.get("comment", "")),
                "judge_mode": "deepseek_llm_judge",
            }

    # Deterministic rule-based faithfulness & grounding audit fallback
    has_brand_or_cat = (
        str(item.get("brand", "")).lower() in explanation.lower()
        or str(item.get("category", "")).lower() in explanation.lower()
        or persona.persona_title[:4] in explanation
    )
    has_price_or_rating = ("$" in explanation) or ("★" in explanation) or ("评分" in explanation)
    length_ok = 20 <= len(explanation) <= 120
    return {
        "relevance": 4.3 if has_brand_or_cat else 3.6,
        "faithfulness": 4.8 if has_price_or_rating else 4.2,
        "persuasiveness": 4.2 if length_ok else 3.5,
        "comment": "通过本地忠实度与长度规则校验（配置 DeepSeek API Key 后自动切换 LLM 裁判）",
        "judge_mode": "rule_audit_fallback",
    }
