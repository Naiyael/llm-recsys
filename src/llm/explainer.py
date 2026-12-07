"""Grounded streaming explanation generator (SSE) for individual recommendations."""

from __future__ import annotations

from typing import Any, Iterator

from src.core.llm_client import DeepSeekClient
from src.core.schemas import LLMUserPersona

EXPLAIN_SYSTEM_PROMPT = """你是一位电商个性化推荐导购助手。请用 2 句自然、专业、不浮夸的中文，向用户解释为什么为他推荐这件商品。
要求：
1. 必须锚定用户的真实画像偏好或历史交互；
2. 明确点出商品的真实亮点（品牌、品类、价位、口碑等），严禁虚构不存在的成分或折扣。"""


class GroundedExplainer:
    def __init__(self, llm_client: DeepSeekClient | None = None) -> None:
        self.llm = llm_client or DeepSeekClient()

    def stream_explanation(
        self,
        persona: LLMUserPersona,
        item: dict[str, Any],
        recent_history_titles: list[str],
    ) -> Iterator[str]:
        if self.llm.is_configured:
            prompt = (
                f"用户画像：{persona.persona_title} — {persona.persona_summary}\n"
                f"近期买过/看过的商品：{'; '.join(recent_history_titles[-3:]) or '冷启动新用户'}\n"
                f"当前推荐商品：{item['title']} | 品类：{item['category']} | 品牌：{item['brand']} "
                f"| 价格：${float(item['price']):.2f} | 评分：{float(item['average_rating']):.1f}★ ({item['rating_number']}条评价)\n"
                f"商品特性：{item.get('features_text', '')[:200]}\n\n请输出推荐理由："
            )
            try:
                yielded = False
                for chunk in self.llm.stream_text(EXPLAIN_SYSTEM_PROMPT, prompt, temperature=0.3, max_tokens=220):
                    yielded = True
                    yield chunk
                if yielded:
                    return
            except Exception:
                pass

        # Deterministic streaming fallback
        fallback = (
            f"结合您的「{persona.persona_title}」画像特征与对 {item['category']} 品类的关注，"
            f"这款来自 {item['brand']} 的单品定价 ${float(item['price']):.2f}，拥有 {float(item['average_rating']):.1f}★ 用户评分，"
            f"与您近期偏好高度契合，适合作为下一步升级选择。"
        )
        for idx in range(0, len(fallback), 8):
            yield fallback[idx : idx + 8]
