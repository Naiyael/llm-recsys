"""Unit tests for MMR diversity shaping, anti-hallucination whitelist enforcement, and SQLite LLM cache."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.core.database import LocalDatabase
from src.core.llm_client import DeepSeekClient, LLMCallMeta
from src.core.schemas import InterestTag, LLMUserPersona
from src.eval.metrics import intra_list_diversity
from src.features.explicit_profile import compute_explicit_user_profile
from src.llm.reranker import LLMListwiseReranker, apply_mmr_diversity


class _FakeVectorIndex:
    def __init__(self, emb_map: dict[str, np.ndarray]) -> None:
        self.emb_map = emb_map

    def get_item_embedding(self, item_id: str) -> np.ndarray | None:
        return self.emb_map.get(item_id)


def test_mmr_diversity_increases_ild() -> None:
    # 3 near-identical items + 2 diverse items
    v_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v_c = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    emb_map = {"i1": v_a, "i2": v_a, "i3": v_a, "i4": v_b, "i5": v_c}
    vi = _FakeVectorIndex(emb_map)

    cands = [
        {"item_id": "i1", "ranking_score": 0.99, "brand": "B1", "category": "Skincare"},
        {"item_id": "i2", "ranking_score": 0.96, "brand": "B1", "category": "Skincare"},
        {"item_id": "i3", "ranking_score": 0.93, "brand": "B1", "category": "Skincare"},
        {"item_id": "i4", "ranking_score": 0.85, "brand": "B2", "category": "Fragrance"},
        {"item_id": "i5", "ranking_score": 0.82, "brand": "B3", "category": "Haircare"},
    ]

    pure_rel = apply_mmr_diversity(cands, vi, top_k=3, mmr_lambda=1.0, score_key="ranking_score")  # type: ignore[arg-type]
    diverse = apply_mmr_diversity(cands, vi, top_k=3, mmr_lambda=0.5, score_key="ranking_score")  # type: ignore[arg-type]

    ild_rel = intra_list_diversity([c["item_id"] for c in pure_rel], emb_map, k=3)
    ild_div = intra_list_diversity([c["item_id"] for c in diverse], emb_map, k=3)
    assert ild_div > ild_rel


def test_reranker_strict_whitelist_blocks_hallucinated_items() -> None:
    fake_llm = MagicMock(spec=DeepSeekClient)
    fake_llm.is_configured = True
    # Simulated hallucinating LLM returning nonexistent ID + duplicate ID
    fake_llm.complete_json.return_value = (
        {
            "ranked_items": [
                {"item_id": "HALLUCINATED_999", "rerank_score": 0.99, "explanation": "fake"},
                {"item_id": "item_2", "rerank_score": 0.95, "explanation": "good match", "evidence_tags": ["精准"]},
                {"item_id": "item_2", "rerank_score": 0.94, "explanation": "duplicate"},
            ]
        },
        LLMCallMeta(model="deepseek-chat", cached=False, prompt_tokens=100, completion_tokens=50),
    )

    reranker = LLMListwiseReranker(llm_client=fake_llm)
    persona = LLMUserPersona(
        user_id="u1",
        persona_title="测试画像",
        long_term_interests=[InterestTag(topic="护肤", weight=0.9)],
        persona_summary="测试用户画像",
    )
    cands = [
        {"item_id": "item_1", "title": "Serum A", "category": "Skincare", "brand": "BrandA", "price": 20.0, "price_tier": "mid", "average_rating": 4.6, "rating_number": 100, "ranking_score": 0.9, "channels": ["sasrec"]},
        {"item_id": "item_2", "title": "Cream B", "category": "Skincare", "brand": "BrandB", "price": 18.0, "price_tier": "mid", "average_rating": 4.8, "rating_number": 200, "ranking_score": 0.8, "channels": ["llm_persona"]},
        {"item_id": "item_3", "title": "Toner C", "category": "Skincare", "brand": "BrandC", "price": 15.0, "price_tier": "mid", "average_rating": 4.5, "rating_number": 80, "ranking_score": 0.7, "channels": ["two_tower"]},
    ]
    vi = _FakeVectorIndex({})

    out, applied, fallback, _, _ = reranker.rerank(persona, cands, vi, top_k=3, mmr_lambda=0.9, use_llm=True)  # type: ignore[arg-type]
    out_ids = [x["item_id"] for x in out]
    assert applied is True
    assert fallback is False
    assert "HALLUCINATED_999" not in out_ids
    assert len(out_ids) == 3
    assert len(set(out_ids)) == 3
    assert out_ids[0] == "item_2"  # LLM promotion respected while backfilling valid items


def test_explicit_profile_bounds() -> None:
    events = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a", "rating": 5.0, "timestamp": 1000},
            {"user_id": "u1", "item_id": "b", "rating": 4.0, "timestamp": 2000},
            {"user_id": "u1", "item_id": "c", "rating": 2.0, "timestamp": 3000},
            {"user_id": "u1", "item_id": "d", "rating": 5.0, "timestamp": 4000},
        ]
    )
    items = {
        "a": {"price": 12.0, "category": "Skincare", "brand": "B1"},
        "b": {"price": 18.0, "category": "Skincare", "brand": "B1"},
        "c": {"price": 45.0, "category": "Haircare", "brand": "B2"},
        "d": {"price": 30.0, "category": "Fragrance", "brand": "B3"},
    }
    prof = compute_explicit_user_profile("u1", events, items, reference_ts=5000)
    assert 0.0 <= prof.exploration_entropy <= 1.0
    assert 0.0 <= prof.interest_drift_score <= 1.0
    assert len(prof.radar_dimensions) == 6
    assert all(0.0 <= v <= 100.0 for v in prof.radar_dimensions.values())


def test_sqlite_llm_cache_roundtrip(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "test.db")
    db.set_llm_cache("k1", "deepseek-chat", "test", '{"ok": true}', 12, 8, 42.5)
    hit = db.get_llm_cache("k1")
    assert hit is not None
    assert hit["response_text"] == '{"ok": true}'
    assert hit["prompt_tokens"] == 12


def test_steering_currency_parsing_usd_vs_rmb(tmp_path: Path) -> None:
    from src.llm.agent import ConversationalSteeringAgent

    db = LocalDatabase(tmp_path / "steer.db")
    agent = ConversationalSteeringAgent(db=db)
    persona = LLMUserPersona(user_id="u1", persona_title="测试", persona_summary="测试")

    res_usd = agent._heuristic_steer("预算25美元以内，不要浓香", persona)
    assert res_usd["extracted_intent"]["max_price_usd"] == 25.0

    res_rmb = agent._heuristic_steer("预算144元以内，推荐保湿面霜", persona)
    assert res_rmb["extracted_intent"]["max_price_usd"] == 20.0


def test_universal_llm_providers_and_think_tag_stripping() -> None:
    import json

    from src.core.llm_client import _strip_json_fences
    from src.core.llm_providers import infer_provider_id, list_provider_dicts

    providers = list_provider_dicts()
    ids = {p["id"] for p in providers}
    assert {"opencode_go", "deepseek", "openrouter", "siliconflow", "dashscope", "ollama_local", "custom"}.issubset(ids)

    assert infer_provider_id("https://opencode.ai/zen/go/v1") == "opencode_go"
    assert infer_provider_id("https://openrouter.ai/api/v1") == "openrouter"
    assert infer_provider_id("https://api.siliconflow.cn/v1") == "siliconflow"
    assert infer_provider_id("http://127.0.0.1:11434/v1") == "ollama_local"
    assert infer_provider_id("https://my-relay.example.com/v1") == "custom"

    raw_thinking_output = '<think>Analyzing user profile carefully...</think>\n```json\n{"status": "ok", "score": 0.92}\n```'
    parsed = json.loads(_strip_json_fences(raw_thinking_output))
    assert parsed["status"] == "ok"
    assert parsed["score"] == 0.92
