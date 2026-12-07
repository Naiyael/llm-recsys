"""Domain Pydantic schemas shared across data, models, LLM modules, distillation, cohorts, and API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ItemMetadata(BaseModel):
    item_id: str
    title: str
    brand: str = "Unknown"
    domain: str = "All_Beauty"
    category: str = "All Beauty"
    subcategories: list[str] = Field(default_factory=list)
    price: float = 0.0
    price_tier: Literal["budget", "mid", "premium", "luxury"] = "mid"
    average_rating: float = 0.0
    rating_number: int = 0
    description: str = ""
    features_text: str = ""
    image_url: str = ""
    semantic_text: str = ""


class UserEvent(BaseModel):
    user_id: str
    item_id: str
    rating: float
    timestamp: int
    review_title: str = ""
    review_text: str = ""
    verified_purchase: bool = True
    helpful_vote: int = 0
    is_positive: bool = True


class ExplicitUserProfile(BaseModel):
    user_id: str
    segment: Literal["warm", "cold_start"]
    interaction_count: int
    positive_rate: float
    avg_rating: float
    avg_price: float
    price_std: float
    price_sensitivity: Literal["value_driven", "balanced", "quality_first", "luxury_oriented"]
    category_distribution: dict[str, float] = Field(default_factory=dict)
    brand_affinity: dict[str, float] = Field(default_factory=dict)
    domain_distribution: dict[str, float] = Field(default_factory=dict)
    is_multi_domain: bool = False
    exploration_entropy: float = 0.0
    interest_drift_score: float = 0.0
    recency_days: float = 0.0
    radar_dimensions: dict[str, float] = Field(default_factory=dict)


class InterestTag(BaseModel):
    topic: str
    weight: float = Field(ge=0.0, le=1.0)
    evidence: str = ""


class LLMUserPersona(BaseModel):
    user_id: str
    persona_title: str = Field(description="Concise persona archetype label")
    long_term_interests: list[InterestTag] = Field(default_factory=list)
    short_term_intents: list[str] = Field(default_factory=list)
    implicit_traits: dict[str, str] = Field(default_factory=dict)
    price_preference: str = "balanced"
    negative_preferences: list[str] = Field(default_factory=list)
    persona_summary: str = Field(description="High-density semantic summary for vector retrieval & reranking")
    english_search_query: str = Field(
        default="",
        description="English e-commerce semantic query aligned with Amazon catalog vocabulary",
    )
    evidence_item_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    source_mode: Literal["deepseek_live", "deepseek_cached", "heuristic_fallback"] = "heuristic_fallback"


class PersonaVersionRecord(BaseModel):
    version: int
    created_at: str
    trigger_reason: str
    persona: LLMUserPersona


class DINAttentionEvidence(BaseModel):
    item_id: str
    title: str
    category: str = ""
    attention_weight: float


class CandidateTrace(BaseModel):
    item_id: str
    channels: list[str] = Field(default_factory=list)
    channel_scores: dict[str, float] = Field(default_factory=dict)
    merged_retrieval_score: float = 0.0
    retrieval_rank: int = 0
    lgbm_score: float = 0.0
    din_score: float = 0.0
    pred_rating: float = 0.0
    ranking_score: float = 0.0
    ranking_rank: int = 0
    rerank_score: float = 0.0
    final_rank: int = 0
    rank_delta: int = 0
    top_feature_contributions: dict[str, float] = Field(default_factory=dict)
    din_attention_evidence: list[DINAttentionEvidence] = Field(default_factory=list)


class RecommendationItem(BaseModel):
    item: ItemMetadata
    final_rank: int
    final_score: float
    explanation: str = ""
    evidence_tags: list[str] = Field(default_factory=list)
    trace: CandidateTrace


class StageLatency(BaseModel):
    retrieval_ms: float = 0.0
    ranking_ms: float = 0.0
    rerank_ms: float = 0.0
    explanation_ms: float = 0.0
    total_ms: float = 0.0


class RecommendationRequest(BaseModel):
    user_id: str
    top_k: int = Field(default=10, ge=1, le=30)
    use_llm_persona: bool = True
    use_llm_rerank: bool = True
    rerank_mode: Literal["auto", "none", "distilled", "deepseek", "adaptive"] = "auto"
    ranking_model: Literal["ensemble", "lgbm", "din"] = "ensemble"
    objective_mode: Literal["precision", "quality", "gmv_balanced"] = "precision"
    generate_explanations: bool = True
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    query_override: str | None = None


class RecommendationResponse(BaseModel):
    request_id: str
    user_id: str
    user_segment: Literal["warm", "cold_start"]
    items: list[RecommendationItem]
    channel_contribution_counts: dict[str, int] = Field(default_factory=dict)
    llm_rerank_applied: bool = False
    rerank_mode_used: str = "mmr"
    ranking_model_used: str = "ensemble"
    objective_mode_used: str = "precision"
    route_decision: str = ""
    route_reason: str = ""
    expected_aov: float = 0.0
    list_ild: float = 0.0
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    latency: StageLatency
    token_usage: dict[str, Any] = Field(default_factory=dict)


class ABStrategyConfig(BaseModel):
    label: str = "Strategy"
    use_llm_persona: bool = True
    ranking_model: Literal["ensemble", "lgbm", "din"] = "ensemble"
    rerank_mode: Literal["none", "distilled", "deepseek", "adaptive"] = "distilled"
    objective_mode: Literal["precision", "quality", "gmv_balanced"] = "precision"
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)


class ABCompareRequest(BaseModel):
    user_id: str
    top_k: int = Field(default=8, ge=1, le=20)
    strategy_a: ABStrategyConfig
    strategy_b: ABStrategyConfig


class ABCompareResponse(BaseModel):
    user_id: str
    label_a: str
    label_b: str
    result_a: RecommendationResponse
    result_b: RecommendationResponse
    overlap_jaccard: float
    shared_item_ids: list[str]
    aov_delta_usd: float
    ild_delta: float
    latency_delta_ms: float


class FeedbackRequest(BaseModel):
    item_id: str
    action: Literal["click", "favorite", "purchase", "dislike", "skip"]
    note: str = ""


class FeedbackResponse(BaseModel):
    status: str
    user_id: str
    item_id: str
    action: str
    persona_updated: bool
    new_persona_version: int | None = None
    updated_persona: LLMUserPersona | None = None


class ChatSteerRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    persist_to_persona: bool = True
    top_k: int = Field(default=8, ge=1, le=20)


class ChatSteerResponse(BaseModel):
    user_id: str
    assistant_reply: str
    extracted_intent: dict[str, Any] = Field(default_factory=dict)
    persona_diff: dict[str, Any] = Field(default_factory=dict)
    updated_persona: LLMUserPersona
    recommendations: RecommendationResponse
