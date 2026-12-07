"""FastAPI V2 application: Cross-Domain Recommendations, DIN Attention, Distilled Reranker, Adaptive Router, A/B Diff & Cohorts."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from src.core.config import PROJECT_ROOT, get_config
from src.core.llm_providers import get_provider_label, infer_provider_id, list_provider_dicts
from src.core.schemas import (
    ABCompareRequest,
    ABCompareResponse,
    ChatSteerRequest,
    ChatSteerResponse,
    FeedbackRequest,
    FeedbackResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from src.eval.llm_judge import judge_recommendation_explanation
from src.pipeline.engine import RecommendationEngine

engine: RecommendationEngine | None = None


def get_engine() -> RecommendationEngine:
    global engine
    if engine is None:
        engine = RecommendationEngine(get_config()).load()
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_engine()
    except FileNotFoundError:
        pass
    yield


cfg = get_config()
app = FastAPI(
    title="LLM-RecSys V2: Cross-Domain User Modeling & Precision Personalization API",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.api.cors_origins + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DeepSeekKeyUpdate(BaseModel):
    provider: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    save_to_env: bool = False


class LLMTestRequest(BaseModel):
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None


class LLMListModelsRequest(BaseModel):
    api_key: str | None = None
    base_url: str | None = None


class JudgeRequest(BaseModel):
    user_id: str
    item_id: str
    explanation: str


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    eda_path = cfg.paths.processed_dir / "eda_report.json"
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    llm_stats = eng.llm_client.stats
    return {
        "status": "ok",
        "version": "0.2.0",
        "device": cfg.resolve_device(),
        "models_loaded": eng._loaded,
        "has_din": eng._has_din,
        "has_distilled": eng._has_distilled,
        "has_cohorts": not eng.cohorts_df.empty,
        "deepseek_configured": eng.llm_client.is_configured,
        "deepseek_model": eng.cfg.llm.model,
        "deepseek_base_url": eng.cfg.llm.base_url,
        "llm_configured": eng.llm_client.is_configured,
        "llm_provider": eng.cfg.llm.provider,
        "llm_provider_label": get_provider_label(eng.cfg.llm.provider),
        "llm_model": eng.cfg.llm.model,
        "llm_base_url": eng.cfg.llm.base_url,
        "llm_input_cost_per_1m": eng.cfg.llm.input_cost_per_1m_usd,
        "llm_output_cost_per_1m": eng.cfg.llm.output_cost_per_1m_usd,
        "llm_stats": {
            "total_calls": llm_stats.total_calls,
            "cache_hits": llm_stats.cache_hits,
            "live_calls": llm_stats.live_calls,
            "prompt_tokens": llm_stats.prompt_tokens,
            "completion_tokens": llm_stats.completion_tokens,
            "estimated_cost_usd": round(llm_stats.estimated_cost_usd, 6),
        },
        "dataset_summary": {
            "dataset": eda.get("dataset"),
            "total_users": eda.get("total_users"),
            "warm_users": eda.get("warm_users"),
            "cold_start_users": eda.get("cold_start_users"),
            "multi_domain_users": eda.get("multi_domain_users"),
            "cross_domain_test_cases": eda.get("cross_domain_test_cases"),
            "total_items": eda.get("total_items"),
            "total_interactions": eda.get("total_interactions"),
        },
    }


@app.get("/api/v1/config/llm/providers")
def list_llm_providers() -> dict[str, Any]:
    eng = get_engine()
    return {
        "active_provider": eng.cfg.llm.provider,
        "active_base_url": eng.cfg.llm.base_url,
        "active_model": eng.cfg.llm.model,
        "providers": list_provider_dicts(),
    }


@app.post("/api/v1/config/llm")
@app.post("/api/v1/config/deepseek-key")
def configure_deepseek_key(body: DeepSeekKeyUpdate) -> dict[str, Any]:
    eng = get_engine()
    target_base = (body.base_url.strip().rstrip("/") if body.base_url else eng.cfg.llm.base_url)
    is_local = any(h in target_base.lower() for h in ("127.0.0.1", "localhost", "0.0.0.0"))

    if body.api_key is not None and body.api_key.strip():
        key = body.api_key.strip()
        if not is_local and len(key) < 8:
            raise HTTPException(status_code=400, detail="API Key length must be at least 8 characters")
        eng.cfg.llm.api_key = key
    elif is_local and not eng.cfg.llm.api_key:
        eng.cfg.llm.api_key = "ollama"

    key = eng.cfg.llm.api_key
    if not is_local and not key:
        raise HTTPException(status_code=400, detail="API Key is required for remote gateways")

    eng.cfg.llm.base_url = target_base
    if body.model and body.model.strip():
        eng.cfg.llm.model = body.model.strip()
    if body.input_cost_per_1m is not None:
        eng.cfg.llm.input_cost_per_1m_usd = max(0.0, float(body.input_cost_per_1m))
    if body.output_cost_per_1m is not None:
        eng.cfg.llm.output_cost_per_1m_usd = max(0.0, float(body.output_cost_per_1m))

    eng.cfg.llm.provider = infer_provider_id(eng.cfg.llm.base_url, body.provider)
    eng.llm_client._client = None

    if body.save_to_env:
        env_path = PROJECT_ROOT / ".env"
        lines = [
            f"LLM_PROVIDER={eng.cfg.llm.provider}",
            f"LLM_API_KEY={key or 'ollama'}",
            f"LLM_BASE_URL={eng.cfg.llm.base_url}",
            f"LLM_MODEL={eng.cfg.llm.model}",
            f"LLM_INPUT_COST_PER_1M={eng.cfg.llm.input_cost_per_1m_usd}",
            f"LLM_OUTPUT_COST_PER_1M={eng.cfg.llm.output_cost_per_1m_usd}",
        ]
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    masked = f"{key[:4]}...{key[-4:]}" if len(key) >= 10 else ("local" if is_local else "***")
    return {
        "configured": eng.llm_client.is_configured,
        "masked_key": masked,
        "provider": eng.cfg.llm.provider,
        "provider_label": get_provider_label(eng.cfg.llm.provider),
        "model": eng.cfg.llm.model,
        "base_url": eng.cfg.llm.base_url,
        "input_cost_per_1m": eng.cfg.llm.input_cost_per_1m_usd,
        "output_cost_per_1m": eng.cfg.llm.output_cost_per_1m_usd,
    }


@app.post("/api/v1/config/llm/models")
def discover_llm_models(body: LLMListModelsRequest) -> dict[str, Any]:
    eng = get_engine()
    return eng.llm_client.list_available_models(api_key=body.api_key, base_url=body.base_url)


@app.post("/api/v1/config/llm/test")
@app.post("/api/v1/config/test-llm")
def test_llm_connection(body: LLMTestRequest) -> dict[str, Any]:
    eng = get_engine()
    return eng.llm_client.test_connection(
        api_key=body.api_key,
        base_url=body.base_url,
        model=body.model,
    )


@app.get("/api/v1/users")
def list_users(
    segment: str = Query(default="all", pattern="^(all|warm|cold_start)$"),
    search: str = Query(default=""),
    limit: int = Query(default=40, ge=1, le=120),
) -> dict[str, Any]:
    eng = get_engine()
    users = eng.list_sample_users(limit=max(limit, 60))
    if segment != "all":
        users = [u for u in users if u["segment"] == segment]
    if search.strip():
        q = search.strip().lower()
        users = [
            u
            for u in users
            if q in u["user_id"].lower()
            or q in u["top_category"].lower()
            or q in (u.get("persona_title") or "").lower()
        ]
    return {"users": users[:limit], "total": len(users)}


@app.get("/api/v1/users/{user_id}/profile")
def get_user_profile(user_id: str, refresh_persona: bool = False) -> dict[str, Any]:
    eng = get_engine()
    if user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found")
    return eng.get_user_full_profile(user_id, force_refresh_persona=refresh_persona)


@app.post("/api/v1/recommend", response_model=RecommendationResponse)
def recommend(req: RecommendationRequest) -> RecommendationResponse:
    eng = get_engine()
    if req.user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{req.user_id}' not found")
    return eng.recommend(req)


@app.post("/api/v1/recommend/ab-compare", response_model=ABCompareResponse)
def ab_compare(req: ABCompareRequest) -> ABCompareResponse:
    eng = get_engine()
    if req.user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{req.user_id}' not found")
    return eng.compare_ab(req)


@app.get("/api/v1/cohorts")
def get_cohorts(max_points: int = Query(default=1200, ge=100, le=3000)) -> dict[str, Any]:
    eng = get_engine()
    return eng.get_cohorts_view(max_points=max_points)


@app.get("/api/v1/recommend/explain/stream")
def stream_explanation(user_id: str, item_id: str):
    eng = get_engine()
    if user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found")
    item_meta = eng.items_lookup.get(item_id)
    if not item_meta:
        raise HTTPException(status_code=404, detail=f"Item '{item_id}' not found")

    persona = eng.get_or_build_persona(user_id, allow_live_llm=False)
    base_df = eng.user_train_groups[user_id].sort_values("timestamp")
    recent_titles = [
        str(eng.items_lookup[str(iid)]["title"])
        for iid in base_df["item_id"].tail(3)
        if str(iid) in eng.items_lookup
    ]

    def event_gen():
        for chunk in eng.explainer.stream_explanation(persona, item_meta, recent_titles):
            yield {"event": "token", "data": json.dumps({"chunk": chunk}, ensure_ascii=False)}
        yield {"event": "done", "data": json.dumps({"item_id": item_id})}

    return EventSourceResponse(event_gen())


@app.post("/api/v1/users/{user_id}/feedback", response_model=FeedbackResponse)
def submit_feedback(user_id: str, req: FeedbackRequest) -> FeedbackResponse:
    eng = get_engine()
    if user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found")
    return eng.submit_feedback(user_id, req)


@app.delete("/api/v1/users/{user_id}/feedback")
def clear_feedback(user_id: str) -> dict[str, Any]:
    eng = get_engine()
    eng.db.clear_user_feedback(user_id)
    return {"status": "cleared", "user_id": user_id}


@app.post("/api/v1/users/{user_id}/chat-steer", response_model=ChatSteerResponse)
def chat_steer(user_id: str, req: ChatSteerRequest) -> ChatSteerResponse:
    eng = get_engine()
    if user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found")
    return eng.chat_steer(user_id, req)


@app.post("/api/v1/eval/judge")
def judge_explanation(req: JudgeRequest) -> dict[str, Any]:
    eng = get_engine()
    if req.user_id not in eng.user_train_groups:
        raise HTTPException(status_code=404, detail=f"User '{req.user_id}' not found")
    item_meta = eng.items_lookup.get(req.item_id)
    if not item_meta:
        raise HTTPException(status_code=404, detail=f"Item '{req.item_id}' not found")
    persona = eng.get_or_build_persona(req.user_id, allow_live_llm=False)
    return judge_recommendation_explanation(eng.llm_client, persona, item_meta, req.explanation)


@app.get("/api/v1/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    eda_path = cfg.paths.processed_dir / "eda_report.json"
    ablation_path = cfg.paths.experiments_dir / "ablation_report.json"
    pareto_path = cfg.paths.experiments_dir / "pareto_report.json"
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    ablation = json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else {}
    pareto = json.loads(pareto_path.read_text(encoding="utf-8")) if pareto_path.exists() else {}
    return {"eda": eda, "ablation": ablation, "pareto": pareto}
