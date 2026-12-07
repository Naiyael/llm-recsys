"""V2 automated tests: DIN Target Attention, Multi-Objective, Distilled Student, Adaptive Router, Cohorts & A/B API."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app
from src.core.schemas import ExplicitUserProfile
from src.models.ranking.din_ranker import apply_multi_objective_score, normalize_scores_minmax
from src.models.ranking.distilled_reranker import STUDENT_FEAT_DIM, DistilledStudentReranker
from src.models.ranking.stacking import StackingMetaRanker
from src.pipeline.engine import select_domain_balanced_pool
from src.pipeline.router import AdaptiveLLMRouter, compute_top_k_score_entropy


def test_multi_objective_and_minmax_calibration() -> None:
    arr = np.array([0.41, 0.45, 0.52], dtype=np.float32)
    norm = normalize_scores_minmax(arr)
    assert np.isclose(norm[0], 0.0)
    assert np.isclose(norm[-1], 1.0)

    s_low_price = apply_multi_objective_score(0.7, 4.2, 10.0, beta_quality=0.18, beta_gmv=0.22)
    s_high_price = apply_multi_objective_score(0.7, 4.2, 65.0, beta_quality=0.18, beta_gmv=0.22)
    assert s_high_price > s_low_price


def test_adaptive_router_separates_warm_and_cold_start() -> None:
    router = AdaptiveLLMRouter()
    warm_confident = ExplicitUserProfile(
        user_id="w1",
        segment="warm",
        interaction_count=15,
        positive_rate=0.9,
        avg_rating=4.6,
        avg_price=22.0,
        price_std=4.0,
        price_sensitivity="balanced",
        is_multi_domain=False,
        exploration_entropy=0.3,
        interest_drift_score=0.1,
    )
    # Sharp score gap -> low entropy -> routes to Distilled Student
    rd_warm = router.decide(warm_confident, [0.98, 0.42, 0.31, 0.25, 0.20], deepseek_available=True, student_available=True)
    assert rd_warm.target == "distilled"

    cold_user = warm_confident.model_copy(update={"user_id": "c1", "segment": "cold_start", "interaction_count": 2})
    rd_cold = router.decide(cold_user, [0.98, 0.42, 0.31], deepseek_available=True, student_available=True)
    assert rd_cold.target == "deepseek"

    # High entropy (flat scores) triggers DeepSeek even for warm user
    ent_flat = compute_top_k_score_entropy([0.61, 0.60, 0.60, 0.59, 0.59, 0.58])
    assert ent_flat > 0.9


def test_distilled_student_learns_teacher_ordering() -> None:
    rng = np.random.default_rng(7)
    feat_lists = []
    teacher_lists = []
    for _ in range(24):
        f = rng.normal(0, 1, size=(12, STUDENT_FEAT_DIM)).astype(np.float32)
        # Teacher strictly prefers higher feature[3] (persona sim) + feature[0] (ranking score)
        t = 1.0 / (1.0 + np.exp(-(1.5 * f[:, 3] + 1.0 * f[:, 0])))
        feat_lists.append(f)
        teacher_lists.append(t.astype(np.float32))

    student = DistilledStudentReranker()
    meta = student.fit_from_teacher(feat_lists, teacher_lists)
    assert meta["val_teacher_pairwise_agreement"] > 0.70


def test_v2_api_endpoints_cohorts_ab_and_din_attention() -> None:
    with TestClient(app) as client:
        h = client.get("/api/v1/health").json()
        assert h["has_din"] is True
        assert h["has_distilled"] is True
        assert h["has_cohorts"] is True

        # Cohorts endpoint
        r_coh = client.get("/api/v1/cohorts?max_points=200")
        assert r_coh.status_code == 200
        coh = r_coh.json()
        assert coh["available"] is True
        assert coh["optimal_k"] >= 5
        assert len(coh["cohorts"]) == coh["optimal_k"]
        assert len(coh["points"]) > 0
        # Joint contrastive DeepSeek cohort naming must produce 100% unique names
        cohort_names = [c["cohort_name"] for c in coh["cohorts"]]
        assert len(set(cohort_names)) == len(cohort_names), f"Duplicate cohort names detected: {cohort_names}"

        # Pick a warm user with history for DIN attention check
        users = client.get("/api/v1/users?segment=warm&limit=5").json()["users"]
        uid = users[0]["user_id"]

        # Distilled local reranker mode (<100ms, zero LLM call)
        r_dist = client.post(
            "/api/v1/recommend",
            json={
                "user_id": uid,
                "top_k": 6,
                "use_llm_persona": True,
                "use_llm_rerank": True,
                "rerank_mode": "distilled",
                "ranking_model": "ensemble",
                "objective_mode": "gmv_balanced",
            },
        )
        assert r_dist.status_code == 200
        d = r_dist.json()
        assert d["rerank_mode_used"] == "distilled"
        assert len(d["items"]) == 6
        assert len(d["items"][0]["trace"]["din_attention_evidence"]) >= 1
        assert d["expected_aov"] > 0

        # A/B side-by-side comparison endpoint
        r_ab = client.post(
            "/api/v1/recommend/ab-compare",
            json={
                "user_id": uid,
                "top_k": 6,
                "strategy_a": {
                    "label": "No-LLM LightGBM",
                    "use_llm_persona": False,
                    "ranking_model": "lgbm",
                    "rerank_mode": "none",
                    "objective_mode": "precision",
                    "mmr_lambda": 0.72,
                },
                "strategy_b": {
                    "label": "DIN+LGBM Distilled",
                    "use_llm_persona": True,
                    "ranking_model": "ensemble",
                    "rerank_mode": "distilled",
                    "objective_mode": "gmv_balanced",
                    "mmr_lambda": 0.72,
                },
            },
        )
        assert r_ab.status_code == 200
        ab = r_ab.json()
        assert 0.0 <= ab["overlap_jaccard"] <= 1.0
        assert len(ab["result_a"]["items"]) == 6
        assert len(ab["result_b"]["items"]) == 6

        # Benchmarks include pareto report
        bm = client.get("/api/v1/benchmarks").json()
        assert "pareto" in bm
        assert "strategies" in bm["pareto"]


def test_stacking_meta_ranker_and_nan_safety() -> None:
    rng = np.random.default_rng(42)
    X_list, y_list = [], []
    for _ in range(20):
        lgbm = rng.uniform(0.1, 0.9, size=15)
        din = rng.uniform(0.1, 0.9, size=15)
        per = rng.uniform(0.1, 0.9, size=15)
        sas = rng.uniform(0.1, 0.9, size=15)
        tt = rng.uniform(0.1, 0.9, size=15)
        lgbm[0] = 0.99
        din[0] = 0.95
        X_list.append(StackingMetaRanker.build_meta_features(lgbm, din, per, sas, tt))
        y_list.append(np.array([1] + [0] * 14, dtype=np.int32))
    meta = StackingMetaRanker()
    weights = meta.fit(np.vstack(X_list), np.concatenate(y_list))
    assert abs(sum(weights.values()) - 1.0) < 1e-2

    # Ensure NaN inputs are defensively sanitized without crashing
    preds = meta.predict(
        np.array([0.8, np.nan, 0.2], dtype=np.float32),
        np.array([0.7, 0.5, 0.1], dtype=np.float32),
        np.array([0.6, 0.4, 0.2], dtype=np.float32),
        np.array([0.5, 0.3, 0.1], dtype=np.float32),
        np.array([0.4, 0.2, 0.1], dtype=np.float32),
    )
    assert np.all(np.isfinite(preds))
    assert preds[0] > preds[-1]


def test_domain_balanced_pool_breaks_echo_chamber() -> None:
    # 20 primary-domain items outscoring 10 secondary-domain items
    cands = [
        {"item_id": f"b_{i}", "domain": "All_Beauty", "ranking_score": 0.95 - i * 0.01}
        for i in range(20)
    ] + [
        {"item_id": f"h_{i}", "domain": "Health_and_Personal_Care", "ranking_score": 0.60 - i * 0.01}
        for i in range(10)
    ]
    balanced = select_domain_balanced_pool(cands, primary_domain="All_Beauty", pool_k=20, min_secondary=6)
    assert len(balanced) == 20
    sec_items = [c for c in balanced if c["domain"] == "Health_and_Personal_Care"]
    assert len(sec_items) == 6
    assert sec_items[0]["item_id"] == "h_0"
