"""Phase 4 integration tests: recommendation funnel, feedback loop, chat steering, fallback, and benchmarks."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_full_api_lifecycle() -> None:
    with TestClient(app) as client:
        # 1. Health & dataset check
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["models_loaded"] is True

        # 2. Sample users list (both warm & cold_start)
        r_users = client.get("/api/v1/users?limit=12")
        assert r_users.status_code == 200
        users = r_users.json()["users"]
        assert len(users) >= 2
        sample_uid = users[0]["user_id"]

        # 3. Full user profile (explicit + LLM/fallback persona + timeline)
        r_prof = client.get(f"/api/v1/users/{sample_uid}/profile")
        assert r_prof.status_code == 200
        prof = r_prof.json()
        assert prof["explicit_profile"]["user_id"] == sample_uid
        assert len(prof["explicit_profile"]["radar_dimensions"]) == 6
        assert len(prof["llm_persona"]["persona_summary"]) > 10

        # 4. Precision recommendation funnel (Fast LightGBM mode -> < 200ms)
        r_rec = client.post(
            "/api/v1/recommend",
            json={
                "user_id": sample_uid,
                "top_k": 8,
                "use_llm_persona": True,
                "use_llm_rerank": False,
                "mmr_lambda": 0.72,
            },
        )
        assert r_rec.status_code == 200
        rec = r_rec.json()
        assert len(rec["items"]) == 8
        assert rec["latency"]["total_ms"] >= 0
        # Ensure zero duplicate items and non-empty TreeSHAP feature contributions
        item_ids = [x["item"]["item_id"] for x in rec["items"]]
        assert len(item_ids) == len(set(item_ids))
        assert len(rec["items"][0]["trace"]["top_feature_contributions"]) >= 1

        # 5. Live feedback -> incremental persona version bump & dislike filtering
        target_iid = item_ids[0]
        r_fb = client.post(
            f"/api/v1/users/{sample_uid}/feedback",
            json={"item_id": target_iid, "action": "dislike", "note": "香味太浓"},
        )
        assert r_fb.status_code == 200
        fb = r_fb.json()
        assert fb["persona_updated"] is True
        assert fb["new_persona_version"] >= 2

        # Disliked item should no longer appear in fresh recommendations
        r_rec2 = client.post(
            "/api/v1/recommend",
            json={"user_id": sample_uid, "top_k": 8, "use_llm_persona": True, "use_llm_rerank": False},
        )
        assert r_rec2.status_code == 200
        item_ids_2 = [x["item"]["item_id"] for x in r_rec2.json()["items"]]
        assert target_iid not in item_ids_2

        # Cleanup test feedback
        r_clr = client.delete(f"/api/v1/users/{sample_uid}/feedback")
        assert r_clr.status_code == 200

        # 6. Conversational steering agent
        r_steer = client.post(
            f"/api/v1/users/{sample_uid}/chat-steer",
            json={"message": "最近想找适合敏感肌的平价保湿精华，预算25美元以内", "persist_to_persona": False, "top_k": 6},
        )
        assert r_steer.status_code == 200
        steer = r_steer.json()
        assert len(steer["assistant_reply"]) > 10
        assert len(steer["recommendations"]["items"]) >= 1

        # 7. Benchmarks & LLM-as-a-Judge
        r_bm = client.get("/api/v1/benchmarks")
        assert r_bm.status_code == 200
        bm = r_bm.json()
        assert "models" in bm["ablation"]
        assert "Hybrid LightGBM (+Persona)" in bm["ablation"]["models"]
        assert "DIN + LightGBM Ensemble" in bm["ablation"]["models"]

        r_j = client.post(
            "/api/v1/eval/judge",
            json={
                "user_id": sample_uid,
                "item_id": rec["items"][1]["item"]["item_id"],
                "explanation": rec["items"][1]["explanation"],
            },
        )
        assert r_j.status_code == 200
        assert 1.0 <= r_j.json()["faithfulness"] <= 5.0
