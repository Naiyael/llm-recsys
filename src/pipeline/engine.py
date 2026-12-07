"""V2 Unified RecommendationEngine: Cross-Domain Retrieval, DIN+LGBM Multi-Objective Ranking, Distilled Reranker, Adaptive Router, A/B Diff & Cohorts."""

from __future__ import annotations

import html
import json
import re
import time
import uuid
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.core.config import AppConfig, get_config
from src.core.database import LocalDatabase
from src.core.llm_client import DeepSeekClient
from src.core.schemas import (
    ABCompareRequest,
    ABCompareResponse,
    CandidateTrace,
    ChatSteerRequest,
    ChatSteerResponse,
    DINAttentionEvidence,
    ExplicitUserProfile,
    FeedbackRequest,
    FeedbackResponse,
    ItemMetadata,
    LLMUserPersona,
    RecommendationItem,
    RecommendationRequest,
    RecommendationResponse,
    StageLatency,
)
from src.eval.metrics import intra_list_diversity
from src.features.explicit_profile import compute_explicit_user_profile
from src.llm.agent import ConversationalSteeringAgent
from src.llm.explainer import GroundedExplainer
from src.llm.persona import PersonaEngine
from src.llm.reranker import LLMListwiseReranker, apply_mmr_diversity
from src.models.ranking.din_ranker import DINRanker, apply_multi_objective_score, normalize_scores_minmax
from src.models.ranking.distilled_reranker import DistilledStudentReranker
from src.models.ranking.lgbm_ranker import LGBMRanker, extract_candidate_features
from src.models.ranking.stacking import StackingMetaRanker
from src.models.retrieval.baselines import ItemCFRetriever, PopularityRetriever


def select_domain_balanced_pool(
    candidates: list[dict[str, Any]],
    primary_domain: str,
    pool_k: int = 20,
    min_secondary: int = 6,
) -> list[dict[str, Any]]:
    """
    Guarantee cross-domain bridge candidates enter the Top-K rerank pool (breaking same-domain echo chamber).
    Preserves top-ranked items while reserving up to `min_secondary` slots for secondary-domain candidates.
    """
    if len(candidates) <= pool_k:
        return [dict(c) for c in candidates]
    primary_quota = max(1, pool_k - min_secondary)
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    sec_count = 0

    # First pass: take top primary_quota overall
    for c in candidates:
        if len(chosen) >= primary_quota:
            break
        chosen.append(dict(c))
        chosen_ids.add(str(c["item_id"]))
        if str(c.get("domain", "All_Beauty")) != primary_domain:
            sec_count += 1

    # Second pass: fill secondary domain quota from remaining highest-ranked secondary items
    if sec_count < min_secondary:
        for c in candidates:
            iid = str(c["item_id"])
            if iid in chosen_ids:
                continue
            if str(c.get("domain", "All_Beauty")) != primary_domain:
                chosen.append(dict(c))
                chosen_ids.add(iid)
                sec_count += 1
                if sec_count >= min_secondary or len(chosen) >= pool_k:
                    break

    # Third pass: backfill remaining slots by overall ranking score
    for c in candidates:
        if len(chosen) >= pool_k:
            break
        iid = str(c["item_id"])
        if iid not in chosen_ids:
            chosen.append(dict(c))
            chosen_ids.add(iid)

    chosen.sort(key=lambda x: float(x.get("ranking_score", 0.0)), reverse=True)
    return chosen
from src.models.retrieval.sasrec import SASRecRetriever
from src.models.retrieval.two_tower import TwoTowerRetriever
from src.models.retrieval.vector_index import SemanticVectorIndex
from src.pipeline.router import AdaptiveLLMRouter


class RecommendationEngine:
    """Loads V2 trained models and serves white-box, routed, multi-objective recommendations & cohort analytics."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or get_config()
        self.db = LocalDatabase(self.cfg.paths.sqlite_db)
        self.llm_client = DeepSeekClient(self.cfg, self.db)
        self.persona_engine = PersonaEngine(self.llm_client, self.db, self.cfg)
        self.reranker = LLMListwiseReranker(self.llm_client, self.cfg)
        self.explainer = GroundedExplainer(self.llm_client)
        self.steering_agent = ConversationalSteeringAgent(self.llm_client, self.db)
        self.router = AdaptiveLLMRouter(self.cfg)

        self.items_df: pd.DataFrame = pd.DataFrame()
        self.train_df: pd.DataFrame = pd.DataFrame()
        self.users_df: pd.DataFrame = pd.DataFrame()
        self.cohorts_df: pd.DataFrame = pd.DataFrame()
        self.cohort_insights: dict[str, Any] = {}
        self.items_lookup: dict[str, dict[str, Any]] = {}
        self.item_emb_lookup: dict[str, np.ndarray] = {}
        self.user_train_groups: dict[str, pd.DataFrame] = {}
        self.reference_ts: int = 0

        self.vector_index = SemanticVectorIndex(self.cfg)
        self.pop_retriever = PopularityRetriever()
        self.itemcf_retriever = ItemCFRetriever()
        self.two_tower = TwoTowerRetriever(self.cfg)
        self.sasrec = SASRecRetriever(self.cfg)
        self.ranker = LGBMRanker(self.cfg, include_persona_signal=True)
        self.din_ranker = DINRanker(self.cfg)
        self.stacking_meta = StackingMetaRanker()
        self.distilled_reranker = DistilledStudentReranker(self.cfg)

        self._has_din = False
        self._has_stacking = False
        self._has_distilled = False
        self._loaded = False

    def load(self) -> "RecommendationEngine":
        if self._loaded:
            return self
        p_dir = self.cfg.paths.processed_dir
        a_dir = self.cfg.paths.artifact_dir

        self.items_df = pd.read_parquet(p_dir / "items.parquet")
        self.train_df = pd.read_parquet(p_dir / "train.parquet")
        self.users_df = pd.read_parquet(p_dir / "users.parquet")
        self.items_lookup = self.items_df.set_index("item_id").to_dict(orient="index")
        for iid, meta in self.items_lookup.items():
            meta["item_id"] = iid
            meta.setdefault("domain", "All_Beauty")

        self.reference_ts = int(self.train_df["timestamp"].max()) if not self.train_df.empty else 0
        self.user_train_groups = {
            str(uid): grp.sort_values("timestamp").copy()
            for uid, grp in self.train_df.groupby("user_id", sort=False)
        }

        self.vector_index.load(self.cfg.paths.vector_dir)
        self.vector_index._get_model()  # Pre-warm embedding model on GPU
        assert self.vector_index.embeddings is not None
        self.item_emb_lookup = {
            iid: self.vector_index.embeddings[idx]
            for idx, iid in enumerate(self.vector_index.item_ids)
        }

        self.pop_retriever.load(a_dir / "popularity.pkl")
        self.itemcf_retriever.load(a_dir / "itemcf.pkl")
        self.two_tower.load(a_dir / "two_tower.pt")
        self.sasrec.load(a_dir / "sasrec.pt")
        self.ranker.load(a_dir / "lgbm_ranker.pkl")

        if (a_dir / "din_ranker.pt").exists():
            self.din_ranker.load(a_dir / "din_ranker.pt")
            self._has_din = True

        if (a_dir / "stacking_meta.pkl").exists():
            self.stacking_meta.load(a_dir / "stacking_meta.pkl")
            self._has_stacking = True

        if (a_dir / "distilled_reranker.pt").exists():
            self.distilled_reranker.load(a_dir / "distilled_reranker.pt")
            self._has_distilled = True

        if (p_dir / "user_cohorts.parquet").exists():
            self.cohorts_df = pd.read_parquet(p_dir / "user_cohorts.parquet")
        if (p_dir / "cohort_insights.json").exists():
            self.cohort_insights = json.loads((p_dir / "cohort_insights.json").read_text(encoding="utf-8"))

        self._loaded = True
        return self

    def _get_live_feedback_sets(self, user_id: str) -> tuple[list[str], set[str], list[dict[str, Any]]]:
        fb = self.db.get_user_feedback(user_id, limit=50)
        pos_items: list[str] = []
        disliked: set[str] = set()
        for row in reversed(fb):
            iid = str(row["item_id"])
            act = str(row["action"])
            if act in ("click", "favorite", "purchase"):
                if iid not in pos_items:
                    pos_items.append(iid)
            elif act in ("dislike", "skip"):
                disliked.add(iid)
        return pos_items, disliked, fb

    def _build_effective_history(self, user_id: str) -> tuple[pd.DataFrame, list[str], set[str], list[str]]:
        base_df = self.user_train_groups.get(user_id, self.train_df.iloc[0:0].copy())
        pos_extra, disliked, _ = self._get_live_feedback_sets(user_id)
        hist_ids = [str(x) for x in base_df["item_id"].tolist()] + pos_extra
        return base_df, hist_ids, disliked, pos_extra

    def _compute_history_vectors(self, hist_ids: list[str]) -> tuple[np.ndarray | None, np.ndarray | None]:
        vecs = [self.item_emb_lookup[iid] for iid in hist_ids if iid in self.item_emb_lookup]
        if not vecs:
            return None, None
        mean_v = np.mean(vecs, axis=0).astype(np.float32)
        n = np.linalg.norm(mean_v)
        if n > 0:
            mean_v = mean_v / n
        return mean_v, vecs[-1]

    def get_explicit_profile(self, user_id: str) -> ExplicitUserProfile:
        base_df = self.user_train_groups.get(user_id, self.train_df.iloc[0:0].copy())
        return compute_explicit_user_profile(user_id, base_df, self.items_lookup, reference_ts=self.reference_ts)

    def get_or_build_persona(self, user_id: str, force_refresh: bool = False, allow_live_llm: bool = True) -> LLMUserPersona:
        base_df = self.user_train_groups.get(user_id, self.train_df.iloc[0:0].copy())
        persona, _ = self.persona_engine.build_or_get_persona(
            user_id=user_id,
            events_df=base_df,
            items_lookup=self.items_lookup,
            force_refresh=force_refresh,
            allow_live_llm=allow_live_llm,
        )
        return persona

    def multi_channel_retrieve(
        self,
        user_id: str,
        segment: str,
        hist_ids: list[str],
        exclude_ids: set[str],
        pos_extra: list[str],
        persona: LLMUserPersona | None = None,
        use_llm_persona: bool = True,
        query_override: str | None = None,
        max_price_usd: float | None = None,
        avoid_keywords: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], np.ndarray | None]:
        top_k_ch = self.cfg.retrieval.top_k_per_channel
        weights = self.cfg.retrieval.channel_weights.get(segment, self.cfg.retrieval.channel_weights["warm"])

        channel_results: dict[str, list[tuple[str, float]]] = {}
        channel_results["two_tower"] = self.two_tower.retrieve(
            user_id, top_k=top_k_ch, exclude_ids=exclude_ids, extra_item_ids=pos_extra or None
        )
        channel_results["sasrec"] = self.sasrec.retrieve_from_history(hist_ids, top_k=top_k_ch, exclude_ids=exclude_ids)
        channel_results["itemcf"] = self.itemcf_retriever.retrieve_from_history(hist_ids, top_k=top_k_ch, exclude_ids=exclude_ids)
        channel_results["popularity"] = self.pop_retriever.retrieve(top_k=top_k_ch, exclude_ids=exclude_ids)

        persona_vec: np.ndarray | None = None
        if use_llm_persona and persona is not None:
            persona_vec = self.persona_engine.encode_persona_vector(persona, self.vector_index, hist_item_ids=hist_ids)
            channel_results["llm_persona"] = self.vector_index.search_by_vector(
                persona_vec, top_k=top_k_ch, exclude_ids=exclude_ids
            )
        else:
            channel_results["llm_persona"] = []

        # Dedicated Cross-Domain Bridge Channel: break same-domain semantic echo chamber
        # Determine user's most recent / dominant domain and retrieve semantically relevant items from secondary domain
        hist_domains = [str(self.items_lookup[iid].get("domain", "All_Beauty")) for iid in hist_ids if iid in self.items_lookup]
        primary_dom = hist_domains[-1] if hist_domains else "All_Beauty"
        all_doms = self.cfg.dataset.categories or ["All_Beauty", "Health_and_Personal_Care"]
        secondary_doms = [d for d in all_doms if d != primary_dom]
        bridge_vec = persona_vec
        if bridge_vec is None:
            h_mean, _ = self._compute_history_vectors(hist_ids)
            bridge_vec = h_mean
        if secondary_doms and bridge_vec is not None:
            channel_results["cross_domain_bridge"] = self.vector_index.search_by_vector(
                bridge_vec, top_k=30, exclude_ids=exclude_ids, domain_filter=secondary_doms[0]
            )
        else:
            channel_results["cross_domain_bridge"] = []

        if query_override:
            channel_results["steer_query"] = self.vector_index.search_by_text(
                query_override, top_k=top_k_ch, exclude_ids=exclude_ids
            )

        merged: dict[str, dict[str, Any]] = {}
        channel_counts: Counter[str] = Counter()

        for ch_name, pairs in channel_results.items():
            if ch_name == "steer_query":
                w = 0.55
            elif ch_name == "cross_domain_bridge":
                w = 0.24
            else:
                w = float(weights.get(ch_name, 0.1))
            for iid, sc in pairs:
                meta = self.items_lookup.get(iid)
                if not meta:
                    continue
                if max_price_usd is not None and float(meta["price"]) > max_price_usd * 1.15:
                    continue
                if avoid_keywords:
                    blob = f"{meta['title']} {meta['category']} {meta.get('features_text', '')}".lower()
                    if any(ak.lower() in blob for ak in avoid_keywords if ak):
                        continue

                if iid not in merged:
                    merged[iid] = {
                        **meta,
                        "channels": [],
                        "channel_scores": {},
                        "merged_retrieval_score": 0.0,
                    }
                if ch_name not in merged[iid]["channels"]:
                    merged[iid]["channels"].append(ch_name)
                    channel_counts[ch_name] += 1
                merged[iid]["channel_scores"][ch_name] = round(float(sc), 4)
                merged[iid]["merged_retrieval_score"] += w * float(sc)

        cand_list = sorted(merged.values(), key=lambda x: x["merged_retrieval_score"], reverse=True)
        cand_list = cand_list[: self.cfg.retrieval.merged_top_k]

        cand_ids = [str(c["item_id"]) for c in cand_list]
        tt_all = self.two_tower.score_pairs(user_id, cand_ids, extra_item_ids=pos_extra or None)
        sas_all = self.sasrec.score_candidates(hist_ids, cand_ids)
        icf_all = self.itemcf_retriever.score_candidates(hist_ids, cand_ids)
        for rank_i, c in enumerate(cand_list, start=1):
            iid = str(c["item_id"])
            c["retrieval_rank"] = rank_i
            c["channel_scores"]["two_tower"] = round(tt_all.get(iid, 0.5), 4)
            c["channel_scores"]["sasrec"] = round(sas_all.get(iid, 0.5), 4)
            c["channel_scores"]["itemcf"] = round(icf_all.get(iid, 0.0), 4)
            c["channel_scores"]["popularity"] = round(float(self.pop_retriever.item_pop_prob.get(iid, 0.0)) * 200.0, 4)

        return cand_list, dict(channel_counts), persona_vec

    def _resolve_rerank_mode(self, req: RecommendationRequest) -> str:
        if req.rerank_mode != "auto":
            return req.rerank_mode
        if not req.use_llm_rerank:
            return "none"
        return "adaptive" if self._has_distilled else "deepseek"

    def recommend(
        self,
        req: RecommendationRequest,
        max_price_usd: float | None = None,
        avoid_keywords: list[str] | None = None,
    ) -> RecommendationResponse:
        self.load()
        t_total = time.perf_counter()
        user_id = req.user_id

        _, hist_ids, disliked, pos_extra = self._build_effective_history(user_id)
        explicit_prof = self.get_explicit_profile(user_id)
        persona = self.get_or_build_persona(user_id, allow_live_llm=req.use_llm_persona)
        exclude_ids = set(hist_ids) | disliked

        # Stage 1: Multi-Channel Cross-Domain Retrieval
        t0 = time.perf_counter()
        candidates, ch_counts, persona_vec = self.multi_channel_retrieve(
            user_id=user_id,
            segment=explicit_prof.segment,
            hist_ids=hist_ids,
            exclude_ids=exclude_ids,
            pos_extra=pos_extra,
            persona=persona if req.use_llm_persona else None,
            use_llm_persona=req.use_llm_persona,
            query_override=req.query_override,
            max_price_usd=max_price_usd,
            avoid_keywords=avoid_keywords,
        )
        if not candidates and (max_price_usd is not None or avoid_keywords):
            candidates, ch_counts, persona_vec = self.multi_channel_retrieve(
                user_id=user_id,
                segment=explicit_prof.segment,
                hist_ids=hist_ids,
                exclude_ids=exclude_ids,
                pos_extra=pos_extra,
                persona=persona if req.use_llm_persona else None,
                use_llm_persona=req.use_llm_persona,
                query_override=req.query_override,
            )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: DIN Target Attention + LightGBM Precision Ranking + Multi-Objective Scoring
        t1 = time.perf_counter()
        hist_vec, last_vec = self._compute_history_vectors(hist_ids)
        X = extract_candidate_features(
            user_profile=explicit_prof,
            candidates=candidates,
            items_lookup=self.items_lookup,
            item_emb_lookup=self.item_emb_lookup,
            user_hist_vec=hist_vec,
            last_item_vec=last_vec,
            persona_vec=persona_vec if req.use_llm_persona else None,
            include_persona_signal=req.use_llm_persona,
        )
        lgbm_scores, shap_contribs = self.ranker.score_and_explain(X)

        cand_ids = [str(c["item_id"]) for c in candidates]
        if self._has_din:
            din_scores, pred_ratings, din_attn_lists = self.din_ranker.score_and_attend(hist_ids, cand_ids, top_k_evidence=3)
        else:
            din_scores = lgbm_scores.copy()
            pred_ratings = np.array([float(c.get("average_rating", 4.2)) for c in candidates], dtype=np.float32)
            din_attn_lists = [[] for _ in candidates]

        w_lgbm = self.cfg.ranking.din.ensemble_lgbm_weight
        mo_preset = self.cfg.ranking.multi_objective.get(req.objective_mode)
        beta_q = mo_preset.beta_quality if mo_preset else 0.0
        beta_g = mo_preset.beta_gmv if mo_preset else 0.0

        ranking_model_used = req.ranking_model if (self._has_din or req.ranking_model == "lgbm") else "lgbm"
        lgbm_norm = normalize_scores_minmax(lgbm_scores)
        din_norm = normalize_scores_minmax(din_scores)
        if self._has_stacking and ranking_model_used == "ensemble":
            p_sims_arr = X[:, 4]  # persona_sem_sim
            sas_arr = X[:, 1]
            tt_arr = X[:, 0]
            ens_norm = self.stacking_meta.predict(lgbm_scores, din_scores, p_sims_arr, sas_arr, tt_arr)
        else:
            ens_norm = w_lgbm * lgbm_norm + (1.0 - w_lgbm) * din_norm

        for i, c in enumerate(candidates):
            s_lgbm = float(lgbm_scores[i])
            s_din = float(din_scores[i])
            p_rat = float(pred_ratings[i])
            if ranking_model_used == "lgbm":
                rel_score = float(lgbm_norm[i])
            elif ranking_model_used == "din":
                rel_score = float(din_norm[i])
            else:
                rel_score = float(ens_norm[i])

            if req.query_override and "steer_query" in c["channel_scores"]:
                rel_score = 0.55 * rel_score + 0.45 * float(c["channel_scores"]["steer_query"])

            mo_score = apply_multi_objective_score(
                rel_score=rel_score,
                pred_rating=p_rat,
                price=float(c.get("price", 20.0)),
                beta_quality=beta_q,
                beta_gmv=beta_g,
            )
            c["lgbm_score"] = round(s_lgbm, 5)
            c["din_score"] = round(s_din, 5)
            c["pred_rating"] = round(p_rat, 2)
            c["ranking_score"] = round(mo_score, 5)
            c["top_feature_contributions"] = shap_contribs[i]

            attn_ev = []
            for h_iid, aw in din_attn_lists[i]:
                h_meta = self.items_lookup.get(h_iid)
                if h_meta:
                    attn_ev.append(
                        {
                            "item_id": h_iid,
                            "title": str(h_meta["title"])[:64],
                            "category": str(h_meta["category"]),
                            "attention_weight": round(float(aw), 4),
                        }
                    )
            c["din_attention_evidence"] = attn_ev

        candidates.sort(key=lambda x: x["ranking_score"], reverse=True)
        for idx, c in enumerate(candidates, start=1):
            c["ranking_rank"] = idx
        ranking_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Domain-Balanced Pool + Adaptive Routing + Distilled Student / Live DeepSeek / MMR Reranking
        t2 = time.perf_counter()
        primary_dom = next(iter((explicit_prof.domain_distribution or {}).keys()), "All_Beauty")
        balanced_candidates = select_domain_balanced_pool(
            candidates,
            primary_domain=primary_dom,
            pool_k=max(req.top_k + 6, self.cfg.llm.rerank_candidate_k),
            min_secondary=6 if (explicit_prof.is_multi_domain or not req.query_override) else 3,
        )
        requested_mode = self._resolve_rerank_mode(req)
        top_domains = {str(c.get("domain", "All_Beauty")) for c in balanced_candidates[:12]}
        is_cross_dom_mix = len(top_domains) >= 2

        route_decision = ""
        route_reason = ""
        rerank_mode_used = requested_mode
        llm_applied = False
        fallback_triggered = False
        fallback_reason: str | None = None
        llm_meta = None

        if requested_mode == "adaptive":
            rd = self.router.decide(
                profile=explicit_prof,
                ranking_scores=[float(c["ranking_score"]) for c in balanced_candidates[:10]],
                is_cross_domain_candidate_mix=is_cross_dom_mix,
                deepseek_available=self.llm_client.is_configured,
                student_available=self._has_distilled,
                has_query_override=bool(req.query_override),
            )
            route_decision = rd.target
            route_reason = rd.reason
            effective_mode = rd.target
        else:
            effective_mode = requested_mode
            route_decision = effective_mode
            route_reason = {
                "none": "手动指定：跳过重排，仅 LightGBM/DIN + MMR 多样性重塑",
                "distilled": "手动指定：本地知识蒸馏学生重排器（<25ms，零 Token 成本）",
                "deepseek": "手动指定：全量 DeepSeek 列表级重排（Teacher）",
            }.get(effective_mode, effective_mode)

        if effective_mode == "deepseek":
            reranked, llm_applied, fallback_triggered, fallback_reason, llm_meta = self.reranker.rerank(
                persona=persona,
                candidates=balanced_candidates,
                vector_index=self.vector_index,
                top_k=req.top_k,
                mmr_lambda=req.mmr_lambda,
                use_llm=True,
                query_override=req.query_override,
            )
            rerank_mode_used = "deepseek" if llm_applied else "mmr_fallback"
        elif effective_mode == "distilled" and self._has_distilled:
            student_ranked = self.distilled_reranker.rerank(
                candidates=balanced_candidates,
                item_emb_lookup=self.item_emb_lookup,
                user_hist_vec=hist_vec,
                persona_vec=persona_vec if req.use_llm_persona else None,
                user_avg_price=explicit_prof.avg_price,
                is_cold_start=(explicit_prof.segment == "cold_start"),
                is_multi_domain=explicit_prof.is_multi_domain,
                top_k=max(req.top_k + 4, 14),
            )
            reranked = apply_mmr_diversity(
                student_ranked, self.vector_index, top_k=req.top_k, mmr_lambda=req.mmr_lambda, score_key="rerank_score"
            )
            for c in reranked:
                exp, tags = self.reranker._heuristic_explanation(c, persona, c.get("channels", []), req.query_override)
                c["explanation"] = exp
                c["evidence_tags"] = ["蒸馏小模型重排"] + tags[:2]
            rerank_mode_used = "distilled"
        else:
            reranked, llm_applied, fallback_triggered, fallback_reason, llm_meta = self.reranker.rerank(
                persona=persona,
                candidates=balanced_candidates,
                vector_index=self.vector_index,
                top_k=req.top_k,
                mmr_lambda=req.mmr_lambda,
                use_llm=False,
                query_override=req.query_override,
            )
            rerank_mode_used = "mmr"
        rerank_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 4: Assemble White-Box Response
        rec_items: list[RecommendationItem] = []
        for f_rank, c in enumerate(reranked, start=1):
            r_rank = int(c.get("ranking_rank", f_rank))
            subcats = c.get("subcategories")
            if isinstance(subcats, np.ndarray):
                subcats = subcats.tolist()
            item_obj = ItemMetadata(
                item_id=str(c["item_id"]),
                title=str(c["title"]),
                brand=str(c["brand"]),
                domain=str(c.get("domain", "All_Beauty")),
                category=str(c["category"]),
                subcategories=list(subcats) if isinstance(subcats, (list, tuple)) else [str(c["category"])],
                price=float(c["price"]),
                price_tier=str(c["price_tier"]),  # type: ignore[arg-type]
                average_rating=float(c["average_rating"]),
                rating_number=int(c["rating_number"]),
                description=str(c.get("description", "")),
                features_text=str(c.get("features_text", "")),
                image_url=str(c.get("image_url", "")),
                semantic_text=str(c.get("semantic_text", "")),
            )
            trace = CandidateTrace(
                item_id=item_obj.item_id,
                channels=list(c.get("channels", [])),
                channel_scores={k: float(v) for k, v in (c.get("channel_scores") or {}).items()},
                merged_retrieval_score=round(float(c.get("merged_retrieval_score", 0.0)), 4),
                retrieval_rank=int(c.get("retrieval_rank", f_rank)),
                lgbm_score=round(float(c.get("lgbm_score", c.get("ranking_score", 0.0))), 4),
                din_score=round(float(c.get("din_score", 0.5)), 4),
                pred_rating=round(float(c.get("pred_rating", item_obj.average_rating)), 2),
                ranking_score=round(float(c.get("ranking_score", 0.0)), 4),
                ranking_rank=r_rank,
                rerank_score=round(float(c.get("rerank_score", c.get("ranking_score", 0.0))), 4),
                final_rank=f_rank,
                rank_delta=r_rank - f_rank,
                top_feature_contributions=dict(c.get("top_feature_contributions") or {}),
                din_attention_evidence=[
                    DINAttentionEvidence(**ev) for ev in (c.get("din_attention_evidence") or [])
                ],
            )
            rec_items.append(
                RecommendationItem(
                    item=item_obj,
                    final_rank=f_rank,
                    final_score=trace.rerank_score,
                    explanation=str(c.get("explanation", "")) if req.generate_explanations else "",
                    evidence_tags=list(c.get("evidence_tags") or []),
                    trace=trace,
                )
            )

        rec_ids = [x.item.item_id for x in rec_items]
        expected_aov = round(float(np.mean([x.item.price for x in rec_items])) if rec_items else 0.0, 2)
        list_ild = round(intra_list_diversity(rec_ids, self.item_emb_lookup, k=len(rec_ids)), 4)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        token_usage: dict[str, Any] = {}
        if llm_meta is not None:
            token_usage = {
                "model": llm_meta.model,
                "cached": llm_meta.cached,
                "prompt_tokens": llm_meta.prompt_tokens,
                "completion_tokens": llm_meta.completion_tokens,
                "estimated_cost_usd": round(llm_meta.estimated_cost_usd, 6),
            }

        return RecommendationResponse(
            request_id=uuid.uuid4().hex[:12],
            user_id=user_id,
            user_segment=explicit_prof.segment,
            items=rec_items,
            channel_contribution_counts=ch_counts,
            llm_rerank_applied=llm_applied,
            rerank_mode_used=rerank_mode_used,
            ranking_model_used=ranking_model_used,
            objective_mode_used=req.objective_mode,
            route_decision=route_decision,
            route_reason=route_reason,
            expected_aov=expected_aov,
            list_ild=list_ild,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            latency=StageLatency(
                retrieval_ms=round(retrieval_ms, 2),
                ranking_ms=round(ranking_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                explanation_ms=0.0,
                total_ms=round(total_ms, 2),
            ),
            token_usage=token_usage,
        )

    def compare_ab(self, req: ABCompareRequest) -> ABCompareResponse:
        """Run two distinct personalization strategies side-by-side on the same user and compute diff telemetry."""
        self.load()
        req_a = RecommendationRequest(
            user_id=req.user_id,
            top_k=req.top_k,
            use_llm_persona=req.strategy_a.use_llm_persona,
            use_llm_rerank=(req.strategy_a.rerank_mode != "none"),
            rerank_mode=req.strategy_a.rerank_mode,
            ranking_model=req.strategy_a.ranking_model,
            objective_mode=req.strategy_a.objective_mode,
            mmr_lambda=req.strategy_a.mmr_lambda,
            generate_explanations=True,
        )
        req_b = RecommendationRequest(
            user_id=req.user_id,
            top_k=req.top_k,
            use_llm_persona=req.strategy_b.use_llm_persona,
            use_llm_rerank=(req.strategy_b.rerank_mode != "none"),
            rerank_mode=req.strategy_b.rerank_mode,
            ranking_model=req.strategy_b.ranking_model,
            objective_mode=req.strategy_b.objective_mode,
            mmr_lambda=req.strategy_b.mmr_lambda,
            generate_explanations=True,
        )
        res_a = self.recommend(req_a)
        res_b = self.recommend(req_b)

        set_a = {x.item.item_id for x in res_a.items}
        set_b = {x.item.item_id for x in res_b.items}
        shared = sorted(set_a & set_b)
        union_n = max(1, len(set_a | set_b))

        return ABCompareResponse(
            user_id=req.user_id,
            label_a=req.strategy_a.label,
            label_b=req.strategy_b.label,
            result_a=res_a,
            result_b=res_b,
            overlap_jaccard=round(len(shared) / union_n, 4),
            shared_item_ids=shared,
            aov_delta_usd=round(res_b.expected_aov - res_a.expected_aov, 2),
            ild_delta=round(res_b.list_ild - res_a.list_ild, 4),
            latency_delta_ms=round(res_b.latency.total_ms - res_a.latency.total_ms, 2),
        )

    def get_cohorts_view(self, max_points: int | None = None) -> dict[str, Any]:
        self.load()
        if self.cohorts_df.empty or not self.cohort_insights:
            return {"available": False, "cohorts": [], "points": []}

        cap = max_points or self.cfg.cohorts.scatter_max_points
        df = self.cohorts_df
        if len(df) > cap:
            df = df.sample(n=cap, random_state=self.cfg.seed)

        points = [
            {
                "user_id": str(r.user_id),
                "cohort_id": int(r.cohort_id),
                "x": float(r.x),
                "y": float(r.y),
                "segment": str(r.segment),
                "interaction_count": int(r.interaction_count),
                "avg_price": round(float(r.avg_price), 2),
                "top_category": str(r.top_category),
                "is_multi_domain": bool(r.is_multi_domain),
                "churn_risk": float(r.churn_risk),
            }
            for r in df.itertuples(index=False)
        ]
        return {
            "available": True,
            **self.cohort_insights,
            "points": points,
        }

    def submit_feedback(self, user_id: str, req: FeedbackRequest) -> FeedbackResponse:
        self.load()
        self.db.add_feedback(user_id, req.item_id, req.action, req.note)
        meta = self.items_lookup.get(req.item_id)
        if not meta:
            return FeedbackResponse(
                status="recorded_without_persona_update",
                user_id=user_id,
                item_id=req.item_id,
                action=req.action,
                persona_updated=False,
            )
        current_persona = self.get_or_build_persona(user_id, allow_live_llm=False)
        updated, ver = self.persona_engine.update_persona_with_feedback(
            user_id=user_id,
            current_persona=current_persona,
            item_meta=meta,
            action=req.action,
            note=req.note,
        )
        return FeedbackResponse(
            status="ok",
            user_id=user_id,
            item_id=req.item_id,
            action=req.action,
            persona_updated=True,
            new_persona_version=ver,
            updated_persona=updated,
        )

    def chat_steer(self, user_id: str, req: ChatSteerRequest) -> ChatSteerResponse:
        self.load()
        current_persona = self.get_or_build_persona(user_id, allow_live_llm=True)
        reply, extracted, diff, updated_persona = self.steering_agent.steer(
            user_id=user_id,
            message=req.message,
            current_persona=current_persona,
            persist_to_persona=req.persist_to_persona,
        )
        eng_query = str(extracted.get("english_search_query") or req.message)
        max_price = extracted.get("max_price_usd")
        avoid_kw = extracted.get("avoid_keywords") or []

        rec_req = RecommendationRequest(
            user_id=user_id,
            top_k=req.top_k,
            use_llm_persona=True,
            use_llm_rerank=True,
            rerank_mode="deepseek",
            generate_explanations=True,
            query_override=eng_query,
        )
        recs = self.recommend(
            rec_req,
            max_price_usd=float(max_price) if max_price is not None else None,
            avoid_keywords=[str(x) for x in avoid_kw] if avoid_kw else None,
        )
        return ChatSteerResponse(
            user_id=user_id,
            assistant_reply=reply,
            extracted_intent=extracted,
            persona_diff=diff,
            updated_persona=updated_persona,
            recommendations=recs,
        )

    def list_sample_users(self, limit: int = 40) -> list[dict[str, Any]]:
        self.load()
        has_multi = "is_multi_domain" in self.users_df.columns
        warm = self.users_df[self.users_df["user_segment"] == "warm"]
        cold = self.users_df[self.users_df["user_segment"] == "cold_start"]

        if has_multi:
            warm = warm.sort_values(["is_multi_domain", "train_interactions"], ascending=[False, False])
            cold = cold.sort_values(["is_multi_domain", "train_interactions"], ascending=[False, True])
        else:
            warm = warm.sort_values("train_interactions", ascending=False)
            cold = cold.sort_values("train_interactions", ascending=True)

        selected_rows: list[pd.Series] = []
        n_warm = min(len(warm), int(limit * 0.65))
        n_cold = min(len(cold), limit - n_warm)
        if n_warm > 0:
            step = max(1, min(6, len(warm) // max(1, n_warm)))
            selected_rows.extend([warm.iloc[i] for i in range(0, min(len(warm), step * n_warm), step)][:n_warm])
        if n_cold > 0:
            step = max(1, min(6, len(cold) // max(1, n_cold)))
            selected_rows.extend([cold.iloc[i] for i in range(0, min(len(cold), step * n_cold), step)][:n_cold])

        cohort_map = (
            self.cohorts_df.set_index("user_id")["cohort_id"].to_dict()
            if not self.cohorts_df.empty
            else {}
        )

        out: list[dict[str, Any]] = []
        for row in selected_rows:
            uid = str(row["user_id"])
            prof = self.get_explicit_profile(uid)
            top_cat = next(iter(prof.category_distribution.keys()), "Beauty Essentials")
            cached_p = self.db.get_latest_persona(uid)
            archetype = cached_p["persona"].get("persona_title", "") if cached_p else ""
            out.append(
                {
                    "user_id": uid,
                    "segment": prof.segment,
                    "interaction_count": prof.interaction_count,
                    "avg_price": prof.avg_price,
                    "avg_rating": prof.avg_rating,
                    "top_category": top_cat,
                    "is_multi_domain": prof.is_multi_domain,
                    "cohort_id": int(cohort_map[uid]) if uid in cohort_map else None,
                    "interest_drift_score": prof.interest_drift_score,
                    "exploration_entropy": prof.exploration_entropy,
                    "persona_title": archetype,
                }
            )
        return out

    def get_user_full_profile(self, user_id: str, force_refresh_persona: bool = False) -> dict[str, Any]:
        self.load()
        explicit = self.get_explicit_profile(user_id)
        persona = self.get_or_build_persona(user_id, force_refresh=force_refresh_persona, allow_live_llm=True)
        history_versions = self.db.get_persona_history(user_id, limit=8)
        live_feedback = self.db.get_user_feedback(user_id, limit=30)
        chat_hist = self.db.get_chat_history(user_id, limit=30)

        base_df = self.user_train_groups.get(user_id, self.train_df.iloc[0:0].copy()).sort_values("timestamp", ascending=False)
        timeline: list[dict[str, Any]] = []
        for r in base_df.head(20).itertuples(index=False):
            meta = self.items_lookup.get(str(r.item_id), {})
            timeline.append(
                {
                    "item_id": str(r.item_id),
                    "title": str(meta.get("title", r.item_id)),
                    "domain": str(meta.get("domain", "All_Beauty")),
                    "category": str(meta.get("category", "Beauty Essentials")),
                    "brand": str(meta.get("brand", "Unknown")),
                    "price": float(meta.get("price", 0.0)),
                    "image_url": str(meta.get("image_url", "")),
                    "rating": float(r.rating),
                    "timestamp": int(r.timestamp),
                    "review_title": html.unescape(str(getattr(r, "review_title", "") or "")),
                    "review_text": re.sub(r"<br\s*/?>", " ", html.unescape(str(getattr(r, "review_text", "") or ""))).strip(),
                }
            )

        return {
            "user_id": user_id,
            "explicit_profile": explicit.model_dump(),
            "llm_persona": persona.model_dump(),
            "persona_versions": history_versions,
            "interaction_timeline": timeline,
            "live_feedback": live_feedback,
            "chat_history": chat_hist,
            "deepseek_configured": self.llm_client.is_configured,
        }
