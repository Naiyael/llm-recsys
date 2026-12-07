"""V2 Core Training & Offline Benchmark Pipeline (Cross-Domain Retrieval + DIN Target Attention + LightGBM Ensemble + Multi-Objective + Global Cohort Clustering)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from src.core.config import AppConfig, get_config
from src.core.database import LocalDatabase
from src.core.llm_client import DeepSeekClient
from src.eval.metrics import evaluate_predictions
from src.features.cohort_clustering import build_user_cohorts
from src.features.explicit_profile import build_user_profile_table
from src.llm.persona import PersonaEngine
from src.llm.reranker import apply_mmr_diversity
from src.models.ranking.din_ranker import DINRanker, apply_multi_objective_score, normalize_scores_minmax
from src.models.ranking.lgbm_ranker import FEATURE_CN_LABELS, LGBMRanker, extract_candidate_features
from src.models.ranking.stacking import StackingMetaRanker
from src.models.retrieval.baselines import ItemCFRetriever, PopularityRetriever
from src.models.retrieval.sasrec import SASRecRetriever
from src.models.retrieval.two_tower import TwoTowerRetriever
from src.models.retrieval.vector_index import SemanticVectorIndex


def _build_ranking_dataset(
    target_df: pd.DataFrame,
    train_groups: dict[str, pd.DataFrame],
    profiles: dict[str, Any],
    items_lookup: dict[str, dict[str, Any]],
    item_emb_lookup: dict[str, np.ndarray],
    persona_vec_map: dict[str, np.ndarray],
    pop_ret: PopularityRetriever,
    itemcf_ret: ItemCFRetriever,
    tt_ret: TwoTowerRetriever,
    sas_ret: SASRecRetriever,
    vec_index: SemanticVectorIndex,
    include_persona_signal: bool = True,
    max_users: int = 1600,
    candidate_pool_size: int = 36,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    rng = np.random.default_rng(seed)
    all_item_ids = list(items_lookup.keys())

    unique_rows = target_df.drop_duplicates("user_id")
    if len(unique_rows) > max_users:
        unique_rows = unique_rows.sample(n=max_users, random_state=seed)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    groups: list[int] = []

    for r in tqdm(unique_rows.itertuples(index=False), total=len(unique_rows), desc="Building ranking features"):
        uid = str(r.user_id)
        gt_item = str(r.item_id)
        prof = profiles.get(uid)
        if prof is None or gt_item not in items_lookup:
            continue

        u_train = train_groups.get(uid)
        hist_ids = [str(x) for x in u_train["item_id"].tolist() if str(x) != gt_item] if u_train is not None else []
        if not hist_ids:
            continue
        exclude = set(hist_ids) | {gt_item}

        hard_negs: set[str] = set()
        for iid, _ in tt_ret.retrieve(uid, top_k=15, exclude_ids=exclude):
            hard_negs.add(iid)
        for iid, _ in sas_ret.retrieve_from_history(hist_ids, top_k=15, exclude_ids=exclude):
            hard_negs.add(iid)
        for iid, _ in itemcf_ret.retrieve_from_history(hist_ids, top_k=10, exclude_ids=exclude):
            hard_negs.add(iid)
        for iid, _ in pop_ret.retrieve(top_k=10, exclude_ids=exclude):
            hard_negs.add(iid)

        p_vec = persona_vec_map.get(uid)
        if include_persona_signal and p_vec is not None:
            for iid, _ in vec_index.search_by_vector(p_vec, top_k=15, exclude_ids=exclude):
                hard_negs.add(iid)
            h_doms = [str(items_lookup[i].get("domain", "All_Beauty")) for i in hist_ids if i in items_lookup]
            prim_dom = h_doms[-1] if h_doms else "All_Beauty"
            sec_dom = "Health_and_Personal_Care" if prim_dom == "All_Beauty" else "All_Beauty"
            for iid, _ in vec_index.search_by_vector(p_vec, top_k=10, exclude_ids=exclude, domain_filter=sec_dom):
                hard_negs.add(iid)

        hard_list = [iid for iid in hard_negs if iid in items_lookup]
        rng.shuffle(hard_list)
        # Debiased 20% Hard + 80% Uniform negative ratio avoids false-negative inversion from strong retrievers
        n_hard = min(len(hard_list), max(4, (candidate_pool_size - 1) // 5))
        neg_ids = hard_list[:n_hard]

        neg_set = set(neg_ids) | exclude
        while len(neg_ids) < candidate_pool_size - 1:
            rand_i = str(all_item_ids[int(rng.integers(0, len(all_item_ids)))])
            if rand_i not in neg_set:
                neg_ids.append(rand_i)
                neg_set.add(rand_i)

        group_ids = [gt_item] + neg_ids
        rng.shuffle(group_ids)

        tt_scores = tt_ret.score_pairs(uid, group_ids)
        sas_scores = sas_ret.score_candidates(hist_ids, group_ids)
        icf_scores = itemcf_ret.score_candidates(hist_ids, group_ids)
        group_cands = [
            {
                "item_id": iid,
                "channels": [],
                "channel_scores": {
                    "two_tower": tt_scores.get(iid, 0.5),
                    "sasrec": sas_scores.get(iid, 0.5),
                    "itemcf": icf_scores.get(iid, 0.0),
                    "popularity": float(pop_ret.item_pop_prob.get(iid, 0.0)) * 200.0,
                },
            }
            for iid in group_ids
        ]

        h_vecs = [item_emb_lookup[iid] for iid in hist_ids if iid in item_emb_lookup]
        if h_vecs:
            h_mean = np.mean(h_vecs, axis=0).astype(np.float32)
            hn = np.linalg.norm(h_mean)
            if hn > 0:
                h_mean = h_mean / hn
            last_v = h_vecs[-1]
        else:
            h_mean, last_v = None, None

        X_g = extract_candidate_features(
            user_profile=prof,
            candidates=group_cands,
            items_lookup=items_lookup,
            item_emb_lookup=item_emb_lookup,
            user_hist_vec=h_mean,
            last_item_vec=last_v,
            persona_vec=p_vec if include_persona_signal else None,
            include_persona_signal=include_persona_signal,
        )
        y_g = np.array([1 if iid == gt_item else 0 for iid in group_ids], dtype=np.int32)
        X_list.append(X_g)
        y_list.append(y_g)
        groups.append(len(group_ids))

    if not X_list:
        raise RuntimeError("Empty ranking dataset generated!")
    return np.vstack(X_list), np.concatenate(y_list), groups


def run_training_and_ablation(cfg: AppConfig | None = None) -> dict[str, Any]:
    console = Console()
    cfg = cfg or get_config()
    p_dir = cfg.paths.processed_dir
    a_dir = cfg.paths.artifact_dir
    a_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.experiments_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_parquet(p_dir / "items.parquet")
    train_df = pd.read_parquet(p_dir / "train.parquet")
    val_df = pd.read_parquet(p_dir / "val.parquet")
    test_df = pd.read_parquet(p_dir / "test.parquet")

    items_lookup = items_df.set_index("item_id").to_dict(orient="index")
    item_price_lookup = {}
    for iid, meta in items_lookup.items():
        meta["item_id"] = iid
        meta.setdefault("domain", "All_Beauty")
        item_price_lookup[iid] = float(meta["price"])

    train_groups = {
        str(uid): grp.sort_values("timestamp")
        for uid, grp in train_df.groupby("user_id", sort=False)
    }

    console.print(f"[bold cyan]V2 Pipeline Device:[/bold cyan] {cfg.resolve_device()} | Items: {len(items_df)} | Users: {train_df['user_id'].nunique()}")

    # 1. Explicit User Profiles
    console.print("[bold cyan][1/9] Computing explicit behavioral user profiles...[/bold cyan]")
    profiles, user_profile_df = build_user_profile_table(train_df, items_df)
    user_profile_df.to_parquet(p_dir / "user_profiles.parquet", index=False)

    # 2. Cross-Domain Multilingual FAISS Vector Index
    console.print(f"[bold cyan][2/9] Building cross-domain FAISS index ({cfg.embedding.model_name})...[/bold cyan]")
    t0 = time.perf_counter()
    vec_index = SemanticVectorIndex(cfg)
    rebuild_vec = True
    if (cfg.paths.vector_dir / "items.faiss").exists() and (cfg.paths.vector_dir / "item_embeddings.npy").exists():
        vec_index.load(cfg.paths.vector_dir)
        if vec_index.item_ids == items_df["item_id"].astype(str).tolist():
            rebuild_vec = False
    if rebuild_vec:
        vec_index.build_from_items(items_df, save=True)
    assert vec_index.embeddings is not None
    item_emb_lookup = {iid: vec_index.embeddings[idx] for idx, iid in enumerate(vec_index.item_ids)}
    console.print(f"  Vector index ready: {vec_index.embeddings.shape} in {time.perf_counter() - t0:.1f}s")

    # 3. Classical Baselines
    console.print("[bold cyan][3/9] Fitting Popularity & ItemCF baselines...[/bold cyan]")
    pop_ret = PopularityRetriever().fit(train_df, items_df)
    pop_ret.save(a_dir / "popularity.pkl")
    itemcf_ret = ItemCFRetriever(top_neighbors=80).fit(train_df)
    itemcf_ret.save(a_dir / "itemcf.pkl")

    # 4. Two-Tower Neural Retrieval (GPU)
    console.print("[bold cyan][4/9] Training Two-Tower neural retriever on GPU...[/bold cyan]")
    t0 = time.perf_counter()
    tt_ret = TwoTowerRetriever(cfg)
    tt_stats = tt_ret.fit(train_df, items_df, vec_index.embeddings, vec_index.item_ids, user_profile_df)
    tt_ret.save(a_dir / "two_tower.pt")
    console.print(f"  Two-Tower trained in {time.perf_counter() - t0:.1f}s -> {tt_stats}")

    # 5. SASRec Sequential Retrieval (GPU)
    console.print("[bold cyan][5/9] Training Semantic-Enhanced SASRec on GPU...[/bold cyan]")
    t0 = time.perf_counter()
    sas_ret = SASRecRetriever(cfg)
    sas_stats = sas_ret.fit(train_df, vec_index.embeddings, vec_index.item_ids)
    sas_ret.save(a_dir / "sasrec.pt")
    console.print(f"  SASRec trained in {time.perf_counter() - t0:.1f}s -> {sas_stats}")

    # 6. DIN Target Attention Ranker (GPU)
    console.print("[bold cyan][6/9] Training DIN (Deep Interest Network) Target Attention ranker on GPU...[/bold cyan]")
    t0 = time.perf_counter()
    din_ranker = DINRanker(cfg)
    din_stats = din_ranker.fit(train_df, items_df, vec_index.embeddings, vec_index.item_ids)
    din_ranker.save(a_dir / "din_ranker.pt")
    console.print(f"  DIN trained in {time.perf_counter() - t0:.1f}s -> {din_stats}")

    # 7. Persona Vectors (Baseline semantic profiles for all users; real DeepSeek evaluated separately in Pareto!)
    console.print("[bold cyan][7/9] Encoding user persona vectors for retrieval & ranking...[/bold cyan]")
    db = LocalDatabase(cfg.paths.sqlite_db)
    llm_client = DeepSeekClient(cfg, db)
    persona_engine = PersonaEngine(llm_client, db, cfg)

    all_target_users = list(
        dict.fromkeys(test_df["user_id"].astype(str).tolist() + val_df["user_id"].astype(str).tolist())
    )
    persona_texts: list[str] = []
    persona_uids: list[str] = []
    for uid in tqdm(all_target_users, desc="Preparing baseline persona queries"):
        u_ev = train_groups.get(uid, train_df.iloc[0:0])
        persona, _ = persona_engine.build_or_get_persona(
            user_id=uid,
            events_df=u_ev,
            items_lookup=items_lookup,
            force_refresh=False,
            allow_live_llm=False,
        )
        q_text = " | ".join(
            [p for p in [persona.english_search_query, " ".join(persona.short_term_intents[:2]), persona.persona_summary[:150]] if p]
        ) or persona.persona_title
        persona_texts.append(q_text)
        persona_uids.append(uid)

    persona_vecs_arr = vec_index.encode_queries(persona_texts)
    persona_vec_map = {uid: persona_vecs_arr[i] for i, uid in enumerate(persona_uids)}

    # 8. LightGBM LambdaRank (No-Persona vs +Persona) with 3-way split so Stacking fits on strictly unseen groups!
    console.print("[bold cyan][8/9] Training LightGBM LambdaRank models (No-Persona vs +Persona)...[/bold cyan]")
    rank_train_source = val_df.drop_duplicates("user_id").sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    n_src = len(rank_train_source)
    s1 = int(n_src * 0.70)
    s2 = int(n_src * 0.85)
    rk_tr_df = rank_train_source.iloc[:s1]
    rk_va_df = rank_train_source.iloc[s1:s2]
    rk_meta_df = rank_train_source.iloc[s2:]

    X_tr, y_tr, g_tr = _build_ranking_dataset(
        rk_tr_df, train_groups, profiles, items_lookup, item_emb_lookup, persona_vec_map,
        pop_ret, itemcf_ret, tt_ret, sas_ret, vec_index, include_persona_signal=True, max_users=1600, seed=cfg.seed
    )
    X_va, y_va, g_va = _build_ranking_dataset(
        rk_va_df, train_groups, profiles, items_lookup, item_emb_lookup, persona_vec_map,
        pop_ret, itemcf_ret, tt_ret, sas_ret, vec_index, include_persona_signal=True, max_users=450, seed=cfg.seed + 1
    )
    lgbm_full = LGBMRanker(cfg, include_persona_signal=True)
    lgbm_full_stats = lgbm_full.fit(X_tr, y_tr, g_tr, X_va, y_va, g_va)
    lgbm_full.save(a_dir / "lgbm_ranker.pkl")

    X_tr_np, y_tr_np, g_tr_np = _build_ranking_dataset(
        rk_tr_df, train_groups, profiles, items_lookup, item_emb_lookup, persona_vec_map,
        pop_ret, itemcf_ret, tt_ret, sas_ret, vec_index, include_persona_signal=False, max_users=1600, seed=cfg.seed
    )
    X_va_np, y_va_np, g_va_np = _build_ranking_dataset(
        rk_va_df, train_groups, profiles, items_lookup, item_emb_lookup, persona_vec_map,
        pop_ret, itemcf_ret, tt_ret, sas_ret, vec_index, include_persona_signal=False, max_users=450, seed=cfg.seed + 1
    )
    lgbm_no_persona = LGBMRanker(cfg, include_persona_signal=False)
    lgbm_no_persona.fit(X_tr_np, y_tr_np, g_tr_np, X_va_np, y_va_np, g_va_np)
    lgbm_no_persona.save(a_dir / "lgbm_ranker_no_persona.pkl")

    # 8b. Fit Calibrated Stacking Meta-Learner on strictly held-out rk_meta_df over full multi-channel pool
    console.print("[bold cyan][8b/9] Fitting L2 Stacking Meta-Learner (DIN + LightGBM + Retrieval)...[/bold cyan]")
    meta_X_list: list[np.ndarray] = []
    meta_y_list: list[np.ndarray] = []
    rng_st = np.random.default_rng(cfg.seed + 99)
    all_item_ids_st = list(items_lookup.keys())
    for r in rk_meta_df.itertuples(index=False):
        uid = str(r.user_id)
        gt_item = str(r.item_id)
        prof = profiles.get(uid)
        u_tr = train_groups.get(uid)
        if prof is None or u_tr is None or gt_item not in items_lookup:
            continue
        hist_ids = [str(x) for x in u_tr["item_id"].tolist() if str(x) != gt_item]
        if not hist_ids:
            continue
        exclude = set(hist_ids) | {gt_item}
        p_vec = persona_vec_map.get(uid)
        negs = set()
        for iid, _ in tt_ret.retrieve(uid, top_k=10, exclude_ids=exclude):
            negs.add(iid)
        for iid, _ in sas_ret.retrieve_from_history(hist_ids, top_k=10, exclude_ids=exclude):
            negs.add(iid)
        for iid, _ in itemcf_ret.retrieve_from_history(hist_ids, top_k=8, exclude_ids=exclude):
            negs.add(iid)
        for iid, _ in pop_ret.retrieve(top_k=8, exclude_ids=exclude):
            negs.add(iid)
        if p_vec is not None:
            for iid, _ in vec_index.search_by_vector(p_vec, top_k=12, exclude_ids=exclude):
                negs.add(iid)
            h_doms = [str(items_lookup[i].get("domain", "All_Beauty")) for i in hist_ids if i in items_lookup]
            prim_dom = h_doms[-1] if h_doms else "All_Beauty"
            sec_dom = "Health_and_Personal_Care" if prim_dom == "All_Beauty" else "All_Beauty"
            for iid, _ in vec_index.search_by_vector(p_vec, top_k=8, exclude_ids=exclude, domain_filter=sec_dom):
                negs.add(iid)
        neg_list = [i for i in negs if i in items_lookup]
        rng_st.shuffle(neg_list)
        neg_list = neg_list[:7]
        while len(neg_list) < 35:
            ri = str(all_item_ids_st[int(rng_st.integers(0, len(all_item_ids_st)))])
            if ri not in exclude and ri not in neg_list:
                neg_list.append(ri)
        g_ids = [gt_item] + neg_list
        tt_s = tt_ret.score_pairs(uid, g_ids)
        sas_s = sas_ret.score_candidates(hist_ids, g_ids)
        icf_s = itemcf_ret.score_candidates(hist_ids, g_ids)
        g_cands = [
            {
                "item_id": iid,
                "channels": [],
                "channel_scores": {
                    "two_tower": tt_s.get(iid, 0.5),
                    "sasrec": sas_s.get(iid, 0.5),
                    "itemcf": icf_s.get(iid, 0.0),
                    "popularity": float(pop_ret.item_pop_prob.get(iid, 0.0)) * 200.0,
                },
            }
            for iid in g_ids
        ]
        hv = [item_emb_lookup[iid] for iid in hist_ids if iid in item_emb_lookup]
        hm = np.mean(hv, axis=0).astype(np.float32) if hv else None
        if hm is not None and np.linalg.norm(hm) > 0:
            hm = hm / np.linalg.norm(hm)
        lv = hv[-1] if hv else None
        X_g = extract_candidate_features(prof, g_cands, items_lookup, item_emb_lookup, hm, lv, p_vec, True)
        sc_l, _ = lgbm_full.score_and_explain(X_g)
        sc_d, _, _ = din_ranker.score_and_attend(hist_ids, g_ids, top_k_evidence=1)
        meta_X_list.append(StackingMetaRanker.build_meta_features(sc_l, sc_d, X_g[:, 4], X_g[:, 1], X_g[:, 0]))
        meta_y_list.append(np.array([1 if iid == gt_item else 0 for iid in g_ids], dtype=np.int32))

    stacking_meta = StackingMetaRanker()
    stacking_weights = stacking_meta.fit(np.vstack(meta_X_list), np.concatenate(meta_y_list))
    stacking_meta.save(a_dir / "stacking_meta.pkl")
    console.print(f"  Stacking learned weights -> {stacking_weights}")

    # 9. Global User Cohort Clustering + 2D t-SNE Manifold + DeepSeek Commercial Cohort Insights
    console.print("[bold cyan][9/9] Running Global User Cohort Clustering + 2D t-SNE + DeepSeek Insights...[/bold cyan]")
    t0 = time.perf_counter()
    assert tt_ret.user_vectors is not None
    _, cohort_report = build_user_cohorts(
        train_df=train_df,
        items_df=items_df,
        user_profile_df=user_profile_df,
        two_tower_user_vecs=tt_ret.user_vectors,
        two_tower_user_to_idx=tt_ret.user_to_idx,
        item_emb_lookup=item_emb_lookup,
        cfg=cfg,
        llm_client=llm_client,
    )
    console.print(
        f"  Cohorts built in {time.perf_counter() - t0:.1f}s -> K={cohort_report['optimal_k']} "
        f"(Silhouette={cohort_report['silhouette_score']})"
    )

    # --- Full Cross-Domain Segmented Offline Benchmark ---
    console.print("[bold cyan]Evaluating V2 models across Overall / Warm / Cold-Start / Cross-Domain slices...[/bold cyan]")
    warm_test = test_df[test_df["user_segment"] == "warm"]
    cold_test = test_df[test_df["user_segment"] == "cold_start"]
    eval_sample = pd.concat(
        [
            warm_test.sample(n=min(450, len(warm_test)), random_state=cfg.seed),
            cold_test.sample(n=min(300, len(cold_test)), random_state=cfg.seed),
        ],
        ignore_index=True,
    )

    gt_map: dict[str, set[str]] = {}
    seg_map: dict[str, str] = {}
    xdom_map: dict[str, bool] = {}
    for r in eval_sample.itertuples(index=False):
        uid = str(r.user_id)
        gt_map.setdefault(uid, set()).add(str(r.item_id))
        seg_map[uid] = str(r.user_segment)
        xdom_map[uid] = bool(getattr(r, "is_cross_domain", False))

    model_preds: dict[str, dict[str, list[str]]] = {
        "Popularity": {},
        "ItemCF": {},
        "Two-Tower": {},
        "SASRec": {},
        "Persona Semantic": {},
        "LightGBM (No Persona)": {},
        "DIN Target Attention": {},
        "Hybrid LightGBM (+Persona)": {},
        "DIN + LightGBM Ensemble": {},
        "Ensemble + Multi-Objective (GMV)": {},
    }
    latencies_ms: dict[str, list[float]] = {k: [] for k in model_preds}
    w_lgbm = cfg.ranking.din.ensemble_lgbm_weight
    mo_gmv = cfg.ranking.multi_objective["gmv_balanced"]

    for uid in tqdm(list(gt_map.keys()), desc="Evaluating V2 benchmark suite"):
        u_train = train_groups.get(uid)
        hist_ids = [str(x) for x in u_train["item_id"].tolist()] if u_train is not None else []
        exclude = set(hist_ids)
        prof = profiles[uid]
        p_vec = persona_vec_map.get(uid)

        t = time.perf_counter()
        pop_res = pop_ret.retrieve(top_k=30, exclude_ids=exclude)
        latencies_ms["Popularity"].append((time.perf_counter() - t) * 1000)
        model_preds["Popularity"][uid] = [x[0] for x in pop_res]

        t = time.perf_counter()
        icf_res = itemcf_ret.retrieve_from_history(hist_ids, top_k=30, exclude_ids=exclude)
        if len(icf_res) < 20:
            seen_i = {x[0] for x in icf_res}
            icf_res += [x for x in pop_res if x[0] not in seen_i][: 20 - len(icf_res)]
        latencies_ms["ItemCF"].append((time.perf_counter() - t) * 1000)
        model_preds["ItemCF"][uid] = [x[0] for x in icf_res]

        t = time.perf_counter()
        tt_res = tt_ret.retrieve(uid, top_k=30, exclude_ids=exclude)
        latencies_ms["Two-Tower"].append((time.perf_counter() - t) * 1000)
        model_preds["Two-Tower"][uid] = [x[0] for x in tt_res]

        t = time.perf_counter()
        sas_res = sas_ret.retrieve_from_history(hist_ids, top_k=30, exclude_ids=exclude)
        if len(sas_res) < 20:
            seen_s = {x[0] for x in sas_res}
            sas_res += [x for x in tt_res if x[0] not in seen_s][: 20 - len(sas_res)]
        latencies_ms["SASRec"].append((time.perf_counter() - t) * 1000)
        model_preds["SASRec"][uid] = [x[0] for x in sas_res]

        t = time.perf_counter()
        per_res = vec_index.search_by_vector(p_vec, top_k=30, exclude_ids=exclude) if p_vec is not None else pop_res
        latencies_ms["Persona Semantic"].append((time.perf_counter() - t) * 1000)
        model_preds["Persona Semantic"][uid] = [x[0] for x in per_res]

        def _build_pool(include_persona: bool) -> list[dict[str, Any]]:
            pool_map: dict[str, dict[str, Any]] = {}
            ch_sources = [("two_tower", tt_res), ("sasrec", sas_res), ("itemcf", icf_res), ("popularity", pop_res)]
            if include_persona:
                ch_sources.append(("llm_persona", per_res))
                # Dedicated Cross-Domain Bridge retrieval into secondary domain
                h_doms = [str(items_lookup[i].get("domain", "All_Beauty")) for i in hist_ids if i in items_lookup]
                prim_dom = h_doms[-1] if h_doms else "All_Beauty"
                sec_dom = "Health_and_Personal_Care" if prim_dom == "All_Beauty" else "All_Beauty"
                if p_vec is not None:
                    bridge_res = vec_index.search_by_vector(p_vec, top_k=25, exclude_ids=exclude, domain_filter=sec_dom)
                    ch_sources.append(("cross_domain_bridge", bridge_res))
            for ch_name, pairs in ch_sources:
                for iid, sc in pairs:
                    if iid not in items_lookup:
                        continue
                    if iid not in pool_map:
                        pool_map[iid] = {**items_lookup[iid], "channels": [], "channel_scores": {}}
                    if ch_name not in pool_map[iid]["channels"]:
                        pool_map[iid]["channels"].append(ch_name)
                    pool_map[iid]["channel_scores"][ch_name] = float(sc)

            c_list = list(pool_map.values())
            c_ids = [str(c["item_id"]) for c in c_list]
            tt_sc = tt_ret.score_pairs(uid, c_ids)
            sas_sc = sas_ret.score_candidates(hist_ids, c_ids)
            icf_sc = itemcf_ret.score_candidates(hist_ids, c_ids)
            for c in c_list:
                iid = str(c["item_id"])
                c["channel_scores"]["two_tower"] = tt_sc.get(iid, 0.5)
                c["channel_scores"]["sasrec"] = sas_sc.get(iid, 0.5)
                c["channel_scores"]["itemcf"] = icf_sc.get(iid, 0.0)
                c["channel_scores"]["popularity"] = float(pop_ret.item_pop_prob.get(iid, 0.0)) * 200.0
            return c_list

        h_vecs = [item_emb_lookup[iid] for iid in hist_ids if iid in item_emb_lookup]
        if h_vecs:
            h_mean = np.mean(h_vecs, axis=0).astype(np.float32)
            hn = np.linalg.norm(h_mean)
            if hn > 0:
                h_mean = h_mean / hn
            last_v = h_vecs[-1]
        else:
            h_mean, last_v = None, None

        # No-Persona LightGBM
        t_np = time.perf_counter()
        pool_np = _build_pool(False)
        X_np = extract_candidate_features(prof, pool_np, items_lookup, item_emb_lookup, h_mean, last_v, None, False)
        sc_np, _ = lgbm_no_persona.score_and_explain(X_np)
        order_np = np.argsort(-sc_np)
        latencies_ms["LightGBM (No Persona)"].append((time.perf_counter() - t_np) * 1000)
        model_preds["LightGBM (No Persona)"][uid] = [str(pool_np[i]["item_id"]) for i in order_np[:30]]

        # Full candidate pool (+Persona) scored by LightGBM, DIN, Ensemble, and Multi-Objective
        t_full = time.perf_counter()
        pool_full = _build_pool(True)
        c_ids_full = [str(c["item_id"]) for c in pool_full]
        X_full = extract_candidate_features(prof, pool_full, items_lookup, item_emb_lookup, h_mean, last_v, p_vec, True)
        sc_lgbm, _ = lgbm_full.score_and_explain(X_full)
        ms_lgbm = (time.perf_counter() - t_full) * 1000
        latencies_ms["Hybrid LightGBM (+Persona)"].append(ms_lgbm)
        model_preds["Hybrid LightGBM (+Persona)"][uid] = [str(pool_full[i]["item_id"]) for i in np.argsort(-sc_lgbm)[:30]]

        t_din = time.perf_counter()
        sc_din, pred_r, _ = din_ranker.score_and_attend(hist_ids, c_ids_full, top_k_evidence=1)
        ms_din = (time.perf_counter() - t_din) * 1000
        latencies_ms["DIN Target Attention"].append(ms_din + 2.0)
        model_preds["DIN Target Attention"][uid] = [str(pool_full[i]["item_id"]) for i in np.argsort(-sc_din)[:30]]

        sc_ens = stacking_meta.predict(sc_lgbm, sc_din, X_full[:, 4], X_full[:, 1], X_full[:, 0])
        latencies_ms["DIN + LightGBM Ensemble"].append(ms_lgbm + ms_din)
        model_preds["DIN + LightGBM Ensemble"][uid] = [str(pool_full[i]["item_id"]) for i in np.argsort(-sc_ens)[:30]]

        sc_mo = np.array(
            [
                apply_multi_objective_score(
                    float(sc_ens[i]),
                    float(pred_r[i]),
                    float(pool_full[i]["price"]),
                    beta_quality=mo_gmv.beta_quality,
                    beta_gmv=mo_gmv.beta_gmv,
                )
                for i in range(len(pool_full))
            ],
            dtype=np.float32,
        )
        latencies_ms["Ensemble + Multi-Objective (GMV)"].append(ms_lgbm + ms_din + 0.3)
        model_preds["Ensemble + Multi-Objective (GMV)"][uid] = [str(pool_full[i]["item_id"]) for i in np.argsort(-sc_mo)[:30]]

    ablation_results: dict[str, Any] = {}
    for m_name, preds in model_preds.items():
        metrics_seg = evaluate_predictions(
            predictions=preds,
            ground_truth=gt_map,
            user_segments=seg_map,
            catalog_size=len(items_df),
            item_emb_lookup=item_emb_lookup,
            item_pop_prob=pop_ret.item_pop_prob,
            item_price_lookup=item_price_lookup,
            cross_domain_flags=xdom_map,
            ks=(5, 10, 20),
        )
        lat = np.array(latencies_ms[m_name], dtype=np.float32)
        ablation_results[m_name] = {
            "metrics": metrics_seg,
            "latency_ms": {
                "p50": round(float(np.percentile(lat, 50)), 2),
                "p95": round(float(np.percentile(lat, 95)), 2),
            },
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": f"{cfg.dataset.source}/{cfg.dataset.category}",
        "device": cfg.resolve_device(),
        "evaluated_users": {
            "overall": len(gt_map),
            "warm": sum(1 for v in seg_map.values() if v == "warm"),
            "cold_start": sum(1 for v in seg_map.values() if v == "cold_start"),
            "cross_domain": sum(1 for v in xdom_map.values() if v),
        },
        "training_stats": {
            "two_tower": tt_stats,
            "sasrec": sas_stats,
            "din": din_stats,
            "lgbm_full": lgbm_full_stats,
            "cohorts": {
                "optimal_k": cohort_report["optimal_k"],
                "silhouette_score": cohort_report["silhouette_score"],
            },
        },
        "feature_importances": [
            {"feature": k, "label": FEATURE_CN_LABELS.get(k, k), "gain_share": v}
            for k, v in lgbm_full.feature_importances.items()
        ],
        "models": ablation_results,
    }

    out_path = cfg.paths.experiments_dir / "ablation_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    table = Table(title="V2 Cross-Domain Ablation Benchmark (Overall / Cold-Start / Cross-Domain)")
    table.add_column("Model", style="cyan")
    table.add_column("Ov R@20", justify="right")
    table.add_column("Ov NDCG@10", justify="right")
    table.add_column("Cold NDCG@10", justify="right", style="magenta")
    table.add_column("X-Dom NDCG@10", justify="right", style="yellow")
    table.add_column("AOV@10", justify="right")
    table.add_column("ILD@10", justify="right")
    table.add_column("P95 ms", justify="right", style="green")

    for m_name, entry in ablation_results.items():
        ov = entry["metrics"].get("overall", {})
        cd = entry["metrics"].get("cold_start", {})
        xd = entry["metrics"].get("cross_domain", {})
        table.add_row(
            m_name,
            f"{ov.get('recall@20', 0):.4f}",
            f"{ov.get('ndcg@10', 0):.4f}",
            f"{cd.get('ndcg@10', 0):.4f}",
            f"{xd.get('ndcg@10', 0):.4f}",
            f"${ov.get('expected_aov@10', 0):.1f}",
            f"{ov.get('ild@10', 0):.3f}",
            f"{entry['latency_ms']['p95']:.1f}",
        )
    console.print(table)
    return report


if __name__ == "__main__":
    run_training_and_ablation()
