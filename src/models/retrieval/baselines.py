"""Classical retrieval baselines: Bayesian Popularity and IUF-weighted ItemCF."""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse


class PopularityRetriever:
    """Popularity baseline blending interaction volume and Bayesian smoothed ratings."""

    def __init__(self) -> None:
        self.ranked_items: list[tuple[str, float]] = []
        self.item_pop_prob: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame) -> "PopularityRetriever":
        counts = train_df.groupby("item_id").agg(cnt=("rating", "count"), mean_r=("rating", "mean"))
        global_mean = float(train_df["rating"].mean())
        m = 5.0  # Bayesian smoothing prior
        counts["bayes_rating"] = (counts["cnt"] * counts["mean_r"] + m * global_mean) / (counts["cnt"] + m)
        counts["pop_score"] = np.log1p(counts["cnt"]) * (counts["bayes_rating"] / 5.0)

        max_s = float(counts["pop_score"].max()) or 1.0
        counts["norm_score"] = counts["pop_score"] / max_s

        # Include zero-train items with tiny prior from catalog rating
        all_scores: dict[str, float] = {}
        for r in items_df.itertuples(index=False):
            all_scores[str(r.item_id)] = 0.01 * (float(r.average_rating) / 5.0)
        for iid, row in counts.iterrows():
            all_scores[str(iid)] = float(row["norm_score"])

        self.ranked_items = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)

        total_cnt = float(counts["cnt"].sum()) + len(items_df)
        self.item_pop_prob = {
            str(iid): (float(counts.loc[iid, "cnt"]) + 1.0) / total_cnt if iid in counts.index else 1.0 / total_cnt
            for iid in all_scores
        }
        return self

    def retrieve(self, top_k: int = 50, exclude_ids: Iterable[str] = ()) -> list[tuple[str, float]]:
        excluded = set(exclude_ids)
        out: list[tuple[str, float]] = []
        for iid, sc in self.ranked_items:
            if iid in excluded:
                continue
            out.append((iid, sc))
            if len(out) >= top_k:
                break
        return out

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            pickle.dump({"ranked_items": self.ranked_items, "item_pop_prob": self.item_pop_prob}, f)

    def load(self, path: Path) -> "PopularityRetriever":
        with path.open("rb") as f:
            d = pickle.load(f)
        self.ranked_items = d["ranked_items"]
        self.item_pop_prob = d["item_pop_prob"]
        return self


class ItemCFRetriever:
    """Sparse cosine Item-Item Collaborative Filtering with IUF weighting and recency decay."""

    def __init__(self, top_neighbors: int = 80) -> None:
        self.top_neighbors = top_neighbors
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.sim_neighbors: dict[int, list[tuple[int, float]]] = {}

    def fit(self, train_df: pd.DataFrame) -> "ItemCFRetriever":
        users = train_df["user_id"].astype(str).unique().tolist()
        items = train_df["item_id"].astype(str).unique().tolist()
        user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {it: i for i, it in enumerate(items)}
        self.idx_to_item = items

        user_deg = train_df["user_id"].value_counts().to_dict()
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for r in train_df.itertuples(index=False):
            u = str(r.user_id)
            it = str(r.item_id)
            # IUF penalty for super-active users + positive rating emphasis
            iuf = 1.0 / math.log1p(1.0 + user_deg.get(u, 1))
            w = max(0.25, float(r.rating) / 5.0) * iuf
            rows.append(user_to_idx[u])
            cols.append(self.item_to_idx[it])
            vals.append(w)

        ui_mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)), dtype=np.float32)
        # Normalize columns (items) to unit L2 norm
        col_norms = np.sqrt(np.asarray(ui_mat.power(2).sum(axis=0)).ravel())
        col_norms[col_norms == 0] = 1.0
        ui_norm = ui_mat.multiply(1.0 / col_norms)

        # Item-Item cosine similarity matrix
        sim_mat = (ui_norm.T @ ui_norm).tocsr()
        sim_mat.setdiag(0.0)
        sim_mat.eliminate_zeros()

        self.sim_neighbors = {}
        for idx in range(len(items)):
            start, end = sim_mat.indptr[idx], sim_mat.indptr[idx + 1]
            c_idx = sim_mat.indices[start:end]
            c_val = sim_mat.data[start:end]
            if len(c_idx) == 0:
                continue
            if len(c_idx) > self.top_neighbors:
                top_pos = np.argpartition(c_val, -self.top_neighbors)[-self.top_neighbors :]
                c_idx = c_idx[top_pos]
                c_val = c_val[top_pos]
            order = np.argsort(-c_val)
            self.sim_neighbors[idx] = [(int(c_idx[o]), float(c_val[o])) for o in order]
        return self

    def retrieve_from_history(
        self,
        history_item_ids: list[str],
        top_k: int = 50,
        exclude_ids: Iterable[str] = (),
    ) -> list[tuple[str, float]]:
        excluded = set(exclude_ids) | set(history_item_ids)
        scores: dict[int, float] = defaultdict(float)
        # Focus on latest 15 items with exponential recency weight
        recent = history_item_ids[-15:]
        n = len(recent)
        for pos, iid in enumerate(recent):
            idx = self.item_to_idx.get(iid)
            if idx is None:
                continue
            recency_w = 0.5 + 0.5 * ((pos + 1) / max(1, n))
            for nb_idx, sim in self.sim_neighbors.get(idx, ()):
                scores[nb_idx] += recency_w * sim

        if not scores:
            return []
        max_s = max(scores.values()) or 1.0
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        out: list[tuple[str, float]] = []
        for idx, sc in ranked:
            iid = self.idx_to_item[idx]
            if iid in excluded:
                continue
            out.append((iid, float(sc / max_s)))
            if len(out) >= top_k:
                break
        return out

    def score_candidates(self, history_item_ids: list[str], candidate_item_ids: list[str]) -> dict[str, float]:
        """Compute exact IUF-weighted ItemCF score for any list of candidate items symmetrically."""
        recent = history_item_ids[-15:]
        n = len(recent)
        if n == 0:
            return {iid: 0.0 for iid in candidate_item_ids}
        cand_idx_map = {self.item_to_idx[iid]: iid for iid in candidate_item_ids if iid in self.item_to_idx}
        scores: dict[str, float] = {iid: 0.0 for iid in candidate_item_ids}
        for pos, iid in enumerate(recent):
            idx = self.item_to_idx.get(iid)
            if idx is None:
                continue
            recency_w = 0.5 + 0.5 * ((pos + 1) / max(1, n))
            for nb_idx, sim in self.sim_neighbors.get(idx, ()):
                c_iid = cand_idx_map.get(nb_idx)
                if c_iid is not None:
                    scores[c_iid] += recency_w * sim
        max_s = max(scores.values()) if scores else 0.0
        if max_s > 0:
            for k in scores:
                scores[k] = float(scores[k] / max_s)
        return scores

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            pickle.dump(
                {
                    "top_neighbors": self.top_neighbors,
                    "item_to_idx": self.item_to_idx,
                    "idx_to_item": self.idx_to_item,
                    "sim_neighbors": self.sim_neighbors,
                },
                f,
            )

    def load(self, path: Path) -> "ItemCFRetriever":
        with path.open("rb") as f:
            d = pickle.load(f)
        self.top_neighbors = d["top_neighbors"]
        self.item_to_idx = d["item_to_idx"]
        self.idx_to_item = d["idx_to_item"]
        self.sim_neighbors = d["sim_neighbors"]
        return self
