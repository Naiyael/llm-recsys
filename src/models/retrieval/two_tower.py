"""Semantic-Primary Residual Two-Tower (Dual-Encoder) with Leave-One-Out History Pooling & Full-Catalog Softmax."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.core.config import AppConfig, get_config


class _LOOUserItemDataset(Dataset):
    def __init__(self, user_indices: np.ndarray, item_indices: np.ndarray, user_loo_sems: np.ndarray) -> None:
        self.u = torch.from_numpy(user_indices).long()
        self.i = torch.from_numpy(item_indices).long()
        self.u_sem = torch.from_numpy(user_loo_sems).float()

    def __len__(self) -> int:
        return len(self.u)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.u[idx], self.i[idx], self.u_sem[idx]


class TwoTowerNet(nn.Module):
    """Shared semantic backbone + collaborative/feature residual towers aligned in unit hypersphere."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        sem_dim: int,
        user_feat_dim: int,
        item_feat_dim: int,
        emb_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        # Shared semantic projector keeps user & item towers pre-aligned from step 0
        self.shared_sem_proj = nn.Sequential(
            nn.Linear(sem_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.user_id_emb = nn.Embedding(num_users + 1, emb_dim // 2, padding_idx=0)
        self.item_id_emb = nn.Embedding(num_items + 1, emb_dim // 2, padding_idx=0)

        self.user_res_mlp = nn.Sequential(
            nn.Linear(emb_dim // 2 + emb_dim + user_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.item_res_mlp = nn.Sequential(
            nn.Linear(emb_dim // 2 + emb_dim + item_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, emb_dim),
        )

    def encode_user(self, u_idx: torch.Tensor, u_sem: torch.Tensor, u_feat: torch.Tensor) -> torch.Tensor:
        base = self.shared_sem_proj(u_sem)
        res = self.user_res_mlp(torch.cat([self.user_id_emb(u_idx), base, u_feat], dim=-1))
        return F.normalize(base + 0.35 * res, p=2, dim=-1)

    def encode_item(self, i_idx: torch.Tensor, i_sem: torch.Tensor, i_feat: torch.Tensor) -> torch.Tensor:
        base = self.shared_sem_proj(i_sem)
        res = self.item_res_mlp(torch.cat([self.item_id_emb(i_idx), base, i_feat], dim=-1))
        return F.normalize(base + 0.35 * res, p=2, dim=-1)


class TwoTowerRetriever:
    """Trains and serves a Semantic-Residual Full-Catalog Softmax Two-Tower retrieval model."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or get_config()
        self.device = torch.device(self.cfg.resolve_device())
        self.user_to_idx: dict[str, int] = {}
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.model: TwoTowerNet | None = None
        self.item_vectors: np.ndarray | None = None
        self.user_vectors: np.ndarray | None = None
        self.sem_dim: int = 384
        self.item_sem_matrix: np.ndarray | None = None
        self.item_feat_matrix: np.ndarray | None = None
        self.user_sem_matrix: np.ndarray | None = None
        self.user_feat_matrix: np.ndarray | None = None

    def _build_item_features(self, items_df: pd.DataFrame) -> np.ndarray:
        log_p = np.log1p(items_df["price"].astype(float).to_numpy())
        log_p = (log_p - log_p.mean()) / (log_p.std() + 1e-6)
        avg_r = (items_df["average_rating"].astype(float).to_numpy() - 3.5) / 1.5
        log_n = np.log1p(items_df["rating_number"].astype(float).to_numpy())
        log_n = (log_n - log_n.mean()) / (log_n.std() + 1e-6)
        return np.stack([log_p, avg_r, log_n], axis=1).astype(np.float32)

    def fit(
        self,
        train_df: pd.DataFrame,
        items_df: pd.DataFrame,
        item_sem_embeddings: np.ndarray,
        item_ids_order: list[str],
        user_profile_df: pd.DataFrame,
    ) -> dict[str, float]:
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.idx_to_item = list(item_ids_order)
        self.item_to_idx = {iid: idx + 1 for idx, iid in enumerate(self.idx_to_item)}
        items_aligned = items_df.set_index("item_id").loc[self.idx_to_item].reset_index()

        self.sem_dim = item_sem_embeddings.shape[1]
        num_items = len(self.idx_to_item)

        item_sem = np.vstack([np.zeros((1, self.sem_dim), dtype=np.float32), item_sem_embeddings.astype(np.float32)])
        item_feat_raw = self._build_item_features(items_aligned)
        item_feat = np.vstack([np.zeros((1, item_feat_raw.shape[1]), dtype=np.float32), item_feat_raw])

        users = sorted(train_df["user_id"].astype(str).unique().tolist())
        self.user_to_idx = {u: idx + 1 for idx, u in enumerate(users)}
        num_users = len(users)

        # Compute full user semantic sums + exact Leave-One-Out (LOO) semantic vectors per training interaction
        user_sem_sum = np.zeros((num_users + 1, self.sem_dim), dtype=np.float32)
        user_w_sum = np.zeros(num_users + 1, dtype=np.float32)

        for uid, grp in train_df.groupby("user_id", sort=False):
            u_idx = self.user_to_idx[str(uid)]
            for r in grp.itertuples(index=False):
                i_idx = self.item_to_idx.get(str(r.item_id))
                if i_idx is not None:
                    w = max(0.3, float(r.rating) / 5.0)
                    user_sem_sum[u_idx] += w * item_sem[i_idx]
                    user_w_sum[u_idx] += w

        user_sem = np.zeros((num_users + 1, self.sem_dim), dtype=np.float32)
        for u_idx in range(1, num_users + 1):
            if user_w_sum[u_idx] > 0:
                v = user_sem_sum[u_idx] / user_w_sum[u_idx]
                nrm = np.linalg.norm(v)
                user_sem[u_idx] = v / nrm if nrm > 0 else v

        prof_map = user_profile_df.set_index("user_id").to_dict(orient="index")
        user_feat = np.zeros((num_users + 1, 4), dtype=np.float32)
        for u, u_idx in self.user_to_idx.items():
            p = prof_map.get(u, {})
            user_feat[u_idx] = [
                math.log1p(float(p.get("interaction_count", 1))) / 3.0,
                math.log1p(float(p.get("avg_price", 22.0))) / 4.0,
                (float(p.get("avg_rating", 4.0)) - 3.5) / 1.5,
                float(p.get("exploration_entropy", 0.3)),
            ]

        self.item_sem_matrix = item_sem
        self.item_feat_matrix = item_feat
        self.user_sem_matrix = user_sem
        self.user_feat_matrix = user_feat

        # Build zero-leakage LOO training pairs (only users with >= 2 train items have clean LOO history)
        pos_df = train_df[train_df["rating"] >= 3.0]
        if len(pos_df) < 500:
            pos_df = train_df

        u_list: list[int] = []
        i_list: list[int] = []
        loo_sems: list[np.ndarray] = []

        for r in pos_df.itertuples(index=False):
            u_idx = self.user_to_idx[str(r.user_id)]
            i_idx = self.item_to_idx.get(str(r.item_id))
            if i_idx is None:
                continue
            w = max(0.3, float(r.rating) / 5.0)
            rem_w = user_w_sum[u_idx] - w
            if rem_w <= 1e-4:
                continue  # Skip 1-item users in LOO training so we never leak target into user_sem!
            v_loo = (user_sem_sum[u_idx] - w * item_sem[i_idx]) / rem_w
            nrm = np.linalg.norm(v_loo)
            if nrm > 0:
                v_loo = v_loo / nrm
            u_list.append(u_idx)
            i_list.append(i_idx - 1)  # 0-based class index into all_items [0..N-1]
            loo_sems.append(v_loo)

        ds = _LOOUserItemDataset(
            np.asarray(u_list, dtype=np.int64),
            np.asarray(i_list, dtype=np.int64),
            np.asarray(loo_sems, dtype=np.float32),
        )
        tt_cfg = self.cfg.retrieval.two_tower
        loader = DataLoader(ds, batch_size=min(256, tt_cfg.batch_size), shuffle=True)

        self.model = TwoTowerNet(
            num_users=num_users,
            num_items=num_items,
            sem_dim=self.sem_dim,
            user_feat_dim=4,
            item_feat_dim=item_feat.shape[1],
            emb_dim=tt_cfg.embedding_dim,
            hidden_dim=tt_cfg.hidden_dim,
        ).to(self.device)

        item_sem_t = torch.from_numpy(item_sem).to(self.device)
        item_feat_t = torch.from_numpy(item_feat).to(self.device)
        user_sem_t = torch.from_numpy(user_sem).to(self.device)
        user_feat_t = torch.from_numpy(user_feat).to(self.device)
        all_item_idx = torch.arange(1, num_items + 1, device=self.device)

        # Mild LogQ popularity bias prior (prevents head-item collapse while keeping recall sharp)
        item_cnts = train_df["item_id"].value_counts().to_dict()
        pop_prior = np.array([math.log1p(item_cnts.get(iid, 0)) for iid in self.idx_to_item], dtype=np.float32)
        pop_prior = (pop_prior - pop_prior.mean()) / (pop_prior.std() + 1e-6)
        pop_bias_t = torch.from_numpy(pop_prior).to(self.device) * 0.15

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=tt_cfg.lr, weight_decay=5e-4)
        epochs = max(18, tt_cfg.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        last_loss = 0.0
        self.model.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            steps = 0
            for bu, bi_cls, bu_sem in loader:
                bu = bu.to(self.device)
                bi_cls = bi_cls.to(self.device)
                bu_sem = bu_sem.to(self.device)

                # Full-catalog softmax over all N_items eliminates negative sampling variance!
                all_i_vecs = self.model.encode_item(all_item_idx, item_sem_t[1:], item_feat_t[1:])  # [N, D]
                u_vec = self.model.encode_user(bu, bu_sem, user_feat_t[bu])  # [B, D]

                logits = (u_vec @ all_i_vecs.T) / max(0.08, tt_cfg.temperature) + pop_bias_t
                loss = F.cross_entropy(logits, bi_cls, label_smoothing=0.05)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                steps += 1
            scheduler.step()
            last_loss = epoch_loss / max(1, steps)

        self._precompute_vectors(item_sem_t, item_feat_t, user_sem_t, user_feat_t)
        return {"final_train_loss": round(last_loss, 4), "num_users": num_users, "num_items": num_items}

    @torch.no_grad()
    def _precompute_vectors(
        self,
        item_sem_t: torch.Tensor,
        item_feat_t: torch.Tensor,
        user_sem_t: torch.Tensor,
        user_feat_t: torch.Tensor,
    ) -> None:
        assert self.model is not None
        self.model.eval()
        n_items = len(self.idx_to_item)
        item_vecs = []
        for start in range(1, n_items + 1, 1024):
            end = min(n_items + 1, start + 1024)
            idx = torch.arange(start, end, device=self.device)
            v = self.model.encode_item(idx, item_sem_t[idx], item_feat_t[idx])
            item_vecs.append(v.cpu().numpy())
        self.item_vectors = np.vstack(item_vecs).astype(np.float32)

        n_users = len(self.user_to_idx)
        user_vecs = [np.zeros((1, self.cfg.retrieval.two_tower.embedding_dim), dtype=np.float32)]
        for start in range(1, n_users + 1, 1024):
            end = min(n_users + 1, start + 1024)
            idx = torch.arange(start, end, device=self.device)
            v = self.model.encode_user(idx, user_sem_t[idx], user_feat_t[idx])
            user_vecs.append(v.cpu().numpy())
        self.user_vectors = np.vstack(user_vecs).astype(np.float32)

    @torch.no_grad()
    def get_user_vector(self, user_id: str, extra_item_ids: list[str] | None = None) -> np.ndarray | None:
        u_idx = self.user_to_idx.get(user_id, 0)
        if not extra_item_ids and self.user_vectors is not None and u_idx > 0:
            return self.user_vectors[u_idx]
        if self.model is None or self.item_sem_matrix is None:
            return None
        base_sem = self.user_sem_matrix[u_idx].copy() if self.user_sem_matrix is not None else np.zeros(self.sem_dim, dtype=np.float32)
        if extra_item_ids:
            extra_vecs = [
                self.item_sem_matrix[self.item_to_idx[iid]]
                for iid in extra_item_ids
                if iid in self.item_to_idx
            ]
            if extra_vecs:
                recent_mean = np.mean(extra_vecs, axis=0)
                base_sem = 0.65 * base_sem + 0.35 * recent_mean
                norm = np.linalg.norm(base_sem)
                if norm > 0:
                    base_sem = base_sem / norm
        base_feat = self.user_feat_matrix[u_idx] if self.user_feat_matrix is not None else np.zeros(4, dtype=np.float32)
        self.model.eval()
        u_t = torch.tensor([u_idx], dtype=torch.long, device=self.device)
        sem_t = torch.from_numpy(base_sem[None, :]).to(self.device)
        feat_t = torch.from_numpy(base_feat[None, :]).to(self.device)
        return self.model.encode_user(u_t, sem_t, feat_t).cpu().numpy()[0]

    def retrieve(
        self,
        user_id: str,
        top_k: int = 50,
        exclude_ids: Iterable[str] = (),
        extra_item_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self.item_vectors is None:
            return []
        u_vec = self.get_user_vector(user_id, extra_item_ids=extra_item_ids)
        if u_vec is None:
            return []
        scores = self.item_vectors @ u_vec
        excluded = set(exclude_ids)
        fetch_k = min(len(self.idx_to_item), top_k + len(excluded) + 10)
        top_indices = np.argpartition(scores, -fetch_k)[-fetch_k:]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        out: list[tuple[str, float]] = []
        for idx in top_indices:
            iid = self.idx_to_item[int(idx)]
            if iid in excluded:
                continue
            out.append((iid, float((scores[int(idx)] + 1.0) * 0.5)))
            if len(out) >= top_k:
                break
        return out

    def score_pairs(self, user_id: str, item_ids: list[str], extra_item_ids: list[str] | None = None) -> dict[str, float]:
        if self.item_vectors is None:
            return {iid: 0.5 for iid in item_ids}
        u_vec = self.get_user_vector(user_id, extra_item_ids=extra_item_ids)
        if u_vec is None:
            return {iid: 0.5 for iid in item_ids}
        out: dict[str, float] = {}
        for iid in item_ids:
            idx = self.item_to_idx.get(iid)
            if idx is None:
                out[iid] = 0.5
            else:
                out[iid] = float((float(self.item_vectors[idx - 1] @ u_vec) + 1.0) * 0.5)
        return out

    def save(self, path: Path) -> None:
        assert self.model is not None
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "user_to_idx": self.user_to_idx,
                "item_to_idx": self.item_to_idx,
                "idx_to_item": self.idx_to_item,
                "item_vectors": self.item_vectors,
                "user_vectors": self.user_vectors,
                "item_sem_matrix": self.item_sem_matrix,
                "item_feat_matrix": self.item_feat_matrix,
                "user_sem_matrix": self.user_sem_matrix,
                "user_feat_matrix": self.user_feat_matrix,
                "sem_dim": self.sem_dim,
            },
            path,
        )

    def load(self, path: Path) -> "TwoTowerRetriever":
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.user_to_idx = ckpt["user_to_idx"]
        self.item_to_idx = ckpt["item_to_idx"]
        self.idx_to_item = ckpt["idx_to_item"]
        self.item_vectors = ckpt["item_vectors"]
        self.user_vectors = ckpt["user_vectors"]
        self.item_sem_matrix = ckpt["item_sem_matrix"]
        self.item_feat_matrix = ckpt["item_feat_matrix"]
        self.user_sem_matrix = ckpt["user_sem_matrix"]
        self.user_feat_matrix = ckpt["user_feat_matrix"]
        self.sem_dim = int(ckpt["sem_dim"])

        tt_cfg = self.cfg.retrieval.two_tower
        self.model = TwoTowerNet(
            num_users=len(self.user_to_idx),
            num_items=len(self.idx_to_item),
            sem_dim=self.sem_dim,
            user_feat_dim=4,
            item_feat_dim=3,
            emb_dim=tt_cfg.embedding_dim,
            hidden_dim=tt_cfg.hidden_dim,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        return self
