"""DIN (Deep Interest Network) Target Attention precision ranker + Multi-Objective Scoring in PyTorch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.core.config import AppConfig, get_config


def normalize_scores_minmax(scores: np.ndarray) -> np.ndarray:
    """Per-query min-max normalization to [0, 1] preventing scale-mismatch dominance in model ensembling."""
    arr = np.nan_to_num(np.asarray(scores, dtype=np.float32), nan=0.5, posinf=1.0, neginf=0.0)
    if len(arr) <= 1:
        return np.full_like(arr, 0.5)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-7:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def apply_multi_objective_score(
    rel_score: float,
    pred_rating: float,
    price: float,
    beta_quality: float = 0.0,
    beta_gmv: float = 0.0,
) -> float:
    """Multi-Objective business re-scoring: Relevance x Expected Quality x Expected GMV."""
    q_factor = 1.0 + beta_quality * ((float(np.clip(pred_rating, 1.0, 5.0)) - 3.5) / 1.5)
    gmv_factor = 1.0 + beta_gmv * (math.log1p(max(0.0, float(price))) / 4.5)
    return float(max(0.0, rel_score * max(0.2, q_factor) * max(0.2, gmv_factor)))


class _DINDataset(Dataset):
    def __init__(
        self,
        hist_seqs: np.ndarray,
        hist_masks: np.ndarray,
        target_ids: np.ndarray,
        labels: np.ndarray,
        ratings: np.ndarray,
    ) -> None:
        self.hist_seqs = torch.from_numpy(hist_seqs).long()
        self.hist_masks = torch.from_numpy(hist_masks).float()
        self.target_ids = torch.from_numpy(target_ids).long()
        self.labels = torch.from_numpy(labels).float()
        self.ratings = torch.from_numpy(ratings).float()

    def __len__(self) -> int:
        return len(self.target_ids)

    def __getitem__(self, idx: int):
        return (
            self.hist_seqs[idx],
            self.hist_masks[idx],
            self.target_ids[idx],
            self.labels[idx],
            self.ratings[idx],
        )


class DINNet(nn.Module):
    """Deep Interest Network with Local Activation Unit (Target Attention) & Dual Heads (CTR + Rating)."""

    def __init__(
        self,
        num_items: int,
        item_sem_matrix: np.ndarray,
        item_feat_matrix: np.ndarray,
        emb_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.item_id_emb = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.register_buffer("item_sem_buf", torch.from_numpy(item_sem_matrix.astype(np.float32)))
        self.register_buffer("item_feat_buf", torch.from_numpy(item_feat_matrix.astype(np.float32)))

        self.sem_proj = nn.Sequential(
            nn.Linear(item_sem_matrix.shape[1], emb_dim),
            nn.LayerNorm(emb_dim),
        )
        # Local Activation Unit: [e_h, e_t, e_h - e_t, e_h * e_t] -> scalar attention logit
        self.attn_mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        in_dim = emb_dim * 3 + item_feat_matrix.shape[1]
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.rel_head = nn.Linear(64, 1)
        self.rating_head = nn.Linear(64, 1)

    def _item_vec(self, item_ids: torch.Tensor) -> torch.Tensor:
        id_e = self.item_id_emb(item_ids)
        sem_e = self.sem_proj(self.item_sem_buf[item_ids])
        rep = id_e + 0.7 * sem_e
        mask = (item_ids != 0).unsqueeze(-1).float()
        return F.normalize(rep, p=2, dim=-1) * mask

    def forward(
        self,
        hist_ids: torch.Tensor,
        hist_mask: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (rel_logits [B], pred_ratings [B], attn_weights [B, L])."""
        h_vec = self._item_vec(hist_ids)  # [B, L, D]
        t_vec = self._item_vec(target_ids)  # [B, D]
        t_exp = t_vec.unsqueeze(1).expand_as(h_vec)  # [B, L, D]

        attn_in = torch.cat([h_vec, t_exp, h_vec - t_exp, h_vec * t_exp], dim=-1)  # [B, L, 4D]
        attn_logits = self.attn_mlp(attn_in).squeeze(-1)  # [B, L]
        attn_logits = attn_logits.masked_fill(hist_mask <= 0, -1e9)
        attn_weights = F.softmax(attn_logits, dim=-1) * hist_mask
        # Normalize weights safely when mask is non-empty
        w_sum = attn_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        attn_weights = attn_weights / w_sum

        user_interest = torch.bmm(attn_weights.unsqueeze(1), h_vec).squeeze(1)  # [B, D]
        t_feat = self.item_feat_buf[target_ids]  # [B, F]

        combined = torch.cat([user_interest, t_vec, user_interest * t_vec, t_feat], dim=-1)
        hidden = self.shared_mlp(combined)
        rel_logit = self.rel_head(hidden).squeeze(-1)
        # Map rating head cleanly into [1.0, 5.0]
        pred_rating = 1.0 + 4.0 * torch.sigmoid(self.rating_head(hidden).squeeze(-1))
        return rel_logit, pred_rating, attn_weights


class DINRanker:
    """Trains and serves Deep Interest Network with behavioral Target Attention explainability."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or get_config()
        self.device = torch.device(self.cfg.resolve_device())
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.model: DINNet | None = None
        self.sem_dim: int = 384
        self.feat_dim: int = 3

    def _build_item_feats(self, items_df: pd.DataFrame) -> np.ndarray:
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
    ) -> dict[str, Any]:
        torch.manual_seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        self.idx_to_item = list(item_ids_order)
        self.item_to_idx = {iid: idx + 1 for idx, iid in enumerate(self.idx_to_item)}
        num_items = len(self.idx_to_item)
        self.sem_dim = item_sem_embeddings.shape[1]

        items_aligned = items_df.set_index("item_id").loc[self.idx_to_item].reset_index()
        item_sem_padded = np.vstack(
            [np.zeros((1, self.sem_dim), dtype=np.float32), item_sem_embeddings.astype(np.float32)]
        )
        feat_raw = self._build_item_feats(items_aligned)
        self.feat_dim = feat_raw.shape[1]
        item_feat_padded = np.vstack([np.zeros((1, self.feat_dim), dtype=np.float32), feat_raw])

        d_cfg = self.cfg.ranking.din
        max_len = d_cfg.max_seq_len

        # Precompute FAISS semantic hard-negative neighbors (top-35 similar items per item) in <0.5s
        # Aligns DIN training negatives with the exact hard candidate pool DIN ranks at serving time!
        import faiss

        sem_norm = item_sem_embeddings.astype(np.float32).copy()
        nrms = np.linalg.norm(sem_norm, axis=1, keepdims=True)
        nrms[nrms == 0] = 1.0
        sem_norm /= nrms
        tmp_idx = faiss.IndexFlatIP(sem_norm.shape[1])
        tmp_idx.add(sem_norm)
        _, hard_nbrs = tmp_idx.search(sem_norm, min(36, num_items))  # [num_items, 36] 0-based

        # Build chronological prefix -> next-item samples + 2 hard negatives + 2 random negatives per positive
        hist_seqs: list[list[int]] = []
        hist_masks: list[list[float]] = []
        targets: list[int] = []
        labels: list[float] = []
        ratings: list[float] = []

        for _, grp in train_df.sort_values(["user_id", "timestamp"]).groupby("user_id", sort=False):
            i_list = [self.item_to_idx[str(iid)] for iid in grp["item_id"] if str(iid) in self.item_to_idx]
            r_list = [float(r) for iid, r in zip(grp["item_id"], grp["rating"]) if str(iid) in self.item_to_idx]
            if len(i_list) < 2:
                continue
            user_seen = set(i_list)
            start_pos = max(1, len(i_list) - 6)
            for t in range(start_pos, len(i_list)):
                prefix = i_list[max(0, t - max_len) : t]
                pad = max_len - len(prefix)
                seq_arr = [0] * pad + prefix
                mask_arr = [0.0] * pad + [1.0] * len(prefix)

                # Positive
                hist_seqs.append(seq_arr)
                hist_masks.append(mask_arr)
                targets.append(i_list[t])
                labels.append(1.0)
                ratings.append(r_list[t])

                # 2 Hard semantic negatives drawn from neighbors of the most recent history item
                last_item_0 = prefix[-1] - 1
                cand_hards = [int(nb) + 1 for nb in hard_nbrs[last_item_0][1:] if (int(nb) + 1) not in user_seen]
                picked_negs: list[int] = []
                if cand_hards:
                    n_pick = min(2, len(cand_hards))
                    chosen = rng.choice(np.array(cand_hards), size=n_pick, replace=False).tolist()
                    picked_negs.extend(chosen)

                # Fill up to 4 total negatives with random catalog negatives (50% hard + 50% random)
                while len(picked_negs) < 4:
                    neg = int(rng.integers(1, num_items + 1))
                    if neg not in user_seen and neg not in picked_negs:
                        picked_negs.append(neg)

                for neg in picked_negs:
                    hist_seqs.append(seq_arr)
                    hist_masks.append(mask_arr)
                    targets.append(neg)
                    labels.append(0.0)
                    ratings.append(3.5)

        ds = _DINDataset(
            np.asarray(hist_seqs, dtype=np.int64),
            np.asarray(hist_masks, dtype=np.float32),
            np.asarray(targets, dtype=np.int64),
            np.asarray(labels, dtype=np.float32),
            np.asarray(ratings, dtype=np.float32),
        )
        loader = DataLoader(ds, batch_size=d_cfg.batch_size, shuffle=True)

        self.model = DINNet(
            num_items=num_items,
            item_sem_matrix=item_sem_padded,
            item_feat_matrix=item_feat_padded,
            emb_dim=d_cfg.embedding_dim,
            dropout=d_cfg.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=d_cfg.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, d_cfg.epochs))

        last_loss = 0.0
        self.model.train()
        for _ in range(d_cfg.epochs):
            ep_loss = 0.0
            steps = 0
            for bh, bm, bt, by, br in loader:
                bh, bm, bt, by, br = (
                    bh.to(self.device),
                    bm.to(self.device),
                    bt.to(self.device),
                    by.to(self.device),
                    br.to(self.device),
                )
                rel_logit, pred_r, _ = self.model(bh, bm, bt)
                loss_bce = F.binary_cross_entropy_with_logits(rel_logit, by)
                # Rating MSE loss evaluated strictly on observed positive samples
                pos_mask = by > 0.5
                if pos_mask.any():
                    loss_r = F.mse_loss(pred_r[pos_mask], br[pos_mask])
                else:
                    loss_r = torch.tensor(0.0, device=self.device)
                loss = loss_bce + 0.15 * loss_r

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                ep_loss += float(loss.item())
                steps += 1
            scheduler.step()
            last_loss = ep_loss / max(1, steps)

        self.model.eval()
        return {"final_train_loss": round(last_loss, 4), "num_samples": len(ds)}

    @torch.no_grad()
    def score_and_attend(
        self,
        history_item_ids: list[str],
        candidate_item_ids: list[str],
        top_k_evidence: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[str, float]]]]:
        """
        Score candidates against chronological history via DIN Target Attention.
        Returns:
          - rel_probs: [N] in (0, 1)
          - pred_ratings: [N] in [1, 5]
          - attention_evidence: list of top_k_evidence (hist_item_id, attention_weight) per candidate
        """
        n = len(candidate_item_ids)
        if self.model is None or n == 0:
            return np.full(n, 0.5, dtype=np.float32), np.full(n, 4.0, dtype=np.float32), [[] for _ in range(n)]

        max_len = self.cfg.ranking.din.max_seq_len
        valid_hist = [(iid, self.item_to_idx[iid]) for iid in history_item_ids if iid in self.item_to_idx][-max_len:]
        if not valid_hist:
            return np.full(n, 0.5, dtype=np.float32), np.full(n, 4.0, dtype=np.float32), [[] for _ in range(n)]

        pad = max_len - len(valid_hist)
        seq_row = [0] * pad + [idx for _, idx in valid_hist]
        mask_row = [0.0] * pad + [1.0] * len(valid_hist)
        hist_item_names = [""] * pad + [iid for iid, _ in valid_hist]

        cand_indices = [self.item_to_idx.get(iid, 0) for iid in candidate_item_ids]

        bh = torch.tensor([seq_row] * n, dtype=torch.long, device=self.device)
        bm = torch.tensor([mask_row] * n, dtype=torch.float32, device=self.device)
        bt = torch.tensor(cand_indices, dtype=torch.long, device=self.device)

        self.model.eval()
        rel_logits, pred_r, attn_w = self.model(bh, bm, bt)
        rel_probs = torch.sigmoid(rel_logits).cpu().numpy().astype(np.float32)
        pred_ratings = pred_r.cpu().numpy().astype(np.float32)
        attn_np = attn_w.cpu().numpy()  # [N, L]

        evidence_all: list[list[tuple[str, float]]] = []
        for i in range(n):
            weights = attn_np[i]
            # Extract non-padded positions sorted by attention weight descending
            pairs = [
                (hist_item_names[pos], float(weights[pos]))
                for pos in range(pad, max_len)
                if weights[pos] > 0.01
            ]
            pairs.sort(key=lambda x: x[1], reverse=True)
            evidence_all.append([(iid, round(w, 4)) for iid, w in pairs[:top_k_evidence]])

        return rel_probs, pred_ratings, evidence_all

    def save(self, path: Path) -> None:
        assert self.model is not None
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "item_to_idx": self.item_to_idx,
                "idx_to_item": self.idx_to_item,
                "sem_dim": self.sem_dim,
                "feat_dim": self.feat_dim,
            },
            path,
        )

    def load(self, path: Path) -> "DINRanker":
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.item_to_idx = ckpt["item_to_idx"]
        self.idx_to_item = ckpt["idx_to_item"]
        self.sem_dim = int(ckpt["sem_dim"])
        self.feat_dim = int(ckpt["feat_dim"])

        d_cfg = self.cfg.ranking.din
        dummy_sem = np.zeros((len(self.idx_to_item) + 1, self.sem_dim), dtype=np.float32)
        dummy_feat = np.zeros((len(self.idx_to_item) + 1, self.feat_dim), dtype=np.float32)
        self.model = DINNet(
            num_items=len(self.idx_to_item),
            item_sem_matrix=dummy_sem,
            item_feat_matrix=dummy_feat,
            emb_dim=d_cfg.embedding_dim,
            dropout=d_cfg.dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        return self
