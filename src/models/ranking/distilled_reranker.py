"""LLM-to-Small-Model Knowledge Distillation Reranker (Set-Attention Listwise Student on RTX 4070)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import AppConfig, get_config

STUDENT_FEAT_DIM = 14


def build_listwise_student_features(
    candidates: list[dict[str, Any]],
    item_emb_lookup: dict[str, np.ndarray],
    user_hist_vec: np.ndarray | None,
    persona_vec: np.ndarray | None,
    user_avg_price: float,
    is_cold_start: bool,
    is_multi_domain: bool,
) -> np.ndarray:
    """
    Build [K, STUDENT_FEAT_DIM] listwise context-aware features for the Distilled Student Reranker.
    Includes cross-candidate listwise context (intra-list similarity & brand/category concentration)
    so the Set-Attention Student learns both DeepSeek's relevance judgment AND diversity shaping.
    """
    k = len(candidates)
    mat = np.zeros((k, STUDENT_FEAT_DIM), dtype=np.float32)
    if k == 0:
        return mat

    # Pre-fetch embeddings for intra-list similarity calculation
    embs: list[np.ndarray | None] = [item_emb_lookup.get(str(c["item_id"])) for c in candidates]
    valid_vecs = [e for e in embs if e is not None]
    list_centroid = np.mean(valid_vecs, axis=0).astype(np.float32) if valid_vecs else None
    if list_centroid is not None:
        nrm = np.linalg.norm(list_centroid)
        if nrm > 0:
            list_centroid = list_centroid / nrm

    cat_counts: dict[str, int] = {}
    brand_counts: dict[str, int] = {}
    for c in candidates:
        cat_counts[str(c.get("category", ""))] = cat_counts.get(str(c.get("category", "")), 0) + 1
        brand_counts[str(c.get("brand", ""))] = brand_counts.get(str(c.get("brand", "")), 0) + 1

    u_p = max(1.0, float(user_avg_price))
    for i, c in enumerate(candidates):
        e = embs[i]
        ch = c.get("channel_scores") or {}
        p_sim = float(np.clip(float(persona_vec @ e), -1.0, 1.0)) if (persona_vec is not None and e is not None) else 0.0
        h_sim = float(np.clip(float(user_hist_vec @ e), -1.0, 1.0)) if (user_hist_vec is not None and e is not None) else 0.0
        centroid_sim = float(np.clip(float(list_centroid @ e), -1.0, 1.0)) if (list_centroid is not None and e is not None) else 0.5

        price = float(c.get("price", 20.0))
        cat_share = cat_counts.get(str(c.get("category", "")), 1) / float(k)
        brand_share = brand_counts.get(str(c.get("brand", "")), 1) / float(k)

        mat[i] = [
            float(c.get("ranking_score", 0.5)),
            float(c.get("lgbm_score", c.get("ranking_score", 0.5))),
            float(c.get("din_score", 0.5)),
            p_sim,
            h_sim,
            float(ch.get("two_tower", 0.5)),
            float(ch.get("sasrec", 0.5)),
            float(c.get("average_rating", 4.0)) / 5.0,
            math.log1p(max(0, int(c.get("rating_number", 0)))) / 10.0,
            min(4.0, price / u_p) / 4.0,
            centroid_sim,
            cat_share,
            brand_share,
            1.0 if (is_cold_start or is_multi_domain) else 0.0,
        ]
    return np.nan_to_num(mat, nan=0.0, posinf=1.0, neginf=-1.0)


class SetAttentionRerankNet(nn.Module):
    """Permutation-equivariant Set-Attention Transformer distilled from DeepSeek Listwise Teacher."""

    def __init__(
        self,
        in_dim: int = STUDENT_FEAT_DIM,
        hidden_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Learnable residual blend anchored to base ensemble ranking score (feature 0)
        self.base_weight = nn.Parameter(torch.tensor(0.35))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, K, F] -> logits [B, K]."""
        h = self.in_proj(x)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        delta = self.score_head(h).squeeze(-1)
        return delta + torch.clamp(self.base_weight, 0.0, 1.5) * x[:, :, 0]


class DistilledStudentReranker:
    """
    Knowledge-distilled listwise reranker trained from DeepSeek Teacher soft scores & preference pairs.
    Delivers <20ms local listwise reranking at $0 online token cost.
    """

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or get_config()
        self.device = torch.device(self.cfg.resolve_device())
        self.model: SetAttentionRerankNet | None = None
        self.is_trained: bool = False
        self.training_meta: dict[str, Any] = {}

    def fit_from_teacher(
        self,
        feature_lists: list[np.ndarray],
        teacher_scores_list: list[np.ndarray],
        gt_masks_list: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """
        Train with Joint Distillation Loss:
          L = w_kl * KL(softmax(teacher/T) || softmax(student/T))
            + w_pair * PairwiseMarginLoss(student_i - student_j for teacher_i > teacher_j)
            + w_gt * GroundTruthAnchorLoss (when ground truth item is in candidate list)
        """
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        dcfg = self.cfg.distillation
        max_k = max(len(x) for x in feature_lists)
        n_groups = len(feature_lists)

        X_pad = np.zeros((n_groups, max_k, STUDENT_FEAT_DIM), dtype=np.float32)
        T_pad = np.zeros((n_groups, max_k), dtype=np.float32)
        M_pad = np.ones((n_groups, max_k), dtype=bool)  # True = padded
        G_pad = np.zeros((n_groups, max_k), dtype=np.float32)

        for i in range(n_groups):
            k = len(feature_lists[i])
            X_pad[i, :k] = np.nan_to_num(feature_lists[i], nan=0.0, posinf=1.0, neginf=-1.0)
            T_pad[i, :k] = np.nan_to_num(teacher_scores_list[i], nan=0.5, posinf=1.0, neginf=0.0)
            M_pad[i, :k] = False
            if gt_masks_list is not None:
                G_pad[i, :k] = np.nan_to_num(gt_masks_list[i], nan=0.0, posinf=1.0, neginf=0.0)

        # Standardize features across training lists for rock-solid Transformer convergence
        valid_vals = X_pad[~M_pad]
        f_mean = np.mean(valid_vals, axis=0).astype(np.float32)
        f_std = np.std(valid_vals, axis=0).astype(np.float32) + 1e-5
        X_pad = np.where(M_pad[:, :, None], 0.0, np.clip((X_pad - f_mean) / f_std, -5.0, 5.0)).astype(np.float32)
        self._feat_mean = f_mean
        self._feat_std = f_std

        # 85/15 train/val split across teacher lists
        perm = np.random.default_rng(self.cfg.seed).permutation(n_groups)
        split = max(1, int(n_groups * 0.85))
        tr_idx = perm[:split]
        va_idx = perm[split:] if split < n_groups else perm[: max(1, n_groups // 5)]

        X_tr = torch.from_numpy(X_pad[tr_idx]).to(self.device)
        T_tr = torch.from_numpy(T_pad[tr_idx]).to(self.device)
        M_tr = torch.from_numpy(M_pad[tr_idx]).to(self.device)
        G_tr = torch.from_numpy(G_pad[tr_idx]).to(self.device)

        X_va = torch.from_numpy(X_pad[va_idx]).to(self.device)
        T_va = torch.from_numpy(T_pad[va_idx]).to(self.device)
        M_va = torch.from_numpy(M_pad[va_idx]).to(self.device)

        self.model = SetAttentionRerankNet(
            in_dim=STUDENT_FEAT_DIM,
            hidden_dim=dcfg.student_hidden_dim,
            num_heads=dcfg.student_heads,
            num_layers=dcfg.student_layers,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=dcfg.student_lr, weight_decay=5e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, dcfg.student_epochs))
        temp = float(dcfg.temperature)

        best_val_kendall = -1.0
        best_state = None
        batch_size = 32
        last_loss = 0.0

        for _ in range(dcfg.student_epochs):
            self.model.train()
            order = torch.randperm(len(X_tr), device=self.device)
            ep_loss = 0.0
            steps = 0
            for start in range(0, len(X_tr), batch_size):
                idx = order[start : start + batch_size]
                bx, bt, bm, bg = X_tr[idx], T_tr[idx], M_tr[idx], G_tr[idx]
                # Pass mask only if any token is actually padded (avoids PyTorch cu126 SDPA edge NaN)
                use_mask = bm if bm.any() else None
                logits = torch.clamp(self.model(bx, key_padding_mask=use_mask), -20.0, 20.0)
                valid_f = (~bm).float()
                logits_masked = logits.masked_fill(bm, -1e4)
                bt_masked = bt.masked_fill(bm, -1e4)

                # 1. NaN-safe ListNet KL Divergence loss against DeepSeek Teacher soft distribution
                teacher_prob = F.softmax(bt_masked / temp, dim=-1) * valid_f
                teacher_prob = teacher_prob / teacher_prob.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                student_log_prob = F.log_softmax(logits_masked / temp, dim=-1)
                teacher_log_prob = torch.log(teacher_prob.clamp(min=1e-8))
                kl_elem = (teacher_prob * (teacher_log_prob - student_log_prob)) * valid_f
                kl_loss = kl_elem.sum(dim=-1).mean()

                # 2. Pairwise Margin Ranking Loss on Teacher preference pairs (t_i - t_j > 0.04)
                valid_pair = (~bm.unsqueeze(2)) & (~bm.unsqueeze(1))
                t_diff = bt.unsqueeze(2) - bt.unsqueeze(1)
                pref_mask = valid_pair & (t_diff > 0.04)
                if pref_mask.any():
                    s_diff = logits.unsqueeze(2) - logits.unsqueeze(1)
                    pair_loss = F.softplus(-s_diff[pref_mask] * 3.0).mean()
                else:
                    pair_loss = torch.tensor(0.0, device=self.device)

                # 3. Ground-truth anchor loss (where ground truth target exists in list)
                has_gt = bg.sum(dim=-1) > 0
                if has_gt.any():
                    gt_logp = F.log_softmax(logits_masked[has_gt], dim=-1)
                    gt_loss = -(gt_logp * bg[has_gt] * valid_f[has_gt]).sum(dim=-1).mean()
                else:
                    gt_loss = torch.tensor(0.0, device=self.device)

                loss = dcfg.kl_weight * kl_loss + dcfg.pairwise_weight * pair_loss + dcfg.gt_weight * gt_loss
                if not torch.isfinite(loss):
                    continue
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
                optimizer.step()
                ep_loss += float(loss.item())
                steps += 1
            scheduler.step()
            last_loss = ep_loss / max(1, steps)

            # Evaluate pairwise agreement (concordance rate) with DeepSeek Teacher on validation lists
            self.model.eval()
            with torch.no_grad():
                va_use_mask = M_va if M_va.any() else None
                va_logits = self.model(X_va, key_padding_mask=va_use_mask)
                agrees = []
                for j in range(len(X_va)):
                    valid_k = int((~M_va[j]).sum().item())
                    if valid_k < 2:
                        continue
                    t_v = T_va[j, :valid_k].cpu().numpy()
                    s_v = va_logits[j, :valid_k].cpu().numpy()
                    td = t_v[:, None] - t_v[None, :]
                    sd = s_v[:, None] - s_v[None, :]
                    mask_p = td > 0.05
                    if mask_p.any():
                        agrees.append(float((sd[mask_p] > 0).mean()))
                concordance = float(np.mean(agrees)) if agrees else 0.0
                if concordance >= best_val_kendall:
                    best_val_kendall = concordance
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self.is_trained = True
        self.training_meta = {
            "num_teacher_lists": n_groups,
            "final_distill_loss": round(last_loss, 4),
            "val_teacher_pairwise_agreement": round(best_val_kendall, 4),
        }
        return self.training_meta

    @torch.no_grad()
    def rerank(
        self,
        candidates: list[dict[str, Any]],
        item_emb_lookup: dict[str, np.ndarray],
        user_hist_vec: np.ndarray | None,
        persona_vec: np.ndarray | None,
        user_avg_price: float,
        is_cold_start: bool,
        is_multi_domain: bool,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        pool = [dict(c) for c in candidates[: max(top_k, self.cfg.distillation.candidate_k)]]
        if self.model is None or not self.is_trained:
            for c in pool:
                c["rerank_score"] = float(c.get("ranking_score", 0.5))
            return pool[:top_k]

        feats = build_listwise_student_features(
            pool, item_emb_lookup, user_hist_vec, persona_vec, user_avg_price, is_cold_start, is_multi_domain
        )
        if getattr(self, "_feat_mean", None) is not None and getattr(self, "_feat_std", None) is not None:
            feats = np.clip((feats - self._feat_mean) / self._feat_std, -5.0, 5.0).astype(np.float32)
        x_t = torch.from_numpy(feats[None, :, :]).to(self.device)
        self.model.eval()
        logits = self.model(x_t)[0].cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))

        for i, c in enumerate(pool):
            c["rerank_score"] = round(float(probs[i]), 5)
        pool.sort(key=lambda x: x["rerank_score"], reverse=True)
        return pool[:top_k]

    def save(self, path: Path) -> None:
        assert self.model is not None
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "training_meta": self.training_meta,
                "feat_mean": getattr(self, "_feat_mean", None),
                "feat_std": getattr(self, "_feat_std", None),
            },
            path,
        )

    def load(self, path: Path) -> "DistilledStudentReranker":
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        dcfg = self.cfg.distillation
        self.model = SetAttentionRerankNet(
            in_dim=STUDENT_FEAT_DIM,
            hidden_dim=dcfg.student_hidden_dim,
            num_heads=dcfg.student_heads,
            num_layers=dcfg.student_layers,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.is_trained = True
        self.training_meta = ckpt.get("training_meta", {})
        self._feat_mean = ckpt.get("feat_mean", None)
        self._feat_std = ckpt.get("feat_std", None)
        return self
