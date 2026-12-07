"""Full-Catalog Softmax Semantic-Primary SASRec (Self-Attentive Sequential Recommendation) in PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.core.config import AppConfig, get_config


class _SeqDataset(Dataset):
    def __init__(self, seqs: list[list[int]], max_len: int) -> None:
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        for seq in seqs:
            if len(seq) < 2:
                continue
            trimmed = seq[-(max_len + 1) :]
            inp = trimmed[:-1]
            tgt = trimmed[1:]
            pad_len = max_len - len(inp)
            # Right-padding guarantees pos 0 is always a valid non-pad token, so causal + padding mask never creates all-masked rows (no SDPA NaN)
            inp_arr = np.array(inp + [0] * pad_len, dtype=np.int64)
            tgt_arr = np.array(tgt + [0] * pad_len, dtype=np.int64)
            self.samples.append((inp_arr, tgt_arr))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


class SASRecNet(nn.Module):
    """Causal Transformer sequence encoder with Semantic-Primary Residual item representations."""

    def __init__(
        self,
        num_items: int,
        item_sem_matrix: np.ndarray,
        max_seq_len: int = 30,
        hidden_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.hidden_dim = hidden_dim
        self.num_items = num_items
        self.item_id_emb = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        nn.init.normal_(self.item_id_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_id_emb.weight[0].zero_()

        self.register_buffer("item_sem_buf", torch.from_numpy(item_sem_matrix.astype(np.float32)))
        self.sem_proj = nn.Sequential(
            nn.Linear(item_sem_matrix.shape[1], hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.emb_drop = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(hidden_dim)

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
        self.out_norm = nn.LayerNorm(hidden_dim)

    def get_item_representations(self, item_indices: torch.Tensor) -> torch.Tensor:
        """Semantic backbone + small collaborative ID residual for sparse generalization."""
        sem_e = self.sem_proj(self.item_sem_buf[item_indices])
        id_e = self.item_id_emb(item_indices)
        rep = sem_e + 0.25 * id_e
        mask = (item_indices != 0).unsqueeze(-1).float()
        return F.normalize(rep, p=2, dim=-1) * mask

    def all_catalog_vectors(self) -> torch.Tensor:
        """Compute normalized [num_items, D] matrix for exact Full-Catalog Softmax."""
        sem_all = self.sem_proj(self.item_sem_buf[1:])
        id_all = self.item_id_emb.weight[1:]
        return F.normalize(sem_all + 0.25 * id_all, p=2, dim=-1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = seq.shape
        pos = torch.arange(seq_len, device=seq.device).unsqueeze(0).expand(bsz, -1)
        item_reps = self.get_item_representations(seq)
        x = item_reps + self.pos_emb(pos)
        x = self.emb_drop(self.emb_norm(x))

        causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=seq.device, dtype=torch.bool), diagonal=1)
        key_padding_mask = seq == 0
        # Guarantee position 0 is unmasked so every query q >= 0 attends to at least k = 0
        if key_padding_mask[:, 0].any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[:, 0] = False

        kpm = key_padding_mask if key_padding_mask.any() else None
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=kpm)
        # Residual shortcut to recent item representation accelerates sparse convergence
        return F.normalize(self.out_norm(h + 0.35 * item_reps), p=2, dim=-1)


class SASRecRetriever:
    """Full-Catalog Softmax SASRec capturing dynamic sequential & cross-domain intent."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or get_config()
        self.device = torch.device(self.cfg.resolve_device())
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.model: SASRecNet | None = None
        self.all_item_vecs: np.ndarray | None = None
        self.sem_dim: int = 384

    def fit(
        self,
        train_df: pd.DataFrame,
        item_sem_embeddings: np.ndarray,
        item_ids_order: list[str],
    ) -> dict[str, float]:
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.idx_to_item = list(item_ids_order)
        self.item_to_idx = {iid: idx + 1 for idx, iid in enumerate(self.idx_to_item)}
        num_items = len(self.idx_to_item)
        self.sem_dim = item_sem_embeddings.shape[1]

        item_sem_padded = np.vstack(
            [np.zeros((1, self.sem_dim), dtype=np.float32), item_sem_embeddings.astype(np.float32)]
        )

        seqs: list[list[int]] = []
        for _, grp in train_df.sort_values(["user_id", "timestamp"]).groupby("user_id", sort=False):
            seq = [self.item_to_idx[str(iid)] for iid in grp["item_id"] if str(iid) in self.item_to_idx]
            if len(seq) >= 2:
                seqs.append(seq)

        s_cfg = self.cfg.retrieval.sasrec
        ds = _SeqDataset(seqs, max_len=s_cfg.max_seq_len)
        loader = DataLoader(ds, batch_size=64, shuffle=True)

        self.model = SASRecNet(
            num_items=num_items,
            item_sem_matrix=item_sem_padded,
            max_seq_len=s_cfg.max_seq_len,
            hidden_dim=s_cfg.hidden_dim,
            num_heads=s_cfg.num_heads,
            num_layers=s_cfg.num_layers,
            dropout=s_cfg.dropout,
        ).to(self.device)

        epochs = max(20, s_cfg.epochs)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=max(2e-3, s_cfg.lr * 1.5), weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        last_loss = 0.0
        self.model.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            steps = 0
            for x_seq, y_tgt in loader:
                x_seq = x_seq.to(self.device)
                y_tgt = y_tgt.to(self.device)

                seq_out = self.model(x_seq)  # [B, L, D]
                valid_mask = y_tgt != 0
                if not valid_mask.any():
                    continue

                h_valid = seq_out[valid_mask]  # [M, D]
                pos_cls = y_tgt[valid_mask] - 1  # 0-based class index [0..N-1]

                # Exact Full-Catalog Softmax eliminates negative-sampling bias completely!
                all_i_vecs = self.model.all_catalog_vectors()  # [N, D]
                logits = (h_valid @ all_i_vecs.T) / 0.1
                loss = F.cross_entropy(logits, pos_cls, label_smoothing=0.05)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                steps += 1
            scheduler.step()
            last_loss = epoch_loss / max(1, steps)

        self._precompute_item_vectors()
        return {"final_train_loss": round(last_loss, 4), "num_train_sequences": len(seqs)}

    @torch.no_grad()
    def _precompute_item_vectors(self) -> None:
        assert self.model is not None
        self.model.eval()
        self.all_item_vecs = self.model.all_catalog_vectors().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_sequence(self, history_item_ids: list[str]) -> np.ndarray | None:
        if self.model is None or not history_item_ids:
            return None
        idxs = [self.item_to_idx[iid] for iid in history_item_ids if iid in self.item_to_idx]
        if not idxs:
            return None
        max_len = self.cfg.retrieval.sasrec.max_seq_len
        trimmed = idxs[-max_len:]
        # Right-padded training starts at pos 0, so inference passes exact unpadded sequence cleanly!
        seq = torch.tensor([trimmed], dtype=torch.long, device=self.device)
        self.model.eval()
        h = self.model(seq)
        vec = h[0, -1].cpu().numpy().astype(np.float32)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def retrieve_from_history(
        self,
        history_item_ids: list[str],
        top_k: int = 50,
        exclude_ids: Iterable[str] = (),
    ) -> list[tuple[str, float]]:
        if self.all_item_vecs is None:
            return []
        q_vec = self.encode_sequence(history_item_ids)
        if q_vec is None:
            return []
        scores = self.all_item_vecs @ q_vec
        excluded = set(exclude_ids) | set(history_item_ids)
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

    def score_candidates(self, history_item_ids: list[str], candidate_item_ids: list[str]) -> dict[str, float]:
        if self.all_item_vecs is None:
            return {iid: 0.5 for iid in candidate_item_ids}
        q_vec = self.encode_sequence(history_item_ids)
        if q_vec is None:
            return {iid: 0.5 for iid in candidate_item_ids}
        out: dict[str, float] = {}
        for iid in candidate_item_ids:
            idx = self.item_to_idx.get(iid)
            if idx is None:
                out[iid] = 0.5
            else:
                out[iid] = float((float(self.all_item_vecs[idx - 1] @ q_vec) + 1.0) * 0.5)
        return out

    def save(self, path: Path) -> None:
        assert self.model is not None
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "item_to_idx": self.item_to_idx,
                "idx_to_item": self.idx_to_item,
                "all_item_vecs": self.all_item_vecs,
                "sem_dim": self.sem_dim,
            },
            path,
        )

    def load(self, path: Path) -> "SASRecRetriever":
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.item_to_idx = ckpt["item_to_idx"]
        self.idx_to_item = ckpt["idx_to_item"]
        self.all_item_vecs = ckpt["all_item_vecs"]
        self.sem_dim = int(ckpt["sem_dim"])

        s_cfg = self.cfg.retrieval.sasrec
        dummy_sem = np.zeros((len(self.idx_to_item) + 1, self.sem_dim), dtype=np.float32)
        self.model = SASRecNet(
            num_items=len(self.idx_to_item),
            item_sem_matrix=dummy_sem,
            max_seq_len=s_cfg.max_seq_len,
            hidden_dim=s_cfg.hidden_dim,
            num_heads=s_cfg.num_heads,
            num_layers=s_cfg.num_layers,
            dropout=s_cfg.dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        return self
