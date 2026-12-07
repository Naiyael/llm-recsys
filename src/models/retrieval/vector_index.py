"""Cross-lingual semantic embedding generator & domain-aware FAISS vector index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.core.config import AppConfig, get_config


class SemanticVectorIndex:
    """Encodes catalog items and queries into a shared multilingual semantic vector space with domain filtering."""

    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or get_config()
        self._model: SentenceTransformer | None = None
        self.item_ids: list[str] = []
        self.item_domains: list[str] = []
        self.item_id_to_idx: dict[str, int] = {}
        self.embeddings: np.ndarray | None = None
        self.index: faiss.IndexFlatIP | None = None
        self._domain_indices: dict[str, tuple[faiss.IndexFlatIP, list[str]]] = {}

    @property
    def _is_e5(self) -> bool:
        return "e5" in self.cfg.embedding.model_name.lower()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            device = self.cfg.resolve_device()
            self._model = SentenceTransformer(self.cfg.embedding.model_name, device=device)
        return self._model

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        prefixed = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        vecs = model.encode(
            prefixed,
            batch_size=self.cfg.embedding.batch_size,
            show_progress_bar=len(texts) > 256,
            normalize_embeddings=self.cfg.embedding.normalize,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        model = self._get_model()
        prefixed = [f"query: {q}" for q in queries] if self._is_e5 else queries
        vecs = model.encode(
            prefixed,
            batch_size=min(64, max(1, len(queries))),
            show_progress_bar=False,
            normalize_embeddings=self.cfg.embedding.normalize,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def _build_domain_subindices(self) -> None:
        self._domain_indices = {}
        if self.embeddings is None or not self.item_domains:
            return
        dim = self.embeddings.shape[1]
        dom_buckets: dict[str, list[int]] = {}
        for idx, dom in enumerate(self.item_domains):
            dom_buckets.setdefault(dom, []).append(idx)
        for dom, idxs in dom_buckets.items():
            sub_embs = np.ascontiguousarray(self.embeddings[idxs], dtype=np.float32)
            sub_idx = faiss.IndexFlatIP(dim)
            sub_idx.add(sub_embs)
            self._domain_indices[dom] = (sub_idx, [self.item_ids[i] for i in idxs])

    def build_from_items(self, items_df: pd.DataFrame, save: bool = True) -> None:
        self.item_ids = items_df["item_id"].astype(str).tolist()
        self.item_domains = (
            items_df["domain"].astype(str).tolist()
            if "domain" in items_df.columns
            else ["All_Beauty"] * len(self.item_ids)
        )
        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        texts = items_df["semantic_text"].astype(str).tolist()
        self.embeddings = self.encode_passages(texts)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)
        self._build_domain_subindices()

        if save:
            self.save()

    def save(self, directory: Path | None = None) -> None:
        out = directory or self.cfg.paths.vector_dir
        out.mkdir(parents=True, exist_ok=True)
        assert self.embeddings is not None and self.index is not None
        np.save(out / "item_embeddings.npy", self.embeddings)
        with (out / "item_ids.json").open("w", encoding="utf-8") as f:
            json.dump(self.item_ids, f)
        with (out / "item_domains.json").open("w", encoding="utf-8") as f:
            json.dump(self.item_domains, f)
        faiss.write_index(self.index, str(out / "items.faiss"))

    def load(self, directory: Path | None = None) -> "SemanticVectorIndex":
        out = directory or self.cfg.paths.vector_dir
        self.embeddings = np.load(out / "item_embeddings.npy").astype(np.float32)
        with (out / "item_ids.json").open("r", encoding="utf-8") as f:
            self.item_ids = json.load(f)
        dom_file = out / "item_domains.json"
        if dom_file.exists():
            with dom_file.open("r", encoding="utf-8") as f:
                self.item_domains = json.load(f)
        else:
            # Backfill from processed items.parquet if migrating from older index
            items_p = self.cfg.paths.processed_dir / "items.parquet"
            if items_p.exists():
                idf = pd.read_parquet(items_p, columns=["item_id", "domain"]) if "domain" in pd.read_parquet(items_p).columns else None
                if idf is not None:
                    dm = idf.set_index("item_id")["domain"].to_dict()
                    self.item_domains = [str(dm.get(iid, "All_Beauty")) for iid in self.item_ids]
                else:
                    self.item_domains = ["All_Beauty"] * len(self.item_ids)
            else:
                self.item_domains = ["All_Beauty"] * len(self.item_ids)
        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.index = faiss.read_index(str(out / "items.faiss"))
        self._build_domain_subindices()
        return self

    def get_item_embedding(self, item_id: str) -> np.ndarray | None:
        if self.embeddings is None:
            return None
        idx = self.item_id_to_idx.get(item_id)
        return None if idx is None else self.embeddings[idx]

    def search_by_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 50,
        exclude_ids: Iterable[str] = (),
        domain_filter: str | None = None,
    ) -> list[tuple[str, float]]:
        assert self.index is not None
        excluded = set(exclude_ids)
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        if norm[0, 0] > 0:
            q = q / norm

        if domain_filter and domain_filter in self._domain_indices:
            target_index, target_ids = self._domain_indices[domain_filter]
        else:
            target_index, target_ids = self.index, self.item_ids

        fetch_k = min(len(target_ids), top_k + len(excluded) + 20)
        if fetch_k <= 0:
            return []
        scores, indices = target_index.search(q, fetch_k)
        results: list[tuple[str, float]] = []
        for sc, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            iid = target_ids[int(idx)]
            if iid in excluded:
                continue
            results.append((iid, float(sc)))
            if len(results) >= top_k:
                break
        return results

    def search_by_text(
        self,
        query_text: str,
        top_k: int = 50,
        exclude_ids: Iterable[str] = (),
        domain_filter: str | None = None,
    ) -> list[tuple[str, float]]:
        qvec = self.encode_queries([query_text])[0]
        return self.search_by_vector(qvec, top_k=top_k, exclude_ids=exclude_ids, domain_filter=domain_filter)
