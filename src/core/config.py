"""Application configuration loaded from YAML + .env overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class PathsConfig(BaseModel):
    raw_dir: Path
    processed_dir: Path
    vector_dir: Path
    artifact_dir: Path
    experiments_dir: Path
    sqlite_db: Path


class DatasetConfig(BaseModel):
    source: str = "amazon_2023"
    category: str = "All_Beauty+Health_and_Personal_Care"
    categories: list[str] = Field(default_factory=lambda: ["All_Beauty", "Health_and_Personal_Care"])
    base_review_url: str
    base_meta_url: str
    min_item_interactions: int = 3
    warm_user_min_interactions: int = 5
    cold_user_min_interactions: int = 2
    cold_user_max_interactions: int = 3
    max_warm_users: int = 4200
    max_cold_users: int = 1500
    max_items: int = 14000
    max_raw_reviews_scan: int = 750000
    positive_rating_threshold: float = 3.5


class EmbeddingConfig(BaseModel):
    model_name: str = "intfloat/multilingual-e5-small"
    batch_size: int = 128
    max_length: int = 256
    normalize: bool = True


class TwoTowerConfig(BaseModel):
    embedding_dim: int = 64
    hidden_dim: int = 128
    epochs: int = 22
    batch_size: int = 512
    lr: float = 0.002
    temperature: float = 0.07
    weight_decay: float = 0.0001


class SASRecConfig(BaseModel):
    max_seq_len: int = 30
    hidden_dim: int = 64
    num_heads: int = 2
    num_layers: int = 2
    dropout: float = 0.2
    epochs: int = 22
    batch_size: int = 256
    lr: float = 0.001


class RetrievalConfig(BaseModel):
    top_k_per_channel: int = 50
    merged_top_k: int = 120
    two_tower: TwoTowerConfig = Field(default_factory=TwoTowerConfig)
    sasrec: SASRecConfig = Field(default_factory=SASRecConfig)
    channel_weights: dict[str, dict[str, float]]


class LightGBMConfig(BaseModel):
    objective: str = "lambdarank"
    metric: str = "ndcg"
    ndcg_eval_at: list[int] = Field(default_factory=lambda: [5, 10])
    num_leaves: int = 31
    learning_rate: float = 0.05
    n_estimators: int = 280
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8


class DINConfig(BaseModel):
    embedding_dim: int = 64
    max_seq_len: int = 25
    epochs: int = 14
    batch_size: int = 256
    lr: float = 0.0015
    dropout: float = 0.2
    ensemble_lgbm_weight: float = 0.62


class MultiObjectivePreset(BaseModel):
    beta_quality: float = 0.0
    beta_gmv: float = 0.0


class RankingConfig(BaseModel):
    candidate_pool_size: int = 40
    negatives_per_positive: int = 4
    lightgbm: LightGBMConfig = Field(default_factory=LightGBMConfig)
    din: DINConfig = Field(default_factory=DINConfig)
    multi_objective: dict[str, MultiObjectivePreset] = Field(
        default_factory=lambda: {
            "precision": MultiObjectivePreset(beta_quality=0.0, beta_gmv=0.0),
            "quality": MultiObjectivePreset(beta_quality=0.28, beta_gmv=0.04),
            "gmv_balanced": MultiObjectivePreset(beta_quality=0.18, beta_gmv=0.22),
        }
    )


class DistillationConfig(BaseModel):
    teacher_train_users: int = 180
    eval_users_per_slice: int = 55
    candidate_k: int = 20
    student_hidden_dim: int = 96
    student_heads: int = 4
    student_layers: int = 2
    student_epochs: int = 35
    student_lr: float = 0.0015
    temperature: float = 0.30
    kl_weight: float = 0.55
    pairwise_weight: float = 0.35
    gt_weight: float = 0.10


class RouterConfig(BaseModel):
    drift_threshold: float = 0.45
    entropy_threshold: float = 0.86
    cold_start_to_llm: bool = True
    cross_domain_to_llm: bool = True


class CohortsConfig(BaseModel):
    min_k: int = 5
    max_k: int = 8
    scatter_max_points: int = 1200


class LLMConfig(BaseModel):
    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    api_key: str = ""
    temperature: float = 0.2
    timeout_seconds: float = 30.0
    max_retries: int = 2
    enable_cache: bool = True
    rerank_candidate_k: int = 20
    final_top_k: int = 10
    mmr_lambda: float = 0.72
    input_cost_per_1m_usd: float = 0.27
    output_cost_per_1m_usd: float = 1.10


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])


class AppConfig(BaseModel):
    project_name: str
    seed: int = 42
    device: str = "auto"
    paths: PathsConfig
    dataset: DatasetConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    ranking: RankingConfig
    distillation: DistillationConfig = Field(default_factory=DistillationConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    cohorts: CohortsConfig = Field(default_factory=CohortsConfig)
    llm: LLMConfig
    api: APIConfig

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def ensure_dirs(self) -> None:
        for p in [
            self.paths.raw_dir,
            self.paths.processed_dir,
            self.paths.vector_dir,
            self.paths.artifact_dir,
            self.paths.experiments_dir,
            self.paths.sqlite_db.parent,
        ]:
            p.mkdir(parents=True, exist_ok=True)


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@lru_cache(maxsize=1)
def get_config(config_path: str | None = None) -> AppConfig:
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    cfg_file = Path(config_path or os.getenv("APP_CONFIG_PATH") or (PROJECT_ROOT / "configs/default.yaml"))
    if not cfg_file.is_absolute():
        cfg_file = PROJECT_ROOT / cfg_file
    with cfg_file.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    paths_raw = raw["paths"]
    paths = PathsConfig(
        raw_dir=_resolve_path(paths_raw["raw_dir"]),
        processed_dir=_resolve_path(paths_raw["processed_dir"]),
        vector_dir=_resolve_path(paths_raw["vector_dir"]),
        artifact_dir=_resolve_path(paths_raw["artifact_dir"]),
        experiments_dir=_resolve_path(paths_raw["experiments_dir"]),
        sqlite_db=_resolve_path(paths_raw["sqlite_db"]),
    )

    llm_raw = dict(raw["llm"])
    env_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENCODE_GO_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or ""
    ).strip()
    llm_raw["api_key"] = env_key

    env_base = (
        os.getenv("LLM_BASE_URL")
        or os.getenv("OPENCODE_GO_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or ""
    ).strip()
    if env_base:
        llm_raw["base_url"] = env_base.rstrip("/")

    env_model = (
        os.getenv("LLM_MODEL")
        or os.getenv("OPENCODE_GO_MODEL")
        or os.getenv("DEEPSEEK_MODEL")
        or ""
    ).strip()
    if env_model:
        llm_raw["model"] = env_model

    if os.getenv("LLM_INPUT_COST_PER_1M") is not None:
        try:
            llm_raw["input_cost_per_1m_usd"] = float(os.getenv("LLM_INPUT_COST_PER_1M", "0"))
        except ValueError:
            pass
    if os.getenv("LLM_OUTPUT_COST_PER_1M") is not None:
        try:
            llm_raw["output_cost_per_1m_usd"] = float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0"))
        except ValueError:
            pass

    from src.core.llm_providers import infer_provider_id

    llm_raw["provider"] = infer_provider_id(
        str(llm_raw.get("base_url", "")),
        os.getenv("LLM_PROVIDER") or llm_raw.get("provider"),
    )

    cfg = AppConfig(
        project_name=raw["project"]["name"],
        seed=raw["project"]["seed"],
        device=raw["project"]["device"],
        paths=paths,
        dataset=DatasetConfig(**raw["dataset"]),
        embedding=EmbeddingConfig(**raw["embedding"]),
        retrieval=RetrievalConfig(**raw["retrieval"]),
        ranking=RankingConfig(**raw["ranking"]),
        distillation=DistillationConfig(**(raw.get("distillation") or {})),
        router=RouterConfig(**(raw.get("router") or {})),
        cohorts=CohortsConfig(**(raw.get("cohorts") or {})),
        llm=LLMConfig(**llm_raw),
        api=APIConfig(**raw["api"]),
    )
    cfg.ensure_dirs()
    return cfg
