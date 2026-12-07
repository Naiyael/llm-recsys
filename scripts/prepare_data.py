"""CLI script for Phase 0: Download, preprocess, and split Amazon Reviews 2023."""

from __future__ import annotations

import json
from rich.console import Console
from rich.table import Table

from src.core.config import get_config
from src.data.amazon_loader import build_processed_amazon_dataset
from src.data.splitter import temporal_leave_last_split


def main() -> None:
    console = Console()
    cfg = get_config()
    console.print(f"[bold cyan]Phase 0: Preparing dataset {cfg.dataset.source}/{cfg.dataset.category}...[/bold cyan]")
    interactions, items = build_processed_amazon_dataset(cfg)
    _, _, _, eda = temporal_leave_last_split(interactions, items, cfg)

    table = Table(title="Dataset EDA Summary (Leak-Free Temporal Split)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for k in [
        "dataset",
        "total_users",
        "warm_users",
        "cold_start_users",
        "multi_domain_users",
        "cross_domain_test_cases",
        "total_items",
        "total_interactions",
        "train_interactions",
        "val_interactions",
        "test_interactions",
        "matrix_sparsity",
        "positive_ratio",
        "avg_rating",
        "temporal_leakage_verified",
    ]:
        table.add_row(k, str(eda[k]))
    console.print(table)
    console.print("[bold green]EDA report saved to:[/bold green]", str(cfg.paths.processed_dir / "eda_report.json"))
    console.print(json.dumps(eda["category_distribution"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
