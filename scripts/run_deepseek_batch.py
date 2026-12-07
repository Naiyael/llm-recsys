"""Optional batch script: enrich sample users with live DeepSeek personas & run LLM-as-a-Judge audit.

Usage:
    # First set DEEPSEEK_API_KEY in .env
    python -m scripts.run_deepseek_batch --num-users 12
"""

from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.table import Table

from src.core.config import get_config
from src.core.schemas import RecommendationRequest
from src.eval.llm_judge import judge_recommendation_explanation
from src.pipeline.engine import RecommendationEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch enrich sample users with DeepSeek personas & LLM-as-a-Judge.")
    parser.add_argument("--num-users", type=int, default=10, help="Number of sample warm + cold-start users to enrich")
    args = parser.parse_args()

    console = Console()
    cfg = get_config()
    eng = RecommendationEngine(cfg).load()

    if not eng.llm_client.is_configured:
        console.print("[bold red]DEEPSEEK_API_KEY is not configured in .env![/bold red]")
        console.print("Copy .env.example to .env and set DEEPSEEK_API_KEY=sk-... first.")
        return

    users = eng.list_sample_users(limit=args.num_users)
    judge_rows = []

    for u in users:
        uid = u["user_id"]
        console.print(f"[cyan]Building live DeepSeek persona & reranking for {uid} ({u['segment']})...[/cyan]")
        persona = eng.get_or_build_persona(uid, force_refresh=True, allow_live_llm=True)
        rec = eng.recommend(
            RecommendationRequest(
                user_id=uid,
                top_k=5,
                use_llm_persona=True,
                use_llm_rerank=True,
                generate_explanations=True,
            )
        )
        if rec.items:
            top_item = rec.items[0]
            j = judge_recommendation_explanation(
                eng.llm_client, persona, top_item.item.model_dump(), top_item.explanation
            )
            judge_rows.append(
                {
                    "user_id": uid,
                    "segment": u["segment"],
                    "persona_title": persona.persona_title,
                    "top_item": top_item.item.title[:50],
                    "llm_rerank_applied": rec.llm_rerank_applied,
                    **j,
                }
            )

    table = Table(title="DeepSeek Live Persona & LLM-as-a-Judge Audit")
    table.add_column("User", style="cyan")
    table.add_column("Segment")
    table.add_column("Persona Title", style="green")
    table.add_column("Rel", justify="right")
    table.add_column("Faith", justify="right")
    table.add_column("Persuade", justify="right")
    for r in judge_rows:
        table.add_row(
            r["user_id"][:12],
            r["segment"],
            r["persona_title"],
            f"{r['relevance']:.1f}",
            f"{r['faithfulness']:.1f}",
            f"{r['persuasiveness']:.1f}",
        )
    console.print(table)

    out_path = cfg.paths.experiments_dir / "deepseek_judge_audit.json"
    out_path.write_text(json.dumps(judge_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = eng.llm_client.stats
    console.print(
        f"[bold green]Saved audit to {out_path} | Live calls={stats.live_calls} | "
        f"Tokens={stats.prompt_tokens + stats.completion_tokens} | Est. cost=${stats.estimated_cost_usd:.5f}[/bold green]"
    )


if __name__ == "__main__":
    main()
