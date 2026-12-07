"""High-concurrency FastAPI serving stress test measuring real QPS, P50/P95/P99 latency, and error rate."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone

import httpx
import numpy as np
from rich.console import Console
from rich.table import Table

from src.core.config import get_config


async def run_load_test(
    base_url: str = "http://127.0.0.1:8000",
    concurrency: int = 20,
    total_requests: int = 160,
    rerank_mode: str = "distilled",
) -> dict:
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        users_resp = await client.get("/api/v1/users?limit=20")
        users_resp.raise_for_status()
        user_ids = [u["user_id"] for u in users_resp.json()["users"]]

        # Warm-up all sampled users so personas & model caches reflect steady-state online serving
        for uid in user_ids:
            await client.post(
                "/api/v1/recommend",
                json={
                    "user_id": uid,
                    "top_k": 10,
                    "use_llm_persona": True,
                    "use_llm_rerank": True,
                    "rerank_mode": rerank_mode,
                    "ranking_model": "ensemble",
                    "objective_mode": "precision",
                },
            )

        sem = asyncio.Semaphore(concurrency)
        latencies: list[float] = []
        errors = 0

        async def _one(i: int) -> None:
            nonlocal errors
            uid = user_ids[i % len(user_ids)]
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post(
                        "/api/v1/recommend",
                        json={
                            "user_id": uid,
                            "top_k": 10,
                            "use_llm_persona": True,
                            "use_llm_rerank": True,
                            "rerank_mode": rerank_mode,
                            "ranking_model": "ensemble",
                            "objective_mode": "precision",
                        },
                    )
                    if r.status_code != 200:
                        errors += 1
                    else:
                        latencies.append((time.perf_counter() - t0) * 1000.0)
                except Exception:
                    errors += 1

        t_start = time.perf_counter()
        await asyncio.gather(*[_one(i) for i in range(total_requests)])
        wall_sec = time.perf_counter() - t_start

    arr = np.asarray(latencies, dtype=np.float32) if latencies else np.array([0.0])
    return {
        "rerank_mode": rerank_mode,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(latencies),
        "errors": errors,
        "error_rate_pct": round((errors / max(1, total_requests)) * 100.0, 2),
        "wall_seconds": round(wall_sec, 2),
        "qps": round(len(latencies) / max(1e-3, wall_sec), 2),
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "mean": round(float(np.mean(arr)), 2),
        },
    }


def main() -> None:
    console = Console()
    cfg = get_config()
    console.print("[bold cyan]Running FastAPI Serving Stress Test (Concurrency=20)...[/bold cyan]")
    res_dist = asyncio.run(run_load_test(concurrency=20, total_requests=160, rerank_mode="distilled"))
    res_mmr = asyncio.run(run_load_test(concurrency=20, total_requests=160, rerank_mode="none"))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": cfg.resolve_device(),
        "benchmarks": [res_dist, res_mmr],
    }
    out_path = cfg.paths.experiments_dir / "serving_load_test.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    table = Table(title="FastAPI Concurrent Serving Benchmark (Concurrency=20, N=160)")
    table.add_column("Mode", style="cyan")
    table.add_column("QPS", justify="right", style="green")
    table.add_column("P50 ms", justify="right")
    table.add_column("P95 ms", justify="right")
    table.add_column("P99 ms", justify="right")
    table.add_column("Error %", justify="right")
    for r in payload["benchmarks"]:
        table.add_row(
            r["rerank_mode"],
            f"{r['qps']:.1f}",
            f"{r['latency_ms']['p50']:.1f}",
            f"{r['latency_ms']['p95']:.1f}",
            f"{r['latency_ms']['p99']:.1f}",
            f"{r['error_rate_pct']:.1f}%",
        )
    console.print(table)
    console.print(f"[bold green]Saved serving load test report to {out_path}[/bold green]")


if __name__ == "__main__":
    main()
