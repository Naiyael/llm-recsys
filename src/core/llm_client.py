"""Unified DeepSeek (OpenAI-compatible) LLM gateway with SQLite caching, retries, and observability."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator, TypeVar

from openai import OpenAI
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from src.core.config import AppConfig, get_config
from src.core.database import LocalDatabase

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMCallMeta:
    model: str
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    stored_live_latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    error: str | None = None


@dataclass
class LLMGatewayStats:
    total_calls: int = 0
    cache_hits: int = 0
    live_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    failures: int = 0


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    # Strip <think>...</think> reasoning blocks emitted by R1 / V4 / QwQ / GLM / Kimi thinking models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    # Extract outermost JSON object if extra prose wraps it
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class DeepSeekClient:
    """OpenAI-compatible client tailored for DeepSeek with SQLite cache and strict JSON validation."""

    def __init__(self, cfg: AppConfig | None = None, db: LocalDatabase | None = None) -> None:
        self.cfg = cfg or get_config()
        self.db = db or LocalDatabase(self.cfg.paths.sqlite_db)
        self.stats = LLMGatewayStats()
        self._client: OpenAI | None = None
        self._session_id: str = f"llm-recsys-{uuid.uuid4().hex[:16]}"
        self._disable_reasoning_effort: set[tuple[str, str]] = set()
        self._disable_json_mode: set[tuple[str, str]] = set()

    def _should_pass_reasoning_none(self, base_url: str, model: str) -> bool:
        key = (base_url.strip().rstrip("/").lower(), model.strip().lower())
        if key in self._disable_reasoning_effort:
            return False
        m = model.lower()
        # Hybrid/thinking models that default to burning max_tokens on reasoning_content unless set to "none"
        return (
            "opencode.ai" in base_url.lower()
            or "v4" in m
            or "gemini-2.5" in m
            or "qwen3" in m
            or "glm-5" in m
            or "glm-4.5" in m
            or "kimi-k2.5" in m
        )

    @property
    def is_configured(self) -> bool:
        base_lower = (self.cfg.llm.base_url or "").lower()
        is_local = any(h in base_lower for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        if is_local:
            return True
        key = self.cfg.llm.api_key
        lower = key.lower()
        return bool(
            key
            and len(key) >= 8
            and "your_deepseek_api_key" not in lower
            and "your_opencode_go_api_key" not in lower
            and "your_api_key" not in lower
        )

    def _build_openai_client(self, api_key: str, base_url: str, timeout: float | None = None) -> OpenAI:
        effective_key = api_key.strip() or "local-no-key"
        headers: dict[str, str] = {}
        url_lower = base_url.lower()
        if "openrouter.ai" in url_lower:
            headers["HTTP-Referer"] = "http://127.0.0.1:5173"
            headers["X-Title"] = "LLM-RecSys"
        elif "opencode.ai" in url_lower:
            # OpenCode Zen / Go documented routing & prompt-caching headers (honest app User-Agent + stable session ID)
            headers["User-Agent"] = "LLM-RecSys/0.2.0"
            headers["x-opencode-session"] = self._session_id
        return OpenAI(
            api_key=effective_key,
            base_url=base_url.strip().rstrip("/"),
            timeout=timeout or self.cfg.llm.timeout_seconds,
            default_headers=headers or None,
        )

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = self._build_openai_client(self.cfg.llm.api_key, self.cfg.llm.base_url)
        return self._client

    def _cache_key(self, task_type: str, system_prompt: str, user_prompt: str, model: str, temp: float) -> str:
        payload = f"{model}|{task_type}|{temp:.2f}|{system_prompt}||{user_prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens / 1_000_000 * self.cfg.llm.input_cost_per_1m_usd
            + completion_tokens / 1_000_000 * self.cfg.llm.output_cost_per_1m_usd
        )

    def _call_raw_api(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int = 1200,
    ) -> tuple[str, int, int]:
        client = self._get_client()
        endpoint_key = (self.cfg.llm.base_url.strip().rstrip("/").lower(), self.cfg.llm.model.strip().lower())
        kwargs: dict[str, Any] = {
            "model": self.cfg.llm.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.llm.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and endpoint_key not in self._disable_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self._should_pass_reasoning_none(self.cfg.llm.base_url, self.cfg.llm.model):
            kwargs["reasoning_effort"] = "none"

        @retry(stop=stop_after_attempt(max(1, self.cfg.llm.max_retries)), wait=wait_exponential(min=1, max=6))
        def _invoke(call_kwargs: dict[str, Any]):
            return client.chat.completions.create(**call_kwargs)

        def _invoke_with_compat(call_kwargs: dict[str, Any]):
            cur = dict(call_kwargs)
            for _ in range(3):
                try:
                    return _invoke(cur)
                except Exception as exc:
                    err_l = str(exc).lower()
                    if "reasoning_effort" in cur and ("reasoning" in err_l or "400" in err_l or "unknown" in err_l):
                        self._disable_reasoning_effort.add(endpoint_key)
                        cur.pop("reasoning_effort", None)
                        continue
                    if "response_format" in cur and ("response_format" in err_l or "400" in err_l or "bad request" in err_l):
                        self._disable_json_mode.add(endpoint_key)
                        cur.pop("response_format", None)
                        continue
                    raise
            return _invoke(cur)

        resp = _invoke_with_compat(kwargs)
        content = resp.choices[0].message.content or ""
        finish = getattr(resp.choices[0], "finish_reason", None)

        # If a pure reasoning model (e.g. R1/reasoner) spent all tokens thinking and returned empty content, expand budget once
        if not content.strip() and finish == "length":
            expanded = dict(kwargs)
            expanded.pop("reasoning_effort", None)
            expanded["max_tokens"] = max(max_tokens * 3, 3500)
            resp = _invoke_with_compat(expanded)
            content = resp.choices[0].message.content or ""

        usage = resp.usage
        p_tok = int(usage.prompt_tokens) if usage else 0
        c_tok = int(usage.completion_tokens) if usage else 0
        return content, p_tok, c_tok

    def list_available_models(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        """Discover live model IDs from any OpenAI-compatible gateway via GET /models."""
        key = (api_key or self.cfg.llm.api_key or "").strip()
        url = (base_url or self.cfg.llm.base_url or "").strip().rstrip("/")
        is_local = any(h in url.lower() for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        if not is_local and len(key) < 8:
            return {"ok": False, "base_url": url, "models": [], "error": "请先填写有效的 API Key"}
        try:
            probe = self._build_openai_client(key, url, timeout=12.0)
            resp = probe.models.list()
            ids = sorted({str(m.id).strip() for m in (resp.data or []) if getattr(m, "id", None)})
            return {"ok": True, "base_url": url, "models": ids[:120], "total": len(ids), "error": None}
        except Exception as exc:
            return {"ok": False, "base_url": url, "models": [], "total": 0, "error": str(exc)[:220]}

    def test_connection(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run a lightweight live connectivity probe against the active or supplied OpenAI-compatible gateway."""
        key = (api_key or self.cfg.llm.api_key or "").strip()
        url = (base_url or self.cfg.llm.base_url or "").strip().rstrip("/")
        mdl = (model or self.cfg.llm.model or "").strip()
        is_local = any(h in url.lower() for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        if not is_local and (not key or len(key) < 8):
            return {"ok": False, "model": mdl, "base_url": url, "latency_ms": 0.0, "error": "API Key 未配置或过短"}

        t0 = time.perf_counter()
        try:
            probe_client = self._build_openai_client(key, url, timeout=min(15.0, self.cfg.llm.timeout_seconds))
            probe_kwargs: dict[str, Any] = {
                "model": mdl,
                "messages": [
                    {"role": "system", "content": "Reply with valid JSON: {\"status\":\"ok\"}"},
                    {"role": "user", "content": "ping"},
                ],
                "temperature": 0.0,
                "max_tokens": 64,
            }
            if self._should_pass_reasoning_none(url, mdl):
                probe_kwargs["reasoning_effort"] = "none"
            try:
                resp = probe_client.chat.completions.create(**probe_kwargs)
            except Exception as exc:
                if "reasoning_effort" in probe_kwargs and ("reasoning" in str(exc).lower() or "400" in str(exc)):
                    probe_kwargs.pop("reasoning_effort", None)
                    resp = probe_client.chat.completions.create(**probe_kwargs)
                else:
                    raise
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            reply = (resp.choices[0].message.content or "").strip()[:120]
            return {
                "ok": True,
                "model": mdl,
                "base_url": url,
                "latency_ms": elapsed,
                "reply_preview": reply,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "model": mdl,
                "base_url": url,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "reply_preview": "",
                "error": str(exc)[:260],
            }

    def complete_json(
        self,
        task_type: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[T] | None = None,
        temperature: float | None = None,
        max_tokens: int = 1200,
        use_cache: bool | None = None,
    ) -> tuple[dict[str, Any] | T | None, LLMCallMeta]:
        """Call DeepSeek expecting JSON output, with SQLite cache and optional Pydantic parsing."""
        temp = self.cfg.llm.temperature if temperature is None else temperature
        model = self.cfg.llm.model
        enable_cache = self.cfg.llm.enable_cache if use_cache is None else use_cache
        ckey = self._cache_key(task_type, system_prompt, user_prompt, model, temp)

        self.stats.total_calls += 1
        t0 = time.perf_counter()

        if enable_cache:
            cached = self.db.get_llm_cache(ckey)
            if cached is not None:
                self.stats.cache_hits += 1
                try:
                    parsed_dict = json.loads(_strip_json_fences(cached["response_text"]))
                    result: Any = schema.model_validate(parsed_dict) if schema else parsed_dict
                    meta = LLMCallMeta(
                        model=cached["model"],
                        cached=True,
                        prompt_tokens=cached["prompt_tokens"],
                        completion_tokens=cached["completion_tokens"],
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        stored_live_latency_ms=float(cached["latency_ms"] or 0.0),
                        estimated_cost_usd=0.0,
                    )
                    return result, meta
                except Exception:
                    pass  # Cache corrupted or schema changed -> regenerate

        if not self.is_configured:
            return None, LLMCallMeta(
                model=model,
                cached=False,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error="DEEPSEEK_API_KEY not configured",
            )

        try:
            content, p_tok, c_tok = self._call_raw_api(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_mode=True,
                temperature=temp,
                max_tokens=max_tokens,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            cleaned = _strip_json_fences(content)
            parsed_dict = json.loads(cleaned)
            result = schema.model_validate(parsed_dict) if schema else parsed_dict

            cost = self._estimate_cost(p_tok, c_tok)
            self.stats.live_calls += 1
            self.stats.prompt_tokens += p_tok
            self.stats.completion_tokens += c_tok
            self.stats.estimated_cost_usd += cost

            if enable_cache:
                self.db.set_llm_cache(ckey, model, task_type, cleaned, p_tok, c_tok, elapsed_ms)

            return result, LLMCallMeta(
                model=model,
                cached=False,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=elapsed_ms,
                estimated_cost_usd=cost,
            )
        except Exception as exc:
            self.stats.failures += 1
            return None, LLMCallMeta(
                model=model,
                cached=False,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=str(exc),
            )

    def stream_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.35,
        max_tokens: int = 350,
    ) -> Iterator[str]:
        """Yield streamed text chunks from the configured LLM (used for SSE personalized explanations)."""
        if not self.is_configured:
            return
        client = self._get_client()
        endpoint_key = (self.cfg.llm.base_url.strip().rstrip("/").lower(), self.cfg.llm.model.strip().lower())
        stream_kwargs: dict[str, Any] = {
            "model": self.cfg.llm.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self._should_pass_reasoning_none(self.cfg.llm.base_url, self.cfg.llm.model):
            stream_kwargs["reasoning_effort"] = "none"
        try:
            stream = client.chat.completions.create(**stream_kwargs)
        except Exception as exc:
            if "reasoning_effort" in stream_kwargs and ("reasoning" in str(exc).lower() or "400" in str(exc)):
                self._disable_reasoning_effort.add(endpoint_key)
                stream_kwargs.pop("reasoning_effort", None)
                stream = client.chat.completions.create(**stream_kwargs)
            else:
                raise
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
