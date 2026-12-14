"""Production telemetry manager for Sentry, latency percentiles, OpenRouter costs, and per-user quotas."""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

# USD prices per 1,000,000 tokens (prompt_per_1m, completion_per_1m)
OPENROUTER_PRICING_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "baai/bge-m3": (0.01, 0.0),
    "openai/text-embedding-3-small": (0.02, 0.0),
    "qwen/qwen-2.5-72b-instruct": (0.35, 0.40),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


class QuotaExceededError(RuntimeError):
    """Raised when a user exceeds their daily request quota."""


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100] from pre-sorted latencies."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    value = sorted_values[low] + fraction * (sorted_values[high] - sorted_values[low])
    return round(value, 3)


def _utc_today_key() -> str:
    return datetime.now(timezone.utc).date().isoformat()


class TelemetryManager:
    """Thread-safe observability aggregator for HTTP latency, 5xx errors, LLM costs, and daily quotas."""

    def __init__(self, max_latency_samples: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._max_latency_samples = max(100, int(max_latency_samples))
        self._sentry_enabled = False
        self._sentry_environment = "production"

        self._total_requests = 0
        self._error_4xx_count = 0
        self._error_5xx_count = 0
        self._latencies: deque[float] = deque(maxlen=self._max_latency_samples)
        self._endpoints: dict[str, dict[str, Any]] = {}

        self._llm_calls = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0
        self._models: dict[str, dict[str, Any]] = {}

        self._daily_quotas: dict[tuple[str, str], int] = {}

    def init_sentry(
        self,
        dsn: Optional[str] = None,
        environment: str = "production",
        traces_sample_rate: float = 0.1,
    ) -> bool:
        """Initialize Sentry FastAPI SDK only when a non-empty DSN is provided."""
        resolved_dsn = (dsn if dsn is not None else os.getenv("SENTRY_DSN", "")).strip()
        if not resolved_dsn:
            self._sentry_enabled = False
            self._sentry_environment = environment
            return False

        import sentry_sdk
        from sentry_sdk.integrations.fastapi import FastApiIntegration

        sentry_sdk.init(
            dsn=resolved_dsn,
            environment=environment,
            integrations=[FastApiIntegration()],
            traces_sample_rate=traces_sample_rate,
        )
        self._sentry_enabled = True
        self._sentry_environment = environment
        return True

    @staticmethod
    def estimate_openrouter_cost_usd(
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Estimate USD cost for OpenRouter cloud models; returns 0.0 for local/on-prem models."""
        raw_model = (model or "").strip()
        if not raw_model:
            return 0.0

        # Local HuggingFace / Ollama / vLLM identifiers incur zero external API cost.
        if raw_model == "BAAI/bge-m3" or raw_model.startswith(("local/", "local:", "onprem/", "ollama:", "vllm:")):
            return 0.0

        pricing = OPENROUTER_PRICING_PER_1M_TOKENS.get(raw_model.lower())
        if pricing is None:
            return 0.0

        prompt_rate, completion_rate = pricing
        p_tokens = max(0, int(prompt_tokens))
        c_tokens = max(0, int(completion_tokens))
        cost = (p_tokens / 1_000_000.0) * prompt_rate + (c_tokens / 1_000_000.0) * completion_rate
        return round(cost, 8)

    def record_request(self, endpoint: str, status_code: int, latency_ms: float) -> None:
        """Record an HTTP request's status code and latency for global and per-endpoint metrics."""
        code = int(status_code)
        latency = max(0.0, float(latency_ms))
        ep_key = endpoint or "/"

        with self._lock:
            self._total_requests += 1
            if 400 <= code < 500:
                self._error_4xx_count += 1
            elif code >= 500:
                self._error_5xx_count += 1
            self._latencies.append(latency)

            ep = self._endpoints.get(ep_key)
            if ep is None:
                ep = {
                    "count": 0,
                    "error_4xx_count": 0,
                    "error_5xx_count": 0,
                    "latencies": deque(maxlen=self._max_latency_samples),
                    "latency_sum": 0.0,
                    "last_status_code": code,
                }
                self._endpoints[ep_key] = ep

            ep["count"] += 1
            if 400 <= code < 500:
                ep["error_4xx_count"] += 1
            elif code >= 500:
                ep["error_5xx_count"] += 1
            ep["latencies"].append(latency)
            ep["latency_sum"] += latency
            ep["last_status_code"] = code

    def record_llm_usage(
        self,
        user_id: Optional[str],
        endpoint: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        status_code: int = 200,
        store: Any = None,
    ) -> dict[str, Any]:
        """Record LLM/embedding token usage in memory and persist to PostgresLegalStore when provided."""
        p_tokens = max(0, int(prompt_tokens))
        c_tokens = max(0, int(completion_tokens))
        latency = max(0.0, float(latency_ms))
        code = int(status_code)
        estimated_cost_usd = self.estimate_openrouter_cost_usd(model, p_tokens, c_tokens)

        with self._lock:
            self._llm_calls += 1
            self._total_prompt_tokens += p_tokens
            self._total_completion_tokens += c_tokens
            self._total_cost_usd = round(self._total_cost_usd + estimated_cost_usd, 8)

            model_key = (model or "unknown").strip() or "unknown"
            entry = self._models.get(model_key)
            if entry is None:
                entry = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                }
                self._models[model_key] = entry
            entry["calls"] += 1
            entry["prompt_tokens"] += p_tokens
            entry["completion_tokens"] += c_tokens
            entry["cost_usd"] = round(entry["cost_usd"] + estimated_cost_usd, 8)

        metric_id: Optional[str] = None
        if store is not None and hasattr(store, "record_api_usage"):
            try:
                metric_id = store.record_api_usage(
                    endpoint=endpoint,
                    model=model,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    estimated_cost_usd=estimated_cost_usd,
                    latency_ms=latency,
                    status_code=code,
                    user_id=user_id,
                )
            except Exception as exc:
                logger.warning("Failed to persist API usage telemetry to store: %s", exc)

        return {
            "metric_id": metric_id,
            "user_id": user_id,
            "endpoint": endpoint,
            "model": model,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "estimated_cost_usd": estimated_cost_usd,
            "latency_ms": latency,
            "status_code": code,
        }

    def check_and_consume_quota(
        self,
        user_id: str,
        daily_limit: int = 100,
        raise_on_exceed: bool = True,
    ) -> bool:
        """Enforce and consume one unit of a user's daily request quota (UTC day)."""
        uid = (user_id or "anonymous").strip() or "anonymous"
        limit = int(daily_limit)
        today = _utc_today_key()
        key = (uid, today)

        with self._lock:
            used = self._daily_quotas.get(key, 0)
            if limit <= 0 or used >= limit:
                if raise_on_exceed:
                    raise QuotaExceededError(
                        f"Daily request quota exceeded for user '{uid}' ({used}/{max(0, limit)} on {today})."
                    )
                return False
            self._daily_quotas[key] = used + 1
            return True

    def get_user_quota_usage(self, user_id: str) -> int:
        """Return the number of requests consumed by ``user_id`` for the current UTC day."""
        uid = (user_id or "anonymous").strip() or "anonymous"
        today = _utc_today_key()
        with self._lock:
            return self._daily_quotas.get((uid, today), 0)

    def snapshot(self) -> dict[str, Any]:
        """Return a complete metrics snapshot suitable for ``/api/v1/admin/metrics``."""
        today = _utc_today_key()
        with self._lock:
            sorted_latencies = sorted(self._latencies)
            endpoints_payload: dict[str, dict[str, Any]] = {}
            for ep_name, ep in self._endpoints.items():
                ep_sorted = sorted(ep["latencies"])
                count = ep["count"]
                endpoints_payload[ep_name] = {
                    "count": count,
                    "error_4xx_count": ep["error_4xx_count"],
                    "error_5xx_count": ep["error_5xx_count"],
                    "p50_latency_ms": _percentile(ep_sorted, 50.0),
                    "p95_latency_ms": _percentile(ep_sorted, 95.0),
                    "avg_latency_ms": round(ep["latency_sum"] / count, 3) if count else 0.0,
                    "last_status_code": ep["last_status_code"],
                }

            models_payload = {
                name: dict(stats) for name, stats in self._models.items()
            }
            today_quotas = {
                uid: count for (uid, day), count in self._daily_quotas.items() if day == today
            }

            return {
                "total_requests": self._total_requests,
                "error_4xx_count": self._error_4xx_count,
                "error_5xx_count": self._error_5xx_count,
                "p50_latency_ms": _percentile(sorted_latencies, 50.0),
                "p95_latency_ms": _percentile(sorted_latencies, 95.0),
                "endpoints": endpoints_payload,
                "llm_calls": self._llm_calls,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_tokens": self._total_prompt_tokens + self._total_completion_tokens,
                "total_cost_usd": round(self._total_cost_usd, 8),
                "models": models_payload,
                "sentry_enabled": self._sentry_enabled,
                "sentry_environment": self._sentry_environment,
                "quota_date_utc": today,
                "quota_usage": today_quotas,
            }
