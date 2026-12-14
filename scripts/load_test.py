"""Async httpx load testing CLI for the Mongolian Legislative Overlap Detector API."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import httpx

SAMPLE_TEXT_AUDIT_PAYLOAD: dict[str, Any] = {
    "title": "Ачааллын тестийн хуулийн төсөл",
    "raw_text": (
        "1 дүгээр зүйл. Хуулийн зорилт\n"
        "1.1. Энэ хуулийн зорилт нь байгаль орчны нөлөөллийн үнэлгээ болон тусгай зөвшөөрөл "
        "олгох харилцааг зохицуулахад оршино.\n"
        "2 дугаар зүйл. Тусгай зөвшөөрөл олгох хугацаа\n"
        "2.1. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг хүлээн авснаас хойш "
        "ажлын 10 өдрийн дотор шийдвэрлэнэ."
    ),
    "threshold": 0.62,
    "top_k": 2,
    "use_llm": False,
    "use_reranker": False,
    "save_findings": False,
}


@dataclass(slots=True)
class RequestResult:
    """Single HTTP request execution outcome."""

    ok: bool
    latency_ms: float
    status_code: Optional[int] = None
    error: Optional[str] = None


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return float(sorted_values[lower])
    fraction = rank - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def summarize_results(
    results: Sequence[RequestResult],
    elapsed_seconds: float,
    url: str,
    mode: str,
    concurrency: int,
) -> dict[str, Any]:
    """Aggregate request latencies and status counts into benchmark metrics."""
    total_requests = len(results)
    success_count = sum(1 for r in results if r.ok)
    error_count = total_requests - success_count
    error_rate_pct = round((error_count / total_requests) * 100.0, 2) if total_requests > 0 else 0.0
    safe_elapsed = max(elapsed_seconds, 1e-6)
    rps = round(total_requests / safe_elapsed, 2)

    latencies = sorted(r.latency_ms for r in results)
    p50_ms = round(_percentile(latencies, 50.0), 2)
    p95_ms = round(_percentile(latencies, 95.0), 2)
    max_ms = round(max(latencies), 2) if latencies else 0.0

    status_counts = Counter(str(r.status_code) if r.status_code is not None else "exception" for r in results)

    return {
        "url": url,
        "mode": mode,
        "concurrency": concurrency,
        "elapsed_s": round(elapsed_seconds, 3),
        "total_requests": total_requests,
        "success_count": success_count,
        "error_count": error_count,
        "error_rate_pct": error_rate_pct,
        "rps": rps,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "max_ms": max_ms,
        "status_codes": dict(sorted(status_counts.items())),
    }


async def _execute_one(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    endpoint: str,
    mode: str,
) -> RequestResult:
    """Send a single request guarded by the concurrency semaphore."""
    async with semaphore:
        started = time.perf_counter()
        try:
            if mode == "health":
                resp = await client.get(endpoint)
            else:
                resp = await client.post(endpoint, json=SAMPLE_TEXT_AUDIT_PAYLOAD)
            latency_ms = (time.perf_counter() - started) * 1000.0
            is_ok = 200 <= resp.status_code < 300
            return RequestResult(
                ok=is_ok,
                latency_ms=latency_ms,
                status_code=resp.status_code,
                error=None if is_ok else f"HTTP {resp.status_code}",
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return RequestResult(
                ok=False,
                latency_ms=latency_ms,
                status_code=None,
                error=str(exc),
            )


async def run_load_test(
    base_url: str,
    concurrency: int,
    total_requests: int,
    mode: str,
    timeout_s: float = 30.0,
    token: Optional[str] = None,
) -> dict[str, Any]:
    """Execute concurrent async HTTP requests and return aggregated latency/error stats."""
    normalized_base = base_url.rstrip("/")
    path = "/health" if mode == "health" else "/api/v1/drafts/audit/text"
    endpoint = f"{normalized_base}{path}"

    headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    limits = httpx.Limits(
        max_connections=max(concurrency + 4, 20),
        max_keepalive_connections=max(concurrency, 10),
    )
    semaphore = asyncio.Semaphore(concurrency)

    started_wall = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits, headers=headers) as client:
        tasks = [
            asyncio.create_task(_execute_one(client=client, semaphore=semaphore, endpoint=endpoint, mode=mode))
            for _ in range(total_requests)
        ]
        results = await asyncio.gather(*tasks)
    elapsed_seconds = time.perf_counter() - started_wall

    return summarize_results(
        results=results,
        elapsed_seconds=elapsed_seconds,
        url=endpoint,
        mode=mode,
        concurrency=concurrency,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Async httpx load test runner for MN Legislative Overlap Detector v2.0.0.",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080",
        help="Target API base URL (default: http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=15,
        help="Maximum concurrent in-flight requests (default: 15).",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=60,
        help="Total number of HTTP requests to execute (default: 60).",
    )
    parser.add_argument(
        "--mode",
        choices=("health", "text-audit"),
        default="health",
        help="Target endpoint mode: health (/health) or text-audit (/api/v1/drafts/audit/text).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("LOAD_TEST_TOKEN", ""),
        help="Optional Bearer JWT token for authenticated endpoints.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    if args.requests < 1:
        parser.error("--requests must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")

    metrics = asyncio.run(
        run_load_test(
            base_url=args.url,
            concurrency=args.concurrency,
            total_requests=args.requests,
            mode=args.mode,
            timeout_s=args.timeout,
            token=args.token.strip() or None,
        )
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
