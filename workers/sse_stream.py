"""Async SSE generator streaming audit job progress until completion or failure."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

TERMINAL_JOB_STATUSES = frozenset({"completed", "failed"})


def format_sse_event(payload: dict[str, Any], event: Optional[str] = None) -> str:
    """Format a JSON dictionary as a Server-Sent Events (SSE) frame."""
    encoded = json.dumps(payload, ensure_ascii=False)
    if event:
        return f"event: {event}\ndata: {encoded}\n\n"
    return f"data: {encoded}\n\n"


def _build_event_payload(job_id: str, job: dict[str, Any]) -> dict[str, Any]:
    progress = int(job.get("progress") or 0)
    total = int(job.get("total") or 0)
    pct = round((progress / total) * 100.0, 1) if total > 0 else 0.0
    payload: dict[str, Any] = {
        "job_id": str(job.get("id") or job_id),
        "status": str(job.get("status") or "queued"),
        "progress": progress,
        "total": total,
        "percent": pct,
        "message": str(job.get("message") or ""),
        "draft_title": str(job.get("draft_title") or ""),
        "error_text": job.get("error_text"),
    }
    if payload["status"] == "completed" and job.get("result_json") is not None:
        payload["result_json"] = job["result_json"]
    return payload


async def stream_audit_job_events(
    job_store: Any,
    job_id: str,
    poll_interval: float = 0.5,
    timeout_seconds: float = 1800.0,
    emit_heartbeats: bool = True,
    heartbeat_interval: float = 10.0,
) -> AsyncIterator[str]:
    """Poll job state cleanly and yield `data: {...}\\n\\n` SSE events until terminal state."""
    start = time.monotonic()
    last_emit = start
    last_snapshot: Optional[tuple[Any, ...]] = None
    interval = max(0.01, float(poll_interval))
    hb_interval = max(0.1, float(heartbeat_interval))

    while True:
        job = await asyncio.to_thread(job_store.get_job, job_id)
        if job is None:
            yield format_sse_event(
                {
                    "job_id": job_id,
                    "status": "failed",
                    "progress": 0,
                    "total": 0,
                    "percent": 0.0,
                    "message": "Аудитын ажил олдсонгүй.",
                    "error_text": f"Audit job '{job_id}' not found",
                }
            )
            return

        status = str(job.get("status") or "queued")
        snapshot = (
            status,
            int(job.get("progress") or 0),
            int(job.get("total") or 0),
            str(job.get("message") or ""),
            job.get("error_text"),
        )

        now = time.monotonic()
        if snapshot != last_snapshot or status in TERMINAL_JOB_STATUSES:
            last_snapshot = snapshot
            last_emit = now
            yield format_sse_event(_build_event_payload(job_id, job))
            if status in TERMINAL_JOB_STATUSES:
                return
        elif emit_heartbeats and (now - last_emit) >= hb_interval:
            last_emit = now
            yield ": keepalive\n\n"

        if (time.monotonic() - start) >= timeout_seconds:
            yield format_sse_event(
                {
                    "job_id": job_id,
                    "status": "failed",
                    "progress": int(job.get("progress") or 0),
                    "total": int(job.get("total") or 0),
                    "percent": 0.0,
                    "message": "Аудитын хугацаа хэтэрлээ.",
                    "error_text": f"SSE stream timed out after {timeout_seconds}s",
                }
            )
            return

        await asyncio.sleep(interval)
