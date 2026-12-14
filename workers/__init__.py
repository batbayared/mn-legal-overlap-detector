"""Async background workers, Celery app, and SSE progress streaming."""

from workers.celery_app import CELERY_BROKER_URL, CELERY_RESULT_BACKEND, REDIS_URL, celery_app, is_redis_available
from workers.sse_stream import TERMINAL_JOB_STATUSES, format_sse_event, stream_audit_job_events
from workers.tasks import (
    AuditJobManager,
    InMemoryJobStore,
    format_progress_message,
    run_draft_audit_job,
)

__all__ = [
    "AuditJobManager",
    "CELERY_BROKER_URL",
    "CELERY_RESULT_BACKEND",
    "InMemoryJobStore",
    "REDIS_URL",
    "TERMINAL_JOB_STATUSES",
    "celery_app",
    "format_progress_message",
    "format_sse_event",
    "is_redis_available",
    "run_draft_audit_job",
    "stream_audit_job_events",
]
