"""Compliance & security audit logger with store persistence and in-memory ring-buffer fallback."""

from __future__ import annotations

import logging
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

from security.auth import AuthUser

logger = logging.getLogger(__name__)


class AuditLogger:
    """Records security and compliance events to PostgresLegalStore and an in-memory ring buffer."""

    def __init__(self, store: Any = None, max_buffer_size: int = 1000) -> None:
        self.store = store
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_buffer_size)))
        self._lock = threading.Lock()

    def log(
        self,
        action: str,
        resource: str = "",
        user: Optional[AuthUser] = None,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        role: Optional[str] = None,
        ip_address: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> str:
        """Record an audit event in PostgresLegalStore (when available) and the in-memory ring buffer."""
        resolved_user_id = user_id if user_id is not None else (user.id if user is not None else None)
        resolved_username = username if username is not None else (user.username if user is not None else None)
        resolved_role = role if role is not None else (user.role if user is not None else None)
        merged_details: dict[str, Any] = dict(details or {})
        if resolved_role is not None and "role" not in merged_details:
            merged_details["role"] = resolved_role

        log_id = str(uuid.uuid4())
        if self.store is not None and hasattr(self.store, "record_audit_log"):
            try:
                store_id = self.store.record_audit_log(
                    action=action,
                    resource=resource,
                    user_id=resolved_user_id,
                    username=resolved_username,
                    details=merged_details,
                    ip_address=ip_address,
                )
                if store_id:
                    log_id = str(store_id)
            except Exception as exc:
                logger.warning("Failed to persist audit log to store (%s): %s", action, exc)

        entry: dict[str, Any] = {
            "id": log_id,
            "user_id": resolved_user_id,
            "username": resolved_username,
            "role": resolved_role,
            "action": action,
            "resource": resource,
            "ip_address": ip_address,
            "details": merged_details,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._buffer.appendleft(entry)
        return log_id

    def record(
        self,
        action: str,
        resource: str = "",
        user: Optional[AuthUser] = None,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        role: Optional[str] = None,
        ip_address: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> str:
        """Alias for log()."""
        return self.log(
            action=action,
            resource=resource,
            user=user,
            user_id=user_id,
            username=username,
            role=role,
            ip_address=ip_address,
            details=details,
        )

    def list_logs(
        self,
        limit: int = 100,
        username: Optional[str] = None,
        action: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """List recent audit logs (from store if available and populated, else ring buffer)."""
        capped_limit = max(1, int(limit))
        if self.store is not None and hasattr(self.store, "list_audit_logs"):
            try:
                rows = self.store.list_audit_logs(limit=capped_limit, username=username, action=action)
                if rows:
                    normalized: list[dict[str, Any]] = []
                    for row in rows:
                        item = dict(row)
                        if "details" not in item and "details_json" in item:
                            item["details"] = item.get("details_json") or {}
                        if "role" not in item:
                            item["role"] = (item.get("details") or {}).get("role")
                        normalized.append(item)
                    return normalized
            except Exception as exc:
                logger.warning("Failed to list audit logs from store: %s", exc)

        with self._lock:
            entries = list(self._buffer)

        if username:
            entries = [e for e in entries if e.get("username") == username]
        if action:
            entries = [e for e in entries if e.get("action") == action]
        return entries[:capped_limit]
