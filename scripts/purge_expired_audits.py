"""CLI for purging expired audit_runs rows from PostgreSQL."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from db.postgres_store import PostgresLegalStore  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for expired audit run cleanup."""
    parser = argparse.ArgumentParser(
        prog="python scripts/purge_expired_audits.py",
        description="Purge expired rows from audit_runs (or preview count with --dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count expired audit_runs rows without deleting them.",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional PostgreSQL DSN (defaults to DATABASE_URL from environment/.env).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def _count_expired_audit_runs(store: PostgresLegalStore) -> int:
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM audit_runs WHERE expires_at <= NOW()")
        row = cur.fetchone()
        return int(row[0]) if row else 0


def run(argv: Optional[Sequence[str]] = None) -> int:
    """Execute expired audit purge or dry-run count and print output."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    load_dotenv(override=False)
    store = PostgresLegalStore(args.db_url)
    try:
        store.init_schema()
        expired_count = _count_expired_audit_runs(store)
        purged_count = 0 if args.dry_run else store.purge_expired_audit_runs()
    finally:
        store.close()

    payload: dict[str, Any] = {
        "status": "ok",
        "dry_run": bool(args.dry_run),
        "expired_audit_runs": expired_count,
        "purged_audit_runs": purged_count,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.dry_run:
        print(
            f"[PURGE] dry_run=True expired_audit_runs={expired_count} "
            "purged_audit_runs=0 (no rows deleted)"
        )
    else:
        print(
            f"[PURGE] dry_run=False expired_audit_runs={expired_count} "
            f"purged_audit_runs={purged_count}"
        )
    return 0


def main() -> int:
    """CLI entrypoint."""
    return run()


if __name__ == "__main__":
    sys.exit(main())
