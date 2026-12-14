"""Admin CLI for managing PostgreSQL RBAC user accounts."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any, Optional

from dotenv import load_dotenv

from db.postgres_store import PostgresLegalStore
from security.auth import AuthManager


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for `python -m security.cli`."""
    parser = argparse.ArgumentParser(
        prog="python -m security.cli",
        description="Manage RBAC user accounts in PostgreSQL.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_admin = sub.add_parser("create-admin", help="Create or update an admin user")
    p_admin.add_argument("--username", required=True, help="Unique username")
    p_admin.add_argument("--password", required=True, help="Plaintext password to hash")
    p_admin.add_argument("--email", default=None, help="Optional email address")
    p_admin.add_argument("--daily-quota", type=int, default=500, help="Daily audit quota (default: 500)")

    p_user = sub.add_parser("create-user", help="Create or update a user with an explicit role")
    p_user.add_argument("--username", required=True, help="Unique username")
    p_user.add_argument("--password", required=True, help="Plaintext password to hash")
    p_user.add_argument(
        "--role",
        required=True,
        choices=["admin", "lawyer", "reader"],
        help="User role",
    )
    p_user.add_argument("--email", default=None, help="Optional email address")
    p_user.add_argument("--daily-quota", type=int, default=50, help="Daily audit quota (default: 50)")

    sub.add_parser("list-users", help="List all user accounts")

    p_deact = sub.add_parser("deactivate-user", help="Deactivate an existing user account")
    p_deact.add_argument("--username", required=True, help="Username to deactivate")

    return parser


def _public_user_dict(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k != "hashed_password"}


def run_cli(argv: Optional[Sequence[str]] = None, store: Optional[Any] = None) -> int:
    """Execute the admin CLI command and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    owns_store = store is None
    if store is None:
        load_dotenv(override=False)
        store = PostgresLegalStore()

    try:
        store.init_schema()

        if args.command in ("create-admin", "create-user"):
            role = "admin" if args.command == "create-admin" else str(args.role)
            hashed = AuthManager.hash_password(args.password)
            created = store.upsert_user(
                username=args.username,
                hashed_password=hashed,
                email=args.email,
                role=role,
                daily_quota=int(args.daily_quota),
                is_active=True,
            )
            print(json.dumps(_public_user_dict(created), ensure_ascii=False))
            return 0

        if args.command == "list-users":
            users = [_public_user_dict(u) for u in store.list_users()]
            print(json.dumps(users, ensure_ascii=False, indent=2))
            return 0

        if args.command == "deactivate-user":
            existing = store.get_user_by_username(args.username)
            if existing is None:
                print(f"User not found: {args.username}", file=sys.stderr)
                return 1
            updated = store.update_user(str(existing["id"]), is_active=False)
            print(json.dumps(_public_user_dict(updated or existing), ensure_ascii=False))
            return 0

        return 1
    finally:
        if owns_store and hasattr(store, "close"):
            store.close()


def main() -> int:
    """CLI entrypoint."""
    return run_cli()


if __name__ == "__main__":
    sys.exit(main())
