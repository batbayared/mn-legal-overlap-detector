"""v2.1 hardening: enacted_date & amendments_json on legal_acts, revoked_tokens, audit_runs, reader role default.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-14 12:30:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0003"
down_revision: Union[str, Sequence[str], None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE legal_acts
            ADD COLUMN IF NOT EXISTS enacted_date TEXT,
            ADD COLUMN IF NOT EXISTS amendments_json JSONB NOT NULL DEFAULT '[]'::jsonb;
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS revoked_tokens (
            jti TEXT PRIMARY KEY,
            user_id UUID,
            expires_at TIMESTAMPTZ NOT NULL,
            revoked_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires ON revoked_tokens (expires_at);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_runs (
            id UUID PRIMARY KEY,
            user_id UUID,
            username TEXT,
            draft_title TEXT NOT NULL,
            source_format TEXT NOT NULL DEFAULT 'docx',
            total_provisions INTEGER NOT NULL DEFAULT 0,
            summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            report_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            expires_at TIMESTAMPTZ NOT NULL DEFAULT NOW() + INTERVAL '90 days'
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_runs_user_created ON audit_runs (user_id, created_at DESC);"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_runs_expires ON audit_runs (expires_at);")

    op.execute("UPDATE users SET role = 'reader' WHERE role = 'viewer';")
    op.execute("ALTER TABLE users ALTER COLUMN role SET DEFAULT 'reader';")


def downgrade() -> None:
    op.execute("ALTER TABLE users ALTER COLUMN role SET DEFAULT 'viewer';")

    op.execute("DROP INDEX IF EXISTS idx_audit_runs_expires;")
    op.execute("DROP INDEX IF EXISTS idx_audit_runs_user_created;")
    op.execute("DROP TABLE IF EXISTS audit_runs CASCADE;")

    op.execute("DROP INDEX IF EXISTS idx_revoked_tokens_expires;")
    op.execute("DROP TABLE IF EXISTS revoked_tokens CASCADE;")

    op.execute(
        """
        ALTER TABLE legal_acts
            DROP COLUMN IF EXISTS amendments_json,
            DROP COLUMN IF EXISTS enacted_date;
        """
    )
