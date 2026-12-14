"""v2.0 metadata, provenance, async audit jobs, RBAC users, audit logs & telemetry.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-14 09:05:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0002"
down_revision: Union[str, Sequence[str], None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE legal_acts
            ADD COLUMN IF NOT EXISTS effective_date TEXT,
            ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active',
            ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1,
            ADD COLUMN IF NOT EXISTS sector TEXT,
            ADD COLUMN IF NOT EXISTS content_hash TEXT,
            ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
        """
    )
    op.execute("UPDATE legal_acts SET status = 'draft' WHERE is_draft = TRUE AND status = 'active';")
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_acts_status ON legal_acts (status);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_acts_sector ON legal_acts (sector);")

    op.execute(
        """
        ALTER TABLE legal_provisions
            ADD COLUMN IF NOT EXISTS provision_metadata JSONB NOT NULL DEFAULT '{}'::jsonb;
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id UUID PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            email TEXT,
            hashed_password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'viewer',
            daily_quota INTEGER NOT NULL DEFAULT 50,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users (email) WHERE email IS NOT NULL;")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_jobs (
            id UUID PRIMARY KEY,
            status TEXT NOT NULL DEFAULT 'pending',
            progress INTEGER NOT NULL DEFAULT 0,
            total INTEGER NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT '',
            draft_title TEXT NOT NULL DEFAULT '',
            result_json JSONB,
            error_text TEXT,
            user_id UUID,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_jobs_status ON audit_jobs (status);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_jobs_user_id ON audit_jobs (user_id);")

    op.execute(
        """
        ALTER TABLE overlap_findings
            ADD COLUMN IF NOT EXISTS matched_source_url TEXT,
            ADD COLUMN IF NOT EXISTS review_status TEXT NOT NULL DEFAULT 'pending',
            ADD COLUMN IF NOT EXISTS review_note TEXT NOT NULL DEFAULT '',
            ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            ADD COLUMN IF NOT EXISTS job_id UUID REFERENCES audit_jobs(id) ON DELETE SET NULL;
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_overlap_findings_review_status ON overlap_findings (review_status);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_overlap_findings_job_id ON overlap_findings (job_id);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id UUID PRIMARY KEY,
            user_id UUID,
            username TEXT,
            action TEXT NOT NULL,
            resource TEXT NOT NULL DEFAULT '',
            details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            ip_address TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON audit_logs (created_at DESC);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_action ON audit_logs (action);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS api_usage_metrics (
            id UUID PRIMARY KEY,
            user_id UUID,
            endpoint TEXT NOT NULL,
            model TEXT NOT NULL DEFAULT '',
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            status_code INTEGER NOT NULL DEFAULT 200,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_api_usage_metrics_created_at ON api_usage_metrics (created_at DESC);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_api_usage_metrics_user_id ON api_usage_metrics (user_id);")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS api_usage_metrics CASCADE;")
    op.execute("DROP TABLE IF EXISTS audit_logs CASCADE;")

    op.execute("DROP INDEX IF EXISTS idx_overlap_findings_job_id;")
    op.execute("DROP INDEX IF EXISTS idx_overlap_findings_review_status;")
    op.execute(
        """
        ALTER TABLE overlap_findings
            DROP COLUMN IF EXISTS job_id,
            DROP COLUMN IF EXISTS updated_at,
            DROP COLUMN IF EXISTS review_note,
            DROP COLUMN IF EXISTS review_status,
            DROP COLUMN IF EXISTS matched_source_url;
        """
    )

    op.execute("DROP TABLE IF EXISTS audit_jobs CASCADE;")
    op.execute("DROP TABLE IF EXISTS users CASCADE;")

    op.execute("ALTER TABLE legal_provisions DROP COLUMN IF EXISTS provision_metadata;")

    op.execute("DROP INDEX IF EXISTS idx_legal_acts_sector;")
    op.execute("DROP INDEX IF EXISTS idx_legal_acts_status;")
    op.execute(
        """
        ALTER TABLE legal_acts
            DROP COLUMN IF EXISTS updated_at,
            DROP COLUMN IF EXISTS content_hash,
            DROP COLUMN IF EXISTS sector,
            DROP COLUMN IF EXISTS version,
            DROP COLUMN IF EXISTS status,
            DROP COLUMN IF EXISTS effective_date;
        """
    )
