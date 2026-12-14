"""Initial pgvector + pg_trgm + 6-table Mongolian legislative schema.

Revision ID: 0001
Revises:
Create Date: 2026-12-14 09:00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS legal_acts (
            id UUID PRIMARY KEY,
            title TEXT NOT NULL,
            act_type TEXT NOT NULL DEFAULT 'Хууль',
            source_url TEXT,
            law_id TEXT,
            adopted_date TEXT,
            is_draft BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_acts_law_id ON legal_acts (law_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_acts_is_draft ON legal_acts (is_draft);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS legal_provisions (
            id UUID PRIMARY KEY,
            act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
            provision_code TEXT NOT NULL,
            hierarchy_level TEXT NOT NULL,
            chapter_title TEXT NOT NULL DEFAULT '',
            article_number TEXT NOT NULL DEFAULT '',
            article_title TEXT NOT NULL DEFAULT '',
            paragraph_number TEXT NOT NULL DEFAULT '',
            raw_text TEXT NOT NULL,
            contextual_text TEXT NOT NULL,
            embedding vector(1024),
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', coalesce(contextual_text, ''))) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_provisions_act_id ON legal_provisions (act_id);")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_legal_provisions_embedding_hnsw
            ON legal_provisions USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 128);
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_provisions_tsv_gin ON legal_provisions USING gin (tsv);")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_legal_provisions_raw_text_trgm
            ON legal_provisions USING gin (raw_text gin_trgm_ops);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS legal_definitions (
            id UUID PRIMARY KEY,
            act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
            provision_id UUID REFERENCES legal_provisions(id) ON DELETE CASCADE,
            term TEXT NOT NULL,
            normalized_term TEXT NOT NULL,
            definition_text TEXT NOT NULL
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_definitions_norm_term ON legal_definitions (normalized_term);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_legal_definitions_act_id ON legal_definitions (act_id);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS kg_entities (
            id UUID PRIMARY KEY,
            act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            entity_type TEXT NOT NULL
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_kg_entities_act_id ON kg_entities (act_id);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS kg_edges (
            id UUID PRIMARY KEY,
            act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
            source_entity_id UUID NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
            target_entity_id UUID NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
            relation_type TEXT NOT NULL,
            provision_id UUID REFERENCES legal_provisions(id) ON DELETE SET NULL
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_kg_edges_act_id ON kg_edges (act_id);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS overlap_findings (
            id UUID PRIMARY KEY,
            draft_act_id UUID REFERENCES legal_acts(id) ON DELETE CASCADE,
            draft_provision_code TEXT NOT NULL,
            matched_act_id UUID REFERENCES legal_acts(id) ON DELETE SET NULL,
            matched_provision_code TEXT NOT NULL,
            cosine_similarity DOUBLE PRECISION NOT NULL,
            lexical_similarity DOUBLE PRECISION NOT NULL,
            overlap_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            violated_law_article TEXT NOT NULL DEFAULT '',
            legal_reasoning TEXT NOT NULL DEFAULT '',
            suggested_draft_revision TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_overlap_findings_draft_act_id ON overlap_findings (draft_act_id);")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS overlap_findings CASCADE;")
    op.execute("DROP TABLE IF EXISTS kg_edges CASCADE;")
    op.execute("DROP TABLE IF EXISTS kg_entities CASCADE;")
    op.execute("DROP TABLE IF EXISTS legal_definitions CASCADE;")
    op.execute("DROP TABLE IF EXISTS legal_provisions CASCADE;")
    op.execute("DROP TABLE IF EXISTS legal_acts CASCADE;")
