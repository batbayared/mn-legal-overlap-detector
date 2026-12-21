"""Ontology + Multi-Hop Graph RAG tables (ontology_entities, ontology_relations, ontology_mentions).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-18 18:55:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0004"
down_revision: Union[str, Sequence[str], None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ontology_entities (
            id UUID PRIMARY KEY,
            canonical_key TEXT NOT NULL UNIQUE,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            properties_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            source_act_count INTEGER NOT NULL DEFAULT 1,
            extractor TEXT NOT NULL DEFAULT 'ontology-anything',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_ont_entities_type_norm ON ontology_entities (entity_type, normalized_name);"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_entities_norm ON ontology_entities (normalized_name);")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ont_entities_name_trgm
            ON ontology_entities USING gin (name gin_trgm_ops);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ontology_relations (
            id UUID PRIMARY KEY,
            source_entity_id UUID NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
            target_entity_id UUID NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
            relation_type TEXT NOT NULL,
            act_id UUID REFERENCES legal_acts(id) ON DELETE CASCADE,
            provision_id UUID REFERENCES legal_provisions(id) ON DELETE SET NULL,
            provision_code TEXT NOT NULL DEFAULT '',
            evidence_quote TEXT NOT NULL DEFAULT '',
            locator TEXT NOT NULL DEFAULT '',
            confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
            verified BOOLEAN NOT NULL DEFAULT TRUE,
            strategy TEXT NOT NULL DEFAULT 'mn_legal_statutory',
            properties_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_rel_src ON ontology_relations (source_entity_id, relation_type);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_rel_tgt ON ontology_relations (target_entity_id, relation_type);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_rel_act ON ontology_relations (act_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_rel_prov ON ontology_relations (provision_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_rel_type ON ontology_relations (relation_type);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ontology_mentions (
            id UUID PRIMARY KEY,
            entity_id UUID NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
            act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
            provision_id UUID REFERENCES legal_provisions(id) ON DELETE CASCADE,
            provision_code TEXT NOT NULL DEFAULT '',
            evidence_quote TEXT NOT NULL DEFAULT '',
            verified BOOLEAN NOT NULL DEFAULT TRUE
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_ont_mentions_entity_act ON ontology_mentions (entity_id, act_id);"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_mentions_act ON ontology_mentions (act_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_ont_mentions_prov ON ontology_mentions (provision_id);")

    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mn_legal_ro') THEN
                GRANT SELECT ON ontology_entities, ontology_relations, ontology_mentions TO mn_legal_ro;
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS ontology_mentions CASCADE;")
    op.execute("DROP TABLE IF EXISTS ontology_relations CASCADE;")
    op.execute("DROP TABLE IF EXISTS ontology_entities CASCADE;")
