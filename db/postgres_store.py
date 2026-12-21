"""Production PostgreSQL 16 + pgvector + pg_trgm legislative store."""

from __future__ import annotations

import os
import re
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from mn_legal_overlap_mvp import (
    EMBEDDING_DIM,
    CandidateOverlap,
    ParsedActResult,
    ParsedDefinition,
    ParsedProvision,
    lexical_jaccard,
)


@dataclass
class CandidateOverlapWithSource(CandidateOverlap):
    """CandidateOverlap extended with matched act provenance URL."""

    matched_source_url: Optional[str] = None


def _natural_provision_sort_key(row: dict[str, Any]) -> tuple[int, tuple[tuple[int, int, str], ...], str]:
    """Sort key putting regular numbered articles before annexes in numeric order (2 before 10)."""
    code = str(row.get("provision_code") or "").strip()
    is_annex = 1 if code.lower().startswith("annex") else 0
    parts: list[tuple[int, int, str]] = []
    for seg in code.split("."):
        seg_s = seg.strip()
        m = re.match(r"^(\d+)(.*)$", seg_s)
        if m:
            parts.append((0, int(m.group(1)), m.group(2).lower()))
        else:
            parts.append((1, 0, seg_s.lower()))
    return (is_annex, tuple(parts), code)


def _normalize_sqlalchemy_url(dsn: str) -> str:
    cleaned = dsn.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def _build_safe_tsquery_tokens(text: str, limit: int = 12) -> str:
    """Extract safe Cyrillic/Latin alphanumeric tokens for PostgreSQL OR tsquery."""
    tokens = re.findall(r"[А-ЯӨҮЁа-яөүёA-Za-z0-9]{2,}", text.lower())
    seen: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            continue
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= limit:
            break
    return " | ".join(seen)


def _strip_clause_prefix(text: str) -> str:
    return re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", text).strip()


def _scalar_int(cur: psycopg.Cursor[Any]) -> int:
    row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def _row_to_dict(cur: psycopg.Cursor[Any], row: Optional[tuple[Any, ...]]) -> Optional[dict[str, Any]]:
    if row is None or cur.description is None:
        return None
    cols = [desc[0] for desc in cur.description]
    return dict(zip(cols, row))


def _rows_to_dicts(cur: psycopg.Cursor[Any]) -> list[dict[str, Any]]:
    if cur.description is None:
        return []
    cols = [desc[0] for desc in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _coerce_uuid(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        return str(uuid.UUID(str(value).strip()))
    except (ValueError, AttributeError, TypeError):
        return None


def _normalize_store_role(role: Optional[str]) -> str:
    cleaned = str(role or "reader").strip().lower()
    if not cleaned or cleaned == "viewer":
        return "reader"
    return cleaned


class PostgresLegalStore:
    """PostgreSQL 16 + pgvector HNSW + tsvector GIN + pg_trgm legislative store."""

    backend_name = "postgresql_pgvector"

    def __init__(self, dsn: Optional[str] = None, ef_search: int = 64) -> None:
        resolved = (dsn or os.getenv("DATABASE_URL") or "").strip()
        if not (resolved.startswith("postgresql://") or resolved.startswith("postgres://")):
            raise ValueError(
                "PostgresLegalStore requires a PostgreSQL DATABASE_URL (postgresql://...); "
                "SQLite fallback is disabled."
            )
        self.dsn = resolved
        self.ef_search = max(16, int(ef_search))
        self._pool: Optional[ConnectionPool] = None
        self._pool_lock = threading.Lock()

    @staticmethod
    def _configure_connection(conn: psycopg.Connection[Any]) -> None:
        register_vector(conn)

    def _get_pool(self) -> ConnectionPool:
        if self._pool is None or self._pool.closed:
            with self._pool_lock:
                if self._pool is None or self._pool.closed:
                    self._pool = ConnectionPool(
                        conninfo=self.dsn,
                        min_size=2,
                        max_size=20,
                        open=True,
                        check=ConnectionPool.check_connection,
                        kwargs={},
                        configure=self._configure_connection,
                    )
        return self._pool

    def _connect_raw(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.dsn)

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[Any]]:
        with self._get_pool().connection() as conn:
            yield conn

    def close(self) -> None:
        """Close the lazy connection pool cleanly."""
        with self._pool_lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None

    def pool_stats(self) -> dict[str, Any]:
        """Return connection pool statistics for diagnostics and tests."""
        with self._pool_lock:
            if self._pool is None or self._pool.closed:
                return {
                    "initialized": False,
                    "pool_min": 2,
                    "pool_max": 20,
                    "pool_size": 0,
                    "pool_available": 0,
                }
            stats = self._pool.get_stats()
            return {"initialized": True, **stats}

    def init_schema(self) -> None:
        """Ensure PostgreSQL schema is migrated to Alembic head (0004)."""
        with self._connect_raw() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT to_regclass('public.alembic_version'),
                       to_regclass('public.audit_jobs'),
                       to_regclass('public.revoked_tokens'),
                       to_regclass('public.audit_runs'),
                       to_regclass('public.ontology_entities');
                """
            )
            alembic_tbl, jobs_tbl, revoked_tbl, runs_tbl, ont_tbl = cur.fetchone() or (
                None,
                None,
                None,
                None,
                None,
            )
            if alembic_tbl and jobs_tbl and revoked_tbl and runs_tbl and ont_tbl:
                cur.execute("SELECT version_num FROM alembic_version LIMIT 1;")
                row = cur.fetchone()
                if row and row[0] == "0004":
                    return

        alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
        if alembic_ini.exists():
            from alembic.config import Config

            from alembic import command

            cfg = Config(str(alembic_ini))
            cfg.set_main_option("sqlalchemy.url", _normalize_sqlalchemy_url(self.dsn))
            cfg.attributes["configure_logger"] = False
            cfg.attributes["prefer_config_url"] = True
            command.upgrade(cfg, "head")
            return

        raise RuntimeError(f"alembic.ini not found at {alembic_ini}; cannot initialize schema.")

    def stats(self) -> dict[str, int]:
        """Return counts of active acts, provisions, definitions, entities, findings, and jobs."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM legal_acts WHERE is_draft = FALSE AND status = 'active'")
            acts = _scalar_int(cur)
            cur.execute("SELECT COUNT(*) FROM legal_acts WHERE is_draft = FALSE AND status = 'repealed'")
            repealed = _scalar_int(cur)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM legal_provisions p
                JOIN legal_acts a ON p.act_id = a.id
                WHERE a.is_draft = FALSE AND a.status = 'active'
                """
            )
            provs = _scalar_int(cur)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM legal_definitions d
                JOIN legal_acts a ON d.act_id = a.id
                WHERE a.is_draft = FALSE AND a.status = 'active'
                """
            )
            defs = _scalar_int(cur)
            cur.execute("SELECT COUNT(*) FROM kg_entities")
            entities = _scalar_int(cur)
            cur.execute("SELECT COUNT(*) FROM overlap_findings")
            findings = _scalar_int(cur)
            cur.execute("SELECT COUNT(*) FROM audit_jobs")
            jobs = _scalar_int(cur)
        return {
            "active_acts": acts,
            "repealed_acts": repealed,
            "active_provisions": provs,
            "active_definitions": defs,
            "kg_entities": entities,
            "saved_findings": findings,
            "audit_jobs": jobs,
        }

    def list_acts(
        self,
        sector: Optional[str] = None,
        status: Optional[str] = None,
        search: Optional[str] = None,
        include_drafts: bool = False,
    ) -> list[dict[str, Any]]:
        """List legislative acts with optional sector, status, text search, and draft filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_drafts:
            clauses.append("a.is_draft = FALSE")
        if sector:
            clauses.append("a.sector = %s")
            params.append(sector)
        if status:
            clauses.append("a.status = %s")
            params.append(status)
        if search:
            clauses.append("(a.title ILIKE %s OR COALESCE(a.law_id, '') ILIKE %s)")
            like_pattern = f"%{search.strip()}%"
            params.extend([like_pattern, like_pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT a.id::text, a.title, a.act_type, a.source_url, a.law_id, a.adopted_date,
                   a.effective_date, a.enacted_date, a.amendments_json, a.status, a.version,
                   a.sector, a.content_hash, a.is_draft, a.created_at::text, a.updated_at::text,
                   (SELECT COUNT(*) FROM legal_provisions p WHERE p.act_id = a.id) AS provision_count,
                   (SELECT COUNT(*) FROM legal_definitions d WHERE d.act_id = a.id) AS definition_count
            FROM legal_acts a
            {where_sql}
            ORDER BY a.is_draft ASC, a.created_at DESC
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return _rows_to_dicts(cur)

    def get_existing_acts_map(self) -> dict[str, dict[str, Any]]:
        """Return {law_id: {id, content_hash, version, status}} for incremental corpus sync."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT law_id, id::text, content_hash, version, status
                FROM legal_acts
                WHERE is_draft = FALSE AND law_id IS NOT NULL
                """
            )
            result: dict[str, dict[str, Any]] = {}
            for law_id, act_id, content_hash, version, status in cur.fetchall():
                result[str(law_id)] = {
                    "id": act_id,
                    "content_hash": content_hash,
                    "version": int(version),
                    "status": status,
                }
            return result

    def upsert_act(
        self,
        parsed: ParsedActResult,
        embeddings: np.ndarray,
        act_type: str = "Хууль",
        source_url: str = "",
        law_id: Optional[str] = None,
        adopted_date: Optional[str] = None,
        is_draft: bool = False,
        effective_date: Optional[str] = None,
        status: Optional[str] = None,
        version: int = 1,
        sector: Optional[str] = None,
        content_hash: Optional[str] = None,
        enacted_date: Optional[str] = None,
        amendments: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        """Idempotently store a parsed legislative act, preserving stable UUID on updates."""
        resolved_status = status or ("draft" if is_draft else "active")
        clean_law_id = law_id.strip() if isinstance(law_id, str) and law_id.strip() else None
        raw_amendments = amendments if amendments is not None else getattr(parsed, "amendments", [])
        amendments_payload = Jsonb(list(raw_amendments or []))

        with self._connect() as conn, conn.cursor() as cur:
            existing_row: Optional[tuple[Any, ...]] = None
            if clean_law_id:
                cur.execute(
                    "SELECT id::text, version FROM legal_acts WHERE law_id = %s AND is_draft = %s LIMIT 1",
                    (clean_law_id, is_draft),
                )
                existing_row = cur.fetchone()
            elif not is_draft:
                cur.execute(
                    "SELECT id::text, version FROM legal_acts WHERE title = %s AND is_draft = FALSE LIMIT 1",
                    (parsed.title,),
                )
                existing_row = cur.fetchone()

            if existing_row is not None:
                act_id = str(existing_row[0])
                cur.execute(
                    """
                    UPDATE legal_acts
                    SET title = %s,
                        act_type = %s,
                        source_url = COALESCE(NULLIF(%s, ''), source_url),
                        law_id = COALESCE(%s, law_id),
                        adopted_date = COALESCE(%s, adopted_date),
                        effective_date = COALESCE(%s, effective_date),
                        enacted_date = COALESCE(%s, enacted_date),
                        status = %s,
                        version = COALESCE(version, 1) + 1,
                        sector = COALESCE(%s, sector),
                        content_hash = %s,
                        is_draft = %s,
                        amendments_json = %s,
                        updated_at = NOW()
                    WHERE id = %s::uuid
                    """,
                    (
                        parsed.title,
                        act_type,
                        source_url,
                        clean_law_id,
                        adopted_date,
                        effective_date,
                        enacted_date,
                        resolved_status,
                        sector,
                        content_hash,
                        is_draft,
                        amendments_payload,
                        act_id,
                    ),
                )
                cur.execute("DELETE FROM kg_edges WHERE act_id = %s::uuid", (act_id,))
                cur.execute("DELETE FROM kg_entities WHERE act_id = %s::uuid", (act_id,))
                cur.execute("DELETE FROM legal_definitions WHERE act_id = %s::uuid", (act_id,))
                cur.execute("DELETE FROM legal_provisions WHERE act_id = %s::uuid", (act_id,))
            else:
                act_id = str(uuid.uuid4())
                cur.execute(
                    """
                    INSERT INTO legal_acts (
                        id, title, act_type, source_url, law_id, adopted_date,
                        effective_date, enacted_date, status, version, sector,
                        content_hash, is_draft, amendments_json, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    """,
                    (
                        act_id,
                        parsed.title,
                        act_type,
                        source_url,
                        clean_law_id,
                        adopted_date,
                        effective_date,
                        enacted_date,
                        resolved_status,
                        int(version),
                        sector,
                        content_hash,
                        is_draft,
                        amendments_payload,
                    ),
                )

            if parsed.provisions:
                prov_rows: list[tuple[Any, ...]] = []
                for i, prov in enumerate(parsed.provisions):
                    vec: Optional[list[float]] = None
                    if i < len(embeddings):
                        arr = np.asarray(embeddings[i], dtype=np.float32)
                        if arr.shape[0] != EMBEDDING_DIM:
                            raise ValueError(
                                f"Expected {EMBEDDING_DIM}-dim embedding, got {arr.shape[0]} at index {i}"
                            )
                        vec = arr.tolist()
                    meta = {
                        "hierarchy_level": prov.hierarchy_level,
                        "chapter_title": prov.chapter_title,
                        "article_number": prov.article_number,
                    }
                    prov_rows.append(
                        (
                            prov.id,
                            act_id,
                            prov.provision_code,
                            prov.hierarchy_level,
                            prov.chapter_title,
                            prov.article_number,
                            prov.article_title,
                            prov.paragraph_number,
                            prov.raw_text,
                            prov.contextual_text,
                            vec,
                            Jsonb(meta),
                        )
                    )
                cur.executemany(
                    """
                    INSERT INTO legal_provisions (
                        id, act_id, provision_code, hierarchy_level, chapter_title,
                        article_number, article_title, paragraph_number, raw_text,
                        contextual_text, embedding, provision_metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    prov_rows,
                )

            if parsed.definitions:
                cur.executemany(
                    """
                    INSERT INTO legal_definitions (id, act_id, provision_id, term, normalized_term, definition_text)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (d.id, act_id, d.provision_id, d.term, d.normalized_term, d.definition_text)
                        for d in parsed.definitions
                    ],
                )

            if parsed.entities:
                cur.executemany(
                    """
                    INSERT INTO kg_entities (id, act_id, name, normalized_name, entity_type)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    [(e.id, act_id, e.name, e.normalized_name, e.entity_type) for e in parsed.entities],
                )

            if parsed.edges:
                cur.executemany(
                    """
                    INSERT INTO kg_edges (
                        id, act_id, source_entity_id, target_entity_id, relation_type, provision_id
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (edge.id, act_id, edge.source_entity_id, edge.target_entity_id, edge.relation_type, edge.provision_id)
                        for edge in parsed.edges
                    ],
                )

            conn.commit()
        return act_id

    def mark_act_repealed(self, law_id: str) -> bool:
        """Mark an active legislative act as repealed by its law_id."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE legal_acts
                SET status = 'repealed', updated_at = NOW()
                WHERE law_id = %s AND is_draft = FALSE
                """,
                (law_id,),
            )
            updated = cur.rowcount > 0
            conn.commit()
        return updated

    def find_candidate_overlaps(
        self,
        draft_provisions: list[ParsedProvision],
        draft_embeddings: np.ndarray,
        draft_definitions: list[ParsedDefinition],
        threshold: float = 0.62,
        top_k: int = 3,
        sector: Optional[str] = None,
        exclude_law_id: Optional[str] = None,
    ) -> list[CandidateOverlapWithSource]:
        """Hybrid search combining HNSW cosine, tsvector GIN, pg_trgm, and exact definition match."""
        candidates: list[CandidateOverlapWithSource] = []
        seen: set[tuple[str, str]] = set()
        draft_def_by_prov = {d.provision_id: d for d in draft_definitions}
        clean_exclude_law_id = (
            exclude_law_id.strip() if isinstance(exclude_law_id, str) and exclude_law_id.strip() else None
        )

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SET LOCAL hnsw.ef_search = {self.ef_search};")
            cur.execute("SET LOCAL pg_trgm.similarity_threshold = 0.40;")

            for idx, d_prov in enumerate(draft_provisions):
                vec = np.asarray(draft_embeddings[idx], dtype=np.float32).tolist()
                d_def = draft_def_by_prov.get(d_prov.id)

                # 1. Exact statutory term match recall guarantee (TERM_CONFLICT)
                if d_def:
                    cur.execute(
                        """
                        SELECT p.id::text, p.act_id::text, a.title, a.source_url, p.provision_code,
                               p.article_title, p.raw_text, p.contextual_text,
                               COALESCE(1.0 - (p.embedding <=> %s::vector), 0.0) AS cos_sim
                        FROM legal_definitions d
                        JOIN legal_provisions p ON d.provision_id = p.id
                        JOIN legal_acts a ON p.act_id = a.id
                        WHERE a.is_draft = FALSE
                          AND a.status = 'active'
                          AND d.normalized_term = %s
                          AND (%s::text IS NULL OR a.sector = %s::text)
                          AND (%s::text IS NULL OR a.law_id IS DISTINCT FROM %s::text)
                        """,
                        (vec, d_def.normalized_term, sector, sector, clean_exclude_law_id, clean_exclude_law_id),
                    )
                    for row in cur.fetchall():
                        pair = (d_prov.id, row[0])
                        if pair in seen:
                            continue
                        seen.add(pair)
                        cos_val = float(max(0.0, min(1.0, row[8] or 0.0)))
                        lex_val = lexical_jaccard(d_prov.raw_text, row[6])
                        candidates.append(
                            CandidateOverlapWithSource(
                                draft_provision_id=d_prov.id,
                                draft_provision_code=d_prov.provision_code,
                                draft_raw_text=d_prov.raw_text,
                                draft_contextual_text=d_prov.contextual_text,
                                draft_article_title=d_prov.article_title,
                                matched_act_id=row[1],
                                matched_act_title=row[2],
                                matched_source_url=row[3],
                                matched_provision_id=row[0],
                                matched_provision_code=row[4],
                                matched_raw_text=row[6],
                                matched_contextual_text=row[7],
                                matched_article_title=row[5],
                                cosine_similarity=round(cos_val, 4),
                                lexical_similarity=lex_val,
                                combined_score=round(max(cos_val, 0.85), 4),
                                term_match=d_def.term,
                            )
                        )

                # 2. Hybrid HNSW vector + tsvector GIN + pg_trgm retrieval
                clean_qtext = _strip_clause_prefix(d_prov.raw_text) or d_prov.raw_text
                or_tsquery = _build_safe_tsquery_tokens(clean_qtext, limit=12)
                plain_q = " ".join(clean_qtext.split()[:6])
                vec_limit = max(top_k * 6, 20)
                lex_limit = max(top_k * 4, 12)
                final_limit = max(top_k * 5, 15)

                cur.execute(
                    """
                    WITH vec_hits AS (
                        SELECT p.id
                        FROM legal_provisions p
                        JOIN legal_acts a ON p.act_id = a.id
                        WHERE a.is_draft = FALSE
                          AND a.status = 'active'
                          AND p.embedding IS NOT NULL
                          AND (%(sector)s::text IS NULL OR a.sector = %(sector)s::text)
                          AND (%(exclude_law_id)s::text IS NULL OR a.law_id IS DISTINCT FROM %(exclude_law_id)s::text)
                        ORDER BY p.embedding <=> %(vec)s::vector
                        LIMIT %(vec_limit)s
                    ),
                    tsv_hits AS (
                        SELECT p.id
                        FROM legal_provisions p
                        JOIN legal_acts a ON p.act_id = a.id
                        WHERE a.is_draft = FALSE
                          AND a.status = 'active'
                          AND (%(sector)s::text IS NULL OR a.sector = %(sector)s::text)
                          AND (%(exclude_law_id)s::text IS NULL OR a.law_id IS DISTINCT FROM %(exclude_law_id)s::text)
                          AND %(or_tsq)s <> ''
                          AND p.tsv @@ to_tsquery('simple', %(or_tsq)s)
                        ORDER BY ts_rank_cd(p.tsv, to_tsquery('simple', %(or_tsq)s)) DESC
                        LIMIT %(lex_limit)s
                    ),
                    trgm_hits AS (
                        SELECT p.id
                        FROM legal_provisions p
                        JOIN legal_acts a ON p.act_id = a.id
                        WHERE a.is_draft = FALSE
                          AND a.status = 'active'
                          AND (%(sector)s::text IS NULL OR a.sector = %(sector)s::text)
                          AND (%(exclude_law_id)s::text IS NULL OR a.law_id IS DISTINCT FROM %(exclude_law_id)s::text)
                          AND p.raw_text %% %(qtext)s
                        ORDER BY similarity(p.raw_text, %(qtext)s) DESC
                        LIMIT %(lex_limit)s
                    ),
                    candidate_ids AS (
                        SELECT id FROM vec_hits
                        UNION
                        SELECT id FROM tsv_hits
                        UNION
                        SELECT id FROM trgm_hits
                    )
                    SELECT p.id::text,
                           p.act_id::text,
                           a.title,
                           a.source_url,
                           p.provision_code,
                           p.article_title,
                           p.raw_text,
                           p.contextual_text,
                           COALESCE(1.0 - (p.embedding <=> %(vec)s::vector), 0.0) AS cos_sim,
                           CASE
                               WHEN %(plain_q)s <> ''
                               THEN COALESCE(ts_rank_cd(p.tsv, plainto_tsquery('simple', %(plain_q)s)), 0.0)
                               ELSE 0.0
                           END AS tsv_rank,
                           COALESCE(similarity(p.raw_text, %(qtext)s), 0.0) AS trgm_sim
                    FROM candidate_ids c
                    JOIN legal_provisions p ON p.id = c.id
                    JOIN legal_acts a ON p.act_id = a.id
                    ORDER BY (
                        0.72 * COALESCE(1.0 - (p.embedding <=> %(vec)s::vector), 0.0)
                        + 0.14 * LEAST(1.0, CASE
                            WHEN %(plain_q)s <> ''
                            THEN COALESCE(ts_rank_cd(p.tsv, plainto_tsquery('simple', %(plain_q)s)), 0.0)
                            ELSE 0.0
                        END)
                        + 0.14 * COALESCE(similarity(p.raw_text, %(qtext)s), 0.0)
                    ) DESC
                    LIMIT %(final_limit)s
                    """,
                    {
                        "vec": vec,
                        "sector": sector,
                        "exclude_law_id": clean_exclude_law_id,
                        "vec_limit": vec_limit,
                        "lex_limit": lex_limit,
                        "final_limit": final_limit,
                        "or_tsq": or_tsquery,
                        "plain_q": plain_q,
                        "qtext": clean_qtext,
                    },
                )

                added = 0
                for row in cur.fetchall():
                    cos_val = float(max(0.0, min(1.0, row[8] or 0.0)))
                    tsv_val = float(min(1.0, row[9] or 0.0))
                    trgm_val = float(row[10] or 0.0)
                    lex_val = lexical_jaccard(d_prov.raw_text, row[6])
                    hybrid_score = round(
                        max(cos_val, 0.72 * cos_val + 0.14 * lex_val + 0.14 * max(trgm_val, tsv_val)),
                        4,
                    )

                    passes_threshold = (
                        cos_val >= threshold
                        or hybrid_score >= threshold
                        or (cos_val >= threshold - 0.06 and lex_val >= 0.30)
                        or trgm_val >= 0.45
                    )
                    if not passes_threshold:
                        continue

                    pair = (d_prov.id, row[0])
                    if pair in seen:
                        continue
                    seen.add(pair)

                    candidates.append(
                        CandidateOverlapWithSource(
                            draft_provision_id=d_prov.id,
                            draft_provision_code=d_prov.provision_code,
                            draft_raw_text=d_prov.raw_text,
                            draft_contextual_text=d_prov.contextual_text,
                            draft_article_title=d_prov.article_title,
                            matched_act_id=row[1],
                            matched_act_title=row[2],
                            matched_source_url=row[3],
                            matched_provision_id=row[0],
                            matched_provision_code=row[4],
                            matched_raw_text=row[6],
                            matched_contextual_text=row[7],
                            matched_article_title=row[5],
                            cosine_similarity=round(cos_val, 4),
                            lexical_similarity=lex_val,
                            combined_score=hybrid_score,
                            term_match=None,
                        )
                    )
                    added += 1
                    if added >= top_k:
                        break

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        return candidates

    def save_findings(
        self,
        draft_act_id: str,
        findings: list[dict[str, Any]],
        job_id: Optional[str] = None,
    ) -> list[str]:
        """Persist overlap findings with provenance URL, review state, and optional job link."""
        finding_ids: list[str] = []
        if not findings:
            return finding_ids

        with self._connect() as conn, conn.cursor() as cur:
            matched_ids = list({f["matched_act_id"] for f in findings if f.get("matched_act_id")})
            url_map: dict[str, Optional[str]] = {}
            if matched_ids:
                cur.execute(
                    "SELECT id::text, source_url FROM legal_acts WHERE id::text = ANY(%s)",
                    (matched_ids,),
                )
                url_map = {row[0]: row[1] for row in cur.fetchall()}

            rows: list[tuple[Any, ...]] = []
            for f in findings:
                fid = str(f.get("id") or uuid.uuid4())
                finding_ids.append(fid)
                matched_act_id = f.get("matched_act_id")
                matched_url = f.get("matched_source_url")
                if matched_url is None and matched_act_id:
                    matched_url = url_map.get(str(matched_act_id))
                rows.append(
                    (
                        fid,
                        draft_act_id,
                        f.get("draft_provision_code", ""),
                        matched_act_id,
                        f.get("matched_provision_code", ""),
                        float(f.get("cosine_similarity", 0.0)),
                        float(f.get("lexical_similarity", 0.0)),
                        f.get("overlap_type", "NO_OVERLAP"),
                        f.get("severity", "NONE"),
                        float(f.get("confidence", 0.0)),
                        f.get("violated_law_article", ""),
                        f.get("legal_reasoning", ""),
                        f.get("suggested_draft_revision", ""),
                        matched_url,
                        f.get("review_status", "pending"),
                        f.get("review_note", ""),
                        job_id,
                    )
                )

            cur.executemany(
                """
                INSERT INTO overlap_findings (
                    id, draft_act_id, draft_provision_code, matched_act_id,
                    matched_provision_code, cosine_similarity, lexical_similarity,
                    overlap_type, severity, confidence, violated_law_article,
                    legal_reasoning, suggested_draft_revision, matched_source_url,
                    review_status, review_note, job_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
            conn.commit()
        return finding_ids

    def update_finding_review(
        self,
        finding_id: str,
        review_status: str,
        review_note: str = "",
    ) -> Optional[dict[str, Any]]:
        """Update human review status ('pending' | 'confirmed' | 'false_positive') for a finding."""
        if review_status not in ("pending", "confirmed", "false_positive"):
            raise ValueError(f"Invalid review_status: {review_status}")

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE overlap_findings
                SET review_status = %s,
                    review_note = %s,
                    updated_at = NOW()
                WHERE id = %s
                RETURNING id::text, draft_act_id::text, draft_provision_code,
                          matched_act_id::text, matched_provision_code,
                          overlap_type, severity, confidence,
                          matched_source_url, review_status, review_note,
                          updated_at::text
                """,
                (review_status, review_note, finding_id),
            )
            row = cur.fetchone()
            conn.commit()
            return _row_to_dict(cur, row)

    def list_audit_history(self, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent persisted overlap findings joined with draft and matched act metadata."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT f.id::text,
                       f.draft_act_id::text,
                       da.title AS draft_act_title,
                       f.draft_provision_code,
                       f.matched_act_id::text,
                       ma.title AS matched_act_title,
                       f.matched_provision_code,
                       COALESCE(f.matched_source_url, ma.source_url) AS matched_source_url,
                       f.cosine_similarity,
                       f.lexical_similarity,
                       f.overlap_type,
                       f.severity,
                       f.confidence,
                       f.violated_law_article,
                       f.legal_reasoning,
                       f.suggested_draft_revision,
                       f.review_status,
                       f.review_note,
                       f.job_id::text,
                       f.created_at::text,
                       f.updated_at::text
                FROM overlap_findings f
                LEFT JOIN legal_acts da ON f.draft_act_id = da.id
                LEFT JOIN legal_acts ma ON f.matched_act_id = ma.id
                ORDER BY f.created_at DESC
                LIMIT %s
                """,
                (int(limit),),
            )
            return _rows_to_dicts(cur)

    # ------------------------------------------------------------------
    # Async Audit Jobs
    # ------------------------------------------------------------------

    def create_job(
        self,
        draft_title: str = "",
        total: int = 0,
        user_id: Optional[str] = None,
        message: str = "Queued",
        job_id: Optional[str] = None,
    ) -> str:
        """Create a persistent async audit job record."""
        jid = job_id or str(uuid.uuid4())
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO audit_jobs (id, status, progress, total, message, draft_title, user_id)
                VALUES (%s, 'pending', 0, %s, %s, %s, %s)
                """,
                (jid, int(total), message, draft_title, user_id),
            )
            conn.commit()
        return jid

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        total: Optional[int] = None,
        message: Optional[str] = None,
        result_json: Optional[dict[str, Any]] = None,
        error_text: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Update fields of an audit job and return the updated record."""
        updates: list[str] = ["updated_at = NOW()"]
        params: list[Any] = []
        if status is not None:
            updates.append("status = %s")
            params.append(status)
        if progress is not None:
            updates.append("progress = %s")
            params.append(int(progress))
        if total is not None:
            updates.append("total = %s")
            params.append(int(total))
        if message is not None:
            updates.append("message = %s")
            params.append(message)
        if result_json is not None:
            updates.append("result_json = %s")
            params.append(Jsonb(result_json))
        if error_text is not None:
            updates.append("error_text = %s")
            params.append(error_text)

        params.append(job_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE audit_jobs
                SET {', '.join(updates)}
                WHERE id = %s
                RETURNING id::text, status, progress, total, message, draft_title,
                          result_json, error_text, user_id::text,
                          created_at::text, updated_at::text
                """,
                params,
            )
            row = cur.fetchone()
            conn.commit()
            return _row_to_dict(cur, row)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        """Fetch an audit job by ID."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, status, progress, total, message, draft_title,
                       result_json, error_text, user_id::text,
                       created_at::text, updated_at::text
                FROM audit_jobs
                WHERE id = %s
                """,
                (job_id,),
            )
            return _row_to_dict(cur, cur.fetchone())

    # ------------------------------------------------------------------
    # Users, Audit Runs, Revoked Tokens, Audit Logs & API Telemetry
    # ------------------------------------------------------------------

    def upsert_user(
        self,
        username: str,
        hashed_password: str,
        email: Optional[str] = None,
        role: str = "reader",
        daily_quota: int = 50,
        is_active: bool = True,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create or update a user account by unique username."""
        uid = _coerce_uuid(user_id) or str(uuid.uuid4())
        normalized_role = _normalize_store_role(role)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (id, username, email, hashed_password, role, daily_quota, is_active)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (username) DO UPDATE SET
                    email = COALESCE(EXCLUDED.email, users.email),
                    hashed_password = EXCLUDED.hashed_password,
                    role = EXCLUDED.role,
                    daily_quota = EXCLUDED.daily_quota,
                    is_active = EXCLUDED.is_active
                RETURNING id::text, username, email, hashed_password, role,
                          daily_quota, is_active, created_at::text
                """,
                (uid, username, email, hashed_password, normalized_role, int(daily_quota), is_active),
            )
            row = cur.fetchone()
            conn.commit()
            result = _row_to_dict(cur, row)
            assert result is not None
            return result

    def get_user_by_username(self, username: str) -> Optional[dict[str, Any]]:
        """Look up a user record by username."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, username, email, hashed_password, role,
                       daily_quota, is_active, created_at::text
                FROM users
                WHERE username = %s
                """,
                (username,),
            )
            return _row_to_dict(cur, cur.fetchone())

    def list_users(self) -> list[dict[str, Any]]:
        """List all user accounts without exposing password hashes."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, username, email, role, daily_quota, is_active, created_at::text
                FROM users
                ORDER BY created_at DESC
                """
            )
            return _rows_to_dicts(cur)

    def get_user_by_id(self, user_id: str) -> Optional[dict[str, Any]]:
        """Look up a user record by UUID without exposing password hash."""
        uid = _coerce_uuid(user_id)
        if uid is None:
            return None
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, username, email, role, daily_quota, is_active, created_at::text
                FROM users
                WHERE id = %s::uuid
                """,
                (uid,),
            )
            return _row_to_dict(cur, cur.fetchone())

    def update_user(
        self,
        user_id: str,
        role: Optional[str] = None,
        is_active: Optional[bool] = None,
        daily_quota: Optional[int] = None,
        hashed_password: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Update user role, active flag, quota, or password hash by UUID."""
        uid = _coerce_uuid(user_id)
        if uid is None:
            return None

        updates: list[str] = []
        params: list[Any] = []
        if role is not None:
            updates.append("role = %s")
            params.append(_normalize_store_role(role))
        if is_active is not None:
            updates.append("is_active = %s")
            params.append(bool(is_active))
        if daily_quota is not None:
            updates.append("daily_quota = %s")
            params.append(int(daily_quota))
        if hashed_password is not None:
            updates.append("hashed_password = %s")
            params.append(hashed_password)

        if not updates:
            return self.get_user_by_id(uid)

        params.append(uid)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE users
                SET {', '.join(updates)}
                WHERE id = %s::uuid
                RETURNING id::text, username, email, role, daily_quota, is_active, created_at::text
                """,
                params,
            )
            row = cur.fetchone()
            conn.commit()
            return _row_to_dict(cur, row)

    def save_audit_run(
        self,
        audit_id: str,
        draft_title: str,
        report_json: dict[str, Any],
        summary_json: dict[str, Any],
        total_provisions: int,
        source_format: str = "docx",
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        retention_days: int = 90,
    ) -> str:
        """Persist a full audit run report with configurable retention expiration."""
        aid = _coerce_uuid(audit_id) or str(uuid.uuid4())
        uid = _coerce_uuid(user_id)
        expires_at = datetime.now(timezone.utc) + timedelta(days=max(1, int(retention_days)))

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO audit_runs (
                    id, user_id, username, draft_title, source_format,
                    total_provisions, summary_json, report_json, expires_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    user_id = COALESCE(EXCLUDED.user_id, audit_runs.user_id),
                    username = COALESCE(EXCLUDED.username, audit_runs.username),
                    draft_title = EXCLUDED.draft_title,
                    source_format = EXCLUDED.source_format,
                    total_provisions = EXCLUDED.total_provisions,
                    summary_json = EXCLUDED.summary_json,
                    report_json = EXCLUDED.report_json,
                    expires_at = EXCLUDED.expires_at
                """,
                (
                    aid,
                    uid,
                    username,
                    draft_title,
                    source_format,
                    int(total_provisions),
                    Jsonb(summary_json or {}),
                    Jsonb(report_json or {}),
                    expires_at,
                ),
            )
            conn.commit()
        return aid

    def list_audit_runs(
        self,
        user_id: Optional[str] = None,
        is_admin: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List non-expired audit runs scoped by user unless is_admin is True."""
        clauses = ["expires_at > NOW()"]
        params: list[Any] = []
        if not is_admin and user_id:
            uid = _coerce_uuid(user_id)
            if uid is None:
                return []
            clauses.append("user_id = %s::uuid")
            params.append(uid)

        where_sql = f"WHERE {' AND '.join(clauses)}"
        params.append(max(1, int(limit)))
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id::text, user_id::text, username, draft_title, source_format,
                       total_provisions, summary_json, created_at::text, expires_at::text
                FROM audit_runs
                {where_sql}
                ORDER BY created_at DESC
                LIMIT %s
                """,
                params,
            )
            return _rows_to_dicts(cur)

    def get_audit_run(self, audit_id: str) -> Optional[dict[str, Any]]:
        """Fetch a single non-expired audit run including full report JSON."""
        aid = _coerce_uuid(audit_id)
        if aid is None:
            return None
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, user_id::text, username, draft_title, source_format,
                       total_provisions, summary_json, report_json,
                       created_at::text, expires_at::text
                FROM audit_runs
                WHERE id = %s::uuid AND expires_at > NOW()
                """,
                (aid,),
            )
            return _row_to_dict(cur, cur.fetchone())

    def delete_audit_run(
        self,
        audit_id: str,
        user_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> bool:
        """Delete an audit run if caller is admin or owns the run."""
        aid = _coerce_uuid(audit_id)
        if aid is None:
            return False
        with self._connect() as conn, conn.cursor() as cur:
            if is_admin:
                cur.execute("DELETE FROM audit_runs WHERE id = %s::uuid", (aid,))
            else:
                uid = _coerce_uuid(user_id)
                if uid is None:
                    return False
                cur.execute(
                    "DELETE FROM audit_runs WHERE id = %s::uuid AND user_id = %s::uuid",
                    (aid, uid),
                )
            deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def purge_expired_audit_runs(self) -> int:
        """Delete expired audit runs and return the number of removed rows."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM audit_runs WHERE expires_at <= NOW()")
            count = int(cur.rowcount or 0)
            conn.commit()
        return count

    def revoke_token(
        self,
        jti: str,
        user_id: Optional[str],
        expires_at: datetime,
    ) -> None:
        """Persist a revoked JWT JTI so it cannot be reused before expiry."""
        if not jti or not jti.strip():
            return
        uid = _coerce_uuid(user_id)
        exp = expires_at if expires_at.tzinfo is not None else expires_at.replace(tzinfo=timezone.utc)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO revoked_tokens (jti, user_id, expires_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (jti) DO NOTHING
                """,
                (jti.strip(), uid, exp),
            )
            conn.commit()

    def is_token_revoked(self, jti: str) -> bool:
        """Return True if the JWT JTI has been revoked."""
        if not jti or not jti.strip():
            return False
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = %s LIMIT 1",
                (jti.strip(),),
            )
            return cur.fetchone() is not None

    def count_user_audits_today(self, user_id: str) -> int:
        """Count audit runs created today (UTC) by the given user."""
        uid = _coerce_uuid(user_id)
        if uid is None:
            return 0
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM audit_runs
                WHERE user_id = %s::uuid
                  AND created_at >= (date_trunc('day', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC')
                """,
                (uid,),
            )
            return _scalar_int(cur)

    def get_act_provisions_with_embeddings(
        self,
        act_id: str,
    ) -> tuple[list[ParsedProvision], Optional[np.ndarray], list[ParsedDefinition]]:
        """Load persisted provisions, normalized embeddings, and definitions for an act/draft."""
        aid = _coerce_uuid(act_id)
        if aid is None:
            return ([], None, [])
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, provision_code, hierarchy_level, chapter_title,
                       article_number, article_title, paragraph_number,
                       raw_text, contextual_text, embedding::text AS embedding_str
                FROM legal_provisions
                WHERE act_id = %s::uuid
                ORDER BY article_number NULLS LAST, provision_code
                """,
                (aid,),
            )
            rows = _rows_to_dicts(cur)
            if not rows:
                return ([], None, [])
            rows.sort(key=_natural_provision_sort_key)

            provisions: list[ParsedProvision] = []
            vecs: list[np.ndarray] = []
            for row in rows:
                provisions.append(
                    ParsedProvision(
                        id=str(row["id"]),
                        provision_code=str(row["provision_code"] or ""),
                        hierarchy_level=str(row["hierarchy_level"] or "clause"),
                        chapter_title=str(row["chapter_title"] or ""),
                        article_number=str(row["article_number"] or ""),
                        article_title=str(row["article_title"] or ""),
                        paragraph_number=str(row["paragraph_number"] or ""),
                        raw_text=str(row["raw_text"] or ""),
                        contextual_text=str(row["contextual_text"] or row["raw_text"] or ""),
                    )
                )
                emb_str = row.get("embedding_str") or ""
                if emb_str:
                    arr = np.fromstring(str(emb_str).strip("[]"), sep=",", dtype=np.float32)
                    if arr.size == 1024:
                        vecs.append(arr)

            cur.execute(
                """
                SELECT id::text, term, normalized_term, definition_text, provision_id::text
                FROM legal_definitions
                WHERE act_id = %s::uuid
                """,
                (aid,),
            )
            defs = [
                ParsedDefinition(
                    id=str(d["id"]),
                    term=str(d["term"] or ""),
                    normalized_term=str(d["normalized_term"] or ""),
                    definition_text=str(d["definition_text"] or ""),
                    provision_id=str(d["provision_id"] or ""),
                )
                for d in _rows_to_dicts(cur)
            ]

        emb_mat = np.vstack(vecs).astype(np.float32) if len(vecs) == len(provisions) else None
        return (provisions, emb_mat, defs)

    def list_kg_graph_for_active_acts(self) -> list[dict[str, Any]]:
        """Load active non-draft acts with persisted KG entities, edges, provisions, and definitions."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, title, act_type, source_url, law_id, adopted_date,
                       effective_date, enacted_date, status, version, sector
                FROM legal_acts
                WHERE status = 'active' AND is_draft = FALSE
                ORDER BY created_at DESC
                """
            )
            acts = _rows_to_dicts(cur)
            if not acts:
                return []

            act_ids = [a["id"] for a in acts]
            acts_by_id: dict[str, dict[str, Any]] = {}
            for act in acts:
                act["entities"] = []
                act["edges"] = []
                act["provisions"] = []
                act["definitions"] = []
                acts_by_id[act["id"]] = act

            cur.execute(
                """
                SELECT id::text, act_id::text, name, normalized_name, entity_type
                FROM kg_entities
                WHERE act_id = ANY(%s::uuid[])
                """,
                (act_ids,),
            )
            for row in _rows_to_dicts(cur):
                parent = acts_by_id.get(row.pop("act_id"))
                if parent is not None:
                    parent["entities"].append(row)

            cur.execute(
                """
                SELECT id::text, act_id::text, source_entity_id::text, target_entity_id::text,
                       relation_type, provision_id::text
                FROM kg_edges
                WHERE act_id = ANY(%s::uuid[])
                """,
                (act_ids,),
            )
            for row in _rows_to_dicts(cur):
                parent = acts_by_id.get(row.pop("act_id"))
                if parent is not None:
                    parent["edges"].append(row)

            cur.execute(
                """
                SELECT p.id::text, p.act_id::text, p.provision_code, p.hierarchy_level,
                       p.chapter_title, p.article_number, p.article_title,
                       p.paragraph_number, p.raw_text, p.contextual_text
                FROM legal_provisions p
                WHERE p.act_id = ANY(%s::uuid[])
                  AND p.id IN (
                      SELECT DISTINCT e.provision_id
                      FROM kg_edges e
                      WHERE e.act_id = ANY(%s::uuid[]) AND e.provision_id IS NOT NULL
                  )
                """,
                (act_ids, act_ids),
            )
            for row in _rows_to_dicts(cur):
                parent = acts_by_id.get(row.pop("act_id"))
                if parent is not None:
                    parent["provisions"].append(row)

            cur.execute(
                """
                SELECT act_id::text, term, normalized_term
                FROM legal_definitions
                WHERE act_id = ANY(%s::uuid[])
                """,
                (act_ids,),
            )
            for row in _rows_to_dicts(cur):
                parent = acts_by_id.get(row.pop("act_id"))
                if parent is not None:
                    parent["definitions"].append(row)

            return acts

    def record_audit_log(
        self,
        action: str,
        resource: str = "",
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
        ip_address: Optional[str] = None,
    ) -> str:
        """Append an immutable security/compliance audit log entry."""
        log_id = str(uuid.uuid4())
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO audit_logs (id, user_id, username, action, resource, details_json, ip_address)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (log_id, _coerce_uuid(user_id), username, action, resource, Jsonb(details or {}), ip_address),
            )
            conn.commit()
        return log_id

    def list_audit_logs(
        self,
        limit: int = 50,
        username: Optional[str] = None,
        action: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """List recent audit logs with optional username and action filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if username:
            clauses.append("username = %s")
            params.append(username)
        if action:
            clauses.append("action = %s")
            params.append(action)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id::text, user_id::text, username, action, resource,
                       details_json, ip_address, created_at::text
                FROM audit_logs
                {where_sql}
                ORDER BY created_at DESC
                LIMIT %s
                """,
                params,
            )
            return _rows_to_dicts(cur)

    def record_api_usage(
        self,
        endpoint: str,
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        status_code: int = 200,
        user_id: Optional[str] = None,
    ) -> str:
        """Record an API request / LLM token telemetry event."""
        metric_id = str(uuid.uuid4())
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO api_usage_metrics (
                    id, user_id, endpoint, model, prompt_tokens, completion_tokens,
                    estimated_cost_usd, latency_ms, status_code
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    metric_id,
                    user_id,
                    endpoint,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    float(estimated_cost_usd),
                    float(latency_ms),
                    int(status_code),
                ),
            )
            conn.commit()
        return metric_id

    def get_usage_summary(
        self,
        user_id: Optional[str] = None,
        days: int = 30,
    ) -> dict[str, Any]:
        """Aggregate API request, token, cost, and latency metrics over the trailing window."""
        since = datetime.now(timezone.utc) - timedelta(days=max(1, int(days)))
        clauses = ["created_at >= %s"]
        params: list[Any] = [since]
        if user_id:
            clauses.append("user_id = %s")
            params.append(user_id)
        where_sql = f"WHERE {' AND '.join(clauses)}"

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT COUNT(*),
                       COALESCE(SUM(prompt_tokens), 0),
                       COALESCE(SUM(completion_tokens), 0),
                       COALESCE(SUM(estimated_cost_usd), 0.0),
                       COALESCE(AVG(latency_ms), 0.0)
                FROM api_usage_metrics
                {where_sql}
                """,
                params,
            )
            total_req, total_pt, total_ct, total_cost, avg_lat = cur.fetchone() or (0, 0, 0, 0.0, 0.0)

            cur.execute(
                f"""
                SELECT endpoint, COUNT(*), COALESCE(SUM(estimated_cost_usd), 0.0), COALESCE(AVG(latency_ms), 0.0)
                FROM api_usage_metrics
                {where_sql}
                GROUP BY endpoint
                ORDER BY COUNT(*) DESC
                """,
                params,
            )
            by_endpoint = [
                {
                    "endpoint": r[0],
                    "requests": int(r[1]),
                    "estimated_cost_usd": round(float(r[2]), 6),
                    "avg_latency_ms": round(float(r[3]), 2),
                }
                for r in cur.fetchall()
            ]

        return {
            "window_days": int(days),
            "total_requests": int(total_req),
            "total_prompt_tokens": int(total_pt),
            "total_completion_tokens": int(total_ct),
            "total_cost_usd": round(float(total_cost), 6),
            "avg_latency_ms": round(float(avg_lat), 2),
            "by_endpoint": by_endpoint,
        }

    # ------------------------------------------------------------------
    # Ontology + Multi-Hop Graph RAG Persistence & Retrieval
    # ------------------------------------------------------------------

    def ontology_stats(self) -> dict[str, Any]:
        """Return counts of ontology entities, relations, mentions, and indexed acts."""
        empty: dict[str, Any] = {
            "total_entities": 0,
            "total_relations": 0,
            "total_mentions": 0,
            "indexed_acts": 0,
            "by_entity_type": {},
            "by_relation_type": {},
        }
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT to_regclass('public.ontology_entities'),
                       to_regclass('public.ontology_relations'),
                       to_regclass('public.ontology_mentions');
                """
            )
            t1, t2, t3 = cur.fetchone() or (None, None, None)
            if not (t1 and t2 and t3):
                return empty

            cur.execute("SELECT COUNT(*) FROM ontology_entities")
            total_entities = _scalar_int(cur)
            cur.execute("SELECT COUNT(*) FROM ontology_relations")
            total_relations = _scalar_int(cur)
            cur.execute("SELECT COUNT(*) FROM ontology_mentions")
            total_mentions = _scalar_int(cur)
            cur.execute(
                """
                SELECT COUNT(DISTINCT m.act_id)
                FROM ontology_mentions m
                JOIN legal_acts a ON m.act_id = a.id
                WHERE a.is_draft = FALSE AND a.status = 'active'
                """
            )
            indexed_acts = _scalar_int(cur)
            cur.execute("SELECT entity_type, COUNT(*) FROM ontology_entities GROUP BY entity_type ORDER BY COUNT(*) DESC")
            by_entity_type = {str(r[0]): int(r[1]) for r in cur.fetchall()}
            cur.execute(
                "SELECT relation_type, COUNT(*) FROM ontology_relations GROUP BY relation_type ORDER BY COUNT(*) DESC"
            )
            by_relation_type = {str(r[0]): int(r[1]) for r in cur.fetchall()}

        return {
            "total_entities": total_entities,
            "total_relations": total_relations,
            "total_mentions": total_mentions,
            "indexed_acts": indexed_acts,
            "by_entity_type": by_entity_type,
            "by_relation_type": by_relation_type,
        }

    def upsert_act_ontology(
        self,
        act_id: str,
        entities: Sequence[dict[str, Any]],
        relations: Sequence[dict[str, Any]],
        mentions: Sequence[dict[str, Any]],
        extractor: str = "ontology-anything",
    ) -> dict[str, int]:
        """Replace ontology mentions/relations for an act and upsert canonical ontology entities."""
        aid = _coerce_uuid(act_id)
        if aid is None:
            raise ValueError(f"Invalid act_id UUID: {act_id}")

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT entity_id::text FROM ontology_mentions WHERE act_id = %s::uuid
                UNION
                SELECT DISTINCT source_entity_id::text FROM ontology_relations WHERE act_id = %s::uuid
                UNION
                SELECT DISTINCT target_entity_id::text FROM ontology_relations WHERE act_id = %s::uuid
                """,
                (aid, aid, aid),
            )
            touched_ids: set[str] = {str(r[0]) for r in cur.fetchall() if r[0]}

            cur.execute("DELETE FROM ontology_mentions WHERE act_id = %s::uuid", (aid,))
            cur.execute("DELETE FROM ontology_relations WHERE act_id = %s::uuid", (aid,))

            # Deduplicate entities by canonical_key
            ent_map: dict[str, dict[str, Any]] = {}
            for ent in entities:
                ckey = str(ent.get("canonical_key") or "").strip()
                if not ckey:
                    continue
                if ckey not in ent_map:
                    ent_map[ckey] = dict(ent)

            key_to_id: dict[str, str] = {}
            if ent_map:
                ent_rows = []
                for ckey, ent in ent_map.items():
                    det_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"oa:{ckey}"))
                    ent_rows.append(
                        (
                            det_uuid,
                            ckey,
                            str(ent.get("entity_type") or "Thing"),
                            str(ent.get("name") or ckey),
                            str(ent.get("normalized_name") or ""),
                            Jsonb(dict(ent.get("properties") or {})),
                            extractor,
                        )
                    )
                cur.executemany(
                    """
                    INSERT INTO ontology_entities (
                        id, canonical_key, entity_type, name, normalized_name, properties_json, extractor
                    ) VALUES (%s::uuid, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (canonical_key) DO UPDATE SET
                        name = EXCLUDED.name,
                        normalized_name = EXCLUDED.normalized_name,
                        properties_json = ontology_entities.properties_json || EXCLUDED.properties_json,
                        updated_at = NOW()
                    """,
                    ent_rows,
                )
                cur.execute(
                    "SELECT canonical_key, id::text FROM ontology_entities WHERE canonical_key = ANY(%s)",
                    (list(ent_map.keys()),),
                )
                for ckey, eid in cur.fetchall():
                    key_to_id[str(ckey)] = str(eid)
                    touched_ids.add(str(eid))

            rel_rows = []
            seen_rel_keys: set[tuple[str, str, str, str]] = set()
            for rel in relations:
                src_id = key_to_id.get(str(rel.get("source_key") or ""))
                tgt_id = key_to_id.get(str(rel.get("target_key") or ""))
                rtype = str(rel.get("relation_type") or "").strip()
                pcode = str(rel.get("provision_code") or "")
                if not src_id or not tgt_id or not rtype:
                    continue
                rk = (src_id, tgt_id, rtype, pcode)
                if rk in seen_rel_keys:
                    continue
                seen_rel_keys.add(rk)
                pid = _coerce_uuid(rel.get("provision_id"))
                rel_rows.append(
                    (
                        str(uuid.uuid4()),
                        src_id,
                        tgt_id,
                        rtype,
                        aid,
                        pid,
                        pcode,
                        str(rel.get("evidence_quote") or "")[:500],
                        str(rel.get("locator") or "")[:200],
                        float(rel.get("confidence", 1.0)),
                        bool(rel.get("verified", True)),
                        str(rel.get("strategy") or "mn_legal_statutory"),
                        Jsonb(dict(rel.get("properties") or {})),
                    )
                )
            if rel_rows:
                cur.executemany(
                    """
                    INSERT INTO ontology_relations (
                        id, source_entity_id, target_entity_id, relation_type,
                        act_id, provision_id, provision_code, evidence_quote,
                        locator, confidence, verified, strategy, properties_json
                    ) VALUES (%s::uuid, %s::uuid, %s::uuid, %s, %s::uuid, %s::uuid, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rel_rows,
                )

            mention_rows = []
            seen_mentions: set[tuple[str, str, str]] = set()
            for m in mentions:
                eid = key_to_id.get(str(m.get("canonical_key") or ""))
                if not eid:
                    continue
                pid = _coerce_uuid(m.get("provision_id"))
                pcode = str(m.get("provision_code") or "")
                mk = (eid, pid or "", pcode)
                if mk in seen_mentions:
                    continue
                seen_mentions.add(mk)
                mention_rows.append(
                    (
                        str(uuid.uuid4()),
                        eid,
                        aid,
                        pid,
                        pcode,
                        str(m.get("evidence_quote") or "")[:400],
                        bool(m.get("verified", True)),
                    )
                )
            if mention_rows:
                cur.executemany(
                    """
                    INSERT INTO ontology_mentions (
                        id, entity_id, act_id, provision_id, provision_code, evidence_quote, verified
                    ) VALUES (%s::uuid, %s::uuid, %s::uuid, %s::uuid, %s, %s, %s)
                    """,
                    mention_rows,
                )

            if touched_ids:
                cur.execute(
                    """
                    UPDATE ontology_entities e
                    SET source_act_count = GREATEST(1, COALESCE((
                        SELECT COUNT(DISTINCT m.act_id)
                        FROM ontology_mentions m
                        JOIN legal_acts a ON m.act_id = a.id
                        WHERE m.entity_id = e.id AND a.is_draft = FALSE AND a.status = 'active'
                    ), 0)),
                    updated_at = NOW()
                    WHERE e.id = ANY(%s::uuid[])
                    """,
                    (list(touched_ids),),
                )

            conn.commit()
        return {
            "entities": len(key_to_id),
            "relations": len(rel_rows),
            "mentions": len(mention_rows),
        }

    def find_ontology_entities(
        self,
        terms: Sequence[tuple[str, str]],
        fuzzy_queries: Optional[Sequence[str]] = None,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        """Match ontology entities by exact (entity_type, normalized_name) and pg_trgm similarity."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.ontology_entities');")
            if (cur.fetchone() or (None,))[0] is None:
                return []

            by_id: dict[str, dict[str, Any]] = {}
            typed_keys = [f"{etype}:{norm}" for etype, norm in terms if etype and norm]
            untyped_norms = list({norm for etype, norm in terms if not etype and norm})

            if typed_keys:
                cur.execute(
                    """
                    SELECT id::text, canonical_key, entity_type, name, normalized_name,
                           properties_json, source_act_count
                    FROM ontology_entities
                    WHERE canonical_key = ANY(%s)
                    ORDER BY source_act_count ASC
                    LIMIT %s
                    """,
                    (typed_keys, int(limit)),
                )
                for row in _rows_to_dicts(cur):
                    row["match_kind"] = "exact"
                    row["match_score"] = 1.0
                    by_id[row["id"]] = row

            if untyped_norms:
                cur.execute(
                    """
                    SELECT id::text, canonical_key, entity_type, name, normalized_name,
                           properties_json, source_act_count
                    FROM ontology_entities
                    WHERE normalized_name = ANY(%s)
                    ORDER BY source_act_count ASC
                    LIMIT %s
                    """,
                    (untyped_norms, int(limit)),
                )
                for row in _rows_to_dicts(cur):
                    if row["id"] not in by_id:
                        row["match_kind"] = "exact_norm"
                        row["match_score"] = 0.95
                        by_id[row["id"]] = row

            if fuzzy_queries:
                cur.execute("SET LOCAL pg_trgm.similarity_threshold = 0.42;")
                for q in list(fuzzy_queries)[:12]:
                    clean_q = (q or "").strip()
                    if len(clean_q) < 3:
                        continue
                    cur.execute(
                        """
                        SELECT id::text, canonical_key, entity_type, name, normalized_name,
                               properties_json, source_act_count,
                               similarity(name, %s) AS sim
                        FROM ontology_entities
                        WHERE name %% %s
                        ORDER BY sim DESC, source_act_count ASC
                        LIMIT 15
                        """,
                        (clean_q, clean_q),
                    )
                    for row in _rows_to_dicts(cur):
                        sim = float(row.pop("sim", 0.5) or 0.5)
                        eid = row["id"]
                        if eid not in by_id:
                            row["match_kind"] = "fuzzy"
                            row["match_score"] = round(sim, 4)
                            by_id[eid] = row

            results = list(by_id.values())
            results.sort(key=lambda r: (-float(r.get("match_score", 0.0)), int(r.get("source_act_count", 1))))
            return results[: int(limit)]

    def get_ontology_neighborhood(
        self,
        entity_ids: Sequence[str],
        *,
        sector: Optional[str] = None,
        exclude_law_id: Optional[str] = None,
        hops: int = 2,
        limit_relations: int = 220,
        limit_provisions: int = 120,
        include_embeddings: bool = True,
    ) -> dict[str, Any]:
        """Fetch 1-hop / 2-hop ontology relations, neighbor entities, and grounded active provisions."""
        clean_ids = [uid for uid in (_coerce_uuid(e) for e in entity_ids) if uid]
        if not clean_ids:
            return {"entities": [], "relations": [], "provisions": []}

        clean_exclude = exclude_law_id.strip() if isinstance(exclude_law_id, str) and exclude_law_id.strip() else None
        clean_sector = sector.strip() if isinstance(sector, str) and sector.strip() else None

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.ontology_entities');")
            if (cur.fetchone() or (None,))[0] is None:
                return {"entities": [], "relations": [], "provisions": []}

            relations_by_id: dict[str, dict[str, Any]] = {}
            frontier: list[str] = list(dict.fromkeys(clean_ids))
            seen_entities: set[str] = set(frontier)

            max_hops = max(1, min(3, int(hops)))
            total_budget = max(20, int(limit_relations))
            if max_hops == 1:
                hop_budgets = [total_budget]
            elif max_hops == 2:
                h1 = max(20, int(total_budget * 0.60))
                hop_budgets = [h1, max(20, total_budget - h1)]
            else:
                h1 = max(20, int(total_budget * 0.50))
                h2 = max(15, int(total_budget * 0.30))
                hop_budgets = [h1, h2, max(15, total_budget - h1 - h2)]

            for hop, hop_limit in enumerate(hop_budgets, start=1):
                if not frontier:
                    break
                existing_rel_ids = list(relations_by_id.keys())
                cur.execute(
                    """
                    WITH matched_rels AS (
                        SELECT r.id::text AS id, r.source_entity_id::text AS source_entity_id,
                               r.target_entity_id::text AS target_entity_id,
                               r.relation_type, r.act_id::text AS act_id, a.title AS act_title,
                               a.source_url, a.sector, a.law_id,
                               r.provision_id::text AS provision_id, r.provision_code,
                               r.evidence_quote, r.locator, r.confidence, r.verified, r.strategy,
                               se.name AS source_name, se.entity_type AS source_type, se.source_act_count AS source_act_count,
                               te.name AS target_name, te.entity_type AS target_type, te.source_act_count AS target_act_count,
                               CASE WHEN r.source_entity_id = ANY(%s::uuid[]) THEN r.source_entity_id ELSE r.target_entity_id END AS anchor_id,
                               CASE WHEN r.source_entity_id = ANY(%s::uuid[]) THEN se.source_act_count ELSE te.source_act_count END AS anchor_act_count,
                               CASE WHEN r.source_entity_id = ANY(%s::uuid[]) THEN te.source_act_count ELSE se.source_act_count END AS other_act_count,
                               r.id AS raw_id,
                               r.act_id AS raw_act_id
                        FROM ontology_relations r
                        JOIN ontology_entities se ON r.source_entity_id = se.id
                        JOIN ontology_entities te ON r.target_entity_id = te.id
                        JOIN legal_acts a ON r.act_id = a.id
                        WHERE a.is_draft = FALSE
                          AND a.status = 'active'
                          AND (r.source_entity_id = ANY(%s::uuid[]) OR r.target_entity_id = ANY(%s::uuid[]))
                          AND (%s::text IS NULL OR a.sector = %s::text)
                          AND (%s::text IS NULL OR a.law_id IS DISTINCT FROM %s::text)
                          AND (cardinality(%s::uuid[]) = 0 OR NOT (r.id = ANY(%s::uuid[])))
                    ),
                    per_act AS (
                        SELECT *,
                               ROW_NUMBER() OVER (
                                   PARTITION BY anchor_id, raw_act_id
                                   ORDER BY other_act_count ASC, confidence DESC, raw_id ASC
                               ) AS act_rn
                        FROM matched_rels
                    ),
                    per_anchor AS (
                        SELECT *,
                               ROW_NUMBER() OVER (
                                   PARTITION BY anchor_id
                                   ORDER BY act_rn ASC, other_act_count ASC, confidence DESC, md5(raw_act_id::text) ASC
                               ) AS anchor_rn
                        FROM per_act
                        WHERE act_rn <= 3
                    )
                    SELECT id, source_entity_id, target_entity_id,
                           relation_type, act_id, act_title,
                           source_url, sector, law_id,
                           provision_id, provision_code,
                           evidence_quote, locator, confidence, verified, strategy,
                           source_name, source_type, source_act_count,
                           target_name, target_type, target_act_count
                    FROM per_anchor
                    ORDER BY anchor_act_count ASC, anchor_rn ASC, other_act_count ASC, confidence DESC
                    LIMIT %s
                    """,
                    (
                        frontier,
                        frontier,
                        frontier,
                        frontier,
                        frontier,
                        clean_sector,
                        clean_sector,
                        clean_exclude,
                        clean_exclude,
                        existing_rel_ids,
                        existing_rel_ids,
                        int(hop_limit),
                    ),
                )
                bridge_candidates: list[tuple[int, int, int, str]] = []
                for row in _rows_to_dicts(cur):
                    row["hop"] = hop
                    rid = row["id"]
                    if rid not in relations_by_id:
                        relations_by_id[rid] = row
                    for nid, ntype, cnt in (
                        (
                            row["source_entity_id"],
                            str(row.get("source_type") or ""),
                            int(row.get("source_act_count") or 1),
                        ),
                        (
                            row["target_entity_id"],
                            str(row.get("target_type") or ""),
                            int(row.get("target_act_count") or 1),
                        ),
                    ):
                        # Skip mega-hubs (>250 acts) and prioritize cross-law bridges (cnt >= 2)
                        if nid not in seen_entities and cnt <= 250:
                            seen_entities.add(nid)
                            is_bridge_bucket = 0 if (cnt >= 2 and ntype != "LegalAct") else (1 if cnt >= 2 else 2)
                            bridge_candidates.append((is_bridge_bucket, cnt, len(bridge_candidates), nid))
                bridge_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
                frontier = [item[3] for item in bridge_candidates[:40]]

            all_entity_ids = list(seen_entities)
            cur.execute(
                """
                SELECT id::text, canonical_key, entity_type, name, normalized_name,
                       properties_json, source_act_count, extractor
                FROM ontology_entities
                WHERE id = ANY(%s::uuid[])
                """,
                (all_entity_ids,),
            )
            entities = _rows_to_dicts(cur)

            # Collect grounded provision IDs from relations first, then pad with direct mentions
            prov_ids: list[str] = []
            seen_provs: set[str] = set()
            for r in relations_by_id.values():
                pid = r.get("provision_id")
                if pid and pid not in seen_provs:
                    seen_provs.add(pid)
                    prov_ids.append(pid)

            rel_prov_count = len(prov_ids)
            if rel_prov_count < int(limit_provisions):
                cur.execute(
                    """
                    SELECT DISTINCT m.provision_id::text
                    FROM ontology_mentions m
                    JOIN legal_acts a ON m.act_id = a.id
                    WHERE m.entity_id = ANY(%s::uuid[])
                      AND m.provision_id IS NOT NULL
                      AND a.is_draft = FALSE
                      AND a.status = 'active'
                      AND (%s::text IS NULL OR a.sector = %s::text)
                      AND (%s::text IS NULL OR a.law_id IS DISTINCT FROM %s::text)
                    LIMIT %s
                    """,
                    (
                        clean_ids,
                        clean_sector,
                        clean_sector,
                        clean_exclude,
                        clean_exclude,
                        int(limit_provisions),
                    ),
                )
                for (pid,) in cur.fetchall():
                    if pid and pid not in seen_provs:
                        seen_provs.add(pid)
                        prov_ids.append(str(pid))

            prov_ids = prov_ids[: max(int(limit_provisions), min(rel_prov_count, 320))]
            provisions: list[dict[str, Any]] = []
            if prov_ids:
                emb_col = ", p.embedding::text AS embedding_str" if include_embeddings else ""
                cur.execute(
                    f"""
                    SELECT p.id::text, p.act_id::text, a.title AS act_title, a.source_url,
                           a.sector, a.law_id, p.provision_code, p.article_title,
                           p.raw_text, p.contextual_text{emb_col}
                    FROM legal_provisions p
                    JOIN legal_acts a ON p.act_id = a.id
                    WHERE p.id = ANY(%s::uuid[])
                      AND a.is_draft = FALSE
                      AND a.status = 'active'
                    """,
                    (prov_ids,),
                )
                provisions = _rows_to_dicts(cur)

        return {
            "entities": entities,
            "relations": list(relations_by_id.values()),
            "provisions": provisions,
        }

    def get_ontology_entity_detail(self, entity_id: str, limit: int = 60) -> Optional[dict[str, Any]]:
        """Fetch an ontology entity, its incident relations, mentions, and connected acts."""
        eid = _coerce_uuid(entity_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.ontology_entities');")
            if (cur.fetchone() or (None,))[0] is None:
                return None

            if eid:
                cur.execute(
                    """
                    SELECT id::text, canonical_key, entity_type, name, normalized_name,
                           properties_json, source_act_count, extractor
                    FROM ontology_entities WHERE id = %s::uuid
                    """,
                    (eid,),
                )
            else:
                cur.execute(
                    """
                    SELECT id::text, canonical_key, entity_type, name, normalized_name,
                           properties_json, source_act_count, extractor
                    FROM ontology_entities WHERE canonical_key = %s LIMIT 1
                    """,
                    (entity_id,),
                )
            ent = _row_to_dict(cur, cur.fetchone())
            if ent is None:
                return None

            real_id = ent["id"]
            cur.execute(
                """
                SELECT r.id::text, r.source_entity_id::text, r.target_entity_id::text,
                       r.relation_type, r.act_id::text, a.title AS act_title, a.source_url, a.sector,
                       r.provision_id::text, r.provision_code, r.evidence_quote, r.locator,
                       r.confidence, r.verified, r.strategy,
                       se.name AS source_name, se.entity_type AS source_type,
                       te.name AS target_name, te.entity_type AS target_type
                FROM ontology_relations r
                JOIN ontology_entities se ON r.source_entity_id = se.id
                JOIN ontology_entities te ON r.target_entity_id = te.id
                JOIN legal_acts a ON r.act_id = a.id
                WHERE a.is_draft = FALSE AND a.status = 'active'
                  AND (r.source_entity_id = %s::uuid OR r.target_entity_id = %s::uuid)
                ORDER BY r.confidence DESC, a.title ASC
                LIMIT %s
                """,
                (real_id, real_id, int(limit)),
            )
            relations = _rows_to_dicts(cur)

            cur.execute(
                """
                SELECT m.id::text, m.act_id::text, a.title AS act_title, a.source_url, a.sector,
                       m.provision_id::text, m.provision_code, m.evidence_quote, m.verified
                FROM ontology_mentions m
                JOIN legal_acts a ON m.act_id = a.id
                WHERE a.is_draft = FALSE AND a.status = 'active'
                  AND m.entity_id = %s::uuid
                ORDER BY a.title ASC, m.provision_code ASC
                LIMIT %s
                """,
                (real_id, int(limit)),
            )
            mentions = _rows_to_dicts(cur)

        acts_seen: dict[str, dict[str, Any]] = {}
        for row in [*relations, *mentions]:
            aid = row.get("act_id")
            if aid and aid not in acts_seen:
                acts_seen[aid] = {
                    "act_id": aid,
                    "title": row.get("act_title") or "",
                    "source_url": row.get("source_url") or "",
                    "sector": row.get("sector") or "",
                }

        return {
            "entity": ent,
            "relations": relations,
            "mentions": mentions,
            "connected_acts": list(acts_seen.values()),
        }
