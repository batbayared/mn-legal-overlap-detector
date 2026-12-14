"""Integration tests for PostgreSQL 16 + pgvector + pg_trgm + Alembic migrations."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import psycopg
import pytest
from alembic.config import Config

from alembic import command

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from db.postgres_store import CandidateOverlapWithSource, PostgresLegalStore  # noqa: E402
from mn_legal_overlap_mvp import EMBEDDING_DIM, CandidateOverlap, MongolianLegalParser  # noqa: E402

TEST_DSN = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db",
)


def _normalize_sa_url(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql+psycopg://" + dsn[len("postgres://") :]
    if dsn.startswith("postgresql://"):
        return "postgresql+psycopg://" + dsn[len("postgresql://") :]
    return dsn


def _alembic_cfg(dsn: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", _normalize_sa_url(dsn))
    cfg.attributes["configure_logger"] = False
    return cfg


def _unit_vec(seed: int, base: np.ndarray | None = None, noise_scale: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if base is None:
        v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    else:
        v = base.astype(np.float32) + rng.standard_normal(EMBEDDING_DIM).astype(np.float32) * np.float32(noise_scale)
    v /= np.linalg.norm(v)
    return v.astype(np.float32)


@pytest.fixture(scope="module")
def pg_store() -> PostgresLegalStore:
    cfg = _alembic_cfg(TEST_DSN)
    command.upgrade(cfg, "head")
    return PostgresLegalStore(TEST_DSN)


def test_store_rejects_sqlite_dsn():
    with pytest.raises(ValueError, match="PostgreSQL"):
        PostgresLegalStore("sqlite:///data/mn_legal.db")
    with pytest.raises(ValueError, match="PostgreSQL"):
        PostgresLegalStore("/tmp/mn_legal.db")


def test_alembic_upgrade_downgrade_roundtrip():
    cfg = _alembic_cfg(TEST_DSN)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0001")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")

    with psycopg.connect(TEST_DSN) as conn, conn.cursor() as cur:
        cur.execute("SELECT extname FROM pg_extension WHERE extname IN ('vector', 'pg_trgm') ORDER BY extname;")
        exts = [r[0] for r in cur.fetchall()]
        assert exts == ["pg_trgm", "vector"]

        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
            """
        )
        tables = {r[0] for r in cur.fetchall()}
        for expected in (
            "legal_acts",
            "legal_provisions",
            "legal_definitions",
            "kg_entities",
            "kg_edges",
            "overlap_findings",
            "audit_jobs",
            "users",
            "audit_logs",
            "api_usage_metrics",
        ):
            assert expected in tables

        cur.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE tablename = 'legal_provisions'
            """
        )
        indexes = {r[0] for r in cur.fetchall()}
        assert "idx_legal_provisions_embedding_hnsw" in indexes
        assert "idx_legal_provisions_tsv_gin" in indexes
        assert "idx_legal_provisions_raw_text_trgm" in indexes


def test_upsert_list_sync_map_and_repeal(pg_store: PostgresLegalStore):
    parser = MongolianLegalParser()
    text = (
        "3 дугаар зүйл. Хуулийн нэр томьёо\n"
        '3.1.1. "ашигт малтмал" гэж газрын гадаргуу, түүний хэвлийд байгалийн жамаар бүрэлдсэн эрдсийн хуримтлалыг хэлнэ.\n'
        "7 дугаар зүйл. Тусгай зөвшөөрөл\n"
        "7.1. Эрх бүхий байгууллага тусгай зөвшөөрлийг ажлын 10 өдрийн дотор олгоно."
    )
    parsed = parser.parse(text, "Ашигт малтмалын тухай хууль (тест)")
    vecs = np.vstack([_unit_vec(10), _unit_vec(11)])

    law_id = f"pgtest-{uuid.uuid4().hex[:8]}"
    act_id = pg_store.upsert_act(
        parsed=parsed,
        embeddings=vecs,
        source_url=f"https://legalinfo.mn/mn/detail?lawId={law_id}",
        law_id=law_id,
        adopted_date="2024-05-01",
        effective_date="2024-06-01",
        status="active",
        version=2,
        sector="mining",
        content_hash="sha256-mining-v2",
    )
    assert act_id

    sync_map = pg_store.get_existing_acts_map()
    assert law_id in sync_map
    assert sync_map[law_id]["content_hash"] == "sha256-mining-v2"
    assert sync_map[law_id]["version"] == 2
    assert sync_map[law_id]["status"] == "active"

    listed = pg_store.list_acts(sector="mining", status="active", search=law_id)
    assert len(listed) == 1
    assert listed[0]["provision_count"] == 2
    assert listed[0]["definition_count"] == 1

    assert pg_store.mark_act_repealed(law_id) is True
    assert pg_store.list_acts(status="repealed", search=law_id)[0]["status"] == "repealed"
    assert pg_store.list_acts(status="active", search=law_id) == []


def test_hybrid_search_and_definition_conflict_recall(pg_store: PostgresLegalStore):
    parser = MongolianLegalParser()
    active_text = (
        "3 дугаар зүйл. Нэр томьёо\n"
        '3.1.1. "төсөл" гэж уул уурхай, үйлдвэрийн үйл ажиллагааг ойлгоно.\n'
        "7 дугаар зүйл. Байгаль орчны үнэлгээ\n"
        "7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
    )
    active_parsed = parser.parse(active_text, "Байгаль орчны үнэлгээний тухай хууль (PG тест)")
    v_def = _unit_vec(101)
    v_rule = _unit_vec(102)
    active_url = "https://legalinfo.mn/mn/detail?lawId=8665"
    active_id = pg_store.upsert_act(
        parsed=active_parsed,
        embeddings=np.vstack([v_def, v_rule]),
        source_url=active_url,
        law_id="pgtest-env-8665",
        sector="environment",
        content_hash="hash-env-1",
    )

    draft_text = (
        "2 дугаар зүйл. Нэр томьёо\n"
        '2.1.1. "төсөл" гэж зөвхөн барилга угсралтын ажлыг ойлгоно.\n'
        "4 дугаар зүйл. Үнэлгээ хийх\n"
        "4.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
    )
    draft_parsed = parser.parse(draft_text, "Шинэ төслийн хууль (PG тест)")
    draft_vecs = np.vstack([_unit_vec(201), _unit_vec(202, base=v_rule, noise_scale=0.01)])
    draft_id = pg_store.upsert_act(
        parsed=draft_parsed,
        embeddings=draft_vecs,
        is_draft=True,
        sector="environment",
    )

    candidates = pg_store.find_candidate_overlaps(
        draft_provisions=draft_parsed.provisions,
        draft_embeddings=draft_vecs,
        draft_definitions=draft_parsed.definitions,
        threshold=0.55,
        top_k=3,
        sector="environment",
    )
    assert len(candidates) >= 2
    assert all(isinstance(c, CandidateOverlap) for c in candidates)
    assert all(isinstance(c, CandidateOverlapWithSource) for c in candidates)

    term_hits = [c for c in candidates if c.term_match == "төсөл" and c.matched_act_id == active_id]
    assert term_hits, "Expected exact normalized definition conflict recall"
    assert term_hits[0].matched_source_url == active_url

    rule_hits = [
        c
        for c in candidates
        if c.draft_provision_code == "4.1" and c.matched_provision_code == "7.1" and c.matched_act_id == active_id
    ]
    assert rule_hits, "Expected hybrid HNSW + lexical recall for 4.1 -> 7.1"
    assert rule_hits[0].matched_source_url == active_url
    assert rule_hits[0].cosine_similarity > 0.80

    # Sector filter isolation check
    wrong_sector = pg_store.find_candidate_overlaps(
        draft_provisions=draft_parsed.provisions,
        draft_embeddings=draft_vecs,
        draft_definitions=draft_parsed.definitions,
        threshold=0.55,
        top_k=3,
        sector="nonexistent_sector_xyz",
    )
    assert wrong_sector == []

    # Save findings + human review workflow + audit history
    job_id = pg_store.create_job(draft_title=draft_parsed.title, total=1)
    finding_ids = pg_store.save_findings(
        draft_act_id=draft_id,
        findings=[
            {
                "draft_provision_code": "4.1",
                "matched_act_id": active_id,
                "matched_provision_code": "7.1",
                "cosine_similarity": rule_hits[0].cosine_similarity,
                "lexical_similarity": rule_hits[0].lexical_similarity,
                "overlap_type": "EXACT_DUPLICATE",
                "severity": "HIGH",
                "confidence": 0.94,
                "violated_law_article": "Байгаль орчны үнэлгээний тухай хууль, 7.1",
                "legal_reasoning": "Шууд давхардал илэрлээ.",
                "suggested_draft_revision": "4.1. Холбогдох хуулийн 7.1-д зааснаар зохицуулна.",
            }
        ],
        job_id=job_id,
    )
    assert len(finding_ids) == 1

    reviewed = pg_store.update_finding_review(
        finding_ids[0],
        review_status="confirmed",
        review_note="Хуульч баталгаажуулав",
    )
    assert reviewed is not None
    assert reviewed["review_status"] == "confirmed"
    assert reviewed["matched_source_url"] == active_url

    history = pg_store.list_audit_history(limit=10)
    matched_hist = [h for h in history if h["id"] == finding_ids[0]]
    assert len(matched_hist) == 1
    assert matched_hist[0]["matched_source_url"] == active_url
    assert matched_hist[0]["job_id"] == job_id


def test_jobs_users_audit_logs_and_usage_telemetry(pg_store: PostgresLegalStore):
    user = pg_store.upsert_user(
        username="counsel_test",
        hashed_password="$2b$12$fakehashedpasswordfortest",
        email="counsel_test@parliament.mn",
        role="reviewer",
        daily_quota=100,
    )
    fetched_user = pg_store.get_user_by_username("counsel_test")
    assert fetched_user is not None
    assert fetched_user["id"] == user["id"]
    assert fetched_user["role"] == "reviewer"

    job_id = pg_store.create_job(draft_title="Татварын нэмэлт төсөл", total=10, user_id=user["id"])
    updated_job = pg_store.update_job(
        job_id,
        status="completed",
        progress=10,
        message="Амжилттай дууслаа",
        result_json={"findings_count": 3},
    )
    assert updated_job is not None
    assert updated_job["status"] == "completed"
    assert updated_job["result_json"] == {"findings_count": 3}
    fetched_job = pg_store.get_job(job_id)
    assert fetched_job is not None
    assert fetched_job["progress"] == 10

    log_id = pg_store.record_audit_log(
        action="AUDIT_REVIEW",
        resource=f"job:{job_id}",
        user_id=user["id"],
        username="counsel_test",
        details={"finding_status": "confirmed"},
        ip_address="127.0.0.1",
    )
    assert log_id
    logs = pg_store.list_audit_logs(limit=10, username="counsel_test", action="AUDIT_REVIEW")
    assert any(entry["id"] == log_id for entry in logs)

    metric_id = pg_store.record_api_usage(
        endpoint="/api/v1/audit/draft",
        model="qwen/qwen-2.5-72b-instruct",
        prompt_tokens=1200,
        completion_tokens=300,
        estimated_cost_usd=0.0018,
        latency_ms=420.5,
        status_code=200,
        user_id=user["id"],
    )
    assert metric_id
    summary = pg_store.get_usage_summary(user_id=user["id"], days=7)
    assert summary["total_requests"] >= 1
    assert summary["total_prompt_tokens"] >= 1200
    assert summary["total_cost_usd"] >= 0.0018


def test_backup_restore_roundtrip(pg_store: PostgresLegalStore, tmp_path: Path):
    marker_username = f"backup_marker_{uuid.uuid4().hex[:8]}"
    pg_store.upsert_user(username=marker_username, hashed_password="hash_value", role="admin")
    assert pg_store.get_user_by_username(marker_username) is not None

    script_path = ROOT / "db" / "backup_restore.sh"
    env = os.environ.copy()
    env["DATABASE_URL"] = TEST_DSN

    backup_res = subprocess.run(
        [str(script_path), "backup", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Backup created:" in backup_res.stdout

    dumps = list(tmp_path.glob("mn_legal_db_*.dump"))
    assert len(dumps) == 1
    dump_file = dumps[0]
    assert (tmp_path / f"{dump_file.name}.sha256").exists()

    # Delete the marker user, then restore and verify it returns
    with psycopg.connect(TEST_DSN) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM users WHERE username = %s;", (marker_username,))
        conn.commit()
    assert pg_store.get_user_by_username(marker_username) is None

    restore_res = subprocess.run(
        [str(script_path), "restore", str(dump_file)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Restore completed" in restore_res.stdout
    assert pg_store.get_user_by_username(marker_username) is not None
