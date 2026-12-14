"""Integration tests for PostgreSQL 16 + pgvector + pg_trgm + Alembic migrations."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pytest
from alembic.config import Config
from fastapi import HTTPException

from alembic import command

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.kg_analyzer import KnowledgeGraphAnalyzer  # noqa: E402
from db.postgres_store import CandidateOverlapWithSource, PostgresLegalStore  # noqa: E402
from mn_legal_overlap_mvp import EMBEDDING_DIM, CandidateOverlap, MongolianLegalParser  # noqa: E402
from security.auth import AuthManager, AuthUser, DANSSOAdapter  # noqa: E402
from security.cli import run_cli  # noqa: E402

TEST_DSN = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_test_db",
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
    cfg.attributes["prefer_config_url"] = True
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
def pg_store() -> Any:
    cfg = _alembic_cfg(TEST_DSN)
    command.upgrade(cfg, "head")
    store = PostgresLegalStore(TEST_DSN)
    yield store
    store.close()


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
            "revoked_tokens",
            "audit_runs",
        ):
            assert expected in tables

        cur.execute(
            """
            SELECT column_name, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'legal_acts'
            """
        )
        act_cols = {r[0]: r[1] for r in cur.fetchall()}
        assert "enacted_date" in act_cols
        assert "amendments_json" in act_cols

        cur.execute(
            """
            SELECT column_default
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'users' AND column_name = 'role'
            """
        )
        role_default = cur.fetchone()
        assert role_default is not None and "reader" in str(role_default[0])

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

    # Delete the marker user, close open pooled connections so --clean has no active locks,
    # then restore and verify the marker user returns.
    with psycopg.connect(TEST_DSN) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM users WHERE username = %s;", (marker_username,))
        conn.commit()
    assert pg_store.get_user_by_username(marker_username) is None
    pg_store.close()

    restore_res = subprocess.run(
        [str(script_path), "restore", str(dump_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert restore_res.returncode == 0, (
        f"backup_restore.sh restore failed (rc={restore_res.returncode}):\n"
        f"stdout:\n{restore_res.stdout}\nstderr:\n{restore_res.stderr}"
    )
    assert "Restore completed" in restore_res.stdout
    assert pg_store.get_user_by_username(marker_username) is not None


def test_connection_pool_reuse_and_init_schema(pg_store: PostgresLegalStore):
    isolated = PostgresLegalStore(TEST_DSN)
    try:
        assert isolated.pool_stats()["initialized"] is False
        isolated.init_schema()
        # init_schema uses _connect_raw(), so pool remains uninitialized until first query
        assert isolated.pool_stats()["initialized"] is False

        isolated.stats()
        stats1 = isolated.pool_stats()
        assert stats1["initialized"] is True
        assert stats1["pool_min"] == 2
        assert stats1["pool_max"] == 20
        assert stats1["pool_size"] >= 2

        for _ in range(5):
            isolated.stats()
        stats2 = isolated.pool_stats()
        assert stats2["pool_size"] <= 20
    finally:
        isolated.close()
        assert isolated.pool_stats()["initialized"] is False


def test_stable_uuid_upsert_draft_isolation_and_exclude_law_id(pg_store: PostgresLegalStore):
    parser = MongolianLegalParser()
    law_id = f"stable-{uuid.uuid4().hex[:8]}"
    v1_text = (
        "1 дүгээр зүйл. Зорилт\n"
        "1.1. Төрийн байгууллага байгаль орчны хяналтыг тасралтгүй хэрэгжүүлнэ."
    )
    parsed_v1 = parser.parse(v1_text, "Тогтвортой UUID тест хууль")
    vec1 = np.vstack([_unit_vec(501)])

    act_id_1 = pg_store.upsert_act(
        parsed=parsed_v1,
        embeddings=vec1,
        law_id=law_id,
        source_url=f"https://legalinfo.mn/mn/detail?lawId={law_id}",
        enacted_date="2025-01-15",
        amendments=[{"date": "2025-06-01", "note": "Анхны нэмэлт"}],
        sector="stable_test",
        content_hash="hash-v1",
    )

    # Create a finding referencing act_id_1 to verify update does not delete/nullify it
    draft_parsed = parser.parse("1 дүгээр зүйл. Төсөл\n1.1. Төрийн байгууллага байгаль орчны хяналтыг тасралтгүй хэрэгжүүлнэ.", "Төсөл")
    draft_id = pg_store.upsert_act(parsed=draft_parsed, embeddings=vec1, is_draft=True, sector="stable_test")
    pg_store.save_findings(
        draft_act_id=draft_id,
        findings=[
            {
                "draft_provision_code": "1.1",
                "matched_act_id": act_id_1,
                "matched_provision_code": "1.1",
                "overlap_type": "EXACT_DUPLICATE",
                "severity": "HIGH",
            }
        ],
    )

    # Re-upsert same law_id -> MUST reuse UUID and increment version
    v2_text = (
        "1 дүгээр зүйл. Зорилт\n"
        "1.1. Төрийн эрх бүхий байгууллага байгаль орчны хяналтыг тасралтгүй хэрэгжүүлнэ.\n"
        "1.2. Шинэ заалт."
    )
    parsed_v2 = parser.parse(v2_text, "Тогтвортой UUID тест хууль (шинэчилсэн)")
    vecs2 = np.vstack([_unit_vec(501), _unit_vec(502)])
    act_id_2 = pg_store.upsert_act(
        parsed=parsed_v2,
        embeddings=vecs2,
        law_id=law_id,
        amendments=[{"date": "2025-06-01", "note": "Анхны нэмэлт"}, {"date": "2026-01-10", "note": "Хоёр дахь"}],
        sector="stable_test",
        content_hash="hash-v2",
    )
    assert act_id_2 == act_id_1

    # Draft isolation: include_drafts=False hides drafts, include_drafts=True reveals them
    non_drafts = pg_store.list_acts(sector="stable_test")
    assert all(not a["is_draft"] for a in non_drafts)
    matched = [a for a in non_drafts if a["law_id"] == law_id]
    assert len(matched) == 1
    assert matched[0]["id"] == act_id_1
    assert matched[0]["version"] == 2
    assert matched[0]["enacted_date"] == "2025-01-15"
    assert len(matched[0]["amendments_json"]) == 2
    assert matched[0]["provision_count"] == 2

    with_drafts = pg_store.list_acts(sector="stable_test", include_drafts=True)
    assert any(a["id"] == draft_id and a["is_draft"] for a in with_drafts)

    # Finding still references act_id_1 (not nulled by DELETE cascade)
    with pg_store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT matched_act_id::text FROM overlap_findings WHERE draft_act_id = %s::uuid", (draft_id,))
        row = cur.fetchone()
        assert row is not None and row[0] == act_id_1

    # exclude_law_id excludes self-matches
    self_excluded = pg_store.find_candidate_overlaps(
        draft_provisions=parsed_v2.provisions,
        draft_embeddings=vecs2,
        draft_definitions=parsed_v2.definitions,
        threshold=0.50,
        top_k=3,
        sector="stable_test",
        exclude_law_id=law_id,
    )
    assert all(c.matched_act_id != act_id_1 for c in self_excluded)


def test_audit_runs_persistence_isolation_and_purge(pg_store: PostgresLegalStore):
    u1 = pg_store.upsert_user(
        username=f"runner1_{uuid.uuid4().hex[:6]}",
        hashed_password="h1",
        role="lawyer",
    )
    u2 = pg_store.upsert_user(
        username=f"runner2_{uuid.uuid4().hex[:6]}",
        hashed_password="h2",
        role="reader",
    )

    run1_id = str(uuid.uuid4())
    run2_id = str(uuid.uuid4())
    expired_id = str(uuid.uuid4())

    pg_store.save_audit_run(
        audit_id=run1_id,
        draft_title="Төсөл 1",
        report_json={"audit_id": run1_id, "findings": [{"id": "f1"}]},
        summary_json={"total_findings": 1},
        total_provisions=5,
        source_format="docx",
        user_id=u1["id"],
        username=u1["username"],
    )
    pg_store.save_audit_run(
        audit_id=run2_id,
        draft_title="Төсөл 2",
        report_json={"audit_id": run2_id, "findings": []},
        summary_json={"total_findings": 0},
        total_provisions=3,
        source_format="text",
        user_id=u2["id"],
        username=u2["username"],
    )
    pg_store.save_audit_run(
        audit_id=expired_id,
        draft_title="Хугацаа дууссан төсөл",
        report_json={"audit_id": expired_id},
        summary_json={},
        total_provisions=1,
        user_id=u1["id"],
        username=u1["username"],
        retention_days=1,
    )
    with pg_store._connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE audit_runs SET expires_at = NOW() - INTERVAL '1 day' WHERE id = %s::uuid", (expired_id,))
        conn.commit()

    assert pg_store.count_user_audits_today(u1["id"]) >= 2

    u1_runs = pg_store.list_audit_runs(user_id=u1["id"], is_admin=False)
    assert [r["id"] for r in u1_runs] == [run1_id]

    admin_runs = pg_store.list_audit_runs(user_id=u1["id"], is_admin=True, limit=100)
    admin_ids = {r["id"] for r in admin_runs}
    assert run1_id in admin_ids and run2_id in admin_ids
    assert expired_id not in admin_ids

    fetched = pg_store.get_audit_run(run1_id)
    assert fetched is not None
    assert fetched["report_json"]["findings"] == [{"id": "f1"}]
    assert pg_store.get_audit_run(expired_id) is None

    # Non-admin cannot delete someone else's run
    assert pg_store.delete_audit_run(run1_id, user_id=u2["id"], is_admin=False) is False
    assert pg_store.delete_audit_run(run1_id, user_id=u1["id"], is_admin=False) is True
    assert pg_store.get_audit_run(run1_id) is None

    # Admin can delete any run
    assert pg_store.delete_audit_run(run2_id, user_id=u1["id"], is_admin=True) is True

    purged = pg_store.purge_expired_audit_runs()
    assert purged >= 1


def test_token_revocation_user_validation_and_dan_hardening(pg_store: PostgresLegalStore, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "pg-unit-test-secret-key-32-chars-ok!!")
    mgr = AuthManager()

    uname = f"lawyer_{uuid.uuid4().hex[:6]}"
    db_user = pg_store.upsert_user(
        username=uname,
        hashed_password=mgr.hash_password("StrongPass!1"),
        email=f"{uname}@legal.mn",
        role="viewer",  # legacy role normalized to reader
        daily_quota=75,
        is_active=True,
    )
    assert db_user["role"] == "reader"

    # Update role & quota via update_user, and confirm list_users hides hashed_password
    updated = pg_store.update_user(db_user["id"], role="lawyer", daily_quota=250)
    assert updated is not None and updated["role"] == "lawyer" and updated["daily_quota"] == 250
    all_users = pg_store.list_users()
    assert all("hashed_password" not in u for u in all_users)
    assert any(u["id"] == db_user["id"] for u in all_users)

    # Issue token with stale role/quota, verify validate_user_in_store refreshes from DB
    stale_auth = AuthUser(id=db_user["id"], username=uname, role="reader", daily_quota=10)
    tok = mgr.create_access_token(stale_auth)
    claims = mgr.decode_token_claims(tok)
    jti = claims["jti"]
    assert jti and claims["exp"] is not None

    refreshed = AuthManager.validate_user_in_store(claims["user"], jti, pg_store)
    assert refreshed.role == "lawyer"
    assert refreshed.daily_quota == 250

    # Revoke token in DB -> validate_user_in_store raises 401
    pg_store.revoke_token(jti, db_user["id"], claims["exp"])
    assert pg_store.is_token_revoked(jti) is True
    with pytest.raises(HTTPException) as exc_rev:
        AuthManager.validate_user_in_store(claims["user"], jti, pg_store)
    assert exc_rev.value.status_code == 401

    # Deactivate user -> fresh token still rejected by validate_user_in_store
    tok2 = mgr.create_access_token(stale_auth)
    claims2 = mgr.decode_token_claims(tok2)
    pg_store.update_user(db_user["id"], is_active=False)
    with pytest.raises(HTTPException) as exc_inact:
        AuthManager.validate_user_in_store(claims2["user"], claims2["jti"], pg_store)
    assert exc_inact.value.status_code == 401

    # In-memory fallback revocation without DB store
    tok3 = mgr.create_access_token(stale_auth)
    jti3 = mgr.decode_token_claims(tok3)["jti"]
    mgr.revoke_jti(jti3)
    with pytest.raises(HTTPException):
        AuthManager.validate_user_in_store(AuthUser(id=db_user["id"], username=uname, role="lawyer"), jti3, None)

    # DANSSOAdapter hardening checks
    assert DANSSOAdapter.is_enabled() is False
    monkeypatch.setenv("DAN_SSO_ENABLED", "true")
    assert DANSSOAdapter.is_enabled() is True

    signed = DANSSOAdapter.create_signed_state("dan-state-secret-123")
    assert DANSSOAdapter.verify_signed_state(signed, "dan-state-secret-123") is True
    assert DANSSOAdapter.verify_signed_state(signed + "tamper", "dan-state-secret-123") is False
    assert DANSSOAdapter.verify_signed_state(signed, "dan-state-secret-123", max_age=-1) is False

    adapter = DANSSOAdapter(client_id="cid", client_secret="csec")
    assert "mock_profile" not in adapter.exchange_code_for_user.__code__.co_varnames
    with pytest.raises(Exception, match="state"):
        adapter.exchange_code_for_user("code-1", expected_state=signed, received_state="wrong")


def test_list_kg_graph_for_active_acts_and_analyzer(pg_store: PostgresLegalStore):
    parser = MongolianLegalParser()
    law_id = f"kg-{uuid.uuid4().hex[:8]}"
    text = (
        "5 дугаар зүйл. Төрийн байгууллагын бүрэн эрх\n"
        "5.1. Засгийн газар болон Сангийн яам нь Зөвшөөрөл, мэдэгдлийн тухай хуулийн дагуу тусгай зөвшөөрөл олгоно."
    )
    parsed = parser.parse(text, "KG Тестийн Хууль")
    vecs = np.vstack([_unit_vec(777)])
    act_id = pg_store.upsert_act(
        parsed=parsed,
        embeddings=vecs,
        law_id=law_id,
        source_url=f"https://legalinfo.mn/mn/detail?lawId={law_id}",
        is_draft=False,
        status="active",
    )

    graph = pg_store.list_kg_graph_for_active_acts()
    matching = [g for g in graph if g["id"] == act_id]
    assert len(matching) == 1
    assert len(matching[0]["entities"]) == len(parsed.entities)
    assert len(matching[0]["edges"]) == len(parsed.edges)
    assert all(not g.get("is_draft", False) for g in graph)

    # Confirm KnowledgeGraphAnalyzer consumes DB graph cleanly
    draft = parser.parse(
        "2 дугаар зүйл. Зөвшөөрөл\n2.1. Сангийн яам тусгай зөвшөөрлийг шинээр олгоно.",
        "Шинэ Төсөл",
    )
    insights = KnowledgeGraphAnalyzer().analyze(draft, graph)
    assert isinstance(insights, list)


def test_security_cli_user_management(pg_store: PostgresLegalStore, capsys: pytest.CaptureFixture[str]):
    admin_name = f"cli_admin_{uuid.uuid4().hex[:6]}"
    lawyer_name = f"cli_lawyer_{uuid.uuid4().hex[:6]}"

    assert (
        run_cli(
            ["create-admin", "--username", admin_name, "--password", "AdmPass!99", "--daily-quota", "700"],
            store=pg_store,
        )
        == 0
    )
    assert (
        run_cli(
            [
                "create-user",
                "--username",
                lawyer_name,
                "--password",
                "LawPass!99",
                "--role",
                "lawyer",
                "--email",
                f"{lawyer_name}@legal.mn",
                "--daily-quota",
                "120",
            ],
            store=pg_store,
        )
        == 0
    )

    adm = pg_store.get_user_by_username(admin_name)
    law = pg_store.get_user_by_username(lawyer_name)
    assert adm is not None and adm["role"] == "admin" and adm["daily_quota"] == 700
    assert law is not None and law["role"] == "lawyer" and law["daily_quota"] == 120
    assert AuthManager.verify_password("LawPass!99", law["hashed_password"]) is True

    assert run_cli(["list-users"], store=pg_store) == 0
    out = capsys.readouterr().out
    assert admin_name in out and lawyer_name in out
    assert "hashed_password" not in out

    assert run_cli(["deactivate-user", "--username", lawyer_name], store=pg_store) == 0
    law_after = pg_store.get_user_by_username(lawyer_name)
    assert law_after is not None and law_after["is_active"] is False

    # Missing user returns exit code 1
    assert run_cli(["deactivate-user", "--username", "nonexistent_user_xyz"], store=pg_store) == 1

    # Also verify `python -m security.cli` entrypoint
    env = os.environ.copy()
    env["DATABASE_URL"] = TEST_DSN
    proc = subprocess.run(
        [sys.executable, "-m", "security.cli", "list-users"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert admin_name in proc.stdout
