"""Unit and integration tests for Mongolian Legislative Overlap Detection System."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legalinfo_cleaner import clean_docx_bytes, clean_legalinfo_html, clean_raw_legal_text
from llm_overlap_auditor import LegalAuditResult, LegislativeOverlapAuditor, heuristic_audit
from main import app, init_runtime
from mn_legal_overlap_mvp import (
    EMBEDDING_DIM,
    POSTGRES_SCHEMA_SQL,
    AdaptiveEmbeddingProvider,
    CandidateOverlap,
    MongolianLegalParser,
    SQLiteLegalStore,
)


def _make_docx_bytes(lines: list[str]) -> bytes:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_legalinfo_html_cleaner_strips_noise_tables_footnotes_and_splits():
    sample_html = """
    <html>
      <head><title>БАЙГАЛЬ ОРЧНЫ ҮНЭЛГЭЭНИЙ ТУХАЙ /Шинэчилсэн найруулга/</title></head>
      <body>
        <div class="maincontenter">
          <p>МОНГОЛ УЛСЫН ХУУЛЬ</p>
          <p>2012 оны 5 дугаар сарын 17-ны өдөр</p>
          <p>Улаанбаатар хот</p>
          <p>НЭГДҮГЭЭР БҮЛЭГ</p>
          <p>НИЙТЛЭГ ҮНДЭСЛЭЛ</p>
          <p>1 дүгээр зүйл.Хуулийн зорилт</p>
          <a>Хэвлэх</a>
          <p>1.1.Энэ хуулийн зорилт нь байгаль орчныг хамгаалахад оршино. 1.2.Төрийн бодлогыг Засгийн газар хэрэгжүүлнэ.</p>
          <p>/Энэ хэсгийг 2026 оны 05 дугаар сарын 22-ны өдрийн хуулиар өөрчлөн найруулсан./</p>
          <table><tr><td>Хавсралт хүснэгт</td><td>100</td></tr></table>
          <p>МОНГОЛ УЛСЫН ИХ ХУРЛЫН ДАРГА Д.ДЭМБЭРЭЛ</p>
        </div>
      </body>
    </html>
    """
    cleaned = clean_legalinfo_html(sample_html, source_url="https://legalinfo.mn/mn/detail?lawId=8665")
    assert cleaned.law_id == "8665"
    assert cleaned.adopted_date == "2012 оны 5 дугаар сарын 17-ны өдөр"
    assert cleaned.stripped_tables == 1
    assert cleaned.stripped_footnotes >= 1
    assert "МОНГОЛ УЛСЫН ИХ ХУРЛЫН ДАРГА" not in cleaned.clean_text
    assert "Хэвлэх" not in cleaned.clean_text
    assert "Хавсралт хүснэгт" not in cleaned.clean_text
    assert "1.1.Энэ хуулийн зорилт" in cleaned.clean_text
    assert "\n1.2.Төрийн бодлогыг" in cleaned.clean_text


def test_clean_raw_legal_text_unclosed_footnote_and_inline_article():
    raw = (
        "1 дүгээр зүйл. Нийтлэг үндэслэл\n"
        '1.1. "төсөл" гэж уул уурхайн үйл ажиллагааг ойлгоно.\n'
        "/Энэ хэсгийг 2026 оны 05 дугаар сарын 22-ны өдрийн хуулиар нэмсэн.\n"
        "1.2. Дараагийн заалт. 2 дугаар зүйл. Бүрэн эрх 2.1. Яам хяналт тавина."
    )
    cleaned, footnotes = clean_raw_legal_text(raw)
    assert footnotes == 1
    assert "2026 оны 05 дугаар" not in cleaned
    assert "\n2 дугаар зүйл. Бүрэн эрх" in cleaned
    assert "\n2.1. Яам хяналт тавина." in cleaned


def test_mongolian_legal_parser_hierarchy_context_definitions_and_kg():
    text = (
        "НЭГДҮГЭЭР БҮЛЭГ\n"
        "НИЙТЛЭГ ҮНДЭСЛЭЛ\n"
        "3 дугаар зүйл. Хуулийн нэр томьёо\n"
        "3.1. Энэ хуульд хэрэглэсэн дараах нэр томьёог дор дурдсан утгаар ойлгоно:\n"
        '3.1.1. "төсөл" гэж шинээр байгуулах үйлдвэр, уул уурхайн үйл ажиллагааг хэлнэ.\n'
        "7 дугаар зүйл. Төрийн байгууллагын бүрэн эрх\n"
        "7.1. Засгийн газар болон байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага "
        "Байгаль орчныг хамгаалах тухай хуулийн дагуу хяналт тавина."
    )
    parser = MongolianLegalParser()
    parsed = parser.parse(text, "Байгаль орчны үнэлгээний тухай хууль")

    codes = [p.provision_code for p in parsed.provisions]
    assert codes == ["3.1", "3.1.1", "7.1"]

    clause = parsed.provisions[1]
    assert clause.hierarchy_level == "clause"
    assert "[Хууль: Байгаль орчны үнэлгээний тухай хууль]" in clause.contextual_text
    assert "[3-р зүйл: Хуулийн нэр томьёо]" in clause.contextual_text
    assert "[Хэсэг 3.1:" in clause.contextual_text

    assert len(parsed.definitions) == 1
    assert parsed.definitions[0].normalized_term == "төсөл"

    entity_types = {e.entity_type for e in parsed.entities}
    assert "STATE_ORGAN" in entity_types
    assert "REFERENCED_LAW" in entity_types


def test_postgres_schema_ddl_has_required_tables_and_indexes():
    for required in [
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE TABLE IF NOT EXISTS legal_acts",
        "CREATE TABLE IF NOT EXISTS legal_provisions",
        "vector(1024)",
        "USING hnsw",
        "USING gin",
        "CREATE TABLE IF NOT EXISTS legal_definitions",
        "CREATE TABLE IF NOT EXISTS kg_entities",
        "CREATE TABLE IF NOT EXISTS kg_edges",
        "CREATE TABLE IF NOT EXISTS overlap_findings",
    ]:
        assert required in POSTGRES_SCHEMA_SQL


def test_sqlite_store_and_mock_embeddings_retrieval(tmp_path: Path):
    db_path = tmp_path / "test_legal.db"
    store = SQLiteLegalStore(db_path)
    store.init_schema()

    embedder = AdaptiveEmbeddingProvider(provider="mock")
    parser = MongolianLegalParser()

    active_text = (
        "3 дугаар зүйл. Нэр томьёо\n"
        '3.1.1. "төсөл" гэж уул уурхай, үйлдвэрийн үйл ажиллагааг ойлгоно.\n'
        "7 дугаар зүйл. Үнэлгээ\n"
        "7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
    )
    active_parsed = parser.parse(active_text, "Байгаль орчны үнэлгээний тухай хууль")
    active_vecs = embedder.embed_texts([p.contextual_text for p in active_parsed.provisions])
    assert active_vecs.shape == (2, EMBEDDING_DIM)
    store.upsert_act(active_parsed, active_vecs, law_id="8665", is_draft=False)

    draft_text = (
        "2 дугаар зүйл. Нэр томьёо\n"
        '2.1.1. "төсөл" гэж зөвхөн барилгын ажлыг ойлгоно.\n'
        "4 дугаар зүйл. Үнэлгээ хийх\n"
        "4.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
    )
    draft_parsed = parser.parse(draft_text, "Шинэ төсөл хууль")
    draft_vecs = embedder.embed_texts([p.contextual_text for p in draft_parsed.provisions])

    candidates = store.find_candidate_overlaps(
        draft_provisions=draft_parsed.provisions,
        draft_embeddings=draft_vecs,
        draft_definitions=draft_parsed.definitions,
        threshold=0.50,
        top_k=2,
    )
    assert len(candidates) >= 2
    assert any(c.term_match == "төсөл" for c in candidates)
    assert any(c.draft_provision_code == "4.1" and c.matched_provision_code == "7.1" for c in candidates)


def test_heuristic_auditor_categories():
    dup = CandidateOverlap(
        draft_provision_id="1",
        draft_provision_code="4.1",
        draft_raw_text="4.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
        draft_contextual_text="4.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
        draft_article_title="Үнэлгээ",
        matched_act_id="a1",
        matched_act_title="Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
        matched_provision_id="m1",
        matched_provision_code="7.1",
        matched_raw_text="7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
        matched_contextual_text="7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
        matched_article_title="Үнэлгээ",
        cosine_similarity=0.95,
        lexical_similarity=0.80,
        combined_score=0.95,
    )
    res_dup = heuristic_audit(dup)
    assert res_dup.overlap_type == "EXACT_DUPLICATE"
    assert res_dup.severity == "HIGH"

    contra = CandidateOverlap(
        draft_provision_id="2",
        draft_provision_code="5.1",
        draft_raw_text="5.1. Зөвшөөрөлгүйгээр үйл ажиллагаа эрхлэхийг зөвшөөрнө.",
        draft_contextual_text="5.1. Зөвшөөрөлгүйгээр үйл ажиллагаа эрхлэхийг зөвшөөрнө.",
        draft_article_title="Зөвшөөрөл",
        matched_act_id="a2",
        matched_act_title="Зөвшөөрөл, мэдэгдлийн тухай хууль",
        matched_provision_id="m2",
        matched_provision_code="5.3",
        matched_raw_text="5.3. Зөвшөөрөл авалгүйгээр үйл ажиллагаа эрхлэхийг хориглоно.",
        matched_contextual_text="5.3. Зөвшөөрөл авалгүйгээр үйл ажиллагаа эрхлэхийг хориглоно.",
        matched_article_title="Зөвшөөрөл",
        cosine_similarity=0.81,
        lexical_similarity=0.55,
        combined_score=0.81,
    )
    res_contra = heuristic_audit(contra)
    assert res_contra.overlap_type == "NORM_CONTRADICTION"
    assert res_contra.severity == "HIGH"


@pytest.mark.asyncio
async def test_live_openrouter_embedding_and_auditor_if_key_present():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not configured")

    embedder = AdaptiveEmbeddingProvider(provider="openrouter")
    vecs = embedder.embed_texts(["Төсөл хэрэгжүүлэгч нь байгаль орчны үнэлгээ хийлгэнэ."])
    assert vecs.shape == (1, EMBEDDING_DIM)

    auditor = LegislativeOverlapAuditor()
    cand = CandidateOverlap(
        draft_provision_id="d1",
        draft_provision_code="4.1",
        draft_raw_text="4.1. Төсөл хэрэгжүүлэгч нь байгаль орчны ерөнхий үнэлгээ хийлгэнэ.",
        draft_contextual_text="4.1. Төсөл хэрэгжүүлэгч нь байгаль орчны ерөнхий үнэлгээ хийлгэнэ.",
        draft_article_title="Үнэлгээ",
        matched_act_id="a1",
        matched_act_title="Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
        matched_provision_id="m1",
        matched_provision_code="7.1",
        matched_raw_text="7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
        matched_contextual_text="7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
        matched_article_title="Үнэлгээ",
        cosine_similarity=0.93,
        lexical_similarity=0.72,
        combined_score=0.93,
    )
    finding = await auditor.audit_pair(cand, use_llm=True)
    validated = LegalAuditResult(
        overlap_type=finding["overlap_type"],
        severity=finding["severity"],
        confidence=finding["confidence"],
        violated_law_article=finding["violated_law_article"],
        legal_reasoning=finding["legal_reasoning"],
        suggested_draft_revision=finding["suggested_draft_revision"],
    )
    assert validated.overlap_type in ("EXACT_DUPLICATE", "MANDATE_OVERLAP")
    assert validated.severity in ("HIGH", "MEDIUM")


def test_fastapi_end_to_end_with_mock_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api_test.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    init_runtime()

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_init = client.post("/api/v1/db/init")
    assert r_init.status_code == 200

    active_docx = _make_docx_bytes(
        [
            "БАЙГАЛЬ ОРЧНЫ ЖИШИГ ХУУЛЬ",
            "1 дүгээр зүйл. Зорилт",
            '1.1. "ногоон зээл" гэж байгаль орчинд ээлтэй төсөлд олгох санхүүжилтийг хэлнэ.',
            "2 дугаар зүйл. Үнэлгээ",
            "2.1. Аж ахуйн нэгж нь байгаль орчны ерөнхий үнэлгээ хийлгэсний дараа үйл ажиллагаа эхэлнэ.",
        ]
    )
    r_ingest = client.post(
        "/api/v1/laws/ingest/docx",
        files={"file": ("active_law.docx", active_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"act_type": "Хууль"},
    )
    assert r_ingest.status_code == 200
    assert r_ingest.json()["provisions_indexed"] == 2

    draft_docx = _make_docx_bytes(
        [
            "ШИНЭ ХУУЛИЙН ТӨСӨЛ",
            "1 дүгээр зүйл. Нэр томьёо",
            '1.1. "ногоон зээл" гэж зөвхөн мал аж ахуйд олгох тэтгэлгийг хэлнэ.',
            "2 дугаар зүйл. Үнэлгээ",
            "2.1. Аж ахуйн нэгж нь байгаль орчны ерөнхий үнэлгээ хийлгэсний дараа үйл ажиллагаа эхэлнэ.",
        ]
    )
    r_audit = client.post(
        "/api/v1/drafts/audit/docx",
        files={"file": ("draft.docx", draft_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"threshold": "0.45", "use_llm": "false"},
    )
    assert r_audit.status_code == 200
    body = r_audit.json()
    assert body["summary"]["total_draft_provisions"] == 2
    assert body["summary"]["total_findings"] >= 2
    types = {f["overlap_type"] for f in body["findings"]}
    assert "TERM_CONFLICT" in types
    assert "EXACT_DUPLICATE" in types
