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
from llm_overlap_auditor import LegalAuditResult, LegislativeOverlapAuditor, heuristic_audit, sanitize_llm_result
from main import app, init_runtime
from main import state as app_state
from mn_legal_overlap_mvp import (
    EMBEDDING_DIM,
    POSTGRES_SCHEMA_SQL,
    AdaptiveEmbeddingProvider,
    CandidateOverlap,
    MongolianLegalParser,
    SQLiteLegalStore,
)
from security.auth import AuthUser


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
    monkeypatch.setenv("AUTH_REQUIRED", "false")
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


def test_crossref_preservation_and_quoted_amendment_stripping():
    html = """
    <div class="maincontenter">
      <p>3 дугаар зүйл. Хуулийн нэр томьёо</p>
      <p>3.1.7."үнэлгээний шинжээч" гэж энэ хуулийн <a href="#x">3.1.6-д</a> заасан үнэлгээнд шинжилгээ хийх этгээдийг;</p>
      <p>/Энэ "1.30, 1.31" дэх заалтыг 2023 оны 01 дүгээр сарын 06-ны өдрийн хуулиар нэмсэн./</p>
      <p>8.1.Энэ хуулийн <a href="#y">7.4.3-т</a> заасны дагуу нарийвчилсан үнэлгээ хийнэ.</p>
    </div>
    """
    cleaned = clean_legalinfo_html(html, source_url="https://legalinfo.mn/mn/detail?lawId=8665")
    assert "1.30, 1.31" not in cleaned.clean_text
    assert '3.1.7."үнэлгээний шинжээч" гэж энэ хуулийн 3.1.6-д заасан үнэлгээнд шинжилгээ хийх этгээдийг;' in cleaned.clean_text
    assert "8.1.Энэ хуулийн 7.4.3-т заасны дагуу нарийвчилсан үнэлгээ хийнэ." in cleaned.clean_text


def test_slash_clauses_and_gedegt_definitions():
    raw = (
        "3 дугаар зүйл. Нэр томьёо\n"
        '3.2. Энэ хуульд хэрэглэсэн дараахь нэр томъёог дор дурдсан утгаар ойлгоно: 1/"байгаль орчин" гэдэгт хүний амьдралд шууд нөлөөлөх орчныг; 2/"ашиглалт" гэдэгт байгалийн нөөцийг эдийн засгийн эргэлтэд оруулахыг;\n'
        "15 дугаар зүйл. Бүрэн эрх\n"
        "15.1. Яам дараахь эрх хэрэгжүүлнэ: 1/бодлого боловсруулах; 2/хяналт тавих;"
    )
    cleaned, _ = clean_raw_legal_text(raw)
    parsed = MongolianLegalParser().parse(cleaned, "Байгаль орчныг хамгаалах тухай хууль")
    codes = [p.provision_code for p in parsed.provisions]
    assert "3.2.1" in codes
    assert "3.2.2" in codes
    assert "15.1.1" in codes
    assert "15.1.2" in codes
    terms = {d.normalized_term for d in parsed.definitions}
    assert "байгаль орчин" in terms
    assert "ашиглалт" in terms


def test_draft_title_skips_generic_header_and_guard_prevents_hallucination():
    docx_bytes = _make_docx_bytes(
        [
            "МОНГОЛ УЛСЫН ХУУЛИЙН ТӨСӨЛ",
            "НОГООН ҮЙЛДВЭРЛЭЛ БА ХӨРӨНГӨ ОРУУЛАЛТЫН ЗӨВШӨӨРЛИЙН ТУХАЙ",
            "1 дүгээр зүйл. Зорилт",
            "1.1. Энэ хуулийн зорилт нь ногоон санхүүжилтийг дэмжихэд оршино.",
        ]
    )
    cleaned = clean_docx_bytes(docx_bytes, filename="draft.docx")
    assert cleaned.title == "НОГООН ҮЙЛДВЭРЛЭЛ БА ХӨРӨНГӨ ОРУУЛАЛТЫН ЗӨВШӨӨРЛИЙН ТУХАЙ хууль"

    cand = CandidateOverlap(
        draft_provision_id="d1",
        draft_provision_code="3.2",
        draft_raw_text="3.2. Энэ хуулийг зөрчсөн албан тушаалтанд Төрийн албаны тухай хуулиар хариуцлага хүлээлгэнэ.",
        draft_contextual_text="3.2. Энэ хуулийг зөрчсөн албан тушаалтанд хариуцлага хүлээлгэнэ.",
        draft_article_title="Хариуцлага",
        matched_act_id="a1",
        matched_act_title="Байгаль орчныг хамгаалах тухай хууль",
        matched_provision_id="m1",
        matched_provision_code="58.1",
        matched_raw_text="1.Энэ хуулийг зөрчсөн албан тушаалтанд хариуцлага хүлээлгэнэ.",
        matched_contextual_text="1.Энэ хуулийг зөрчсөн албан тушаалтанд хариуцлага хүлээлгэнэ.",
        matched_article_title="Хариуцлага",
        cosine_similarity=0.90,
        lexical_similarity=0.85,
        combined_score=0.90,
    )
    bad_llm = LegalAuditResult(
        overlap_type="EXACT_DUPLICATE",
        severity="HIGH",
        confidence=0.95,
        violated_law_article="Хууль тогтоомжийн тухай хууль, 29",
        legal_reasoning="Давхардал илэрлээ.",
        suggested_draft_revision="Энэ харилцааг Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.2 дугаар зүйлээр зохицуулна.",
    )
    fixed = sanitize_llm_result(bad_llm, cand)
    assert "Байгаль орчныг хамгаалах тухай хууль" in fixed.violated_law_article
    assert "Зөвшөөрөл, мэдэгдлийн тухай хууль" not in fixed.suggested_draft_revision
    assert "Байгаль орчныг хамгаалах тухай хууль" in fixed.suggested_draft_revision


def test_clean_cross_reference_draft_has_zero_false_positives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'clean_ref.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    init_runtime()

    client = TestClient(app)
    active_docx = _make_docx_bytes(
        [
            "ЗӨВШӨӨРӨЛ, МЭДЭГДЛИЙН ТУХАЙ ХУУЛЬ",
            "5 дугаар зүйл. Зөвшөөрөл олгох журам",
            "5.1. Эрх бүхий байгууллага зөвшөөрөл хүссэн өргөдлийг ажлын 10 өдрийн дотор шийдвэрлэнэ.",
        ]
    )
    client.post(
        "/api/v1/laws/ingest/docx",
        files={"file": ("permits.docx", active_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    clean_draft = _make_docx_bytes(
        [
            "ШИНЭ ХУУЛИЙН ТӨСӨЛ",
            "2 дугаар зүйл. Ишлэл",
            "2.2. Зөвшөөрөл олгох журам болон хугацааг Зөвшөөрөл, мэдэгдлийн тухай хуулиар зохицуулна.",
        ]
    )
    res = client.post(
        "/api/v1/drafts/audit/docx",
        files={"file": ("clean.docx", clean_draft, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"threshold": "0.40", "use_llm": "false"},
    )
    assert res.status_code == 200
    assert res.json()["summary"]["total_findings"] == 0


def test_create_legal_store_uses_postgres_backend():
    from db.postgres_store import PostgresLegalStore as ProdPostgresLegalStore
    from mn_legal_overlap_mvp import create_legal_store

    dsn = os.getenv("DATABASE_URL", "postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db")
    if not dsn.startswith("postgresql"):
        dsn = "postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db"
    store = create_legal_store(dsn)
    assert isinstance(store, ProdPostgresLegalStore)
    assert store.backend_name == "postgresql_pgvector"


def test_sprint3_fastapi_auth_exports_review_history_and_cors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json

    from main import _get_allowed_origins

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'sprint3_api.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("DEV_SEED_USERS", "true")
    monkeypatch.setenv("DEV_SEED_PASSWORD", "test-pass-123")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-key-at-least-32-bytes")
    init_runtime()

    assert "*" not in _get_allowed_origins()
    client = TestClient(app)

    # Unauthenticated mutation rejected with 401 when AUTH_REQUIRED=true
    r_unauth = client.post(
        "/api/v1/drafts/audit/text",
        json={"raw_text": "1 дүгээр зүйл. Зорилт\n1.1. Энэ хуулийн зорилт нь туршилт.", "use_llm": False},
    )
    assert r_unauth.status_code == 401

    # Login as reader vs admin
    r_reader = client.post("/api/v1/auth/login", json={"username": "reader", "password": "test-pass-123"})
    assert r_reader.status_code == 200
    reader_token = r_reader.json()["access_token"]

    r_admin = client.post("/api/v1/auth/login", json={"username": "admin", "password": "test-pass-123"})
    assert r_admin.status_code == 200
    admin_token = r_admin.json()["access_token"]

    # Reader cannot access admin audit logs (403)
    r_forbidden = client.get("/api/v1/admin/audit-logs", headers={"Authorization": f"Bearer {reader_token}"})
    assert r_forbidden.status_code == 403

    # Admin ingests active law, audits draft v1 & v2, reviews finding, exports MNS 5140 & Redline
    admin_hdr = {"Authorization": f"Bearer {admin_token}"}
    active_docx = _make_docx_bytes(
        [
            "БАЙГАЛЬ ОРЧНЫ ЖИШИГ ХУУЛЬ",
            "1 дүгээр зүйл. Үнэлгээ",
            "1.1. Аж ахуйн нэгж байгаль орчны ерөнхий үнэлгээ заавал хийлгэнэ.",
        ]
    )
    assert (
        client.post(
            "/api/v1/laws/ingest/docx",
            headers=admin_hdr,
            files={"file": ("active.docx", active_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        ).status_code
        == 200
    )

    draft_v1 = _make_docx_bytes(
        [
            "ТӨСӨЛ ХУУЛЬ",
            "1 дүгээр зүйл. Үнэлгээ",
            "1.1. Аж ахуйн нэгж байгаль орчны ерөнхий үнэлгээ заавал хийлгэнэ.",
        ]
    )
    r_v1 = client.post(
        "/api/v1/drafts/audit/docx",
        headers=admin_hdr,
        files={"file": ("v1.docx", draft_v1, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"threshold": "0.40", "use_llm": "false"},
    )
    assert r_v1.status_code == 200
    rep1 = r_v1.json()
    assert rep1["summary"]["total_findings"] >= 1
    assert "disclaimer" in rep1

    fid = rep1["findings"][0]["id"]
    r_rev = client.patch(
        f"/api/v1/findings/{fid}/review",
        headers=admin_hdr,
        json={"review_status": "confirmed", "review_note": "Шинжээч баталгаажуулав"},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["finding"]["review_status"] == "confirmed"

    assert client.post("/api/v1/exports/mns5140/docx", json=rep1).status_code == 401
    assert client.post("/api/v1/exports/mns5140/pdf", json=rep1).status_code == 401
    assert client.get("/api/v1/laws").status_code == 401
    assert client.get("/api/v1/audits/history").status_code == 401

    r_laws = client.get("/api/v1/laws", headers=admin_hdr)
    assert r_laws.status_code == 200
    assert all(not a.get("is_draft") for a in r_laws.json()["acts"])

    r_docx = client.post("/api/v1/exports/mns5140/docx", headers=admin_hdr, json=rep1)
    assert r_docx.status_code == 200
    assert r_docx.content[:2] == b"PK"

    r_pdf = client.post("/api/v1/exports/mns5140/pdf", headers=admin_hdr, json=rep1)
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")

    r_red = client.post(
        "/api/v1/exports/redline/docx",
        headers=admin_hdr,
        files={"file": ("v1.docx", draft_v1, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"findings_json": json.dumps(rep1["findings"])},
    )
    assert r_red.status_code == 200
    assert r_red.content[:2] == b"PK"

    r_v2 = client.post(
        "/api/v1/drafts/audit/text",
        headers=admin_hdr,
        json={
            "title": "ТӨСӨЛ ХУУЛЬ v2",
            "raw_text": "1 дүгээр зүйл. Зорилт\n1.1. Энэ хуулийн зорилт нь сайн дурын бүртгэл хийнэ.",
            "threshold": 0.40,
            "use_llm": False,
        },
    )
    assert r_v2.status_code == 200
    rep2 = r_v2.json()

    r_cmp = client.get(f"/api/v1/audits/compare?v1_id={rep1['audit_id']}&v2_id={rep2['audit_id']}", headers=admin_hdr)
    assert r_cmp.status_code == 200
    assert r_cmp.json()["resolved_count"] >= 1

    r_logs = client.get("/api/v1/admin/audit-logs", headers=admin_hdr)
    assert r_logs.status_code == 200
    assert r_logs.json()["count"] >= 3

    r_metrics = client.get("/api/v1/admin/metrics", headers=admin_hdr)
    assert r_metrics.status_code == 200
    assert r_metrics.json()["telemetry"]["total_requests"] >= 5


def test_sprint4_onprem_mode_blocks_openrouter_in_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from ai.runtime_provider import ZeroEgressViolationError

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'onprem.db'}")
    monkeypatch.setenv("AI_MODE", "onprem")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("ONPREM_LLM_BASE_URL", "http://vllm:8000/v1")
    init_runtime()
    client = TestClient(app)
    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["ai_mode"] == "onprem"
    assert r_h.json()["zero_egress_enforced"] is True

    monkeypatch.setenv("ONPREM_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    with pytest.raises(ZeroEgressViolationError):
        init_runtime()


def test_v2_hardening_auth_isolation_quota_ssrf_and_revocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'hardening.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("DEV_SEED_USERS", "true")
    monkeypatch.setenv("DEV_SEED_PASSWORD", "hardening-pass-123")
    monkeypatch.setenv("JWT_SECRET_KEY", "hardening-jwt-secret-key-at-least-32-bytes")
    monkeypatch.setenv("DAN_SSO_ENABLED", "false")
    monkeypatch.setenv("AI_MODE", "cloud")
    init_runtime()

    client = TestClient(app)

    # Admin creates two independent lawyers, one with daily_quota=1
    admin_tok = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "hardening-pass-123"},
    ).json()["access_token"]
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}

    r_create_a = client.post(
        "/api/v1/admin/users",
        headers=admin_hdr,
        json={"username": "lawyer_a", "password": "LawyerAPass!99", "role": "lawyer", "daily_quota": 1},
    )
    assert r_create_a.status_code == 200
    assert "hashed_password" not in r_create_a.json()["user"]

    r_create_b = client.post(
        "/api/v1/admin/users",
        headers=admin_hdr,
        json={"username": "lawyer_b", "password": "LawyerBPass!99", "role": "lawyer", "daily_quota": 10},
    )
    assert r_create_b.status_code == 200

    tok_a = client.post(
        "/api/v1/auth/login",
        json={"username": "lawyer_a", "password": "LawyerAPass!99"},
    ).json()["access_token"]
    tok_b = client.post(
        "/api/v1/auth/login",
        json={"username": "lawyer_b", "password": "LawyerBPass!99"},
    ).json()["access_token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    # User A runs an audit -> succeeds; 2nd audit hits daily_quota=1 (429)
    r_aud_a = client.post(
        "/api/v1/drafts/audit/text",
        headers=hdr_a,
        json={"title": "Нууц төсөл А", "raw_text": "1 дүгээр зүйл. Зорилт\n1.1. Хуулийн зорилт.", "use_llm": False},
    )
    assert r_aud_a.status_code == 200
    audit_id_a = r_aud_a.json()["audit_id"]

    r_quota = client.post(
        "/api/v1/drafts/audit/text",
        headers=hdr_a,
        json={"title": "Нууц төсөл А2", "raw_text": "1 дүгээр зүйл. Зорилт\n1.1. Хоёр дахь оролдлого.", "use_llm": False},
    )
    assert r_quota.status_code == 429

    # User B cannot read/delete User A's audit run (403 per-user isolation)
    assert client.get(f"/api/v1/audits/compare?v1_id={audit_id_a}&v2_id={audit_id_a}", headers=hdr_b).status_code == 403
    assert client.delete(f"/api/v1/audits/{audit_id_a}", headers=hdr_b).status_code == 403
    # User A CAN delete their own audit
    assert client.delete(f"/api/v1/audits/{audit_id_a}", headers=hdr_a).status_code == 200

    # SSRF allowlist rejects metadata IP & non-legalinfo domains
    r_ssrf = client.post(
        "/api/v1/laws/ingest/url",
        headers=hdr_a,
        json={"url": "http://169.254.169.254/latest/meta-data/"},
    )
    assert r_ssrf.status_code == 400

    # DAN callback disabled by default & rejects payload without valid state
    assert client.post("/api/v1/auth/dan/callback", json={"code": "x", "state": "y"}).status_code == 503

    # Logout revokes JWT token immediately
    assert client.post("/api/v1/auth/logout", headers=hdr_a).status_code == 200
    assert client.get("/api/v1/laws", headers=hdr_a).status_code == 401

    # Admin can deactivate User B and immediately block their token
    b_id = r_create_b.json()["user"]["id"]
    assert client.delete(f"/api/v1/admin/users/{b_id}", headers=admin_hdr).status_code == 200
    assert client.get("/api/v1/laws", headers=hdr_b).status_code == 401


def test_dan_callback_auto_provisions_user_in_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'dan_sso.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("DEV_SEED_USERS", "false")
    monkeypatch.setenv("JWT_SECRET_KEY", "dan-sso-jwt-secret-key-at-least-32-bytes")
    monkeypatch.setenv("DAN_SSO_ENABLED", "true")
    monkeypatch.setenv("AI_MODE", "cloud")
    init_runtime()

    client = TestClient(app)

    r_login = client.get("/api/v1/auth/dan/login")
    assert r_login.status_code == 200
    oauth_state = r_login.json()["state"]

    async def _fake_exchange(code: str, expected_state=None, received_state=None) -> AuthUser:
        assert code == "dan-auth-code-99"
        return AuthUser(
            id="dan-sub-99",
            username="dan_lawyer_01",
            email="lawyer@gov.mn",
            role="lawyer",
            daily_quota=42,
        )

    monkeypatch.setattr(app_state.dan_adapter, "aexchange_code_for_user", _fake_exchange)

    r_cb = client.post(
        "/api/v1/auth/dan/callback",
        json={"code": "dan-auth-code-99", "state": oauth_state},
    )
    assert r_cb.status_code == 200
    cb_data = r_cb.json()
    token = cb_data["access_token"]
    persisted_user = cb_data["user"]
    assert persisted_user["username"] == "dan_lawyer_01"
    assert persisted_user["role"] == "lawyer"

    users = app_state.store.list_users()
    matched = [u for u in users if u["username"] == "dan_lawyer_01"]
    assert len(matched) == 1
    assert matched[0]["id"] == persisted_user["id"]
    assert matched[0]["daily_quota"] == 42
    assert matched[0]["is_active"] is True

    hdr = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/v1/laws", headers=hdr).status_code == 200

    assert client.post("/api/v1/auth/logout", headers=hdr).status_code == 200
    assert client.get("/api/v1/laws", headers=hdr).status_code == 401

    # Deactivated DAN user must be rejected on subsequent callback
    app_state.store.update_user(user_id=persisted_user["id"], is_active=False)
    r_login_2 = client.get("/api/v1/auth/dan/login")
    assert r_login_2.status_code == 200
    r_cb_2 = client.post(
        "/api/v1/auth/dan/callback",
        json={"code": "dan-auth-code-99", "state": r_login_2.json()["state"]},
    )
    assert r_cb_2.status_code == 401


def test_get_single_audit_run_endpoint_owner_admin_and_rbac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'audit_get.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("DEV_SEED_USERS", "true")
    monkeypatch.setenv("DEV_SEED_PASSWORD", "test-pass-123")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-key-at-least-32-bytes")
    init_runtime()

    client = TestClient(app)
    r_adm = client.post("/api/v1/auth/login", json={"username": "admin", "password": "test-pass-123"})
    r_law = client.post("/api/v1/auth/login", json={"username": "analyst", "password": "test-pass-123"})
    r_rdr = client.post("/api/v1/auth/login", json={"username": "reader", "password": "test-pass-123"})
    assert r_adm.status_code == 200 and r_law.status_code == 200 and r_rdr.status_code == 200

    adm_hdr = {"Authorization": f"Bearer {r_adm.json()['access_token']}"}
    law_hdr = {"Authorization": f"Bearer {r_law.json()['access_token']}"}
    rdr_hdr = {"Authorization": f"Bearer {r_rdr.json()['access_token']}"}

    r_audit = client.post(
        "/api/v1/drafts/audit/text",
        headers=law_hdr,
        json={"title": "Хувь хүний өгөгдөл шалгах төсөл", "raw_text": "1 дүгээр зүйл. Зорилт\n1.1. Энэ хуулийн зорилт нь туршилт.", "use_llm": False},
    )
    assert r_audit.status_code == 200
    audit_id = r_audit.json()["audit_id"]

    # Owner and admin can fetch full report
    r_own = client.get(f"/api/v1/audits/{audit_id}", headers=law_hdr)
    assert r_own.status_code == 200
    assert r_own.json()["audit_id"] == audit_id

    r_get_adm = client.get(f"/api/v1/audits/{audit_id}", headers=adm_hdr)
    assert r_get_adm.status_code == 200

    # Different non-admin user gets 403; nonexistent ID gets 404
    assert client.get(f"/api/v1/audits/{audit_id}", headers=rdr_hdr).status_code == 403
    assert client.get("/api/v1/audits/00000000-0000-0000-0000-000000000999", headers=adm_hdr).status_code == 404


def test_models_catalog_override_and_compare_models_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json
    from types import SimpleNamespace

    from main import state as app_state

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'model_cmp.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("DEV_SEED_USERS", "true")
    monkeypatch.setenv("DEV_SEED_PASSWORD", "test-pass-123")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-key-at-least-32-bytes")
    init_runtime()

    called_models: list[str] = []

    async def fake_create(**kwargs):
        model_id = str(kwargs["model"])
        called_models.append(model_id)
        sys_msg = str(kwargs["messages"][0]["content"])
        user_msg = str(kwargs["messages"][1]["content"])
        if "Шалгах цоорхойн жагсаалт" in user_msg:
            content = '{"gaps": []}'
        elif "baseline_proposals" in user_msg:
            content = '{"proposals": [{"index": 0, "provision_reference": "5.1", "redraft_proposal": "Зөвшөөрөл, мэдэгдлийн тухай хуульд нийцүүлэх.", "rationale": "ХТтХ 29."}]}'
        else:
            is_claude = "claude" in model_id
            content = json.dumps(
                {
                    "overlap_type": "NORM_CONTRADICTION",
                    "severity": "HIGH" if is_claude else "MEDIUM",
                    "confidence": 0.94 if is_claude else 0.85,
                    "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.2",
                    "legal_reasoning": f"{model_id}: Хугацааны хэм хэмжээ зөрчилдсөн ({sys_msg[:10]}).",
                    "suggested_draft_revision": "5.1. Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.2-т нийцүүлэн мөрдөнө.",
                },
                ensure_ascii=False,
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45),
        )

    app_state.auditor.api_key = ""
    app_state.auditor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))  # type: ignore[assignment]

    client = TestClient(app)
    r_law = client.post("/api/v1/auth/login", json={"username": "analyst", "password": "test-pass-123"})
    r_rdr = client.post("/api/v1/auth/login", json={"username": "reader", "password": "test-pass-123"})
    assert r_law.status_code == 200 and r_rdr.status_code == 200
    law_hdr = {"Authorization": f"Bearer {r_law.json()['access_token']}"}
    rdr_hdr = {"Authorization": f"Bearer {r_rdr.json()['access_token']}"}

    r_models = client.get("/api/v1/models", headers=law_hdr)
    assert r_models.status_code == 200
    model_ids = {m["id"] for m in r_models.json()["models"]}
    assert {
        "anthropic/claude-opus-5.5",
        "google/gemini-4-carbon",
        "openai/gpt-6.2-sol",
        "qwen/qwen3.8-2.4t-a95b",
        "deepseek/deepseek-v4-pro",
        "openai/gpt-5.4",
        "qwen/qwen3-235b-a22b-2507",
    } <= model_ids

    # Seed active law and audit a draft with per-request llm_model override
    active_docx = _make_docx_bytes(
        [
            "ЗӨВШӨӨРӨЛ, МЭДЭГДЛИЙН ТУХАЙ ХУУЛЬ",
            "5 дугаар зүйл. Зөвшөөрлийн хугацаа",
            "5.2. Тусгай зөвшөөрлийн өргөдлийг ажлын 10 өдөрт багтаан шийдвэрлэнэ.",
        ]
    )
    assert (
        client.post(
            "/api/v1/laws/ingest/docx",
            headers=law_hdr,
            files={"file": ("active.docx", active_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        ).status_code
        == 200
    )

    r_txt = client.post(
        "/api/v1/drafts/audit/text",
        headers=law_hdr,
        json={
            "title": "Туршилтын хууль",
            "raw_text": "5 дугаар зүйл. Зөвшөөрөл\n5.1. Тусгай зөвшөөрлийн өргөдлийг ажлын 2 өдөрт шийдвэрлэнэ.",
            "threshold": 0.1,
            "use_llm": True,
            "use_reranker": False,
            "llm_model": "anthropic/claude-sonnet-4.6",
            "use_two_tier": False,
        },
    )
    assert r_txt.status_code == 200
    rep = r_txt.json()
    assert rep["auditor_model_profile"] == "anthropic/claude-sonnet-4.6"
    assert "anthropic/claude-sonnet-4.6" in called_models
    audit_id = rep["audit_id"]

    # Reader blocked (403); analyst can run multi-model comparison
    assert (
        client.post(
            f"/api/v1/audits/{audit_id}/compare-models",
            headers=rdr_hdr,
            json={"models": ["anthropic/claude-sonnet-4.6", "openai/gpt-5.4"]},
        ).status_code
        == 403
    )

    r_cmp = client.post(
        f"/api/v1/audits/{audit_id}/compare-models",
        headers=law_hdr,
        json={"models": ["anthropic/claude-sonnet-4.6", "openai/gpt-5.4"], "max_candidates": 5},
    )
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert cmp_data["candidate_pairs_count"] >= 1
    assert len(cmp_data["models"]) == 2
    assert cmp_data["consensus"]["unanimous_overlaps"] >= 1
    assert "openai/gpt-5.4" in called_models


def test_boilerplate_filter_and_reranker_skip():
    from ai.reranker import CandidateReranker
    from llm_overlap_auditor import (
        LegalAuditResult,
        heuristic_audit,
        is_standard_legislative_boilerplate,
        sanitize_llm_result,
    )
    from mn_legal_overlap_mvp import CandidateOverlap

    boilerplate_samples = [
        "35.1.Энэ хуулийг зөрчсөн албан тушаалтны үйлдэл гэмт хэргийн шинжгүй бол Төрийн албаны тухай хууль¹⁴-д заасан хариуцлага хүлээлгэнэ.",
        "35.2.Энэ хуулийг зөрчсөн хүн, хуулийн этгээдэд үйлдлийн шинж чанараас хамааран Эрүүгийн хууль¹⁵, Зөрчлийн тухай хууль¹⁶-д заасан хариуцлага хүлээлгэнэ.",
        "2.2.Монгол Улсын олон улсын гэрээнд энэ хуульд зааснаас өөрөөр заасан бол олон улсын гэрээний заалтыг дагаж мөрдөнө.",
        "2.1.Нисгэгчгүй агаарын хөлгийн тухай хууль тогтоомж нь Монгол Улсын Үндсэн хууль, Иргэний нисэхийн тухай хууль¹, энэ хууль болон эдгээр хуультай нийцүүлэн гаргасан бусад актаас бүрдэнэ.",
        "5.1.Энэ хуульд хэрэглэсэн дараах нэр томьёог доор дурдсан утгаар ойлгоно:",
        "16.4.Энэ хуулийн 16.1 нь 28.3-т заасан тохиолдолд хамаарахгүй.",
    ]
    for sample in boilerplate_samples:
        assert is_standard_legislative_boilerplate(sample) is True, sample

    non_boilerplate_samples = [
        "6.1.Улсын Их Хурал нисгэгчгүй агаарын хөлгийн үйл ажиллагааны эрх зүйн үндсийг тогтооно.",
        "24.1.6.энэ хуулийн 14 дүгээр зүйлд заасны дагуу бүртгүүлээгүй хөлгөөр нислэг үйлдэх;",
        "35.3.Энэ хуулийг зөрчсөн этгээдэд 500000 төгрөг торгох шийтгэл ногдуулна.",
    ]
    for sample in non_boilerplate_samples:
        assert is_standard_legislative_boilerplate(sample) is False, sample

    reranker = CandidateReranker(mode="hybrid_lexical")
    bp_cand = CandidateOverlap(
        draft_provision_id="d35",
        draft_provision_code="35.1",
        draft_article_title="35 дугаар зүйл. Хууль зөрчигчид хүлээлгэх хариуцлага",
        draft_raw_text=boilerplate_samples[0],
        draft_contextual_text=boilerplate_samples[0],
        matched_provision_id="m13",
        matched_act_id="a1",
        matched_act_title="МОНГОЛ УЛСЫН ТӨРИЙН ОРДНЫ ТУХАЙ",
        matched_provision_code="13.1",
        matched_article_title="13 дугаар зүйл. Хариуцлага",
        matched_raw_text="13.1.Энэ хуулийг зөрчсөн албан тушаалтны үйлдэл нь гэмт хэргийн шинжгүй бол Төрийн албаны тухай хуульд заасан хариуцлага хүлээлгэнэ.",
        matched_contextual_text="13.1.Энэ хуулийг зөрчсөн албан тушаалтны үйлдэл нь гэмт хэргийн шинжгүй бол Төрийн албаны тухай хуульд заасан хариуцлага хүлээлгэнэ.",
        cosine_similarity=0.91,
        lexical_similarity=0.88,
        combined_score=0.90,
    )
    assert reranker.score_hybrid_lexical(bp_cand) == 0.0
    assert heuristic_audit(bp_cand).overlap_type == "NO_OVERLAP"
    llm_over = LegalAuditResult(
        overlap_type="EXACT_DUPLICATE",
        severity="HIGH",
        confidence=0.9,
        violated_law_article="МОНГОЛ УЛСЫН ТӨРИЙН ОРДНЫ ТУХАЙ, 13.1",
        legal_reasoning="dup",
        suggested_draft_revision="bad",
    )
    assert sanitize_llm_result(llm_over, bp_cand).overlap_type == "NO_OVERLAP"

    real_cand = CandidateOverlap(
        draft_provision_id="d2",
        draft_provision_code="5.1",
        draft_article_title="5 дугаар зүйл. Зөвшөөрөл",
        draft_raw_text="5.1.Тусгай зөвшөөрлийн өргөдлийг ажлын 2 өдөрт шийдвэрлэнэ.",
        draft_contextual_text="5.1.Тусгай зөвшөөрлийн өргөдлийг ажлын 2 өдөрт шийдвэрлэнэ.",
        matched_provision_id="m2",
        matched_act_id="a2",
        matched_act_title="ЗӨВШӨӨРӨЛ, МЭДЭГДЛИЙН ТУХАЙ",
        matched_provision_code="5.2",
        matched_article_title="5 дугаар зүйл. Зөвшөөрлийн хугацаа",
        matched_raw_text="5.2.Тусгай зөвшөөрлийн өргөдлийг ажлын 10 өдөрт шийдвэрлэнэ.",
        matched_contextual_text="5.2.Тусгай зөвшөөрлийн өргөдлийг ажлын 10 өдөрт шийдвэрлэнэ.",
        cosine_similarity=0.84,
        lexical_similarity=0.65,
        combined_score=0.79,
    )
    assert reranker.score_hybrid_lexical(real_cand) > 0.45


@pytest.mark.asyncio
async def test_gap_detector_uses_primary_model_when_single_tier_and_full_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    from ai.gap_detector import LegalGapDetector
    from llm_overlap_auditor import LegislativeOverlapAuditor
    from mn_legal_overlap_mvp import ParsedActResult, ParsedProvision

    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    provs: list[ParsedProvision] = []
    for idx in range(1, 25):
        code = f"{idx}.1"
        txt = f"{code}. Энгийн зохицуулалтын заалт дугаар {idx}."
        if idx == 8:
            code = "8.1.1"
            txt = "8.1.1. Иргэний нисэхийн асуудал эрхэлсэн Засгийн газрын гишүүн энэ хуулийн 12 дугаар зүйлд заасан дүрэм, журмыг батална."
        elif idx == 12:
            code = "12.1.2"
            txt = "12.1.2. тусгай ангиллын нислэгийн эрсдэлийн үнэлгээний аргачлалыг журмаар тогтооно."
        provs.append(
            ParsedProvision(
                id=f"p{idx}",
                provision_code=code,
                hierarchy_level="clause",
                chapter_title="",
                article_number=str(idx),
                article_title="",
                paragraph_number="1",
                raw_text=txt,
                contextual_text=txt,
            )
        )
    parsed = ParsedActResult(title="Нисгэгчгүй агаарын хөлгийн тухай хууль", provisions=provs, definitions=[])

    auditor = LegislativeOverlapAuditor(
        api_key="",
        model="openai/gpt-6.2-sol",
        fast_model="google/gemini-2.5-flash-lite",
        use_two_tier=False,
        ai_mode="cloud",
    )
    seen_models: list[str] = []
    seen_prompts: list[str] = []

    async def fake_create(**kwargs):
        seen_models.append(str(kwargs["model"]))
        seen_prompts.append(str(kwargs["messages"][1]["content"]))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"gaps": []}'))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    auditor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))  # type: ignore[assignment]
    detector = LegalGapDetector()
    _gaps, warnings = await detector.analyze_with_llm(parsed, auditor=auditor, full_text="\n".join(p.raw_text for p in provs))
    assert warnings == []
    assert seen_models == ["openai/gpt-6.2-sol"]
    assert "[8.1.1]" in seen_prompts[0]
    assert "[12.1.2]" in seen_prompts[0]


@pytest.mark.asyncio
async def test_zzs_annex_formatting_and_concise_target_preservation(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    from ai.zzs_generator import ZZSCompanionGenerator, format_provision_accusative
    from llm_overlap_auditor import LegislativeOverlapAuditor

    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    assert format_provision_accusative("annex.5.10") == "Төслийн Хавсралтын 5.10 дахь заалтыг"
    assert format_provision_accusative("annex.11.166") == "Төслийн Хавсралтын 11.166 дахь заалтыг"

    auditor = LegislativeOverlapAuditor(
        api_key="",
        model="openai/gpt-6.2-sol",
        use_two_tier=False,
        ai_mode="cloud",
    )

    async def fake_create(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"proposals": [{"index": 0, '
                            '"provision_reference": "Төслийн 29.13 дугаар зүйл — Маш урт тайлбартай өгүүлбэр (Зөрчил давхардал)", '
                            '"redraft_proposal": "Төслийн 29.13-ыг Зөвшөөрөл, мэдэгдлийн тухай хуульд нийцүүлэн найруулсугай.", '
                            '"rationale": "ХТтХ 29, 30 дугаар зүйл."}]}'
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=80, completion_tokens=30),
        )

    auditor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))  # type: ignore[assignment]
    gen = ZZSCompanionGenerator()
    bundle, warnings = await gen.generate_with_llm(
        draft_title="НАХТХ төсөл",
        findings=[
            {
                "draft_provision_code": "29.13",
                "draft_raw_text": "29.13. Нислэгийн коридор тогтооно.",
                "matched_act_title": "ЗӨВШӨӨРӨЛ, МЭДЭГДЛИЙН ТУХАЙ /Шинэчилсэн найруулга/",
                "matched_provision_code": "annex.5.10",
                "matched_raw_text": "5.10. иргэний агаарын хөлгөөр нислэгийн үйл ажиллагаа эрхлэх",
                "overlap_type": "MANDATE_OVERLAP",
                "severity": "HIGH",
                "legal_reasoning": "Чиг үүрэг давхардсан.",
                "suggested_draft_revision": "29.13. Зөвшөөрөл, мэдэгдлийн тухай хуульд нийцүүлнэ.",
                "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=16532629445571",
            }
        ],
        gap_findings=[],
        kg_insights=[],
        auditor=auditor,
        use_llm=True,
    )
    assert warnings == []
    assert bundle["proposals"][0]["target_article_code"] == "29.13"


def test_health_endpoint_degraded_503_on_db_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from main import state as app_state

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'health_err.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    init_runtime()

    def broken_stats():
        raise RuntimeError("FATAL: the database system is in recovery mode")

    monkeypatch.setattr(app_state.store, "stats", broken_stats)
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "degraded"
    assert "recovery mode" in data["error"]


def test_auditor_get_client_recreates_across_closed_event_loops():
    import asyncio
    from types import SimpleNamespace

    auditor = LegislativeOverlapAuditor(
        api_key="test-loop-key",
        model="openai/gpt-6.2-sol",
        use_two_tier=False,
        ai_mode="cloud",
    )

    async def _use_and_close():
        c = auditor.get_client()
        assert c is not None
        await auditor.aclose()
        return id(c)

    first_id = asyncio.run(_use_and_close())
    second_id = asyncio.run(_use_and_close())
    assert first_id != second_id

    # Injected mock client is preserved without closing/recreation
    mock_client = SimpleNamespace(marker="injected")
    auditor.client = mock_client  # type: ignore[assignment]
    assert auditor.get_client() is mock_client


@pytest.mark.asyncio
async def test_gap_detector_salvages_truncated_json_and_batches(monkeypatch: pytest.MonkeyPatch):
    import json
    from types import SimpleNamespace

    from ai.gap_detector import LegalGapDetector

    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    provs = [
        MongolianLegalParser().parse(
            "\n".join(
                [
                    "1 дүгээр зүйл. Зорилт",
                    "1.1. Энэ хуулийн зорилт нь мэдээллийн аюулгүй байдлыг хангахад оршино.",
                    "2.1. Иргэн нууц задруулахыг хориглоно.",
                    "3.1. Зөрчил гаргасан этгээдэд хяналт тавина.",
                    "4.1. Шинэ тусгай зөвшөөрөл олгоно.",
                ]
            ),
            "Цоорхойн багц туршилт",
        )
    ][0]

    auditor = LegislativeOverlapAuditor(
        api_key="",
        model="openai/gpt-6.2-sol",
        use_two_tier=False,
        ai_mode="cloud",
    )
    calls: list[list[str]] = []

    async def fake_create(**kwargs):
        user_msg = kwargs["messages"][1]["content"]
        marker = "Шалгах цоорхойн жагсаалт:\n"
        batch_items = json.loads(user_msg.split(marker, 1)[1])
        calls.append([item["gap_type"] for item in batch_items])
        first = batch_items[0]
        # Return truncated JSON ("Unterminated string") after the first complete object
        truncated = (
            '{"gaps": ['
            + json.dumps(
                {
                    "gap_type": first["gap_type"],
                    "title": first["title"],
                    "is_valid": True,
                    "severity": first["severity"],
                    "description": "Шинэчилсэн товч дүгнэлт.",
                    "recommendation": "Шинэчилсэн зөвлөмж.",
                },
                ensure_ascii=False,
            )
            + ', {"gap_type": "BROKEN", "description": "Дутуу тасарсан'
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=truncated))],
            usage=SimpleNamespace(prompt_tokens=60, completion_tokens=40),
        )

    auditor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))  # type: ignore[assignment]
    detector = LegalGapDetector()
    gaps_out, warnings = await detector.analyze_with_llm(
        provs,
        auditor=auditor,
        max_items=12,
        full_text="\n".join(p.raw_text for p in provs.provisions),
    )
    assert warnings == []
    assert any(g.get("description") == "Шинэчилсэн товч дүгнэлт." for g in gaps_out)
    assert len(calls) >= 1
    assert all(len(batch) <= 6 for batch in calls)


@pytest.mark.asyncio
async def test_zzs_generator_retries_single_item_on_unterminated_json(monkeypatch: pytest.MonkeyPatch):
    import json
    from types import SimpleNamespace

    from ai.zzs_generator import ZZSCompanionGenerator

    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    auditor = LegislativeOverlapAuditor(
        api_key="",
        model="openai/gpt-6.2-sol",
        use_two_tier=False,
        ai_mode="cloud",
    )
    call_sizes: list[int] = []

    async def fake_create(**kwargs):
        req_payload = json.loads(kwargs["messages"][1]["content"])
        batch = req_payload["baseline_proposals"]
        call_sizes.append(len(batch))
        if len(batch) > 1:
            # Simulate Unterminated string with zero complete objects on batch call
            raw = '{"proposals": [{"index": 0, "redraft_proposal": "Тасарсан өгүүлбэр'
        else:
            item = batch[0]
            raw = json.dumps(
                {
                    "proposals": [
                        {
                            "index": item["index"],
                            "provision_reference": item["provision_reference"],
                            "redraft_proposal": f"Ганцаарчилсан амжилттай найруулга #{item['index']}",
                            "rationale": "ХТтХ 29, 30 дугаар зүйл.",
                        }
                    ]
                },
                ensure_ascii=False,
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=30),
        )

    auditor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))  # type: ignore[assignment]
    findings = [
        {
            "draft_provision_code": f"{i + 1}.1",
            "draft_raw_text": f"{i + 1}.1. Зөрчил {i + 1}.",
            "matched_act_title": f"Хууль {i + 1}",
            "matched_provision_code": "2.1",
            "matched_raw_text": "2.1. Хүчин төгөлдөр заалт.",
            "overlap_type": "EXACT_DUPLICATE",
            "severity": "MEDIUM",
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=11119",
        }
        for i in range(3)
    ]
    bundle, warnings = await ZZSCompanionGenerator().generate_with_llm(
        draft_title="ЗЗС дахин оролдлогын туршилт",
        findings=findings,
        gap_findings=[],
        kg_insights=[],
        auditor=auditor,
        max_proposals=3,
        use_llm=True,
    )
    assert warnings == []
    # Tries primary strong_model (3) and fallback_model (3), then retries each item individually (1, 1, 1)
    assert call_sizes == [3, 3, 1, 1, 1]
    assert bundle["engine"] == "llm"
    assert [p["redraft_proposal"] for p in bundle["proposals"]] == [
        "Ганцаарчилсан амжилттай найруулга #0",
        "Ганцаарчилсан амжилттай найруулга #1",
        "Ганцаарчилсан амжилттай найруулга #2",
    ]


def test_jobs_audit_rejects_empty_text_scanned_pdf_with_422(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from pypdf import PdfWriter

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'pdf_422.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    init_runtime()

    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buf)
    blank_pdf = buf.getvalue()

    client = TestClient(app)
    resp = client.post(
        "/api/v1/jobs/audit",
        files={"file": ("scanned_bill.pdf", blank_pdf, "application/pdf")},
        data={"use_llm": "false", "use_celery": "false"},
    )
    assert resp.status_code == 422
    assert "сканнердсан" in resp.json()["detail"]
