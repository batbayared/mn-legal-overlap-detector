"""Cost-free Sprint 3 tests for security (Auth/RBAC, validators, audit log) and MNS 5140-2021 / redline exports."""

from __future__ import annotations

import io
import logging
import re
import sys
import zipfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from docx.shared import Pt
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from lxml import etree
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gap_detector import KHTTKH_SOURCE_URL, PRELIMINARY_DISCLAIMER_MN
from exports.mns5140_report import generate_mns5140_docx, generate_mns5140_pdf
from exports.redline_docx import W_NS, generate_redline_docx
from security.audit_log import AuditLogger
from security.auth import (
    AuthenticationError,
    AuthManager,
    AuthUser,
    DANSSOAdapter,
    get_auth_manager,
    get_current_user,
    get_optional_user,
    require_roles,
)
from security.validators import (
    DocumentValidationError,
    extract_pdf_text,
    validate_uploaded_document,
)


def _sample_draft_docx_bytes() -> bytes:
    doc = Document()
    doc.add_heading("МОНГОЛ УЛСЫН ХУУЛИЙН ТӨСӨЛ", level=1)
    doc.add_paragraph("1 дүгээр зүйл. Хуулийн зорилт")
    doc.add_paragraph(
        "4.1. Төсөл хэрэгжүүлэгч нь шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийг "
        "өргөтгөхдөө байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
    )
    doc.add_paragraph(
        "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг ажлын 5 өдрийн дотор шийдвэрлэнэ."
    )
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _sample_audit_report() -> dict[str, Any]:
    return {
        "draft_title": "Ногоон хөрөнгө оруулалт ба байгаль орчны зөвшөөрлийн тухай хуулийн төсөл",
        "filename": "green_investment_draft.docx",
        "report_date": "2026 оны 12 дугаар сарын 14-ны өдөр",
        "registration_no": "ХЗД-2026/042",
        "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        "summary": {
            "total_draft_provisions": 12,
            "candidate_pairs_evaluated": 6,
            "total_findings": 2,
            "high_severity": 2,
            "medium_severity": 0,
            "low_severity": 0,
            "exact_duplicate": 1,
            "mandate_overlap": 0,
            "norm_contradiction": 1,
            "term_conflict": 0,
            "gaps_detected": 1,
            "kg_insights_count": 1,
            "zzs_proposals_count": 1,
        },
        "findings": [
            {
                "draft_provision_code": "4.1",
                "draft_raw_text": (
                    "4.1. Төсөл хэрэгжүүлэгч нь шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийг "
                    "өргөтгөхдөө байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
                ),
                "matched_act_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
                "matched_provision_code": "7.1",
                "matched_raw_text": (
                    "7.1. Шинээр байгуулах болон ажиллаж байгаа үйлдвэр, үйлчилгээ, уул уурхай, барилга "
                    "байгууламжийг шинэчлэх, өргөтгөх төсөл хэрэгжүүлэгч нь ерөнхий үнэлгээ хийлгэнэ."
                ),
                "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=8665",
                "overlap_type": "EXACT_DUPLICATE",
                "severity": "HIGH",
                "violated_law_article": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулийн 7.1 дэх хэсэг",
                "legal_reasoning": "Хүчин төгөлдөр хуулийн зохицуулалтыг үгчлэн давхардуулсан байна.",
                "suggested_draft_revision": (
                    "4.1. Байгаль орчинд нөлөөлөх байдлын үнэлгээг Байгаль орчинд нөлөөлөх байдлын "
                    "үнэлгээний тухай хуулийн 7 дугаар зүйлийн 7.1 дэх хэсгээр зохицуулна."
                ),
            },
            {
                "draft_provision_code": "5.2",
                "draft_raw_text": (
                    "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг ажлын 5 өдрийн дотор шийдвэрлэнэ."
                ),
                "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
                "matched_provision_code": "5.3",
                "matched_raw_text": (
                    "5.3. Эрх бүхий байгууллага зөвшөөрөл олгох эсэхийг ажлын 10 өдрийн дотор шийдвэрлэнэ."
                ),
                "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
                "overlap_type": "NORM_CONTRADICTION",
                "severity": "HIGH",
                "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.3 дахь хэсэг",
                "legal_reasoning": "Зөвшөөрөл олгох хугацааг хүчин төгөлдөр хуулиас зөрүүтэй тогтоосон.",
                "suggested_draft_revision": (
                    "5.2. Тусгай зөвшөөрөл олгох хугацааг Зөвшөөрөл, мэдэгдлийн тухай хуулийн "
                    "5 дугаар зүйлийн 5.3 дахь хэсэгт нийцүүлэн мөрдөнө."
                ),
            },
        ],
        "gaps": [
            {
                "gap_type": "MISSING_LIABILITY",
                "severity": "HIGH",
                "title": "Хууль зөрчигчид хүлээлгэх хариуцлагын зохицуулалт дутуу",
                "description": "Зөрчил болон эрүүгийн хууль тогтоомжтой уялдсан хариуцлагын зүйл алга.",
                "missing_element": "Хариуцлагын бүлэг / зүйл",
                "legal_basis": "Хууль тогтоомжийн тухай хууль 29 дүгээр зүйл",
                "recommendation": "Зөрчлийн тухай хуультай уялдуулах заалт нэмэх.",
                "verbatim_source_text": "Хуулийн төсөлд хариуцлагын зүйл тусгагдаагүй.",
                "source_url": KHTTKH_SOURCE_URL,
            }
        ],
        "kg_insights": [
            {
                "insight_type": "MANDATE_COLLISION",
                "severity": "MEDIUM",
                "agency_name": "Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага",
                "domain_label": "Тусгай зөвшөөрөл",
                "involved_laws": [
                    "Ногоон хөрөнгө оруулалтын хуулийн төсөл",
                    "Зөвшөөрөл, мэдэгдлийн тухай хууль",
                ],
                "path_description": "Яам -> Тусгай зөвшөөрөл -> Зөвшөөрлийн хуулийн 5.3",
                "recommendation": "Яамны бүрэн эрхийг Зөвшөөрлийн тухай хуультай уялдуулах.",
                "verbatim_source_text": "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл олгоно.",
                "source_urls": ["https://legalinfo.mn/mn/detail?lawId=16530780109311"],
                "source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
            }
        ],
        "zzs_proposals": [
            {
                "proposal_type": "DRAFT_ZZS",
                "target_law_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
                "target_article_code": "7.1",
                "target_source_url": "https://legalinfo.mn/mn/detail?lawId=8665",
                "verbatim_active_text": "7.1. Шинээр байгуулах үйлдвэр нь ерөнхий үнэлгээ хийлгэнэ.",
                "draft_conflict_excerpt": "4.1. Төсөл хэрэгжүүлэгч нь ерөнхий үнэлгээг заавал хийлгэнэ.",
                "amendment_wording": "Төслийн 4.1 дэх хэсгийг хасах буюу ишлэл болгон өөрчлөх.",
                "legal_justification": "Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйлийн дагуу давхардлыг арилгана.",
            }
        ],
    }


# ---------------------------------------------------------------------------
# 1. Auth, JWT, RBAC & DAN SSO tests
# ---------------------------------------------------------------------------


def test_jwt_create_decode_and_ephemeral_warning(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    import security.auth as auth_mod

    auth_mod._EPHEMERAL_DEV_SECRET = None
    with caplog.at_level(logging.WARNING):
        mgr = AuthManager()
        user = AuthUser(id="u-1", username="bat", email="bat@parl.mn", role="analyst", daily_quota=250)
        token = mgr.create_access_token(user)
    assert "ephemeral in-memory dev secret" in caplog.text

    decoded = mgr.decode_token(token)
    assert decoded.id == "u-1"
    assert decoded.username == "bat"
    assert decoded.role == "analyst"
    assert decoded.daily_quota == 250

    with pytest.raises(AuthenticationError):
        mgr.decode_token(token + "tampered")

    expired = mgr.create_access_token(user, expires_delta=timedelta(seconds=-5))
    with pytest.raises(AuthenticationError):
        mgr.decode_token(expired)


def test_password_auth_and_store_lookup(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-secret-key-32-chars-long!!")
    mgr = AuthManager()

    # Without DEV_SEED_USERS=true or force=True, seeding is skipped
    monkeypatch.setenv("DEV_SEED_USERS", "false")
    assert mgr.seed_dev_users() == {}

    # Seed with force=True for unit tests
    seeded = mgr.seed_dev_users(
        passwords={"admin": "Adm!nPass99", "analyst": "Ana!ystPass99", "reader": "Re@derPass99"},
        force=True,
    )
    assert set(seeded.keys()) == {"admin", "analyst", "reader"}

    admin = mgr.authenticate("admin", "Adm!nPass99")
    assert admin is not None and admin.role == "admin"

    assert mgr.authenticate("admin", "wrong-password") is None
    assert mgr.authenticate("nonexistent", "Adm!nPass99") is None

    # Mock PostgresLegalStore lookup
    class MockStore:
        def __init__(self, pw_hash: str) -> None:
            self._hash = pw_hash

        def get_user_by_username(self, username: str) -> dict[str, Any] | None:
            if username == "pg_analyst":
                return {
                    "id": "pg-42",
                    "username": "pg_analyst",
                    "email": "pg@legal.mn",
                    "hashed_password": self._hash,
                    "role": "analyst",
                    "daily_quota": 500,
                    "is_active": True,
                }
            return None

    store = MockStore(mgr.hash_password("PgSecret!23"))
    pg_user = mgr.authenticate("pg_analyst", "PgSecret!23", store=store)
    assert pg_user is not None
    assert pg_user.id == "pg-42"
    assert pg_user.role == "analyst"
    assert mgr.authenticate("pg_analyst", "bad-pass", store=store) is None


def test_dan_sso_adapter_state_flag_and_no_mock_profile(monkeypatch: pytest.MonkeyPatch):
    import inspect

    monkeypatch.delenv("DAN_SSO_ENABLED", raising=False)
    adapter = DANSSOAdapter(client_id="parl-audit-app", default_role="reader")
    assert adapter.is_enabled() is False

    monkeypatch.setenv("DAN_SSO_ENABLED", "true")
    assert adapter.is_enabled() is True

    sig = inspect.signature(adapter.exchange_code_for_user)
    assert "mock_profile" not in sig.parameters

    state_tok = adapter.create_signed_state(secret="dan-state-secret-key-at-least-32-chars")
    assert adapter.verify_signed_state(state_tok, secret="dan-state-secret-key-at-least-32-chars") is True
    assert adapter.verify_signed_state("forged-state", secret="dan-state-secret-key-at-least-32-chars") is False

    url = adapter.get_authorization_url(state=state_tok)
    assert f"state={state_tok}" in url
    assert "client_id=parl-audit-app" in url

    with pytest.raises(AuthenticationError):
        adapter.exchange_code_for_user(code="")

    with pytest.raises(AuthenticationError):
        adapter.exchange_code_for_user(code="real-code-without-secret")


def test_fastapi_rbac_dependencies(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-rbac-secret-key-at-least-32b!!")
    mgr = get_auth_manager()

    app = FastAPI()

    @app.get("/public-opt")
    async def public_opt(user: AuthUser | None = Depends(get_optional_user)):
        return {"username": user.username if user else None}

    @app.get("/reader-or-up")
    async def reader_route(user: AuthUser = Depends(require_roles("reader", "analyst", "admin"))):
        return {"username": user.username, "role": user.role}

    @app.get("/analyst-or-admin")
    async def analyst_route(user: AuthUser = Depends(require_roles("analyst", "admin"))):
        return {"username": user.username, "role": user.role}

    @app.get("/admin-only")
    async def admin_route(user: AuthUser = Depends(require_roles("admin"))):
        return {"username": user.username, "role": user.role}

    @app.get("/me")
    async def me_route(user: AuthUser = Depends(get_current_user)):
        return {"username": user.username, "role": user.role}

    client = TestClient(app)

    admin_tok = mgr.create_access_token(AuthUser(id="1", username="adm", role="admin"))
    analyst_tok = mgr.create_access_token(AuthUser(id="2", username="ana", role="analyst"))
    reader_tok = mgr.create_access_token(AuthUser(id="3", username="rdr", role="reader"))

    # AUTH_REQUIRED=true
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    assert client.get("/me").status_code == 401
    assert client.get("/me", headers={"Authorization": "Bearer invalid.jwt.tok"}).status_code == 401
    assert client.get("/admin-only", headers={"Authorization": f"Bearer {reader_tok}"}).status_code == 403
    assert client.get("/admin-only", headers={"Authorization": f"Bearer {analyst_tok}"}).status_code == 403
    assert client.get("/analyst-or-admin", headers={"Authorization": f"Bearer {reader_tok}"}).status_code == 403

    r_ana = client.get("/analyst-or-admin", headers={"Authorization": f"Bearer {analyst_tok}"})
    assert r_ana.status_code == 200 and r_ana.json()["role"] == "analyst"

    r_adm = client.get("/admin-only", headers={"Authorization": f"Bearer {admin_tok}"})
    assert r_adm.status_code == 200 and r_adm.json()["role"] == "admin"

    # AUTH_REQUIRED=false
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    assert client.get("/public-opt").json()["username"] is None
    assert client.get("/me").json()["role"] == "reader"
    assert client.get("/reader-or-up").status_code == 200
    assert client.get("/admin-only").status_code == 403
    assert client.get("/me", headers={"Authorization": f"Bearer {analyst_tok}"}).json()["username"] == "ana"


# ---------------------------------------------------------------------------
# 2. Upload Validators & Audit Logger tests
# ---------------------------------------------------------------------------


def test_validators_accept_valid_docx_and_pdf():
    docx_bytes = _sample_draft_docx_bytes()
    assert validate_uploaded_document(docx_bytes, "draft.docx") == "docx"

    pdf_bytes = generate_mns5140_pdf(_sample_audit_report())
    assert validate_uploaded_document(pdf_bytes, "report.pdf") == "pdf"
    extracted = extract_pdf_text(pdf_bytes, "report.pdf")
    normalized_extracted = re.sub(r"\s+", " ", extracted)
    assert "ТӨСЛИЙН ХУУЛЬ ЗҮЙН ДАВХАРДАЛ" in normalized_extracted


def test_validators_reject_zip_bomb_xxe_bad_magic_and_oversized():
    # 1. Oversized upload
    with pytest.raises(DocumentValidationError) as exc_size:
        validate_uploaded_document(b"PK\x03\x04" + b"0" * 500, "big.docx", max_bytes=100)
    assert exc_size.value.status_code == 413

    # 2. Invalid magic bytes
    with pytest.raises(DocumentValidationError) as exc_magic:
        validate_uploaded_document(b"NOT_A_DOCX_ARCHIVE", "fake.docx")
    assert exc_magic.value.status_code == 415

    with pytest.raises(DocumentValidationError) as exc_pdf_magic:
        validate_uploaded_document(b"<html>not pdf</html>", "fake.pdf")
    assert exc_pdf_magic.value.status_code == 415

    # 3. ZIP bomb (high compression ratio)
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"<w:document/>")
        zf.writestr("word/bomb.txt", b"A" * (600 * 1024))
    with pytest.raises(DocumentValidationError) as exc_bomb:
        validate_uploaded_document(bomb_buf.getvalue(), "bomb.docx")
    assert exc_bomb.value.status_code == 413

    # 4. Too many ZIP entries (> 500)
    many_buf = io.BytesIO()
    with zipfile.ZipFile(many_buf, "w") as zf:
        zf.writestr("word/document.xml", b"<w:document/>")
        for i in range(505):
            zf.writestr(f"word/extra_{i}.txt", b"x")
    with pytest.raises(DocumentValidationError) as exc_entries:
        validate_uploaded_document(many_buf.getvalue(), "many.docx")
    assert exc_entries.value.status_code == 400

    # 5. XXE payload (<!ENTITY) inside DOCX XML
    xxe_buf = io.BytesIO()
    with zipfile.ZipFile(xxe_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            b"<w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>",
        )
    with pytest.raises(DocumentValidationError) as exc_xxe:
        validate_uploaded_document(xxe_buf.getvalue(), "xxe.docx")
    assert exc_xxe.value.status_code == 400
    assert "XXE" in str(exc_xxe.value)


def test_audit_logger_store_and_ring_buffer():
    captured_store_calls: list[dict[str, Any]] = []

    class FakeStore:
        def record_audit_log(self, **kwargs: Any) -> str:
            captured_store_calls.append(kwargs)
            return "db-log-1"

        def list_audit_logs(self, limit: int = 50, username: str | None = None, action: str | None = None):
            return []

    user = AuthUser(id="u-9", username="bold", role="analyst")
    audit = AuditLogger(store=FakeStore(), max_buffer_size=50)
    log_id = audit.log(
        action="AUDIT_DRAFT_DOCX",
        resource="/api/v1/drafts/audit/docx",
        user=user,
        ip_address="127.0.0.1",
        details={"filename": "draft.docx"},
    )
    assert log_id == "db-log-1"
    assert len(captured_store_calls) == 1
    assert captured_store_calls[0]["details"]["role"] == "analyst"

    logs = audit.list_logs(limit=10)
    assert len(logs) == 1
    assert logs[0]["username"] == "bold"
    assert logs[0]["role"] == "analyst"
    assert logs[0]["action"] == "AUDIT_DRAFT_DOCX"
    assert logs[0]["ip_address"] == "127.0.0.1"


# ---------------------------------------------------------------------------
# 3. MNS 5140-2021 DOCX / PDF & Redline DOCX Export tests
# ---------------------------------------------------------------------------


def test_mns5140_docx_compliance_and_content(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", "true")
    report = _sample_audit_report()
    docx_bytes = generate_mns5140_docx(report)
    assert docx_bytes[:4] == b"PK\x03\x04"

    doc = Document(io.BytesIO(docx_bytes))
    sec = doc.sections[0]
    # A4 210x297mm, margins 20/20/30/15mm (allow 0.1mm EMU rounding)
    assert sec.page_width is not None and abs(sec.page_width.mm - 210.0) < 0.2
    assert sec.page_height is not None and abs(sec.page_height.mm - 297.0) < 0.2
    assert sec.top_margin is not None and abs(sec.top_margin.mm - 20.0) < 0.2
    assert sec.bottom_margin is not None and abs(sec.bottom_margin.mm - 20.0) < 0.2
    assert sec.left_margin is not None and abs(sec.left_margin.mm - 30.0) < 0.2
    assert sec.right_margin is not None and abs(sec.right_margin.mm - 15.0) < 0.2

    normal = doc.styles["Normal"]
    assert normal.font.name == "Arial"
    assert normal.font.size == Pt(12)
    assert normal.paragraph_format.line_spacing == 1.5

    all_text_parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_text_parts.append(cell.text)
    full_text = "\n".join(all_text_parts)

    assert "УЛСЫН ИХ ХУРЛЫН ТАМГЫН ГАЗАР" not in full_text
    assert "ХУУЛЬ ЗҮЙН ДҮГНЭЛТИЙН ТӨСӨЛ (УРЬДЧИЛСАН AI ШИНЖИЛГЭЭ)" in full_text
    assert "ТӨСЛИЙН ХУУЛЬ ЗҮЙН ДАВХАРДАЛ, ЗӨРЧЛИЙН ДҮГНЭЛТ" in full_text
    assert "2026 оны 12 дугаар сарын 14-ны өдөр" in full_text
    assert PRELIMINARY_DISCLAIMER_MN in full_text
    assert "https://legalinfo.mn/mn/detail?lawId=8665" in full_text
    assert "https://legalinfo.mn/mn/detail?lawId=16530780109311" in full_text
    assert "ерөнхий үнэлгээг заавал хийлгэнэ" in full_text
    assert "ажлын 10 өдрийн дотор шийдвэрлэнэ" in full_text
    assert "MISSING_LIABILITY" in full_text
    assert "MANDATE_COLLISION" in full_text
    assert "DRAFT_ZZS" in full_text

    # Empty registration_no should not fabricate ХЗД-... default
    no_reg_report = _sample_audit_report()
    no_reg_report.pop("registration_no", None)
    no_reg_docx = Document(io.BytesIO(generate_mns5140_docx(no_reg_report)))
    no_reg_text = "\n".join(
        cell.text for tbl in no_reg_docx.tables for row in tbl.rows for cell in row.cells
    )
    assert "Бүртгэлийн №: ____" in no_reg_text
    assert "УЛСЫН ИХ ХУРЛЫН ТАМГЫН ГАЗАР" not in no_reg_text


def test_mns5140_pdf_cyrillic_and_readability():
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    report = _sample_audit_report()
    report["draft_title"] = "Кирилл тод текст ₮ №"
    pdf_bytes = generate_mns5140_pdf(report)
    assert pdf_bytes.startswith(b"%PDF-")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    normalized = re.sub(r"\s+", " ", full_text)

    assert "УЛСЫН ИХ ХУРЛЫН ТАМГЫН ГАЗАР" not in normalized
    assert "ХУУЛЬ ЗҮЙН ДҮГНЭЛТИЙН ТӨСӨЛ (УРЬДЧИЛСАН AI ШИНЖИЛГЭЭ)" in normalized
    assert "ТӨСЛИЙН ХУУЛЬ ЗҮЙН ДАВХАРДАЛ" in normalized
    assert "Кирилл тод текст ₮ №" in normalized
    assert "https://legalinfo.mn/mn/detail?lawId=8665" in normalized
    assert "урьдчилсан шинжилгээний лавлагаа" in normalized
    assert "ерөнхий үнэлгээг заавал хийлгэнэ" in normalized
    assert "MISSING_LIABILITY" in normalized
    assert "DRAFT_ZZS" in normalized

    # Verify registerFontFamily("MNCyrillic", ...) renders bold Cyrillic <b>...</b> without Helvetica fallback
    bold_buf = io.BytesIO()
    bold_doc = SimpleDocTemplate(bold_buf)
    bold_style = ParagraphStyle("BoldTest", fontName="MNCyrillic", fontSize=11)
    bold_doc.build([Paragraph("<b>Кирилл тод текст ₮ №</b>", bold_style)])
    bold_pdf = bold_buf.getvalue()
    assert bold_pdf.startswith(b"%PDF-")
    bold_text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(bold_pdf)).pages)
    assert "Кирилл тод текст ₮ №" in re.sub(r"\s+", " ", bold_text)


def test_redline_docx_comments_and_track_changes():
    orig_bytes = _sample_draft_docx_bytes()
    findings = _sample_audit_report()["findings"]

    redlined = generate_redline_docx(orig_bytes, findings, author="Монгол AI Шинжээч")
    assert validate_uploaded_document(redlined, "redlined.docx") == "docx"

    with zipfile.ZipFile(io.BytesIO(redlined), "r") as zf:
        names = set(zf.namelist())
        assert "word/comments.xml" in names
        doc_xml = zf.read("word/document.xml")
        comments_xml = zf.read("word/comments.xml")
        ct_xml = zf.read("[Content_Types].xml")
        rels_xml = zf.read("word/_rels/document.xml.rels")

    doc_root = etree.fromstring(doc_xml)
    comments_root = etree.fromstring(comments_xml)
    ns = {"w": W_NS}

    assert len(doc_root.xpath(".//w:commentRangeStart", namespaces=ns)) == 2
    assert len(doc_root.xpath(".//w:commentRangeEnd", namespaces=ns)) == 2
    assert len(doc_root.xpath(".//w:commentReference", namespaces=ns)) == 2
    assert len(doc_root.xpath(".//w:del", namespaces=ns)) == 2
    assert len(doc_root.xpath(".//w:ins", namespaces=ns)) == 2

    ins_text = "".join(str(t) for t in doc_root.xpath(".//w:ins//w:t/text()", namespaces=ns))
    assert "7 дугаар зүйлийн 7.1 дэх хэсгээр зохицуулна" in ins_text
    assert "5 дугаар зүйлийн 5.3 дахь хэсэгт нийцүүлэн мөрдөнө" in ins_text

    comments = comments_root.xpath(".//w:comment", namespaces=ns)
    assert len(comments) == 2
    comments_text = "".join(str(t) for t in comments_root.xpath(".//w:t/text()", namespaces=ns))
    assert PRELIMINARY_DISCLAIMER_MN in comments_text
    assert "https://legalinfo.mn/mn/detail?lawId=8665" in comments_text
    assert "https://legalinfo.mn/mn/detail?lawId=16530780109311" in comments_text

    assert b"/word/comments.xml" in ct_xml
    assert b"comments.xml" in rels_xml

    # Must reopen cleanly in python-docx with zero errors
    reopened = Document(io.BytesIO(redlined))
    assert len(reopened.paragraphs) >= 3


def test_redline_docx_unmatched_finding_is_non_destructive():
    orig_bytes = _sample_draft_docx_bytes()
    orig_doc = Document(io.BytesIO(orig_bytes))
    orig_texts = [p.text for p in orig_doc.paragraphs]

    unmatched_findings = [
        {
            "draft_provision_code": "99.9",
            "draft_raw_text": "99.9. Баримт бичгийн эх дотор огт таарахгүй шинэ заалт.",
            "matched_act_title": "Татварын ерөнхий хууль",
            "matched_provision_code": "12.4",
            "matched_raw_text": "12.4. Татварын тайлан гаргах хугацаа.",
            "overlap_type": "NORM_CONTRADICTION",
            "severity": "HIGH",
            "legal_reasoning": "Шууд таарах догол мөр олдоогүй.",
            "suggested_draft_revision": "99.9. Татварын ерөнхий хуулийн 12.4-т нийцүүлэн найруулах.",
        }
    ]

    redlined = generate_redline_docx(orig_bytes, unmatched_findings, author="Монгол AI Шинжээч")
    assert validate_uploaded_document(redlined, "redlined_unmatched.docx") == "docx"

    reopened = Document(io.BytesIO(redlined))
    reopened_texts = [p.text for p in reopened.paragraphs]
    # Every original paragraph (including the final paragraph!) must remain completely intact
    assert reopened_texts[: len(orig_texts)] == orig_texts
    assert "Шууд холбох боломжгүй / Хавсралт санал" in reopened_texts
    assert any("99.9. Баримт бичгийн эх дотор огт таарахгүй шинэ заалт." in t for t in reopened_texts)

    with zipfile.ZipFile(io.BytesIO(redlined), "r") as zf:
        doc_root = etree.fromstring(zf.read("word/document.xml"))
        comments_root = etree.fromstring(zf.read("word/comments.xml"))

    ns = {"w": W_NS}
    # Non-destructive: zero <w:del> or <w:ins> elements injected for unmatched findings
    assert len(doc_root.xpath(".//w:del", namespaces=ns)) == 0
    assert len(doc_root.xpath(".//w:ins", namespaces=ns)) == 0
    assert len(doc_root.xpath(".//w:commentRangeStart", namespaces=ns)) == 1
    assert len(doc_root.xpath(".//w:commentReference", namespaces=ns)) == 1

    comments_text = "".join(str(t) for t in comments_root.xpath(".//w:t/text()", namespaces=ns))
    assert "Татварын ерөнхий хууль" in comments_text
    assert "99.9. Татварын ерөнхий хуулийн 12.4-т нийцүүлэн найруулах." in comments_text
    assert "HIGH" in comments_text
