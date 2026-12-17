"""Cost-free v2.1 tests for Mongolian Legislative Methodology Integration."""

from __future__ import annotations

import io
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from docx import Document
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, LegalGapDetector, LegalGapFinding  # noqa: E402
from ai.methodology_analyzer import MethodologyAnalyzer, detect_document_type  # noqa: E402
from exports.mns5140_report import generate_mns5140_docx, generate_mns5140_pdf  # noqa: E402
from llm_overlap_auditor import LegalAuditResult, _coerce_audit_result, _default_criterion_code  # noqa: E402
from mn_legal_overlap_mvp import CandidateOverlap, MongolianLegalParser  # noqa: E402

VERIFIED_URL_RE = re.compile(r"^https://legalinfo\.mn/mn/detail\?lawId=\d+$")


def _assert_gap_metadata(g: LegalGapFinding) -> None:
    assert g.disclaimer == PRELIMINARY_DISCLAIMER_MN
    assert g.verbatim_source_text.strip() != ""
    assert VERIFIED_URL_RE.match(g.source_url)
    assert g.criterion_code.strip() != ""


def test_detect_document_type_auto_and_explicit():
    assert detect_document_type("Шинэ технологийн тухай хуулийн төсөл") == "law_draft"
    assert detect_document_type("Сайдын 454 дүгээр тушаал — Ёс зүйн дүрэм") == "subordinate_act"
    assert (
        detect_document_type(
            "Үнэлгээний баримт",
            "МОНГОЛ УЛСЫН ЗАСГИЙН ГАЗРЫН ТОГТООЛ\n1 дүгээр зүйл. Төсөл шалгаруулах журам батлах тухай",
        )
        == "subordinate_act"
    )
    assert detect_document_type("Тусгай тушаал", requested="law_draft") == "law_draft"
    assert detect_document_type("Хуулийн төсөл", requested="subordinate_act") == "subordinate_act"


def test_methodology_detects_broken_and_repealed_citations_and_ambiguous_charter():
    parser = MongolianLegalParser()
    text = (
        "3 дугаар зүйл. Хамрах хүрээ\n"
        "3.1. Энэ хууль нь үнэлгээний харилцааг зохицуулна.\n"
        "3.2. Эрх бүхий байгууллага дүрмийн 3 дугаар зүйлд заасан шаардлагыг хянана.\n"
        "25 дугаар зүйл. Хариуцлага\n"
        "25.1. Энэ хуулийн 17.4 болон 3.5 дахь хэсгийг зөрчсөн этгээдэд хариуцлага хүлээлгэнэ.\n"
        "25.2. Иновацийн хуучин тухай хуулийн дагуу олгосон эрхийг хадгална."
    )
    parsed = parser.parse(text, "Үнэлгээний тухай хуулийн төсөл")

    class FakeRepealedStore:
        def list_acts(self) -> list[dict[str, Any]]:
            return [
                {
                    "title": "Иновацийн хуучин тухай хууль",
                    "status": "repealed",
                    "law_id": "99901",
                    "source_url": "https://legalinfo.mn/mn/detail?lawId=99901",
                }
            ]

    gaps = MethodologyAnalyzer().analyze_gaps(parsed, full_text=text, store=FakeRepealedStore())
    broken = [g for g in gaps if g.gap_type == "BROKEN_OR_REPEALED_CITATION"]
    titles_and_desc = " ".join(f"{b.title} {b.description}" for b in broken)
    assert "17.4" in titles_and_desc
    assert "3.5" in titles_and_desc
    assert "дүрмийн 3 дугаар зүйл" in titles_and_desc.lower()
    assert "Иновацийн хуучин тухай хууль" in titles_and_desc
    for g in broken:
        _assert_gap_metadata(g)


def test_methodology_736_prohibition_sanction_and_asymmetric_accountability():
    parser = MongolianLegalParser()
    # Case 1: Prohibition without any sanction clause
    unsanctioned_text = (
        "13 дугаар зүйл. Хориглолт\n"
        "13.2.4. Зөвшөөрөлгүйгээр мэдээллийн сан хуулбарлахыг хориглоно.\n"
        "13.2.5. Эрх бүхий байгууллага өргөдлийг 30 хоногт шийдвэрлэнэ."
    )
    parsed_unsanc = parser.parse(unsanctioned_text, "Мэдээллийн тухай хуулийн төсөл")
    gaps1, analysis1 = MethodologyAnalyzer().analyze_all(parsed_unsanc, full_text=unsanctioned_text)
    assert any(g.gap_type == "UNSANCTIONED_PROHIBITION" for g in gaps1)
    assert any(r["mapping_status"] == "unsanctioned" for r in analysis1["prohibition_sanction_matrix"])

    # Case 2: 1-to-1 explicit sanction + asymmetric omission of state official liability
    asym_text = (
        "13 дугаар зүйл. Хориглолт\n"
        "13.2.4. Төрийн захиргааны байгууллага өргөдлийг 30 хоногт шийдвэрлэнэ.\n"
        "13.2.5. Хууль зөрчиж баримт бичиг олгохыг хориглоно.\n"
        "25 дугаар зүйл. Хариуцлага\n"
        "25.1.1. Энэ хуулийн 13.2.5-ыг зөрчсөн хүн, хуулийн этгээдийг Зөрчлийн тухай хуулиар торгоно."
    )
    parsed_asym = parser.parse(asym_text, "Бүртгэлийн тухай хуулийн төсөл")
    gaps2, analysis2 = MethodologyAnalyzer().analyze_all(parsed_asym, full_text=asym_text)
    rows = {r["provision_code"]: r for r in analysis2["prohibition_sanction_matrix"]}
    assert rows["13.2.5"]["mapping_status"] == "explicit_1to1"
    assert rows["13.2.5"]["linked_sanction_code"] == "25.1.1"
    assert any(g.gap_type == "UNSANCTIONED_PROHIBITION" and "тэгш бус" in g.title.lower() for g in gaps2)


def test_methodology_detects_me_declaratory_funding_and_authority_misclassification():
    parser = MongolianLegalParser()
    text = (
        "1 дүгээр зүйл. Дэмжлэг ба хамгаалалт\n"
        "1.1. Судалгааны байгууллага төрийн хамгаалалтад байна.\n"
        "4 дүгээр зүйл. Сан байгуулах\n"
        "4.1. Салбарыг дэмжих зорилгоор үндэсний сан байгуулна.\n"
        "7 дугаар зүйл. Мэргэжлийн холбооны үүрэг\n"
        "7.1. Холбоо нь төрийн захиргааны чиг үүргийг хэрэгжүүлнэ, бүрэн эрхтэй."
    )
    parsed = parser.parse(text, "Инновацын бүтцийн тухай хуулийн төсөл")
    gaps = MethodologyAnalyzer().analyze_gaps(parsed, full_text=text)
    gtypes = {g.gap_type for g in gaps}
    assert "MISSING_ME_MECHANISM" in gtypes
    assert "DECLARATORY_NO_PROCEDURE" in gtypes
    assert "MISSING_FUNDING_MECHANISM" in gtypes
    assert "AUTHORITY_TYPE_MISCLASSIFICATION" in gtypes
    for g in gaps:
        _assert_gap_metadata(g)


def test_methodology_detects_all_ambiguous_drafting_defects():
    parser = MongolianLegalParser()
    text = (
        "2 дугаар зүйл. Бүтэц ба шалгуур\n"
        '2.1. Мэргэжлийн зөвлөл (цаашид "Зөвлөл" гэх) нь шийдвэр гаргана.\n'
        '2.2. Ажлын алба (цаашид "Үндэсний зөвлөл" гэх) нь 3-аас доошгүй доктороор бүрдэнэ.\n'
        "2.3. Гадаадын болон дотоодын пүүсийн гишүүдийг Засгийн газар томилно.\n"
        "2.4. Энэ заалт манай орны, эсвэл Монгол Улсад нийцэж байгаа, эсэх, бодитой, эсэх, тохирох, эсэхийг хянана."
    )
    parsed = parser.parse(text, "Бүтцийн тухай хуулийн төсөл")
    gaps = MethodologyAnalyzer().analyze_gaps(parsed, full_text=text)
    ambig = [g for g in gaps if g.gap_type == "AMBIGUOUS_DRAFTING"]
    joined = " ".join(f"{g.title} {g.description}" for g in ambig).lower()
    assert len(ambig) >= 4
    assert "зөвлөл" in joined and "үндэсний зөвлөл" in joined
    assert "пүүс" in joined
    assert "томилох" in joined and "чөлөөлөх" in joined
    assert "доктор" in joined


def test_subordinate_act_zekh_40_basis_check():
    parser = MongolianLegalParser()
    bad_order = (
        "САЙДЫН ТУШААЛ\n"
        "Ёс зүйн дүрэм батлах тухай\n"
        "1 дүгээр зүйл. Нийтлэг үндэслэл\n"
        "1.1. Энэхүү дүрмээр ажилтны ёс зүйг зохицуулна."
    )
    parsed_bad = parser.parse(bad_order, "Сайдын 454 дүгээр тушаал")
    gaps_bad, analysis_bad = MethodologyAnalyzer().analyze_all(parsed_bad, full_text=bad_order, document_type="auto")
    assert analysis_bad["document_type"] == "subordinate_act"
    assert analysis_bad["subordinate_act_check"]["zekh_40_compliant"] is False
    assert any(g.gap_type == "MISSING_DELEGATION_BASIS" and "lawId=11259" in g.source_url for g in gaps_bad)

    good_order = (
        "ЗАСГИЙН ГАЗРЫН ТОГТООЛ\n"
        "Боловсролын ерөнхий хуулийн 10 дугаар зүйлийн 10.1 дэх хэсгийг үндэслэн ТОГТООХ нь:\n"
        "1 дүгээр зүйл. Журам батлах\n"
        "1.1. Журам баталсугай."
    )
    parsed_good = parser.parse(good_order, "Засгийн газрын тогтоол")
    gaps_good, analysis_good = MethodologyAnalyzer().analyze_all(parsed_good, full_text=good_order, document_type="auto")
    assert analysis_good["document_type"] == "subordinate_act"
    assert analysis_good["subordinate_act_check"]["zekh_40_compliant"] is True
    assert not any(g.gap_type == "MISSING_DELEGATION_BASIS" for g in gaps_good)


def test_matrix_5d_and_delegated_acts_and_gap_detector_backward_compat():
    parser = MongolianLegalParser()
    draft_text = (
        "1 дүгээр зүйл. Зорилт ба хамрах хүрээ\n"
        "1.1. Энэ хуулийн зорилт нь үндэсний сангийн үйл ажиллагааг зохицуулахад оршино.\n"
        "2 дугаар зүйл. Оролцогчдын эрх зүйн байдал, бүрэн эрх\n"
        "2.1. Асуудал эрхэлсэн төрийн захиргааны төв байгууллага хяналт-шинжилгээ, үнэлгээ хийх бүрэн эрхтэй.\n"
        "2.2. Сонгон шалгаруулалтын журмыг Засгийн газар батална.\n"
        "3 дугаар зүйл. Санхүүжилт\n"
        "3.1. Үйл ажиллагааг улсын төсвөөс санхүүжүүлнэ.\n"
        "4 дүгээр зүйл. Хариуцлага\n"
        "4.1. Хууль зөрчсөн этгээдэд Зөрчлийн тухай хуульд заасан хариуцлага хүлээлгэнэ."
    )
    parsed = parser.parse(draft_text, "Үндэсний сангийн тухай хуулийн төсөл")
    detector = LegalGapDetector()

    # Default analyze() keeps classic-only contract
    classic_gaps = detector.analyze(parsed, full_text=draft_text)
    assert all(
        g.gap_type
        in {
            "MISSING_LIABILITY",
            "MISSING_IMPLEMENTING_AGENCY",
            "MISSING_RULEMAKING_AUTHORITY",
            "MISSING_TRANSITIONAL_EFFECTIVE",
            "MISSING_COMPANION_AMENDMENT",
        }
        for g in classic_gaps
    )

    # Methodology analysis produces all 5 dimensions + delegated act registry
    analysis = detector.analyze_methodology(parsed, full_text=draft_text)
    assert len(analysis["matrix_5d"]) == 5
    assert 0.0 <= analysis["matrix_score_pct"] <= 100.0
    valid_levels = {"Нарийвчлан хуульчилсан", "Дутагдалтай хуульчилсан", "Хангалтгүй хуульчилсан", "Хуульчлаагүй"}
    assert all(row["coverage_level_mn"] in valid_levels for row in analysis["matrix_5d"])
    assert len(analysis["delegated_acts"]) == 1
    assert analysis["delegated_acts"][0]["delegated_authority"] == "Засгийн газар"
    assert analysis["delegated_acts"][0]["has_clear_authority"] is True


def test_overlap_auditor_supports_extended_types_and_criterion_codes():
    cand = CandidateOverlap(
        draft_provision_id="d1",
        draft_provision_code="4.1",
        draft_raw_text="4.1. Журамд хуулийн хязгаарыг нарийсган хориглоно.",
        draft_contextual_text="Зүйл 4: Журамд хуулийн хязгаарыг нарийсган хориглоно.",
        draft_article_title="Зөвшөөрөл",
        matched_act_id="a1",
        matched_act_title="Зөвшөөрөл, мэдэгдлийн тухай хууль",
        matched_provision_id="p1",
        matched_provision_code="5.1",
        matched_raw_text="5.1. Хуулиар тогтоосон хязгаарыг зөвхөн хуулиар өөрчилнө.",
        matched_contextual_text="5.1. Хуулиар тогтоосон хязгаарыг зөвхөн хуулиар өөрчилнө.",
        matched_article_title="Хязгаар",
        cosine_similarity=0.81,
        lexical_similarity=0.35,
        combined_score=0.73,
    )
    for ext_type in ("HIERARCHY_CONFLICT", "BROKEN_CITATION", "INTERNAL_CONFLICT"):
        res: LegalAuditResult = _coerce_audit_result(
            {
                "overlap_type": ext_type,
                "severity": "HIGH",
                "confidence": 0.9,
                "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хууль, 5.1",
                "legal_reasoning": "Эрэмблэл болон ишлэлийн шалгуур зөрчсөн.",
                "suggested_draft_revision": "4.1. Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.1-д нийцүүлэн найруулах.",
            },
            cand,
        )
        assert res.overlap_type == ext_type
        assert res.criterion_code == _default_criterion_code(ext_type)


def test_mns5140_exports_include_methodology_section_v_docx_and_pdf():
    parser = MongolianLegalParser()
    text = (
        "1 дүгээр зүйл. Зорилт\n"
        "1.1. Энэ хуулийн зорилт нь үнэлгээний харилцааг зохицуулна.\n"
        "2 дугаар зүйл. Хориглолт\n"
        "2.1. Зөвшөөрөлгүй үйл ажиллагааг хориглоно.\n"
        "2.2. Журам боловсруулах эрхийг Засгийн газар батална."
    )
    parsed = parser.parse(text, "Үнэлгээний хуулийн төсөл")
    detector = LegalGapDetector()
    gaps = [asdict(g) for g in detector.analyze(parsed, full_text=text, include_methodology=True)]
    method = detector.analyze_methodology(parsed, full_text=text)

    report = {
        "draft_title": parsed.title,
        "document_type": "law_draft",
        "filename": "eval_test.docx",
        "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        "summary": {
            "total_draft_provisions": len(parsed.provisions),
            "candidate_pairs_evaluated": 0,
            "total_findings": 0,
            "high_severity": 0,
            "medium_severity": 0,
            "low_severity": 0,
            "gaps_detected": len(gaps),
            "kg_insights_count": 0,
            "zzs_proposals_count": 0,
        },
        "findings": [],
        "gaps": gaps,
        "kg_insights": [],
        "zzs_proposals": [],
        "methodology_analysis": method,
    }

    docx_bytes = generate_mns5140_docx(report)
    doc = Document(io.BytesIO(docx_bytes))
    doc_text = "\n".join(p.text for p in doc.paragraphs)
    assert "V. АРГА ЗҮЙН 5-ХЭМЖЭЭСТ МАТРИЦ" in doc_text

    pdf_bytes = generate_mns5140_pdf(report)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000


def test_fastapi_audit_text_returns_document_type_and_methodology_zero_cost(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    import main as app_main

    os.environ["EMBEDDING_PROVIDER"] = "mock"
    with TestClient(app_main.app) as client:
        resp = client.post(
            "/api/v1/drafts/audit/text",
            json={
                "title": "Сайдын 123 дугаар тушаал — Шалгах журам",
                "raw_text": (
                    "САЙДЫН ТУШААЛ\n"
                    "1 дүгээр зүйл. Зорилт\n"
                    "1.1. Энэ журам нь судалгааг дэмжинэ.\n"
                    "2 дугаар зүйл. Хориглолт\n"
                    "2.1. Бүртгэлгүй үйл ажиллагаа явуулахыг хориглоно."
                ),
                "use_llm": False,
                "save_findings": False,
                "document_type": "auto",
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["document_type"] == "subordinate_act"
    assert "methodology_analysis" in body
    assert len(body["methodology_analysis"]["matrix_5d"]) == 5
    assert body["methodology_analysis"]["subordinate_act_check"]["zekh_40_compliant"] is False
    assert any(g["gap_type"] == "MISSING_DELEGATION_BASIS" for g in body["gaps"])
    assert "methodology_matrix_score" in body["summary"]


def test_coerce_uuid_handles_dev_local_and_valid_uuid():
    from db.postgres_store import _coerce_uuid

    assert _coerce_uuid("dev-local") is None
    assert _coerce_uuid("") is None
    assert _coerce_uuid(None) is None
    sample = "12345678-1234-5678-1234-567812345678"
    assert _coerce_uuid(sample) == sample


def test_health_v21_and_demo_payload_zero_cost(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", "true")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    import main as app_main

    os.environ["EMBEDDING_PROVIDER"] = "mock"
    with TestClient(app_main.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["version"] == "2.1.0"

        d = client.get("/api/v1/demo")
        assert d.status_code == 200
        body = d.json()
        assert body["document_type"] == "law_draft"
        assert len(body["findings"]) == 2
        assert all(f.get("criterion_code") for f in body["findings"])
        assert len(body["gaps"]) >= 2
        assert all(g.get("criterion_code") for g in body["gaps"])
        assert len(body["methodology_analysis"]["matrix_5d"]) == 5
        assert len(body["methodology_analysis"]["prohibition_sanction_matrix"]) >= 2
        assert len(body["methodology_analysis"]["delegated_acts"]) >= 1

        kg = body["kg_insights"]
        assert len(kg) == 3
        assert body["summary"]["kg_insights_count"] == 3
        assert [k["insight_type"] for k in kg].count("MANDATE_COLLISION") == 2
        assert [k["insight_type"] for k in kg].count("CASCADE_IMPACT") == 1
        for k in kg:
            node_ids = {n["id"] for n in k["graph"]["nodes"]}
            assert k["graph"]["edges"]
            assert all(e["source"] in node_ids and e["target"] in node_ids for e in k["graph"]["edges"])
            assert k["verbatim_source_text"].startswith("[Төсөл ")
            assert all(u.startswith("https://legalinfo.mn/mn/detail?lawId=") for u in k["source_urls"])

