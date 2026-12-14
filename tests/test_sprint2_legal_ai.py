"""Cost-free Sprint 2 tests for LegalGapDetector, KnowledgeGraphAnalyzer, and ZZSCompanionGenerator."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    LegalGapDetector,
    LegalGapFinding,
)
from ai.kg_analyzer import KGOverlapInsight, KnowledgeGraphAnalyzer
from ai.zzs_generator import (
    CompanionAmendmentProposal,
    ZZSCompanionGenerator,
    format_companion_bill_prefix,
    format_provision_accusative,
)
from mn_legal_overlap_mvp import MongolianLegalParser

VERIFIED_URL_RE = re.compile(r"^https://legalinfo\.mn/mn/detail\?lawId=\d+$")


def _assert_mandatory_audit_metadata(item: LegalGapFinding | KGOverlapInsight | CompanionAmendmentProposal) -> None:
    """Verify every finding/insight/proposal has verbatim source text, verified legalinfo.mn URL, and disclaimer."""
    assert item.disclaimer == PRELIMINARY_DISCLAIMER_MN
    if isinstance(item, CompanionAmendmentProposal):
        assert item.verbatim_active_text.strip() != ""
        assert item.verbatim_source_text.strip() != ""
        assert VERIFIED_URL_RE.match(item.target_source_url)
        assert VERIFIED_URL_RE.match(item.source_url)
    elif isinstance(item, KGOverlapInsight):
        assert item.verbatim_source_text.strip() != ""
        assert VERIFIED_URL_RE.match(item.source_url)
        assert len(item.source_urls) >= 1
        assert all(VERIFIED_URL_RE.match(u) for u in item.source_urls)
    else:
        assert item.verbatim_source_text.strip() != ""
        assert VERIFIED_URL_RE.match(item.source_url)


# ---------------------------------------------------------------------------
# 1. LegalGapDetector tests
# ---------------------------------------------------------------------------


def test_gap_detector_flags_all_five_missing_elements():
    draft_text = (
        "1 дүгээр зүйл. Хуулийн зорилт\n"
        "1.1. Энэ хуулийн зорилт нь дижитал нүүрстөрөгчийн бүртгэл, тусгай зөвшөөрөл болон "
        "үйлчилгээний хураамж тогтоох харилцааг зохицуулахад оршино.\n"
        "2 дугаар зүйл. Тусгай зөвшөөрөл олгох\n"
        "2.1. Эрх бүхий байгууллага нь тусгай зөвшөөрлийг журмаар зохицуулна.\n"
        "2.2. Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуульд заасан шаардлагыг мөрдөнө."
    )
    parser = MongolianLegalParser()
    parsed = parser.parse(draft_text, "Дижитал нүүрстөрөгчийн тухай хуулийн төсөл")

    detector = LegalGapDetector()
    gaps = detector.analyze(parsed, full_text=draft_text)

    gap_types = {g.gap_type for g in gaps}
    assert gap_types == {
        "MISSING_LIABILITY",
        "MISSING_IMPLEMENTING_AGENCY",
        "MISSING_RULEMAKING_AUTHORITY",
        "MISSING_TRANSITIONAL_EFFECTIVE",
        "MISSING_COMPANION_AMENDMENT",
    }

    for gap in gaps:
        _assert_mandatory_audit_metadata(gap)
        assert gap.missing_element.strip()
        assert gap.recommendation.strip()
        assert "Хууль тогтоомжийн тухай хуул" in gap.legal_basis

    rulemaking_gap = next(g for g in gaps if g.gap_type == "MISSING_RULEMAKING_AUTHORITY")
    assert rulemaking_gap.severity == "HIGH"
    assert "журмаар зохицуулна" in rulemaking_gap.verbatim_source_text

    companion_gap = next(g for g in gaps if g.gap_type == "MISSING_COMPANION_AMENDMENT")
    assert companion_gap.source_url == "https://legalinfo.mn/mn/detail?lawId=8665"


def test_gap_detector_omitted_rulemaking_and_missing_transitional_with_effective_date():
    draft_text = (
        "1 дүгээр зүйл. Төрийн байгууллагын бүрэн эрх\n"
        "1.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага энэ хуулийн "
        "хэрэгжилтийг зохион байгуулж, тусгай зөвшөөрөл олгоно.\n"
        "2 дугаар зүйл. Хууль зөрчигчид хүлээлгэх хариуцлага\n"
        "2.1. Энэ хуулийг зөрчсөн этгээдэд Зөрчлийн тухай хуульд заасан хариуцлага хүлээлгэнэ.\n"
        "3 дугаар зүйл. Хууль хүчин төгөлдөр болох\n"
        "3.1. Энэ хуулийг 2027 оны 01 дүгээр сарын 01-ний өдрөөс эхлэн дагаж мөрдөнө.\n"
        "3.2. Зөвшөөрөл, мэдэгдлийн тухай хуульд нэмэлт, өөрчлөлт оруулах тухай дагалдах хуулийн төсөлтэй хамт өргөн мэдүүлнэ."
    )
    parser = MongolianLegalParser()
    parsed = parser.parse(draft_text, "Шинэ зөвшөөрлийн тухай хуулийн төсөл")

    gaps = LegalGapDetector().analyze(parsed, full_text=draft_text)
    gap_types = {g.gap_type for g in gaps}
    assert "MISSING_RULEMAKING_AUTHORITY" in gap_types
    assert "MISSING_TRANSITIONAL_EFFECTIVE" in gap_types
    assert "MISSING_LIABILITY" not in gap_types
    assert "MISSING_IMPLEMENTING_AGENCY" not in gap_types
    assert "MISSING_COMPANION_AMENDMENT" not in gap_types
    for gap in gaps:
        _assert_mandatory_audit_metadata(gap)


def test_gap_detector_passes_complete_compliant_draft():
    compliant_text = (
        "1 дүгээр зүйл. Хуулийн зорилт\n"
        "1.1. Энэ хуулийн зорилт нь ногоон бүртгэлийн цахим тогтолцоог зохицуулахад оршино.\n"
        "2 дугаар зүйл. Төрийн байгууллагын бүрэн эрх\n"
        "2.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага энэ хуулийн "
        "хэрэгжилтийг зохион байгуулж, хяналт тавина.\n"
        "2.2. Бүртгэл хөтлөх журмыг Засгийн газар батална.\n"
        "3 дугаар зүйл. Хууль зөрчигчид хүлээлгэх хариуцлага\n"
        "3.1. Энэ хуулийг зөрчсөн албан тушаалтанд Төрийн албаны тухай хуульд заасан, "
        "хүн болон хуулийн этгээдэд Эрүүгийн хууль, Зөрчлийн тухай хуульд заасан хариуцлага хүлээлгэнэ.\n"
        "4 дүгээр зүйл. Шилжилтийн зохицуулалт ба хууль хүчин төгөлдөр болох\n"
        "4.1. Энэ хууль хүчин төгөлдөр болохоос өмнө олгосон гэрчилгээ хугацаа дуустал хүчинтэй хэвээр байна.\n"
        "4.2. Энэ хуулийг 2027 оны 01 дүгээр сарын 01-ний өдрөөс эхлэн дагаж мөрдөнө.\n"
        "4.3. Холбогдох дагалдах хуулийн төсөлд нэмэлт, өөрчлөлт оруулах тухай хамт боловсруулав."
    )
    parser = MongolianLegalParser()
    parsed = parser.parse(compliant_text, "Ногоон бүртгэлийн тухай хуулийн төсөл")

    gaps = LegalGapDetector().analyze(parsed, full_text=compliant_text)
    assert gaps == []


@pytest.mark.asyncio
async def test_gap_detector_optional_llm_hook_off_by_default():
    called = False

    async def fake_enricher(findings, parsed, full_text):
        nonlocal called
        called = True
        return findings

    parser = MongolianLegalParser()
    parsed = parser.parse("1 дүгээр зүйл. Зорилт\n1.1. Энгийн заалт.", "Туршилтын хууль")
    detector = LegalGapDetector(use_llm=False, llm_enricher=fake_enricher)

    default_res = await detector.analyze_with_optional_llm(parsed)
    assert called is False
    assert len(default_res) >= 1

    enabled_res = await detector.analyze_with_optional_llm(parsed, use_llm=True)
    assert called is True
    assert len(enabled_res) == len(default_res)


# ---------------------------------------------------------------------------
# 2. KnowledgeGraphAnalyzer tests (Mandate Collisions + Multi-hop Cascades)
# ---------------------------------------------------------------------------


def test_kg_analyzer_detects_mandate_collisions_across_agencies_and_ignores_unrelated_domains():
    parser = MongolianLegalParser()
    draft_text = (
        "4 дүгээр зүйл. Эрх бүхий байгууллагын бүрэн эрх\n"
        "4.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь байгаль орчныг "
        "хамгаалах, нөхөн сэргээх болон улсын хяналт хэрэгжүүлэх чиг үүргийг эрхэлнэ.\n"
        "4.2. Засгийн газар тусгай зөвшөөрөл олгох, сунгах журмыг батална.\n"
        "4.3. Аймаг, нийслэлийн Засаг дарга орон нутагт байгаль орчны нөхөн сэргээлтийн хяналт тавина.\n"
        "4.4. Боловсрол, судалгааны тэтгэлгийн журмыг Засгийн газар тогтооно."
    )
    draft_parsed = parser.parse(draft_text, "Ногоон үйлдвэрлэлийн тухай хуулийн төсөл")

    env_protection_parsed = parser.parse(
        "15 дугаар зүйл. Төрийн захиргааны төв байгууллагын бүрэн эрх\n"
        "15.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь байгаль орчныг "
        "хамгаалах, байгалийн баялгийг зохистой ашиглах, улсын хяналт хэрэгжүүлэх бүрэн эрхтэй.\n"
        "17 дугаар зүйл. Засаг даргын бүрэн эрх\n"
        "17.1. Засаг дарга нутаг дэвсгэртээ байгаль орчныг хамгаалах, нөхөн сэргээх хяналт тавина.",
        "Байгаль орчныг хамгаалах тухай хууль",
    )
    permit_parsed = parser.parse(
        "5 дугаар зүйл. Засгийн газрын бүрэн эрх\n"
        "5.1. Засгийн газар тусгай зөвшөөрөл олгох, сунгах, түдгэлзүүлэх нийтлэг журмыг батална.",
        "Зөвшөөрөл, мэдэгдлийн тухай хууль",
    )
    tax_parsed = parser.parse(
        "8 дугаар зүйл. Татварын хувь хэмжээ\n"
        "8.1. Засгийн газар гаалийн албан татварын хөнгөлөлтийн жагсаалтыг батална.",
        "Татварын ерөнхий хууль",
    )

    active_acts_graph = [
        {
            "title": "Байгаль орчныг хамгаалах тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=8935",
            "parsed": env_protection_parsed,
        },
        {
            "title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
            "parsed": permit_parsed,
        },
        {
            "title": "Татварын ерөнхий хууль",
            "source_url": KHTTKH_SOURCE_URL,
            "parsed": tax_parsed,
        },
    ]

    insights = KnowledgeGraphAnalyzer().analyze(draft_parsed, active_acts_graph)
    collisions = [ins for ins in insights if ins.insight_type == "MANDATE_COLLISION"]

    agencies = {c.agency_name for c in collisions}
    assert "Төрийн захиргааны төв байгууллага" in agencies
    assert "Засгийн газар" in agencies
    assert "Засаг дарга" in agencies

    # Ensure unrelated tax law did not falsely collide with education/permit/environment mandates
    for col in collisions:
        assert "Татварын ерөнхий хууль" not in col.involved_laws
        _assert_mandatory_audit_metadata(col)
        assert "ASSIGNS_MANDATE_TO" in col.path_description


def test_kg_analyzer_detects_two_hop_and_three_hop_cascade_impacts():
    parser = MongolianLegalParser()
    draft_text = (
        "5 дугаар зүйл. Тусгай зөвшөөрлийн хугацаа\n"
        "5.1. Зөвшөөрөл, мэдэгдлийн тухай хуулийн дагуу олгох тусгай зөвшөөрлийг 3 хоногт шийдвэрлэнэ.\n"
        "6 дугаар зүйл. Байгаль орчны нөхцөл\n"
        "6.1. Байгаль орчныг хамгаалах тухай хуульд заасан стандартыг өөрчлөн мөрдөнө."
    )
    draft_parsed = parser.parse(draft_text, "Хөрөнгө оруулалтын зөвшөөрлийн тухай хуулийн төсөл")

    # Hub 1: Зөвшөөрөл, мэдэгдлийн тухай хууль <- Dependent1 (Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль)
    # Hub 2: Байгаль орчныг хамгаалах тухай хууль <- Dependent1 <- Dependent2 (Ойн тухай хууль)
    active_acts_graph = [
        {
            "title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
            "provisions": [
                {
                    "id": "p-perm-1",
                    "provision_code": "5.1",
                    "raw_text": "5.1. Эрх бүхий байгууллага тусгай зөвшөөрлийг ажлын 10 өдөрт шийдвэрлэнэ.",
                }
            ],
        },
        {
            "title": "Байгаль орчныг хамгаалах тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=8935",
            "provisions": [
                {
                    "id": "p-env-1",
                    "provision_code": "16.1",
                    "raw_text": "16.1. Байгаль орчны стандартыг Засгийн газар батална.",
                }
            ],
        },
        {
            "title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=8665",
            "provisions": [
                {
                    "id": "p-eia-1",
                    "provision_code": "7.1",
                    "raw_text": (
                        "7.1. Тусгай зөвшөөрлийг Зөвшөөрөл, мэдэгдлийн тухай хууль болон "
                        "Байгаль орчныг хамгаалах тухай хуулийн дагуу олгоно."
                    ),
                }
            ],
        },
        {
            "title": "Ойн тухай хууль",
            "source_url": KHTTKH_SOURCE_URL,
            "provisions": [
                {
                    "id": "p-forest-1",
                    "provision_code": "12.1",
                    "raw_text": (
                        "12.1. Ойн санд үзүүлэх нөлөөллийг Байгаль орчинд нөлөөлөх байдлын "
                        "үнэлгээний тухай хуулиар тогтооно."
                    ),
                }
            ],
        },
    ]

    overlap_findings = [
        {
            "overlap_type": "NORM_CONTRADICTION",
            "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "draft_provision_code": "5.1",
            "draft_raw_text": "5.1. Зөвшөөрөл, мэдэгдлийн тухай хуулийн дагуу олгох тусгай зөвшөөрлийг 3 хоногт шийдвэрлэнэ.",
            "matched_raw_text": "5.1. Эрх бүхий байгууллага тусгай зөвшөөрлийг ажлын 10 өдөрт шийдвэрлэнэ.",
        }
    ]

    insights = KnowledgeGraphAnalyzer().analyze(
        draft_parsed,
        active_acts_graph,
        overlap_findings=overlap_findings,
    )
    cascades = [ins for ins in insights if ins.insight_type == "CASCADE_IMPACT"]
    assert len(cascades) >= 2

    permit_cascade = next(c for c in cascades if "Зөвшөөрөл, мэдэгдлийн тухай хууль" in c.involved_laws)
    assert "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль" in permit_cascade.involved_laws
    assert "https://legalinfo.mn/mn/detail?lawId=16530780109311" in permit_cascade.source_urls
    assert "https://legalinfo.mn/mn/detail?lawId=8665" in permit_cascade.source_urls
    assert "REFERENCES_LAW" in permit_cascade.path_description
    _assert_mandatory_audit_metadata(permit_cascade)

    env_cascade = next(c for c in cascades if "Байгаль орчныг хамгаалах тухай хууль" in c.involved_laws)
    assert "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль" in env_cascade.involved_laws
    assert "Ойн тухай хууль" in env_cascade.involved_laws
    _assert_mandatory_audit_metadata(env_cascade)


# ---------------------------------------------------------------------------
# 3. ZZSCompanionGenerator tests
# ---------------------------------------------------------------------------


def test_zzs_formatting_helpers_mongolian_grammar():
    assert format_provision_accusative("5.1") == "Төслийн 5 дугаар зүйлийн 5.1 дэх хэсгийг"
    assert format_provision_accusative("1.2") == "Төслийн 1 дүгээр зүйлийн 1.2 дахь хэсгийг"
    assert (
        format_provision_accusative("3.1.1")
        == "Төслийн 3 дугаар зүйлийн 3.1 дэх хэсгийн 3.1.1 дэх заалтыг"
    )
    assert (
        format_companion_bill_prefix("Зөвшөөрөл, мэдэгдлийн тухай хууль")
        == "Зөвшөөрөл, мэдэгдлийн тухай хуульд нэмэлт, өөрчлөлт оруулах тухай хуулийн төслийн"
    )


def test_zzs_generator_produces_draft_zzs_and_companion_amendments():
    findings = [
        {
            "overlap_type": "NORM_CONTRADICTION",
            "draft_provision_code": "5.1",
            "draft_raw_text": (
                "5.1. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг ажлын 3 хоногийн дотор "
                "шийдвэрлэх бөгөөд хариу ирээгүй тохиолдолд зөвшөөрөлгүйгээр үйл ажиллагаа эрхлэхийг зөвшөөрнө."
            ),
            "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "matched_provision_code": "5.2",
            "matched_raw_text": (
                "5.2. Зөвшөөрөлгүйгээр зөвшөөрөлтэй үйл ажиллагаа эрхлэхийг хориглох бөгөөд өргөдлийг "
                "ажлын 10 өдөрт багтаан шийдвэрлэнэ."
            ),
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
            "suggested_draft_revision": (
                "5.1. Зөвшөөрөл олгох хугацаа болон нөхцөлийг Зөвшөөрөл, мэдэгдлийн тухай хуулийн "
                "5.2-д нийцүүлэн мөрдөж, тусгай зөвшөөрөлгүйгээр үйл ажиллагаа эрхлэхийг хориглоно."
            ),
        },
        {
            "overlap_type": "TERM_CONFLICT",
            "draft_provision_code": "2.1.1",
            "draft_raw_text": '2.1.1. "төсөл" гэж зөвхөн улсын төсвийн барилгын ажлыг ойлгоно.',
            "matched_act_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "matched_provision_code": "3.1.1",
            "matched_raw_text": '3.1.1. "төсөл" гэж шинээр байгуулах үйлдвэр, уул уурхайн үйл ажиллагааг хэлнэ.',
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=8665",
            "term_match": "төсөл",
            "suggested_draft_revision": "",
        },
        {
            "overlap_type": "EXACT_DUPLICATE",
            "draft_provision_code": "3.1",
            "draft_raw_text": "3.1. Төсөл хэрэгжүүлэгч байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            "matched_act_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "matched_provision_code": "7.1",
            "matched_raw_text": "7.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=8665",
            "suggested_draft_revision": "",
        },
        {
            "overlap_type": "MANDATE_OVERLAP",
            "draft_provision_code": "4.1",
            "draft_raw_text": (
                "4.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага байгаль орчны "
                "улсын хяналтыг дангаар эрхэлнэ."
            ),
            "matched_act_title": "Байгаль орчныг хамгаалах тухай хууль",
            "matched_provision_code": "15.1",
            "matched_raw_text": (
                "15.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь байгаль "
                "орчны улсын хяналтыг хэрэгжүүлнэ."
            ),
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=8935",
            "suggested_draft_revision": "",
        },
        {
            "overlap_type": "NO_OVERLAP",
            "draft_provision_code": "6.1",
            "draft_raw_text": "6.1. Сайн дурын тайлан нийтэлж болно.",
            "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "matched_provision_code": "1.1",
            "matched_raw_text": "1.1. Энэ хуулийн зорилт...",
        },
    ]

    gaps = [
        LegalGapFinding(
            gap_type="MISSING_LIABILITY",
            severity="HIGH",
            title="Хариуцлагын зүйл дутуу",
            description="Хариуцлага тусгаагүй.",
            missing_element="Хариуцлагын зүйл",
            recommendation="Хариуцлагын зүйл нэмэх.",
            legal_basis="Хууль тогтоомжийн тухай хуулийн 28.3",
            disclaimer=PRELIMINARY_DISCLAIMER_MN,
            verbatim_source_text="5.1. Эрх бүхий байгууллага...",
            source_url=KHTTKH_SOURCE_URL,
        )
    ]

    generator = ZZSCompanionGenerator()
    proposals = generator.generate(
        draft_title="Ногоон үйлдвэрлэлийн тухай хуулийн төсөл",
        findings=findings,
        gaps=gaps,
    )

    draft_zzs = [p for p in proposals if p.proposal_type == "DRAFT_ZZS"]
    companions = [p for p in proposals if p.proposal_type == "COMPANION_AMENDMENT"]

    # 4 overlap findings + 1 gap -> 5 DRAFT_ZZS; NORM_CONTRADICTION + TERM_CONFLICT + MANDATE_OVERLAP -> 3 COMPANION_AMENDMENT
    assert len(draft_zzs) == 5
    assert len(companions) == 3

    norm_zzs = next(p for p in draft_zzs if p.target_article_code == "5.1")
    assert "Төслийн 5 дугаар зүйлийн 5.1 дэх хэсгийг" in norm_zzs.amendment_wording
    assert "гэж өөрчлөн найруулах" in norm_zzs.amendment_wording
    assert norm_zzs.target_source_url == "https://legalinfo.mn/mn/detail?lawId=16530780109311"
    assert "ажлын 10 өдөрт" in norm_zzs.verbatim_active_text
    assert "Хууль тогтоомжийн тухай хуулийн" in norm_zzs.legal_justification

    term_zzs = next(p for p in draft_zzs if p.target_article_code == "2.1.1")
    assert "Төслийн 2 дугаар зүйлийн 2.1 дэх хэсгийн 2.1.1 дэх заалтыг" in term_zzs.amendment_wording
    assert "гэж өөрчлөн найруулах" in term_zzs.amendment_wording

    norm_comp = next(p for p in companions if p.target_law_title == "Зөвшөөрөл, мэдэгдлийн тухай хууль")
    assert "Зөвшөөрөл, мэдэгдлийн тухай хуульд нэмэлт, өөрчлөлт оруулах тухай хуулийн төслийн" in norm_comp.amendment_wording
    assert "дагаж мөрдөнө" in norm_comp.amendment_wording
    assert "Хууль тогтоомжийн тухай хуулийн 16 дугаар зүйлийн 16.3" in norm_comp.legal_justification

    for prop in proposals:
        _assert_mandatory_audit_metadata(prop)
        assert prop.draft_conflict_excerpt.strip() != ""
        assert "6.1" not in prop.target_article_code
