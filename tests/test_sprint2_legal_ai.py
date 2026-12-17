"""Cost-free Sprint 2 tests for LegalGapDetector, KnowledgeGraphAnalyzer, and ZZSCompanionGenerator."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    LegalGapDetector,
    LegalGapFinding,
    is_amendment_bill,
    resolve_verified_legalinfo_url,
)
from ai.kg_analyzer import (
    MONGOLIAN_STATE_ORGANS,
    KGOverlapInsight,
    KnowledgeGraphAnalyzer,
    LegislativeKGAnalyzer,
    extract_act_kg_entities_and_edges,
)
from ai.zzs_generator import (
    CompanionAmendmentProposal,
    ZZSCompanionGenerator,
    format_companion_bill_prefix,
    format_provision_accusative,
)
from llm_overlap_auditor import LegislativeOverlapAuditor
from mn_legal_overlap_mvp import CandidateOverlap, MongolianLegalParser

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
    assert "Байгаль орчин, уур амьсгалын өөрчлөлтийн яам" in agencies
    assert "Монгол Улсын Засгийн газар" in agencies
    assert "Засаг дарга" in agencies

    # Ensure unrelated tax law did not falsely collide with education/permit/environment mandates
    for col in collisions:
        assert "Татварын ерөнхий хууль" not in col.involved_laws
        _assert_mandatory_audit_metadata(col)
        assert "ASSIGNS_MANDATE_TO" in col.path_description

        # Structured graph: draft -> agency <- active laws, all with provision codes
        graph = col.to_dict()["graph"]
        kinds = {n["id"]: n["kind"] for n in graph["nodes"]}
        labels = {n["id"]: n["label"] for n in graph["nodes"]}
        assert list(kinds.values()).count("draft") == 1
        assert list(kinds.values()).count("agency") == 1
        assert list(kinds.values()).count("active") == len(col.involved_laws) - 1
        agency_id = next(i for i, k in kinds.items() if k == "agency")
        assert labels[agency_id] == col.agency_name
        assert len(graph["edges"]) == len(col.involved_laws)
        for edge in graph["edges"]:
            assert edge["target"] == agency_id
            assert edge["relation"] == "ASSIGNS_MANDATE_TO"
            assert edge["provision_code"]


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

    # Structured graph: draft -> hub, downstream laws point at the law they reference
    graph = permit_cascade.to_dict()["graph"]
    by_label = {n["label"]: n for n in graph["nodes"]}
    assert len(by_label) == len(graph["nodes"])  # deduped by title
    draft_id = by_label["Хөрөнгө оруулалтын зөвшөөрлийн тухай хуулийн төсөл"]["id"]
    hub_id = by_label["Зөвшөөрөл, мэдэгдлийн тухай хууль"]["id"]
    eia_id = by_label["Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль"]["id"]
    forest_id = by_label["Ойн тухай хууль"]["id"]
    assert by_label["Зөвшөөрөл, мэдэгдлийн тухай хууль"]["kind"] == "hub"
    edges = {(e["source"], e["target"]): e for e in graph["edges"]}
    assert edges[(draft_id, hub_id)]["relation"] == "ALTERS_OR_CONTRADICTS"
    assert edges[(eia_id, hub_id)] == {
        "source": eia_id,
        "target": hub_id,
        "relation": "REFERENCES_LAW",
        "provision_code": "7.1",
    }
    assert edges[(forest_id, eia_id)]["provision_code"] == "12.1"
    assert len(graph["edges"]) == len(edges)  # no duplicate edges from cumulative BFS chains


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


# ---------------------------------------------------------------------------
# 4. Workstream 3B Tests: Amendment Bills, Verified URLs, Canonical KG, 2-Tier LLM
# ---------------------------------------------------------------------------


def test_gap_detector_amendment_bill_suppresses_standalone_gaps():
    parser = MongolianLegalParser()
    amendment_text = (
        "1 дүгээр зүйл. Татварын ерөнхий хуулийн 12 дугаар зүйлийн 12.1 дэх хэсгийг дор дурдсанаар өөрчлөн найруулсугай:\n"
        "12.1. Татвар төлөгч нь Зөрчлийн тухай хуульд зааснаас гадна тайланг цахимаар хүргүүлнэ.\n"
        "2 дугаар зүйл. Татварын ерөнхий хуульд шинээр зөвшөөрөл олгох заалт нэмсүгэй."
    )
    parsed = parser.parse(
        amendment_text,
        "Татварын ерөнхий хуульд нэмэлт, өөрчлөлт оруулах тухай хуулийн төсөл",
    )
    assert is_amendment_bill(parsed) is True

    gaps = LegalGapDetector().analyze(parsed, full_text=amendment_text)
    gap_types = {g.gap_type for g in gaps}
    assert "MISSING_LIABILITY" not in gap_types
    assert "MISSING_IMPLEMENTING_AGENCY" not in gap_types
    assert "MISSING_RULEMAKING_AUTHORITY" not in gap_types
    assert "MISSING_TRANSITIONAL_EFFECTIVE" in gap_types
    assert "MISSING_COMPANION_AMENDMENT" in gap_types


def test_resolve_verified_legalinfo_url_returns_empty_for_unknown_law():
    assert resolve_verified_legalinfo_url("Огт байхгүй хууль") == ""
    assert resolve_verified_legalinfo_url("") == ""
    assert (
        resolve_verified_legalinfo_url("Байгаль орчныг хамгаалах тухай хууль")
        == "https://legalinfo.mn/mn/detail?lawId=8935"
    )
    assert resolve_verified_legalinfo_url(law_id="998877") == "https://legalinfo.mn/mn/detail?lawId=998877"


def test_kg_canonical_organs_preloaded_db_graph_and_no_ministry_false_collision():
    assert "Монголбанк" in MONGOLIAN_STATE_ORGANS
    assert "Санхүүгийн зохицуулах хороо" in MONGOLIAN_STATE_ORGANS
    assert "Сангийн яам" in MONGOLIAN_STATE_ORGANS
    assert LegislativeKGAnalyzer is KnowledgeGraphAnalyzer

    parser = MongolianLegalParser()
    draft_text = (
        "3 дугаар зүйл. Санхүүгийн зохицуулалт\n"
        "3.1. Төв банк нь төлбөрийн системийн тусгай зөвшөөрөл олгох, хяналт тавих бүрэн эрхийг хэрэгжүүлнэ.\n"
        "3.2. СЗХ нь үнэт цаас, даатгалын тусгай зөвшөөрөл болон санхүүгийн хяналтыг хэрэгжүүлнэ.\n"
        "3.3. Сангийн асуудал эрхэлсэн төрийн захиргааны төв байгууллага төсөв, татварын бодлогыг хэрэгжүүлнэ."
    )
    draft_parsed = parser.parse(draft_text, "Төлбөрийн инновацын тухай хуулийн төсөл")

    entities, edges = extract_act_kg_entities_and_edges(draft_parsed)
    organ_names = {e.name for e in entities if e.entity_type == "STATE_ORGAN"}
    assert "Монголбанк" in organ_names
    assert "Санхүүгийн зохицуулах хороо" in organ_names
    assert "Сангийн яам" in organ_names
    assert "Төрийн захиргааны төв байгууллага" not in organ_names
    assert len(edges) >= 3

    # Active DB graph pre-loaded via entities/edges ONLY (no raw provisions!)
    active_acts_db_graph = [
        {
            "title": "Төв банк (Монголбанк)-ны тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=501",
            "provisions": [],
            "entities": [
                {"name": "Төв банк (Монголбанк)-ны тухай хууль", "normalized_name": "төв банк монголбанкны тухай хууль", "entity_type": "LEGISLATIVE_ACT"},
                {"name": "Монголбанк", "normalized_name": "монголбанк", "entity_type": "STATE_ORGAN"},
                {"name": "Зөвшөөрөл, мэдэгдлийн тухай хууль", "normalized_name": "зөвшөөрөл мэдэгдлийн тухай хууль", "entity_type": "REFERENCED_LAW"},
            ],
            "edges": [
                {
                    "source_name": "Төв банк (Монголбанк)-ны тухай хууль",
                    "target_name": "Монголбанк",
                    "relation_type": "ASSIGNS_MANDATE_TO",
                    "domain": "Тусгай зөвшөөрөл, мэдэгдэл",
                    "provision_code": "19.1",
                },
                {
                    "source_name": "Төв банк (Монголбанк)-ны тухай хууль",
                    "target_name": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
                    "relation_type": "REFERENCES",
                    "provision_code": "19.2",
                },
            ],
        },
        {
            "title": "Санхүүгийн зохицуулах хорооны эрх зүйн байдлын тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=502",
            "provisions": [],
            "entities": [
                {"id": "act-frc", "name": "Санхүүгийн зохицуулах хорооны эрх зүйн байдлын тухай хууль", "normalized_name": "санхүүгийн зохицуулах хорооны эрх зүйн байдлын тухай хууль", "entity_type": "LEGISLATIVE_ACT"},
                {"id": "org-frc", "name": "Санхүүгийн зохицуулах хороо", "normalized_name": "санхүүгийн зохицуулах хороо", "entity_type": "STATE_ORGAN"},
            ],
            "edges": [
                {
                    "source_entity_id": "act-frc",
                    "target_entity_id": "org-frc",
                    "relation_type": "ASSIGNS_MANDATE_TO",
                    "domain": "Тусгай зөвшөөрөл, мэдэгдэл",
                    "provision_code": "6.1",
                }
            ],
        },
        {
            "title": "Байгаль орчныг хамгаалах тухай хууль",
            "source_url": "https://legalinfo.mn/mn/detail?lawId=8935",
            "provisions": [
                {
                    "id": "p-env-min",
                    "provision_code": "15.1",
                    "raw_text": "15.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь төсөв, санхүүгийн хяналт хэрэгжүүлнэ.",
                }
            ],
        },
    ]

    insights = LegislativeKGAnalyzer().analyze(draft_parsed, active_acts_db_graph)
    collisions = [ins for ins in insights if ins.insight_type == "MANDATE_COLLISION"]
    collided_agencies = {c.agency_name for c in collisions}

    assert "Монголбанк" in collided_agencies
    assert "Санхүүгийн зохицуулах хороо" in collided_agencies
    # Сангийн яам and Байгаль орчин, уур амьсгалын өөрчлөлтийн яам must NOT falsely collide
    assert "Сангийн яам" not in collided_agencies
    assert "Байгаль орчин, уур амьсгалын өөрчлөлтийн яам" not in collided_agencies
    for c in collisions:
        assert "Байгаль орчныг хамгаалах тухай хууль" not in c.involved_laws


@pytest.mark.asyncio
async def test_auditor_detailed_loud_fallback_and_two_tier_routing(caplog: pytest.LogCaptureFixture):
    cand = CandidateOverlap(
        draft_provision_id="d1",
        draft_provision_code="5.1",
        draft_raw_text="5.1. Төлбөрийн үйлчилгээг тусгай зөвшөөрөлгүйгээр эрхлэхийг зөвшөөрнө.",
        draft_contextual_text="5.1. Төлбөрийн үйлчилгээг тусгай зөвшөөрөлгүйгээр эрхлэхийг зөвшөөрнө.",
        draft_article_title="Зөвшөөрөл",
        matched_act_id="a1",
        matched_act_title="Зөвшөөрөл, мэдэгдлийн тухай хууль",
        matched_provision_id="m1",
        matched_provision_code="5.2",
        matched_raw_text="5.2. Зөвшөөрөлгүйгээр зөвшөөрөлтэй үйл ажиллагаа эрхлэхийг хориглоно.",
        matched_contextual_text="5.2. Зөвшөөрөлгүйгээр зөвшөөрөлтэй үйл ажиллагаа эрхлэхийг хориглоно.",
        matched_article_title="Хориглолт",
        cosine_similarity=0.88,
        lexical_similarity=0.62,
        combined_score=0.88,
    )

    # 1. Loud fallback when OpenRouter client fails
    auditor_fail = LegislativeOverlapAuditor(api_key="test-key", ai_mode="cloud")
    failing_create = AsyncMock(side_effect=RuntimeError("OpenRouter 503 upstream failure"))
    auditor_fail.client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=failing_create))))

    with caplog.at_level("WARNING"):
        result, engine, warn = await auditor_fail.audit_pair_detailed(cand, use_llm=True)

    assert engine == "heuristic_fallback"
    assert warn is not None and "OpenRouter 503" in warn
    assert result.overlap_type == "NORM_CONTRADICTION"
    assert auditor_fail.usage_stats["fallback_count"] == 1
    assert len(auditor_fail.last_warnings) >= 1
    assert any("OpenRouter 503" in rec.message for rec in caplog.records)

    # 2. 2-tier routing: Tier 1 (fast) detects HIGH -> Tier 2 (strong) refines
    auditor_2tier = LegislativeOverlapAuditor(
        api_key="test-key",
        ai_mode="cloud",
        fast_model="google/gemini-2.5-flash-lite",
        model="qwen/qwen-2.5-72b-instruct",
        use_two_tier=True,
    )
    tier_calls: list[str] = []

    async def fake_create(**kwargs):
        tier_calls.append(kwargs["model"])
        if kwargs["model"] == "google/gemini-2.5-flash-lite":
            payload = (
                '```json\n{"overlap_type": "NORM_CONTRADICTION", "severity": "HIGH", '
                '"confidence": 0.88, "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хууль, 5.2", '
                '"legal_reasoning": "Tier-1 дүгнэлт.", "suggested_draft_revision": "5.1. Зөвшөөрлийн тухай хуулиар зохицуулна."}\n```'
            )
        else:
            payload = (
                '{"overlap_type": "NORM_CONTRADICTION", "severity": "HIGH", '
                '"confidence": 0.95, "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хууль, 5.2", '
                '"legal_reasoning": "Tier-2 нарийвчилсан дүгнэлт (ХТтХ 29).", '
                '"suggested_draft_revision": "5.1. Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.2-т нийцүүлэн мөрдөнө."}'
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        )

    auditor_2tier.client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))))
    res2, eng2, warn2 = await auditor_2tier.audit_pair_detailed(cand, use_llm=True)

    assert eng2 == "llm"
    assert warn2 is None
    assert tier_calls == ["google/gemini-2.5-flash-lite", "qwen/qwen-2.5-72b-instruct"]
    assert res2.confidence == 0.95
    assert auditor_2tier.usage_stats["tier1_calls"] == 1
    assert auditor_2tier.usage_stats["tier2_calls"] == 1
    assert auditor_2tier.usage_stats["prompt_tokens"] == 200
    assert auditor_2tier.usage_stats["completion_tokens"] == 100


@pytest.mark.asyncio
async def test_gap_detector_and_zzs_async_llm_paths():
    parser = MongolianLegalParser()
    parsed = parser.parse(
        "1 дүгээр зүйл. Зорилт\n1.1. Эрх бүхий байгууллага тусгай зөвшөөрөл олгоно.",
        "Туршилтын шинэ хуулийн төсөл",
    )
    auditor = LegislativeOverlapAuditor(api_key="test-key", ai_mode="cloud")

    async def fake_gap_and_zzs_create(**kwargs):
        user_msg = kwargs["messages"][1]["content"]
        if "Шалгах цоорхойн жагсаалт" in user_msg:
            content = '{"gaps": [{"gap_type": "MISSING_LIABILITY", "is_valid": true, "severity": "HIGH", "description": "Шинэчилсэн тайлбар"}]}'
        else:
            content = (
                '{"proposals": [{"index": 0, "provision_reference": "5.1", '
                '"redraft_proposal": "Төслийн 5.1-ийг Зөвшөөрөл, мэдэгдлийн тухай хуульд нийцүүлэх.", '
                '"rationale": "ХТтХ 29, 30 дугаар зүйл."}]}'
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=25),
        )

    auditor.client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_gap_and_zzs_create))))

    gap_dicts, gap_warnings = await LegalGapDetector().analyze_with_llm(parsed, auditor=auditor, max_items=5)
    assert gap_warnings == []
    assert any(g["description"] == "Шинэчилсэн тайлбар" for g in gap_dicts)

    findings = [
        {
            "overlap_type": "NORM_CONTRADICTION",
            "severity": "HIGH",
            "draft_provision_code": "5.1",
            "draft_raw_text": "5.1. Зөвшөөрөлгүй ажиллана.",
            "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "matched_provision_code": "5.2",
            "matched_raw_text": "5.2. Зөвшөөрөлгүй ажиллахыг хориглоно.",
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
        }
    ]
    bundle, zzs_warnings = await ZZSCompanionGenerator().generate_with_llm(
        draft_title="Туршилтын шинэ хуулийн төсөл",
        findings=findings,
        gap_findings=gap_dicts,
        kg_insights=[],
        auditor=auditor,
        max_proposals=6,
    )
    assert zzs_warnings == []
    assert bundle["engine"] == "llm"
    assert len(bundle["proposals"]) >= 1
    assert "Зөвшөөрөл, мэдэгдлийн тухай хуульд нийцүүлэх" in bundle["proposals"][0]["redraft_proposal"]


def test_kg_analyzer_scales_fast_on_large_active_graph() -> None:
    parser = MongolianLegalParser()
    draft_parsed = parser.parse(
        "1 дүгээр зүйл. Зорилт\n"
        "1.1. Байгаль орчин, уур амьсгалын өөрчлөлтийн яам нь байгаль орчны үнэлгээ, тусгай зөвшөөрлийн хяналтыг хэрэгжүүлнэ.",
        "Байгаль орчны хяналтын туршилтын хуулийн төсөл",
    )
    active_graph: list[dict[str, Any]] = []
    for idx in range(750):
        title = f"Салбарын зохицуулалт {idx} тухай хууль"
        provisions = [
            {
                "id": f"p-{idx}-{j}",
                "provision_code": f"{j + 1}.1",
                "article_number": str(j + 1),
                "article_title": "Төрийн байгууллагын бүрэн эрх",
                "raw_text": (
                    f"{j + 1}.1. Засгийн газар болон Сангийн яам нь энэ хуулийн хэрэгжилтийг хангана."
                    if idx % 5 != 0
                    else f"{j + 1}.1. Байгаль орчин, уур амьсгалын өөрчлөлтийн яам нь байгаль орчны хяналтыг хэрэгжүүлнэ."
                ),
            }
            for j in range(10)
        ]
        active_graph.append(
            {
                "id": f"act-{idx}",
                "title": title,
                "source_url": f"https://legalinfo.mn/mn/detail?lawId={10000 + idx}",
                "provisions": provisions,
                "entities": [],
                "edges": [],
                "definitions": [],
            }
        )

    analyzer = KnowledgeGraphAnalyzer()
    t0 = time.perf_counter()
    insights = analyzer.analyze(draft_parsed, active_graph, [])
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"KG analyze took too long on 750 acts (7500 provs): {elapsed:.2f}s"
    assert len(insights) >= 1


@pytest.mark.asyncio
async def test_zzs_generator_chunks_large_proposal_list_and_salvages_truncated_json() -> None:
    from ai.zzs_generator import _parse_zzs_proposals_json

    truncated = (
        '{"proposals": ['
        '{"index": 0, "provision_reference": "1.1", "redraft_proposal": "Эхний бүрэн санал.", "rationale": "Үндэслэл 1."},'
        '{"index": 1, "provision_reference": "2.1", "redraft_proposal": "Хоёр дахь бүрэн санал.", "rationale": "Үндэслэл 2."},'
        '{"index": 2, "provision_reference": "3.1", "redraft_proposal": "Дутуу тасарсан текст'
    )
    salvaged = _parse_zzs_proposals_json(truncated)
    assert len(salvaged) == 2
    assert salvaged[0]["redraft_proposal"] == "Эхний бүрэн санал."
    assert salvaged[1]["index"] == 1

    # Verify chunking across >= 7 proposals sends <= 3 items per LLM call and returns zero warnings
    findings = [
        {
            "overlap_type": "NORM_CONTRADICTION",
            "severity": "MEDIUM",
            "draft_provision_code": f"{i + 1}.1",
            "draft_raw_text": f"{i + 1}.1. Зөрчилтэй заалт {i + 1}.",
            "matched_act_title": f"Туршилтын хууль {i + 1}",
            "matched_provision_code": "5.2",
            "matched_raw_text": "5.2. Хүчин төгөлдөр заалт.",
            "matched_source_url": f"https://legalinfo.mn/mn/detail?lawId={1000 + i}",
        }
        for i in range(4)
    ]
    batch_sizes: list[int] = []
    auditor = LegislativeOverlapAuditor(api_key="test-key", ai_mode="cloud")

    async def fake_chunk_create(**kwargs):
        req_payload = json.loads(kwargs["messages"][1]["content"])
        batch = req_payload["baseline_proposals"]
        batch_sizes.append(len(batch))
        out = {
            "proposals": [
                {
                    "index": item["index"],
                    "provision_reference": item["provision_reference"],
                    "redraft_proposal": f"LLM санал #{item['index']}: ХТтХ 29-д нийцүүлэх.",
                    "rationale": f"Үндэслэл #{item['index']}",
                }
                for item in batch
            ]
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(out, ensure_ascii=False)))],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=30),
        )

    auditor.client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_chunk_create))))
    bundle, zzs_warnings = await ZZSCompanionGenerator().generate_with_llm(
        draft_title="Олон саналтай хуулийн төсөл",
        findings=findings,
        gap_findings=[],
        kg_insights=[],
        auditor=auditor,
        max_proposals=8,
    )
    assert zzs_warnings == []
    assert bundle["engine"] == "llm"
    assert len(bundle["proposals"]) == 8
    assert all(sz <= 3 for sz in batch_sizes)
    assert len(batch_sizes) == 3  # 8 items -> chunks of 3, 3, 2
    assert bundle["proposals"][7]["redraft_proposal"].startswith("LLM санал #7:")
