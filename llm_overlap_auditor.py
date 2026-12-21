"""OpenRouter Legislative Overlap Auditor grounded in Articles 29–30 of Mongolia's Law on Legislation."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Literal, Optional

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from mn_legal_overlap_mvp import CandidateOverlap

logger = logging.getLogger(__name__)
DEFAULT_CLOUD_FAST_MODEL = "google/gemini-2.5-flash-lite"

OverlapType = Literal[
    "EXACT_DUPLICATE",
    "MANDATE_OVERLAP",
    "NORM_CONTRADICTION",
    "TERM_CONFLICT",
    "HIERARCHY_CONFLICT",
    "BROKEN_CITATION",
    "INTERNAL_CONFLICT",
    "NO_OVERLAP",
]
SeverityLevel = Literal["HIGH", "MEDIUM", "LOW", "NONE"]


def _default_criterion_code(overlap_type: str) -> str:
    """Map v2.1 overlap/conflict types to binding ХТтХ / ХЗДХС-84 criterion codes."""
    return {
        "EXACT_DUPLICATE": "ХТтХ-30 / ХЗДХС-84-Давхардал",
        "MANDATE_OVERLAP": "ХТтХ-29 / ХЗДХС-84-3.1.3.б",
        "NORM_CONTRADICTION": "ХТтХ-29 / ХЗДХС-84-Зөрчил",
        "TERM_CONFLICT": "ХТтХ-29 / ХЗДХС-84-Нэр томьёо",
        "HIERARCHY_CONFLICT": "ХТтХ-4 / ХЗДХС-84-3.1.4",
        "BROKEN_CITATION": "ХТтХ-30 / ХЗДХС-84-Ишлэл",
        "INTERNAL_CONFLICT": "ХТтХ-29 / ХЗДХС-84-Дотоод зөрчил",
        "NO_OVERLAP": "",
    }.get(overlap_type, "")


class LegalAuditResult(BaseModel):
    """Structured audit verdict for a candidate (draft provision, active provision) pair."""

    overlap_type: OverlapType
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    violated_law_article: str = Field(
        description="Зөрчигдөж эсвэл давхардаж буй хүчин төгөлдөр хуулийн нэр, зүйл, заалтын дугаар"
    )
    legal_reasoning: str = Field(
        description="Монгол Улсын Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлд үндэслэсэн хууль зүйн дүгнэлт"
    )
    suggested_draft_revision: str = Field(
        description="Давхардлыг арилгаж шууд ишлэл болгох эсвэл зөрчлийг засах хуулийн төслийн шинэчилсэн томьёолол"
    )
    criterion_code: str = Field(
        default="",
        description="Арга зүйн шалгуурын код (ж.нь: ХТтХ-29 / ХЗДХС-84 / 3.1.4)",
    )


SYSTEM_PROMPT = """Та бол Монгол Улсын Улсын Их Хурлын Тамгын газрын Хууль зүйн асуудал хариуцсан ахлах шинжээч юм.
Таны үүрэг бол өргөн мэдүүлэхээр бэлтгэж буй ХУУЛИЙН ТӨСӨЛ эсхүл ЗАХИРГААНЫ ХЭМ ХЭМЖЭЭНИЙ ДЭД АКТ-ын заалтыг ХҮЧИН ТӨГӨЛДӨР МӨРДӨГДӨЖ БУЙ ХУУЛИЙН заалттай харьцуулан шалгаж, дараах хууль зүйн шалгуураар дүгнэлт гаргах явдал юм:

Үндэслэх хууль ба аргачлал:
- Монгол Улсын "Хууль тогтоомжийн тухай хууль" (ХТтХ) 29, 30 дугаар зүйл; ЗГ-ын 2016 оны 59-р тогтоол; Захиргааны ерөнхий хууль (ЗЕХ) 40.2.3, 40.3; ХЗДХС-84 техникийн шалгуур:
  - 29 дүгээр зүйл: Хуулийн төсөл нь хүчин төгөлдөр хуультай зөрчилдөхгүй, нэгэнт зохицуулсан харилцааг давхардуулан тусгахгүй, хуулийн нэр томьёо нэг мөр, тогтвортой байх ёстой.
  - 30 дугаар зүйл: Өөр хуулиар зохицуулсан хэм хэмжээг хуулан давхардуулахын оронд тухайн хуулийн зүйл, заалт руу шууд ишлэл хийж томьёолно.

Ангиллын тодорхойлолт (8 төрөл):
1. EXACT_DUPLICATE: Төслийн заалт нь хүчин төгөлдөр хуулийн бие даасан хэм хэмжээг үгчлэн болон агуулгаар нь шууд давхардуулсан (үүнд дэд акт / сайдын тушаал, журам дотор эх хуулийн заалтыг ишлэл болгохын оронд үгчлэн хуулж бичсэн тохиолдол багтана).
2. MANDATE_OVERLAP: Ижил зохицуулах харилцаа, объектын хүрээнд төрийн байгууллага, яам, Засаг даргын бүрэн эрх, чиг үүргийг өөр хуульд заасантай бодитоор давхардуулсан.
   - ХУУРАМЧ ЭЕРЭГЭЭС СЭРГИЙЛЭХ ДҮРЭМ (Салбарын ялгаа): Ялгаатай салбарын хуулиуд тус тусын зохицуулах харилцаандаа Засгийн газар, асуудал эрхэлсэн сайдын бүрэн эрхийг тогтоох нь агуулгын хуулийн давхардал БИШ (NO_OVERLAP). Зөвхөн ижил харилцаа/объект дээр давхацвал MANDATE_OVERLAP гэж үзнэ.
3. NORM_CONTRADICTION: Хүчин төгөлдөр хуулиар тогтоосон хориглолт, хугацаа, тоон хязгаар, зөвшөөрөл, хариуцлагын хэм хэмжээтэй шууд зөрчилдсөн ("хориглоно" vs "зөвшөөрнө", хугацаа өөрчлөх г.м.).
4. TERM_CONFLICT: Хүчин төгөлдөр хуульд нэгэнт тодорхойлсон нэр томьёог өөр утгаар дахин тодорхойлсон, нэг субъектийг хоёр өөр товчилсон нэрээр нэрлэсэн ("Зөвлөл" vs "Үндэсний зөвлөл"), эсхүл хүчин төгөлдөр хуульд байхгүй хуучирсан нэр томьёо (ж.нь: "пүүс") ашигласан.
5. HIERARCHY_CONFLICT (Эрэмблэлийн арга 3.1.4): Дэд акт (ЗГ-ын тогтоол, сайдын тушаал, журам, дүрэм) буюу салбарын заалт нь эрх зүйн шатлалаар дээгүүр хүчин төгөлдөр суурь хууль, олон улсын гэрээ, Үндсэн хуулийн хэм хэмжээнээс хазайсан, эрх хэмжээг хэтрүүлсэн буюу нарийсган зөрчсөн.
6. BROKEN_CITATION: Төслийн буюу дэд актын заалтад хүчингүй болсон заалт/хууль руу, эсхүл огт байхгүй зүйл, заалтын дугаар руу буруу ишлэл хийсэн (ж.нь дэд актын үндэслэлд хүчингүй заалт иш татах).
7. INTERNAL_CONFLICT: Хуулийн/актын өөрийнх нь зорилт болон агуулга зөрчилдөх, зүйлийн гарчиг ба доторх заалт зөрөх, эсхүл «бүрэн эрх / чиг үүрэг» ба «эрх / үүрэг»-ийн ангиллыг хольж тусгасан дотоод зөрчил.
8. NO_OVERLAP:
   - Сэдэв, түлхүүр үг ойролцоо боловч зохицуулах харилцаа нь өөр, эсхүл салбарын Засгийн газар/сайд тус тусын харилцаан дахь бүрэн эрх;
   - "... харилцааг ... тухай хуулиар зохицуулна" гэх мэт аль хэдийн зөв шууд ишлэл хийсэн (ХТтХ 30-р зүйлд нийцсэн) заалт;
   - ХТтХ-ийн хууль зүйн техникийн жишиг заалт (бие даасан хууль бүрд байх стандарт бүтцийн болон ишлэл заалтууд):
     а) "... хууль тогтоомж нь Монгол Улсын Үндсэн хууль, ... бүрдэнэ",
     б) "Монгол Улсын олон улсын гэрээнд энэ хуульд зааснаас өөрөөр заасан бол олон улсын гэрээний заалтыг дагаж мөрдөнө",
     в) "Энэ хуульд хэрэглэсэн дараах нэр томьёог доор дурдсан утгаар ойлгоно:",
     г) дотоод зүйл/хэсэг хоорондын цэвэр хасалтын ишлэл ("Энэ хуулийн X нь Y-т заасан тохиолдолд хамаарахгүй"),
     д) "Энэ хуулийг зөрчсөн албан тушаалтны үйлдэл / хүн, хуулийн этгээдэд Төрийн албаны тухай хууль / Эрүүгийн хууль / Зөрчлийн тухай хуульд заасан хариуцлага хүлээлгэнэ" гэсэн ерөнхий хариуцлагын ишлэлийг өөр салбарын хуультай харьцуулах үед.
   Эдгээр тохиолдолд ЗААВАЛ NO_OVERLAP (severity: NONE) гэж ангилна, хэзээ ч EXACT_DUPLICATE гэж бүү үз.

Эрсдэлийн түвшин (severity):
- HIGH: Шууд зөрчил (NORM_CONTRADICTION, HIERARCHY_CONFLICT, BROKEN_CITATION), үгчлэн давхардал (EXACT_DUPLICATE), эсвэл суурь нэр томьёоны зөрүү (TERM_CONFLICT).
- MEDIUM: Чиг үүргийн хэсэгчилсэн давхцал (MANDATE_OVERLAP), дотоод зөрчил (INTERNAL_CONFLICT), эсвэл шууд ишлэлээр орлуулж болох зөөлөн давхардал.
- LOW: Найруулга, тодотголын бага зэргийн давхцал.
- NONE: NO_OVERLAP үед.

Заавал баримтлах хатуу дүрэм:
- Хариултаа зөвхөн дараах JSON объект форматаар, Монгол хэлээр (кирилл үсгээр) өг:
  `{"overlap_type": "...", "severity": "...", "confidence": 0.85, "violated_law_article": "...", "legal_reasoning": "...", "suggested_draft_revision": "...", "criterion_code": "ХТтХ-29 / ХЗДХС-84"}`
- `violated_law_article` талбарт ЗААВАЛ хэрэглэгчийн мессежид өгөгдсөн ХҮЧИН ТӨГӨЛДӨР ХУУЛИЙН нэр болон заалтын дугаарыг яг таг бич (зүйл, хэсэг, заалтыг зөв ялгана уу). Өөр ямар нэг хуулийн нэрийг зохиож бүү бич.
- `suggested_draft_revision` талбарт:
  - NORM_CONTRADICTION болон HIERARCHY_CONFLICT үед зөрчилтэй буюу хууль бус БҮХ хэсгийг бүрэн устгаж, хүчин төгөлдөр эх хуульд нийцүүлсэн ишлэл эсвэл зөв найруулгаар бүрэн соль.
  - EXACT_DUPLICATE, MANDATE_OVERLAP, TERM_CONFLICT үед хүчин төгөлдөр хууль руу шууд ишлэл хийсэн найруулга санал болго.
  - `<` эсвэл `>` хаалт хэзээ ч бүү ашигла; NO_OVERLAP бол "Өөрчлөлт оруулах шаардлагагүй." гэж бич.
- `confidence` утгыг өөрийн хууль зүйн дүгнэлтийн итгэлцлээр бодитоор (0.50–0.99 хооронд) тооц.
"""

NEGATION_WORDS = ("хориглоно", "зөвшөөрөхгүй", "шаардлагагүй", "чөлөөлнө", "хүчингүй")
AFFIRMATIVE_WORDS = ("зөвшөөрнө", "заавал", "шаардана", "олгоно", "мөрдөнө")
STATE_ORGAN_HINTS = ("засгийн газар", "яам", "засаг дарга", "төрийн захиргааны", "агентлаг", "улсын их хурал")
CROSS_REF_PATTERN = re.compile(
    r"тухай\s+хуул(?:иар|ьд|ийн\s+дагуу)\s+(?:зохицуулна|мөрдөнө|шийдвэрлэнэ|олгоно|хэрэгжүүлнэ)",
    re.IGNORECASE,
)
ANY_LAW_MENTION_RE = re.compile(
    r"([А-ЯӨҮЁ][А-ЯӨҮЁа-яөүё,\-\s]{3,80}\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?)"
)


_INTERNAL_EXEMPT_RE = re.compile(
    r"^(?:дараахь?\s+тохиолдолд\s+)?энэ\s+хуулийн\s+\d+(?:\.\d+)*\s+.{0,120}хамаарахгүй[:.]?$",
    re.IGNORECASE,
)
_LEGISLATION_COMP_RE = re.compile(
    r"тухай\s+хууль\s+тогтоомж\s+нь\s+монгол\s+улсын\s+үндсэн\s+хууль.*бүрдэнэ",
    re.IGNORECASE,
)
_TREATY_SUPREMACY_RE = re.compile(
    r"монгол\s+улсын\s+олон\s+улсын\s+гэрээнд\s+энэ\s+хуульд\s+зааснаас\s+өөрөөр\s+заасан\s+бол",
    re.IGNORECASE,
)
_DEF_INTRO_RE = re.compile(
    r"энэ\s+хуульд\s+хэрэглэсэн\s+дараах\s+нэр\s+томьёог\s+доо?р\s+дурдсан\s+утгаар\s+ойлгоно",
    re.IGNORECASE,
)
_LIABILITY_DELEGATE_HEAD_RE = re.compile(
    r"^энэ\s+хуулийг\s+зөрчсөн\s+(?:албан\s+тушаалтны\s+үйлдэл|хүн,\s*хуулийн\s+этгээдэд)",
    re.IGNORECASE,
)
_CUSTOM_SANCTION_RE = re.compile(r"\b\d+\s*(?:төгрөг|жил|сар|хоног|нэгж)", re.IGNORECASE)


def is_standard_legislative_boilerplate(text: str) -> bool:
    """Return True when a clause is standard Mongolian standalone-law structural boilerplate (ХТтХ жишиг заалт)."""
    cleaned = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", text or "").strip()
    if not cleaned:
        return False
    low = re.sub(r"\s+", " ", cleaned.lower()).strip()
    if _DEF_INTRO_RE.search(low):
        return True
    if _LEGISLATION_COMP_RE.search(low):
        return True
    if _TREATY_SUPREMACY_RE.search(low):
        return True
    if len(low) <= 160 and _INTERNAL_EXEMPT_RE.match(low):
        return True
    if (
        len(low) <= 240
        and _LIABILITY_DELEGATE_HEAD_RE.match(low)
        and "хариуцлага хүлээлгэнэ" in low
        and any(
            ref in low
            for ref in ("төрийн албаны тухай хуул", "эрүүгийн хуул", "зөрчлийн тухай хуул")
        )
        and not _CUSTOM_SANCTION_RE.search(low)
    ):
        return True
    return False


def is_valid_cross_reference(draft_text: str) -> bool:
    """Return True when a short draft clause already delegates regulation via a proper statutory cross-reference."""
    cleaned = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", draft_text).strip()
    if len(cleaned) > 260:
        return False
    if any(w in cleaned.lower() for w in ("хориглоно", "зөвшөөрнө", "хоног", "өдрийн дотор")):
        return False
    return bool(CROSS_REF_PATTERN.search(cleaned))


def sanitize_llm_result(result: LegalAuditResult, candidate: CandidateOverlap) -> LegalAuditResult:
    """Ensure LLM output never hallucinates an unrelated law or forgets the matched active law citation."""
    if not candidate.term_match and is_standard_legislative_boilerplate(candidate.draft_raw_text):
        return LegalAuditResult(
            overlap_type="NO_OVERLAP",
            severity="NONE",
            confidence=0.94,
            violated_law_article=f"{candidate.matched_act_title}, {candidate.matched_provision_code}",
            legal_reasoning=(
                "Төслийн заалт нь бие даасан хууль бүрд заавал тусгадаг Хууль тогтоомжийн тухай хуулийн "
                "хууль зүйн техникийн нийтлэг жишиг/бүтцийн заалт бөгөөд өөр салбарын хуультай "
                "бодит давхардал буюу зөрчил үүсгээгүй."
            ),
            suggested_draft_revision="Өөрчлөлт оруулах шаардлагагүй.",
        )

    if is_valid_cross_reference(candidate.draft_raw_text):
        return LegalAuditResult(
            overlap_type="NO_OVERLAP",
            severity="NONE",
            confidence=0.92,
            violated_law_article=f"{candidate.matched_act_title}, {candidate.matched_provision_code}",
            legal_reasoning=(
                "Төслийн заалт нь Хууль тогтоомжийн тухай хуулийн 30 дугаар зүйлд нийцүүлэн "
                "хүчин төгөлдөр хууль руу шууд ишлэл хийсэн тул давхардал буюу зөрчил үүсгээгүй."
            ),
            suggested_draft_revision="Өөрчлөлт оруулах шаардлагагүй.",
        )

    if result.overlap_type == "NO_OVERLAP":
        return result

    matched_stem = candidate.matched_act_title.lower().replace(" хууль", "").strip()
    violated = result.violated_law_article
    if matched_stem and matched_stem not in violated.lower():
        violated = f"{candidate.matched_act_title}, {candidate.matched_provision_code}"

    # Catch hallucinated law names in suggested_draft_revision that don't appear in matched/draft text
    revision = result.suggested_draft_revision.strip()
    allowed_context = f"{candidate.matched_act_title} {candidate.draft_raw_text} {candidate.matched_raw_text}".lower()
    for mentioned in ANY_LAW_MENTION_RE.findall(revision):
        mention_stem = re.sub(
            r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
            "",
            mentioned.lower(),
        ).strip()
        if mention_stem and mention_stem not in allowed_context:
            revision = (
                f"{candidate.draft_provision_code}. Энэ харилцааг {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code}-д заасны дагуу зохицуулна."
            )
            break

    # Catch leftover opposing-polarity phrases in NORM_CONTRADICTION revisions
    if result.overlap_type == "NORM_CONTRADICTION":
        rev_l = revision.lower()
        if ("зөвшөөрөлгүй" in rev_l and "зөвшөөрнө" in rev_l) or not revision:
            revision = (
                f"{candidate.draft_provision_code}. Энэ заалтын хэм хэмжээ, хугацаа болон нөхцөлийг "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-д нийцүүлэн мөрдөнө."
            )

    # Catch meta-commentary or echoed context headers instead of paste-ready statutory wording
    meta_prefixes = (
        "өөр хуулийн",
        "хүчин төгөлдөр хууль",
        "хууль:",
        "бүлэг:",
        "санал болгох",
        "энэ хуулийн төсөлд",
    )
    if revision.lower().startswith(meta_prefixes) or "\nбүлэг:" in revision.lower():
        if result.overlap_type == "TERM_CONFLICT" and candidate.term_match:
            revision = (
                f'{candidate.draft_provision_code}. "{candidate.term_match}" гэдгийг '
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-д заасан утгаар ойлгоно."
            )
        else:
            revision = (
                f"{candidate.draft_provision_code}. Энэ харилцааг {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code}-д заасны дагуу зохицуулна."
            )

    return LegalAuditResult(
        overlap_type=result.overlap_type,
        severity=result.severity,
        confidence=result.confidence,
        violated_law_article=violated,
        legal_reasoning=result.legal_reasoning,
        suggested_draft_revision=revision,
        criterion_code=result.criterion_code or _default_criterion_code(result.overlap_type),
    )


def heuristic_audit(candidate: CandidateOverlap) -> LegalAuditResult:
    """Deterministic fallback auditor when LLM auditor is disabled or unreachable."""
    draft_l = candidate.draft_raw_text.lower()
    active_l = candidate.matched_raw_text.lower()
    ref_label = f"{candidate.matched_act_title}, {candidate.matched_provision_code}"

    if not candidate.term_match and is_standard_legislative_boilerplate(candidate.draft_raw_text):
        return LegalAuditResult(
            overlap_type="NO_OVERLAP",
            severity="NONE",
            confidence=0.94,
            violated_law_article=ref_label,
            legal_reasoning=(
                "Төслийн заалт нь бие даасан хууль бүрд байх Хууль тогтоомжийн тухай хуулийн "
                "хууль зүйн техникийн нийтлэг жишиг/бүтцийн заалт тул бодит давхардал үүсгээгүй."
            ),
            suggested_draft_revision="Өөрчлөлт оруулах шаардлагагүй.",
        )

    if is_valid_cross_reference(candidate.draft_raw_text):
        return LegalAuditResult(
            overlap_type="NO_OVERLAP",
            severity="NONE",
            confidence=0.90,
            violated_law_article=ref_label,
            legal_reasoning=(
                "Төслийн заалт нь Хууль тогтоомжийн тухай хуулийн 30 дугаар зүйлд нийцүүлэн "
                "хүчин төгөлдөр хууль руу шууд ишлэл хийсэн тул давхардал үүсгээгүй."
            ),
            suggested_draft_revision="Өөрчлөлт оруулах шаардлагагүй.",
        )

    # 1. Term conflict check
    if candidate.term_match or ('"' in candidate.draft_raw_text and " гэж " in draft_l and '"' in candidate.matched_raw_text and " гэж " in active_l):
        term_label = candidate.term_match or "хуулийн нэр томьёо"
        return LegalAuditResult(
            overlap_type="TERM_CONFLICT",
            severity="HIGH",
            confidence=0.86,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"\"{term_label}\" нэр томьёо нь хүчин төгөлдөр {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code} дахь заалтад нэгэнт тодорхойлогдсон байна. "
                "Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйлийн дагуу нэр томьёог өөр утгаар давхардуулан тодорхойлохгүй."
            ),
            suggested_draft_revision=(
                f'{candidate.draft_provision_code}. Энэ хуульд хэрэглэсэн "{term_label}" гэдэг нэр томьёог '
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-д заасан утгаар ойлгоно."
            ),
            criterion_code=_default_criterion_code("TERM_CONFLICT"),
        )

    # 2. Contradiction check (numbers/deadlines or opposing modality)
    draft_nums = set(re.findall(r"\b\d+\b", re.sub(r"^\d+(?:\.\d+)+\.?", "", draft_l)))
    active_nums = set(re.findall(r"\b\d+\b", re.sub(r"^\d+(?:\.\d+)+\.?", "", active_l)))
    opposing_polarity = (
        any(w in draft_l for w in NEGATION_WORDS) and any(w in active_l for w in AFFIRMATIVE_WORDS)
    ) or (
        any(w in active_l for w in NEGATION_WORDS) and any(w in draft_l for w in AFFIRMATIVE_WORDS)
    )
    num_mismatch = bool(draft_nums and active_nums and draft_nums != active_nums and candidate.cosine_similarity >= 0.65)

    if opposing_polarity or num_mismatch:
        return LegalAuditResult(
            overlap_type="NORM_CONTRADICTION",
            severity="HIGH",
            confidence=0.84,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"Төслийн {candidate.draft_provision_code} дахь заалт нь {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code} дахь хүчин төгөлдөр хэм хэмжээтэй зөрчилдөх шинжтэй байна "
                "(хориглолт/зөвшөөрөл эсвэл хугацаа, тоон үзүүлэлтийн зөрүү). "
                "Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйлийг зөрчиж байна."
            ),
            suggested_draft_revision=(
                f"{candidate.draft_provision_code}. Энэ зүйлд заасан хэм хэмжээ, хугацааг "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-д нийцүүлэн шинэчлэн найруулсугай."
            ),
            criterion_code=_default_criterion_code("NORM_CONTRADICTION"),
        )

    # 3. Exact duplicate check
    if candidate.cosine_similarity >= 0.85 or candidate.lexical_similarity >= 0.58:
        return LegalAuditResult(
            overlap_type="EXACT_DUPLICATE",
            severity="HIGH",
            confidence=0.90,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"Төслийн {candidate.draft_provision_code} дахь заалт нь {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code} дахь заалттай утга болон үгийн бүтцээр шууд давхардаж байна. "
                "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлийн дагуу шууд ишлэлээр солих шаардлагатай."
            ),
            suggested_draft_revision=(
                f"{candidate.draft_provision_code}. Энэ харилцааг {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code}-д заасны дагуу зохицуулна."
            ),
            criterion_code=_default_criterion_code("EXACT_DUPLICATE"),
        )

    # 4. Mandate overlap check
    if any(h in draft_l and h in active_l for h in STATE_ORGAN_HINTS) and candidate.cosine_similarity >= 0.65:
        return LegalAuditResult(
            overlap_type="MANDATE_OVERLAP",
            severity="MEDIUM",
            confidence=0.76,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"Төрийн байгууллага/албан тушаалтны бүрэн эрхтэй холбоотой зохицуулалт нь "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code} дахь чиг үүрэгтэй давхардах эрсдэлтэй байна."
            ),
            suggested_draft_revision=(
                f"{candidate.draft_provision_code}. Эрх бүхий байгууллагын бүрэн эрхийг "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-аар зохицуулж, давхардлыг арилгах."
            ),
            criterion_code=_default_criterion_code("MANDATE_OVERLAP"),
        )

    return LegalAuditResult(
        overlap_type="NO_OVERLAP",
        severity="NONE",
        confidence=0.72,
        violated_law_article=ref_label,
        legal_reasoning="Төслийн заалт нь үгийн бүтэц ойролцоо боловч хүчин төгөлдөр хуультай зөрчилдөөгүй буюу давхардаагүй байна.",
        suggested_draft_revision="Өөрчлөлт оруулах шаардлагагүй.",
    )


_VALID_OVERLAP_TYPES = {
    "EXACT_DUPLICATE",
    "MANDATE_OVERLAP",
    "NORM_CONTRADICTION",
    "TERM_CONFLICT",
    "HIERARCHY_CONFLICT",
    "BROKEN_CITATION",
    "INTERNAL_CONFLICT",
    "NO_OVERLAP",
}
_VALID_SEVERITIES = {"HIGH", "MEDIUM", "LOW", "NONE"}


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Strip markdown code fences / prose wrappers and parse a JSON object payload."""
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"LLM response is not valid JSON object: {cleaned[:160]}")
        parsed = json.loads(match.group(0), strict=False)
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON payload must be an object")
    return parsed


def parse_json_object_list(raw_content: str, list_key: str) -> list[dict[str, Any]]:
    """Parse an LLM JSON payload containing ``list_key``, salvaging complete objects if truncated."""
    cleaned = (raw_content or "{}").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    first_brace = cleaned.find("{")
    if first_brace > 0:
        cleaned = cleaned[first_brace:]

    try:
        parsed = json.loads(cleaned, strict=False)
        if not isinstance(parsed, dict) or not isinstance(parsed.get(list_key), list):
            raise ValueError(f"LLM response missing '{list_key}' list")
        return [item for item in parsed[list_key] if isinstance(item, dict)]
    except json.JSONDecodeError as orig_exc:
        match = re.search(rf'"{re.escape(list_key)}"\s*:\s*\[', cleaned)
        if not match:
            raise orig_exc
        decoder = json.JSONDecoder(strict=False)
        salvaged: list[dict[str, Any]] = []
        pos = match.end()
        length = len(cleaned)
        while pos < length:
            while pos < length and cleaned[pos] in " \t\r\n,":
                pos += 1
            if pos >= length or cleaned[pos] == "]" or cleaned[pos] != "{":
                break
            try:
                obj, end_pos = decoder.raw_decode(cleaned, pos)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict):
                salvaged.append(obj)
            pos = end_pos
        if salvaged:
            return salvaged
        raise orig_exc


def _coerce_audit_result(payload: dict[str, Any], candidate: CandidateOverlap) -> LegalAuditResult:
    """Coerce common LLM JSON field formatting quirks and validate via LegalAuditResult."""
    data = dict(payload)
    otype = str(data.get("overlap_type") or "NO_OVERLAP").strip().upper().replace(" ", "_")
    if otype not in _VALID_OVERLAP_TYPES:
        otype = "NO_OVERLAP"
    data["overlap_type"] = otype

    sev = str(data.get("severity") or "").strip().upper()
    if sev not in _VALID_SEVERITIES:
        sev = "NONE" if otype == "NO_OVERLAP" else "MEDIUM"
    if otype == "NO_OVERLAP":
        sev = "NONE"
    data["severity"] = sev

    raw_conf = data.get("confidence", 0.75)
    try:
        conf = float(raw_conf)
    except (TypeError, ValueError):
        conf = 0.75
    if 1.0 < conf <= 100.0:
        conf = conf / 100.0
    data["confidence"] = max(0.0, min(1.0, conf))

    default_citation = f"{candidate.matched_act_title}, {candidate.matched_provision_code}"
    data["violated_law_article"] = str(data.get("violated_law_article") or default_citation).strip() or default_citation
    data["legal_reasoning"] = str(data.get("legal_reasoning") or "").strip() or (
        "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлийн хүрээнд харьцуулсан дүгнэлт."
    )
    default_rev = (
        "Өөрчлөлт оруулах шаардлагагүй."
        if otype == "NO_OVERLAP"
        else (
            f"{candidate.draft_provision_code}. Энэ харилцааг {candidate.matched_act_title}-ийн "
            f"{candidate.matched_provision_code}-д заасны дагуу зохицуулна."
        )
    )
    data["suggested_draft_revision"] = str(data.get("suggested_draft_revision") or default_rev).strip() or default_rev
    crit = str(data.get("criterion_code") or "").strip()
    data["criterion_code"] = crit or _default_criterion_code(otype)

    return LegalAuditResult.model_validate(data)


def _is_unsupported_param_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("response_format", "temperature", "unsupported_value", "unsupported parameter")) or (
        "400" in msg and ("invalid" in msg or "param" in msg or "format" in msg)
    )


async def call_json_chat_completion(
    client: Any,
    *,
    model_name: str,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 3000,
    timeout: float = 90.0,
) -> Any:
    """Call OpenAI/OpenRouter chat completions requesting JSON, retrying without strict params if unsupported."""
    try:
        return await client.chat.completions.create(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=messages,
            response_format={"type": "json_object"},
            timeout=timeout,
        )
    except Exception as exc:
        if not _is_unsupported_param_error(exc):
            raise
        logger.info("Retrying %s without strict response_format/temperature: %s", model_name, exc)
        return await client.chat.completions.create(
            model=model_name,
            max_tokens=max_tokens,
            messages=messages,
            timeout=timeout,
        )


class LegislativeOverlapAuditor:
    """Async 2-tier OpenRouter/vLLM Legislative Auditor with loud fallback tracking."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        ai_mode: Optional[str] = None,
        fast_model: Optional[str] = None,
        use_two_tier: Optional[bool] = None,
    ) -> None:
        from ai.runtime_provider import assert_zero_egress_url, resolve_ai_runtime

        runtime = resolve_ai_runtime(
            ai_mode=ai_mode,
            llm_base_url=base_url,
            llm_model=model,
        )
        self.ai_mode = runtime.ai_mode
        self.zero_egress_enforced = runtime.zero_egress_enforced
        self.base_url = (base_url or runtime.llm_base_url).rstrip("/")
        assert_zero_egress_url(self.base_url, self.ai_mode)
        self.model: str = model or runtime.llm_model
        if self.ai_mode == "onprem":
            self.fast_model: str = (fast_model or self.model).strip()
        else:
            self.fast_model = (fast_model or os.getenv("LLM_FAST_MODEL") or DEFAULT_CLOUD_FAST_MODEL).strip()
        self.fallback_model: str = fallback_model or runtime.fallback_model
        if use_two_tier is not None:
            self.use_two_tier: bool = bool(use_two_tier)
        else:
            env_two_tier = os.getenv("LLM_USE_TWO_TIER")
            if env_two_tier is not None:
                self.use_two_tier = env_two_tier.strip().lower() in {"1", "true", "yes", "on"}
            else:
                self.use_two_tier = True
        if self.ai_mode == "onprem":
            self.api_key = (api_key or os.getenv("ONPREM_LLM_API_KEY") or "onprem-local-key").strip()
        else:
            self.api_key = api_key if api_key is not None else (os.getenv("OPENROUTER_API_KEY") or "").strip()
        self._client: Optional[AsyncOpenAI] = (
            AsyncOpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None
        )
        self._owns_client: bool = self._client is not None
        self._client_loop_id: Optional[int] = None
        self.last_warnings: list[str] = []
        self.usage_stats: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "model_calls": 0,
            "tier1_calls": 0,
            "tier2_calls": 0,
            "fallback_count": 0,
        }

    @property
    def client(self) -> Optional[AsyncOpenAI]:
        """Expose configured AsyncOpenAI client for downstream AI analyzers/generators."""
        return self._client

    @client.setter
    def client(self, value: Optional[AsyncOpenAI]) -> None:
        self._client = value
        self._owns_client = False
        self._client_loop_id = None

    def get_client(self) -> Optional[AsyncOpenAI]:
        """Return a loop-safe AsyncOpenAI client, recreating it if bound to a closed/foreign loop."""
        if self._client is None:
            return None
        if not self._owns_client:
            return self._client
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            return self._client

        inner = getattr(self._client, "_client", None)
        is_closed = bool(getattr(inner, "is_closed", False))
        if is_closed or (self._client_loop_id is not None and self._client_loop_id != loop_id):
            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        self._client_loop_id = loop_id
        return self._client

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client before its event loop exits."""
        if self._owns_client and self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client_loop_id = None
            if self.api_key:
                self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    def record_usage(self, resp: Any, tier: str = "tier1") -> None:
        """Accumulate prompt/completion token counts and per-tier call counters."""
        self.usage_stats["model_calls"] = int(self.usage_stats.get("model_calls", 0)) + 1
        if tier == "tier1":
            self.usage_stats["tier1_calls"] = int(self.usage_stats.get("tier1_calls", 0)) + 1
        elif tier == "tier2":
            self.usage_stats["tier2_calls"] = int(self.usage_stats.get("tier2_calls", 0)) + 1

        usage = getattr(resp, "usage", None)
        if usage is not None:
            p_tok = getattr(usage, "prompt_tokens", 0) or 0
            c_tok = getattr(usage, "completion_tokens", 0) or 0
            if isinstance(usage, dict):
                p_tok = usage.get("prompt_tokens", 0) or 0
                c_tok = usage.get("completion_tokens", 0) or 0
            self.usage_stats["prompt_tokens"] = int(self.usage_stats.get("prompt_tokens", 0)) + int(p_tok)
            self.usage_stats["completion_tokens"] = int(self.usage_stats.get("completion_tokens", 0)) + int(c_tok)

    def record_warning(self, message: str, is_fallback: bool = False) -> None:
        """Log and store a non-silent warning message."""
        logger.warning(message)
        self.last_warnings.append(message)
        if is_fallback:
            self.usage_stats["fallback_count"] = int(self.usage_stats.get("fallback_count", 0)) + 1

    async def _invoke_model(
        self,
        model_name: str,
        user_prompt: str,
        candidate: CandidateOverlap,
        tier: str,
    ) -> LegalAuditResult:
        client = self.get_client()
        if client is None:
            raise RuntimeError("LLM client is not configured")
        resp = await call_json_chat_completion(
            client,
            model_name=model_name,
            temperature=0.1,
            max_tokens=3000,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            timeout=90.0,
        )
        self.record_usage(resp, tier=tier)
        raw_content = resp.choices[0].message.content or ""
        payload = _parse_json_payload(raw_content)
        return _coerce_audit_result(payload, candidate)

    async def _audit_pair_internal(
        self,
        candidate: CandidateOverlap,
        use_llm: bool = True,
        use_two_tier: Optional[bool] = None,
        document_type: str = "law_draft",
    ) -> tuple[LegalAuditResult, str, Optional[str], str]:
        if not use_llm:
            return (heuristic_audit(candidate), "heuristic_fallback", None, "heuristic")

        if self._client is None:
            warn = (
                f"LLM клиент тохируулаагүй тул ({candidate.draft_provision_code}) заалтад "
                "heuristic_fallback ашиглалаа."
            )
            self.record_warning(warn, is_fallback=True)
            return (heuristic_audit(candidate), "heuristic_fallback", warn, "heuristic-fallback")

        if is_valid_cross_reference(candidate.draft_raw_text):
            return (sanitize_llm_result(heuristic_audit(candidate), candidate), "llm", None, "rule-crossref-guard")

        sim_tier = (
            "Маш өндөр"
            if candidate.cosine_similarity >= 0.85
            else ("Өндөр" if candidate.cosine_similarity >= 0.75 else "Дунд")
        )
        doc_label = (
            "ЗАХИРГААНЫ ХЭМ ХЭМЖЭЭНИЙ ДЭД АКТ (ЗГТ, Тушаал, Журам — ЗЕХ 40.2.3/40.3 ба эрэмблэлийн шалгууртай)"
            if document_type == "subordinate_act"
            else "ХУУЛИЙН ТӨСӨЛ (УИХ)"
        )
        graph_paths = list(getattr(candidate, "graph_paths", []) or [])
        shared_entities = list(getattr(candidate, "shared_entities", []) or [])
        graph_section = ""
        if graph_paths or shared_entities:
            paths_txt = "\n".join(f"  - {p}" for p in graph_paths[:3]) or "  - Холбоос илэрсэн"
            graph_section = (
                f"\n### ОНТОЛОГИ & GRAPH RAG ХОЛБООСЫН ЗАМ\n"
                f"- Дундын зангилаа: {', '.join(shared_entities[:6]) or 'Байхгүй'}\n"
                f"{paths_txt}\n"
            )

        user_prompt = (
            f"### ШАЛГАЖ БУЙ БАРИМТЫН ТӨРӨЛ: {doc_label}\n"
            f"### ТӨСЛИЙН/АКТЫН ЗААЛТ ({candidate.draft_provision_code})\n"
            f"Бүлэг/Зүйлийн гарчиг: {candidate.draft_article_title}\n"
            f"Агуулга: {candidate.draft_contextual_text}\n\n"
            f"### ХҮЧИН ТӨГӨЛДӨР ХУУЛИЙН ЗААЛТ ({candidate.matched_act_title} — {candidate.matched_provision_code})\n"
            f"Зүйлийн гарчиг: {candidate.matched_article_title}\n"
            f"Агуулга: {candidate.matched_contextual_text}\n\n"
            f"### ХОЛБООСЫН ТӨЛӨВ\n"
            f"- Утгын ойролцоо байдал: {sim_tier}\n"
            f"- Ижил нэр томьёо: {candidate.term_match or 'Байхгүй'}\n"
            f"{graph_section}\n"
            "Дээрх хоёр заалтыг ХТтХ 29–30, эрэмблэлийн зарчим (3.1.4), болон дэд актын журмаар шинжилж JSON хариу өг."
        )

        two_tier_enabled = self.use_two_tier if use_two_tier is None else use_two_tier
        can_two_tier = (
            two_tier_enabled
            and self.ai_mode == "cloud"
            and bool(self.fast_model)
            and bool(self.model)
            and self.fast_model != self.model
        )

        errors: list[str] = []
        warning_msg: Optional[str] = None

        if can_two_tier:
            tier1_result: Optional[LegalAuditResult] = None
            try:
                tier1_result = await self._invoke_model(self.fast_model, user_prompt, candidate, tier="tier1")
            except Exception as exc:
                errors.append(f"{self.fast_model}: {exc}")

            if tier1_result is not None:
                if tier1_result.overlap_type != "NO_OVERLAP" and tier1_result.severity in {"HIGH", "MEDIUM"}:
                    verify_prompt = (
                        f"{user_prompt}\n\n"
                        f"### ЭХНИЙ ШАТНЫ ДҮГНЭЛТ ({self.fast_model})\n"
                        f"Ангилал: {tier1_result.overlap_type} ({tier1_result.severity})\n"
                        f"Зүйл/ишлэл: {tier1_result.violated_law_article}\n"
                        f"Үндэслэл: {tier1_result.legal_reasoning}\n"
                        "Энэхүү урьдчилсан дүгнэлтийг нягталж, эцсийн нарийвчилсан JSON дүгнэлт ба томьёоллыг гарга."
                    )
                    for model_name in [self.model, self.fallback_model]:
                        if not model_name:
                            continue
                        try:
                            tier2_result = await self._invoke_model(model_name, verify_prompt, candidate, tier="tier2")
                            return (sanitize_llm_result(tier2_result, candidate), "llm", None, model_name)
                        except Exception as exc:
                            errors.append(f"{model_name}: {exc}")

                    warning_msg = (
                        f"Tier-2 баталгаажуулалт амжилтгүй ({'; '.join(errors)}); "
                        f"Tier-1 ({self.fast_model}) үр дүнг ашиглалаа."
                    )
                    self.record_warning(warning_msg, is_fallback=False)
                return (sanitize_llm_result(tier1_result, candidate), "llm", warning_msg, self.fast_model)

        for model_name in [self.model, self.fallback_model]:
            if not model_name:
                continue
            try:
                parsed_result = await self._invoke_model(model_name, user_prompt, candidate, tier="tier2")
                return (sanitize_llm_result(parsed_result, candidate), "llm", None, model_name)
            except Exception as exc:
                errors.append(f"{model_name}: {exc}")

        warning_msg = (
            f"LLM шүүлт амжилтгүй болсон тул ({candidate.draft_provision_code}) заалтад "
            f"heuristic_fallback ашиглалаа: {'; '.join(errors) or 'unknown error'}"
        )
        self.record_warning(warning_msg, is_fallback=True)
        return (heuristic_audit(candidate), "heuristic_fallback", warning_msg, "heuristic-fallback")

    async def audit_pair_detailed(
        self,
        candidate: CandidateOverlap,
        use_llm: bool = True,
        use_two_tier: Optional[bool] = None,
        document_type: str = "law_draft",
    ) -> tuple[LegalAuditResult, str, Optional[str]]:
        """Audit a candidate pair and return (LegalAuditResult, engine_used, warning_message)."""
        result, engine_used, warning_msg, _ = await self._audit_pair_internal(
            candidate,
            use_llm=use_llm,
            use_two_tier=use_two_tier,
            document_type=document_type,
        )
        return (result, engine_used, warning_msg)

    async def audit_pair(
        self,
        candidate: CandidateOverlap,
        use_llm: bool = True,
        use_two_tier: Optional[bool] = None,
        document_type: str = "law_draft",
    ) -> dict[str, Any]:
        """Audit a single candidate pair and return merged finding dictionary."""
        result, engine_used, warning_msg, used_model = await self._audit_pair_internal(
            candidate,
            use_llm=use_llm,
            use_two_tier=use_two_tier,
            document_type=document_type,
        )

        return {
            "draft_provision_code": candidate.draft_provision_code,
            "draft_article_title": candidate.draft_article_title,
            "draft_raw_text": candidate.draft_raw_text,
            "matched_act_id": candidate.matched_act_id,
            "matched_act_title": candidate.matched_act_title,
            "matched_source_url": getattr(candidate, "matched_source_url", None) or "",
            "matched_provision_code": candidate.matched_provision_code,
            "matched_article_title": candidate.matched_article_title,
            "matched_raw_text": candidate.matched_raw_text,
            "cosine_similarity": candidate.cosine_similarity,
            "lexical_similarity": candidate.lexical_similarity,
            "combined_score": candidate.combined_score,
            "term_match": candidate.term_match,
            "retrieval_source": getattr(candidate, "retrieval_source", "hybrid_vector"),
            "graph_score": float(getattr(candidate, "graph_score", 0.0) or 0.0),
            "graph_paths": list(getattr(candidate, "graph_paths", []) or []),
            "shared_entities": list(getattr(candidate, "shared_entities", []) or []),
            "auditor_model": used_model,
            "audit_engine": engine_used,
            "audit_warning": warning_msg,
            **result.model_dump(),
        }

    async def audit_candidates(
        self,
        candidates: list[CandidateOverlap],
        use_llm: bool = True,
        max_concurrency: int = 5,
        document_type: str = "law_draft",
    ) -> list[dict[str, Any]]:
        """Audit candidate overlaps concurrently with bounded semaphore."""
        sem = asyncio.Semaphore(max_concurrency)

        async def _run(cand: CandidateOverlap) -> dict[str, Any]:
            async with sem:
                return await self.audit_pair(cand, use_llm=use_llm, document_type=document_type)

        tasks = [_run(c) for c in candidates]
        if not tasks:
            return []
        return await asyncio.gather(*tasks)
