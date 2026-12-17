"""Mongolian Legislative Gap Detector grounded in the Law on Legislation (Хууль тогтоомжийн тухай хууль)."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from mn_legal_overlap_mvp import LAW_REF_RE, ParsedActResult, normalize_term

logger = logging.getLogger(__name__)

PRELIMINARY_DISCLAIMER_MN = (
    "Анхааруулга: Энэхүү дүгнэлт нь урьдчилсан шинжилгээний лавлагаа бөгөөд "
    "албан ёсны хууль зүйн дүгнэлтийг орлохгүй; хуулийн шинжээч заавал хянаж баталгаажуулна."
)

KHTTKH_SOURCE_URL = "https://legalinfo.mn/mn/detail?lawId=11119"
ZEKH_SOURCE_URL = "https://legalinfo.mn/mn/detail?lawId=11259"

VERIFIED_LEGALINFO_URLS: dict[str, str] = {
    "хууль тогтоомжийн тухай хууль": "https://legalinfo.mn/mn/detail?lawId=11119",
    "захиргааны ерөнхий хууль": "https://legalinfo.mn/mn/detail?lawId=11259",
    "байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль": "https://legalinfo.mn/mn/detail?lawId=8665",
    "зөвшөөрөл, мэдэгдлийн тухай хууль": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
    "зөвшөөрлийн тухай хууль": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
    "байгаль орчныг хамгаалах тухай хууль": "https://legalinfo.mn/mn/detail?lawId=8935",
}


def resolve_verified_legalinfo_url(
    law_title: str = "",
    explicit_url: Optional[str] = None,
    law_id: Optional[str] = None,
) -> str:
    """Return a verified legalinfo.mn URL from explicit input, law_id, or verified registry, else ''."""
    if explicit_url and re.match(r"^https?://(?:www\.)?legalinfo\.mn/mn/detail\?lawId=\d+", explicit_url.strip()):
        return explicit_url.strip()
    if law_id and re.fullmatch(r"\d+", str(law_id).strip()):
        return f"https://legalinfo.mn/mn/detail?lawId={str(law_id).strip()}"
    norm = normalize_term(law_title)
    if norm:
        for known_title, url in VERIFIED_LEGALINFO_URLS.items():
            known_norm = normalize_term(known_title)
            if known_norm == norm or known_norm in norm:
                return url
    return ""


AMENDMENT_BILL_PATTERNS = (
    re.compile(r"нэмэлт,?\s+өөрчлөлт\s+оруулах\s+тухай", re.IGNORECASE),
    re.compile(r"өөрчлөлт\s+оруулах\s+тухай", re.IGNORECASE),
    re.compile(r"нэмэлт\s+оруулах\s+тухай", re.IGNORECASE),
    re.compile(r"хүчингүй\s+болсонд\s+тооцох\s+тухай", re.IGNORECASE),
)


def is_amendment_bill(parsed: ParsedActResult, full_text: str = "") -> bool:
    """Return True if the draft bill is an amending or repealing bill rather than a standalone law."""
    samples: list[str] = [parsed.title or ""]
    for prov in parsed.provisions[:2]:
        text_piece = f"{prov.article_title} {prov.raw_text}".strip()
        if text_piece and "дагалдах" not in text_piece.lower():
            samples.append(text_piece)
    if full_text:
        opening_lines = [
            ln.strip()
            for ln in full_text.splitlines()
            if ln.strip() and "дагалдах" not in ln.lower()
        ][:4]
        samples.extend(opening_lines)
    combined_head = "\n".join(samples)
    return any(pat.search(combined_head) for pat in AMENDMENT_BILL_PATTERNS)


def _extract_parent_law_norm(draft_title: str) -> str:
    """Extract normalized parent law title from an amendment bill title, if any."""
    cleaned = re.sub(
        r"\s+(?:нэмэлт,?\s+өөрчлөлт\s+оруулах|өөрчлөлт\s+оруулах|нэмэлт\s+оруулах|"
        r"хүчингүй\s+болсонд\s+тооцох)\s+тухай.*$",
        "",
        draft_title.strip(),
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r"хууль[дт]$", "хууль", cleaned, flags=re.IGNORECASE)
    return normalize_term(cleaned)


def _legal_basis_url_for(legal_basis: str) -> str:
    """Return verified official URL when legal_basis cites ХТтХ or ЗЕХ."""
    low = (legal_basis or "").lower()
    if "хууль тогтоомжийн тухай хуул" in low or "хттх" in low:
        return KHTTKH_SOURCE_URL
    if "захиргааны ерөнхий хуул" in low or "зех" in low:
        return ZEKH_SOURCE_URL
    return ""


@dataclass
class LegalGapFinding:
    """Structured legislative gap finding under Хууль тогтоомжийн тухай хууль."""

    gap_type: str
    severity: str
    title: str
    description: str
    missing_element: str
    recommendation: str
    legal_basis: str
    disclaimer: str = PRELIMINARY_DISCLAIMER_MN
    verbatim_source_text: str = ""
    source_url: str = KHTTKH_SOURCE_URL
    legal_basis_url: str = KHTTKH_SOURCE_URL
    matched_act_url: str = ""
    criterion_code: str = ""

    def to_dict(self) -> dict[str, str]:
        """Serialize gap finding to dictionary."""
        return {
            "gap_type": self.gap_type,
            "severity": self.severity,
            "title": self.title,
            "description": self.description,
            "missing_element": self.missing_element,
            "recommendation": self.recommendation,
            "legal_basis": self.legal_basis,
            "legal_basis_url": self.legal_basis_url,
            "matched_act_url": self.matched_act_url,
            "disclaimer": self.disclaimer,
            "verbatim_source_text": self.verbatim_source_text,
            "source_url": self.source_url,
            "criterion_code": self.criterion_code,
        }


LIABILITY_PATTERNS = (
    re.compile(r"хууль\s+(?:тогтоомж\s+)?зөрчигчид\s+хүлээлгэх\s+хариуцлага", re.IGNORECASE),
    re.compile(
        r"(?:эрүүгийн\s+хуул|зөрчлийн\s+тухай\s+хуул|төрийн\s+албаны\s+тухай\s+хуул).*?хариуцлага",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:эрүүгийн|зөрчлийн|захиргааны|сахилгын|эд\s+хөрөнгийн)\s+хариуцлага\s+хүлээлгэнэ",
        re.IGNORECASE,
    ),
    re.compile(
        r"хуулийг\s+зөрчсөн\s+(?:этгээд|албан\s+тушаалтан|хүн|хуулийн\s+этгээд)[^\n.]{0,120}хариуцлага\s+хүлээлгэнэ",
        re.IGNORECASE,
    ),
    re.compile(r"торгууль\s+ногдуулна", re.IGNORECASE),
)

IMPLEMENTING_ORGAN_RE = re.compile(
    r"(?:"
    r"төрийн\s+захиргааны\s+төв\s+байгууллага"
    r"|төрийн\s+захиргааны\s+байгууллага"
    r"|засгийн\s+газар"
    r"|засаг\s+дарга"
    r"|асуудал\s+эрхэлсэн\s+(?:засгийн\s+газрын\s+гишүүн|сайд|яам|байгууллага)"
    r"|иргэдийн\s+төлөөлөгчдийн\s+хурал"
    r"|монголбанк"
    r"|санхүүгийн\s+зохицуулах\s+хороо"
    r"|үндэсний\s+(?:хороо|зөвлөл|агентлаг)"
    r")",
    re.IGNORECASE,
)

IMPLEMENTING_VERB_RE = re.compile(
    r"(?:хэрэгжүүл|хяналт\s+тави|зохион\s+байгуул|хариуц|батал|олго|бүртгэ|чиг\s+үүрэг|бүрэн\s+эрх)",
    re.IGNORECASE,
)

RULEMAKING_MENTION_RE = re.compile(
    r"(?:журам|журмаар|журмыг|журмын\s+дагуу|аргачлал|аргачлалаар|аргачлалыг|заавар|дүрэм|жишиг\s+загвар)",
    re.IGNORECASE,
)

RULEMAKING_ACTION_RE = re.compile(
    r"(?:батал|тогтоо|зохицуул|мөрд|дагаж\s+мөрд|хэрэгжүүл)",
    re.IGNORECASE,
)

RULEMAKING_AUTHORITY_RE = re.compile(
    r"(?:"
    r"засгийн\s+газар"
    r"|төрийн\s+захиргааны\s+төв\s+байгууллага"
    r"|төрийн\s+захиргааны\s+байгууллага"
    r"|засгийн\s+газрын\s+гишүүн"
    r"|асуудал\s+эрхэлсэн\s+сайд"
    r"|улсын\s+их\s+хурал"
    r"|иргэдийн\s+төлөөлөгчдийн\s+хурал"
    r"|засаг\s+дарга"
    r"|монголбанк"
    r"|санхүүгийн\s+зохицуулах\s+хороо"
    r"|ерөнхийлөгч"
    r")",
    re.IGNORECASE,
)

EFFECTIVE_DATE_RE = re.compile(
    r"(?:дагаж\s+мөрдөнө|хүчин\s+төгөлдөр\s+(?:болно|болсон|мөрдөнө))",
    re.IGNORECASE,
)

TRANSITIONAL_RE = re.compile(
    r"(?:шилжилтийн|өмнө\s+олгосон|хүчин\s+төгөлдөр\s+болохоос\s+өмнө|хүчинтэй\s+хэвээр|шилжүүлэн)",
    re.IGNORECASE,
)

NEW_REGIME_RE = re.compile(
    r"(?:тусгай\s+зөвшөөрөл|гэрчилгээ|шинээр\s+байгуул|өөрчлөн\s+байгуул|бүртгэлд\s+хамруул)",
    re.IGNORECASE,
)

PERMIT_FEE_SANCTION_RE = re.compile(
    r"(?:"
    r"тусгай\s+зөвшөөрөл|энгийн\s+зөвшөөрөл|зөвшөөрөл\s+олгоно|лиценз"
    r"|төлбөр|хураамж|татвар|улсын\s+тэмдэгтийн\s+хураамж"
    r"|торгууль|эрүүгийн\s+хариуцлага|зөрчлийн"
    r")",
    re.IGNORECASE,
)

COMPANION_MENTION_RE = re.compile(
    r"(?:"
    r"дагалдах\s+хуул"
    r"|нэмэлт,?\s+өөрчлөлт\s+оруулах\s+тухай"
    r"|өөрчлөлт\s+оруулах\s+тухай"
    r"|нэмэлт\s+оруулах\s+тухай"
    r"|хүчингүй\s+болсонд\s+тооцох\s+тухай"
    r")",
    re.IGNORECASE,
)

LLMEnricher = Callable[[list[LegalGapFinding], ParsedActResult, str], Awaitable[list[LegalGapFinding]]]


class LegalGapDetector:
    """Detects structural and statutory gaps in Mongolian draft bills under ХТтХ."""

    def __init__(
        self,
        use_llm: bool = False,
        llm_enricher: Optional[LLMEnricher] = None,
    ) -> None:
        self.use_llm = use_llm
        self.llm_enricher = llm_enricher

    def _combined_text(self, parsed: ParsedActResult, full_text: str) -> str:
        parts = [parsed.title]
        for prov in parsed.provisions:
            if prov.chapter_title:
                parts.append(prov.chapter_title)
            if prov.article_title:
                parts.append(prov.article_title)
            if prov.raw_text:
                parts.append(prov.raw_text)
        if full_text:
            parts.append(full_text)
        return "\n".join(parts)

    def _pick_verbatim_excerpt(
        self,
        parsed: ParsedActResult,
        full_text: str,
        pattern: Optional[re.Pattern[str]] = None,
        prefer_last: bool = False,
    ) -> str:
        """Return a genuine verbatim excerpt from the parsed provisions or full_text."""
        if pattern is not None:
            for prov in parsed.provisions:
                if pattern.search(prov.raw_text) or pattern.search(prov.article_title):
                    return prov.raw_text.strip()
        if parsed.provisions:
            target = parsed.provisions[-1] if prefer_last else parsed.provisions[0]
            if target.raw_text.strip():
                return target.raw_text.strip()
        if full_text.strip():
            lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
            if lines:
                return lines[-1] if prefer_last else lines[0]
        return parsed.title.strip()

    def _body_text(self, parsed: ParsedActResult, full_text: str) -> str:
        parts: list[str] = []
        for prov in parsed.provisions:
            if prov.chapter_title:
                parts.append(prov.chapter_title)
            if prov.article_title:
                parts.append(prov.article_title)
            if prov.raw_text:
                parts.append(prov.raw_text)
        if full_text:
            parts.append(full_text)
        return "\n".join(parts)

    def analyze(
        self,
        parsed: ParsedActResult,
        full_text: str = "",
        *,
        include_methodology: bool = False,
        document_type: str = "auto",
        store: Any = None,
    ) -> list[LegalGapFinding]:
        """Run deterministic Mongolian legislative gap checks against ХТтХ requirements."""
        combined = self._combined_text(parsed, full_text)
        body_only = self._body_text(parsed, full_text)
        amendment_mode = is_amendment_bill(parsed, full_text=full_text)
        findings: list[LegalGapFinding] = []

        if not amendment_mode:
            # 1. MISSING_LIABILITY (standalone bills only; parent act holds liability chapter for amendments)
            has_liability = any(pat.search(combined) for pat in LIABILITY_PATTERNS)
            if not has_liability:
                obligation_re = re.compile(r"(?:үүрэгтэй|хориглоно|шаардана|хэрэгжүүлнэ)", re.IGNORECASE)
                excerpt = self._pick_verbatim_excerpt(parsed, full_text, obligation_re, prefer_last=True)
                basis = "Хууль тогтоомжийн тухай хуулийн 28 дугаар зүйлийн 28.3 дахь хэсэг, 29 дүгээр зүйл"
                basis_url = _legal_basis_url_for(basis)
                findings.append(
                    LegalGapFinding(
                        gap_type="MISSING_LIABILITY",
                        severity="HIGH",
                        title="Хууль зөрчигчид хүлээлгэх хариуцлагын зүйл, заалт дутуу",
                        description=(
                            f"«{parsed.title}» төсөлд хууль зөрчсөн хүн, хуулийн этгээд болон албан тушаалтанд "
                            "Эрүүгийн хууль, Зөрчлийн тухай хууль, эсхүл Төрийн албаны тухай хуульд заасны дагуу "
                            "хүлээлгэх хариуцлагын бие даасан зүйл, заалт тусгагдаагүй байна."
                        ),
                        missing_element=(
                            "Хууль зөрчигчид хүлээлгэх хариуцлагын зүйл, заалт "
                            "(Эрүүгийн хууль, Зөрчлийн тухай хууль, Төрийн албаны тухай хуулийн ишлэл)"
                        ),
                        recommendation=(
                            "Хуулийн төсөлд «Хууль зөрчигчид хүлээлгэх хариуцлага» зүйл нэмж, "
                            "«Энэ хуулийг зөрчсөн албан тушаалтны үйлдэл нь гэмт хэргийн шинжгүй бол "
                            "Төрийн албаны тухай хуульд заасан хариуцлага хүлээлгэнэ. Энэ хуулийг зөрчсөн хүн, "
                            "хуулийн этгээдэд Эрүүгийн хууль, эсхүл Зөрчлийн тухай хуульд заасан хариуцлага хүлээлгэнэ.» "
                            "гэсэн зохицуулалт болон Зөрчлийн тухай хуульд нэмэлт оруулах дагалдах төслийг тусгах."
                        ),
                        legal_basis=basis,
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=excerpt,
                        source_url=basis_url,
                        legal_basis_url=basis_url,
                        matched_act_url="",
                        criterion_code="ХТтХ-29 / ХЗДХС-84-7.3.6",
                    )
                )

            # 2. MISSING_IMPLEMENTING_AGENCY
            has_implementing_agency = False
            for prov in parsed.provisions:
                if IMPLEMENTING_ORGAN_RE.search(prov.raw_text) and (
                    IMPLEMENTING_VERB_RE.search(prov.raw_text) or "бүрэн эрх" in prov.article_title.lower()
                ):
                    has_implementing_agency = True
                    break
            if not has_implementing_agency and full_text:
                if IMPLEMENTING_ORGAN_RE.search(full_text) and IMPLEMENTING_VERB_RE.search(full_text):
                    has_implementing_agency = True

            if not has_implementing_agency:
                generic_agency_re = re.compile(r"эрх\s+бүхий\s+байгууллага", re.IGNORECASE)
                excerpt = self._pick_verbatim_excerpt(parsed, full_text, generic_agency_re, prefer_last=False)
                basis = (
                    "Хууль тогтоомжийн тухай хуулийн 28 дугаар зүйлийн 28.3 дахь хэсэг; "
                    "ЗГ-ын 2016 оны 59 дүгээр тогтоолын хавсралт (Аргачлал)-ын 5.2.1.5"
                )
                basis_url = _legal_basis_url_for(basis)
                findings.append(
                    LegalGapFinding(
                        gap_type="MISSING_IMPLEMENTING_AGENCY",
                        severity="HIGH",
                        title="Хэрэгжүүлэх төрийн захиргааны төв байгууллага / эрх бүхий этгээд тодорхойгүй",
                        description=(
                            f"«{parsed.title}» төсөлд хуулийн хэрэгжилтийг зохион байгуулах, хяналт тавих "
                            "Засгийн газар, асуудал эрхэлсэн төрийн захиргааны төв байгууллага буюу эрх бүхий "
                            "төрийн байгууллагын бүрэн эрхийг чиг үүргээр нь тодорхой заагаагүй байна."
                        ),
                        missing_element=(
                            "Хэрэгжүүлэх төрийн захиргааны төв байгууллага, Засгийн газар эсхүл "
                            "эрх бүхий байгууллагын бүрэн эрхийн зохицуулалт"
                        ),
                        recommendation=(
                            "Төсөлд «Төрийн байгууллагын бүрэн эрх» зүйл тусгаж, «... асуудал эрхэлсэн "
                            "төрийн захиргааны төв байгууллага» хэлбэрээр (Хууль тогтоомжийн төсөл боловсруулах "
                            "аргачлалын 5.2.1.5) хэрэгжүүлэх байгууллага, чиг үүргийг тодорхойлох."
                        ),
                        legal_basis=basis,
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=excerpt,
                        source_url=basis_url,
                        legal_basis_url=basis_url,
                        matched_act_url="",
                        criterion_code="ХТтХ-29 / ХЗДХС-84-3.1.3.б-3",
                    )
                )

            # 3. MISSING_RULEMAKING_AUTHORITY
            explicit_rulemaking_provs = [
                p
                for p in parsed.provisions
                if RULEMAKING_MENTION_RE.search(p.raw_text)
                and RULEMAKING_ACTION_RE.search(p.raw_text)
                and RULEMAKING_AUTHORITY_RE.search(p.raw_text)
            ]
            ambiguous_rulemaking_prov = next(
                (
                    p
                    for p in parsed.provisions
                    if RULEMAKING_MENTION_RE.search(p.raw_text)
                    and RULEMAKING_ACTION_RE.search(p.raw_text)
                    and not RULEMAKING_AUTHORITY_RE.search(p.raw_text)
                    and not any(
                        ep.article_number == p.article_number for ep in explicit_rulemaking_provs
                    )
                ),
                None,
            )
            has_any_rulemaking = bool(explicit_rulemaking_provs) or (
                bool(RULEMAKING_MENTION_RE.search(combined))
                and bool(RULEMAKING_ACTION_RE.search(combined))
                and bool(RULEMAKING_AUTHORITY_RE.search(combined))
                and ambiguous_rulemaking_prov is None
            )

            if ambiguous_rulemaking_prov is not None:
                basis = (
                    "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл; "
                    "Захиргааны ерөнхий хуулийн захиргааны хэм хэмжээний акт батлах эрх хэмжээний зарчим"
                )
                basis_url = _legal_basis_url_for(basis)
                findings.append(
                    LegalGapFinding(
                        gap_type="MISSING_RULEMAKING_AUTHORITY",
                        severity="HIGH",
                        title="Журам, аргачлал батлах эрх хэмжээг хэн хэрэгжүүлэх нь тодорхойгүй",
                        description=(
                            f"Төслийн {ambiguous_rulemaking_prov.provision_code} дахь хэсэг/заалтад журам, "
                            "аргачлалаар зохицуулах ишлэл орсон боловч уг захиргааны хэм хэмжээний актыг "
                            "аль эрх бүхий этгээд (Засгийн газар, сайд, эсхүл төрийн захиргааны төв байгууллага) "
                            "батлах эрх хэмжээг тодорхой заагаагүй байна."
                        ),
                        missing_element="Журам, аргачлал батлах эрх бүхий субьектийн тодорхойлолт",
                        recommendation=(
                            f"Төслийн {ambiguous_rulemaking_prov.provision_code} дахь заалтад "
                            "«... журмыг Засгийн газар / ... асуудал эрхэлсэн Засгийн газрын гишүүн батална» "
                            "гэж батлах эрх бүхий этгээдийг шууд нэрлэн томьёолох."
                        ),
                        legal_basis=basis,
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=ambiguous_rulemaking_prov.raw_text.strip(),
                        source_url=basis_url,
                        legal_basis_url=basis_url,
                        matched_act_url="",
                        criterion_code="ХТтХ-30 / ХЗДХС-84-Дэд акт",
                    )
                )
            elif not has_any_rulemaking:
                excerpt = self._pick_verbatim_excerpt(parsed, full_text, RULEMAKING_MENTION_RE, prefer_last=False)
                basis = "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл"
                basis_url = _legal_basis_url_for(basis)
                findings.append(
                    LegalGapFinding(
                        gap_type="MISSING_RULEMAKING_AUTHORITY",
                        severity="MEDIUM",
                        title="Журам, аргачлал батлах эрх хэмжээ орхигдсон",
                        description=(
                            f"«{parsed.title}» төсөлд хуулийг хэрэгжүүлэхэд шаардагдах журам, аргачлал, "
                            "заавар батлах эрх хэмжээг аль төрийн байгууллага, албан тушаалтанд олгох нь "
                            "тусгагдаагүй орхигдсон байна."
                        ),
                        missing_element="Дагаж мөрдөх журам, аргачлал батлах эрх хэмжээний заалт",
                        recommendation=(
                            "Хуулийг хэрэгжүүлэх нарийвчилсан журам, аргачлал шаардлагатай харилцаа бүрд "
                            "Засгийн газар эсхүл асуудал эрхэлсэн Засгийн газрын гишүүн батлах эрх хэмжээг "
                            "тодорхой тусгах; шаардлагагүй бол үндэслэлд тайлбарлах."
                        ),
                        legal_basis=basis,
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=excerpt,
                        source_url=basis_url,
                        legal_basis_url=basis_url,
                        matched_act_url="",
                        criterion_code="ХТтХ-30 / ХЗДХС-84-Дэд акт",
                    )
                )

        # 4. MISSING_TRANSITIONAL_EFFECTIVE (applies to both standalone and amendment bills)
        has_effective = bool(EFFECTIVE_DATE_RE.search(combined))
        has_transitional = bool(TRANSITIONAL_RE.search(combined))
        introduces_new_regime = bool(NEW_REGIME_RE.search(combined))

        if not has_effective or (introduces_new_regime and not has_transitional):
            excerpt = self._pick_verbatim_excerpt(parsed, full_text, EFFECTIVE_DATE_RE, prefer_last=True)
            if not has_effective:
                missing_el = "Хууль хүчин төгөлдөр болох (дагаж мөрдөх хугацаа) болон шилжилтийн зохицуулалт"
                desc = (
                    f"«{parsed.title}» төслийн төгсгөлийн хэсэгт хууль хүчин төгөлдөр болох буюу "
                    "дагаж мөрдөх хугацаа болон өмнөх харилцааг зохицуулах шилжилтийн заалт тусгагдаагүй байна."
                )
                sev = "HIGH"
            else:
                missing_el = "Шинэ зөвшөөрөл, бүртгэл, зохион байгуулалтын өөрчлөлтийн шилжилтийн зохицуулалт"
                desc = (
                    f"«{parsed.title}» төсөлд хууль хүчин төгөлдөр болох хугацаа байгаа боловч шинээр "
                    "тогтоосон зөвшөөрөл, гэрчилгээ, бүртгэлийн өмнөх эрх зүйн байдлыг зохицуулах "
                    "шилжилтийн зохицуулалт орхигдсон байна."
                )
                sev = "MEDIUM"
            basis = (
                "Хууль тогтоомжийн тухай хуулийн 28 дугаар зүйлийн 28.3, 28.8.6 дахь заалт; "
                "Аргачлалын 3.6.6"
            )
            basis_url = _legal_basis_url_for(basis)
            findings.append(
                LegalGapFinding(
                    gap_type="MISSING_TRANSITIONAL_EFFECTIVE",
                    severity=sev,
                    title="Шилжилтийн зохицуулалт болон дагаж мөрдөх хугацаа дутуу",
                    description=desc,
                    missing_element=missing_el,
                    recommendation=(
                        "Хуулийн төслийн төгсгөлд «Шилжилтийн үеийн зохицуулалт» болон "
                        "«Хууль хүчин төгөлдөр болох» зүйлийг нэмж, «Энэ хуулийг ... оны ... дугаар сарын "
                        "...-ны өдрөөс эхлэн дагаж мөрдөнө.» гэж тодорхой тусгах."
                    ),
                    legal_basis=basis,
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=basis_url,
                    legal_basis_url=basis_url,
                    matched_act_url="",
                    criterion_code="ХТтХ-31 / ХЗДХС-84-Шилжилт",
                )
            )

        # 5. MISSING_COMPANION_AMENDMENT (applies to both standalone and amendment bills)
        has_companion_mention = bool(COMPANION_MENTION_RE.search(body_only))
        has_new_regime_trigger = bool(PERMIT_FEE_SANCTION_RE.search(body_only))
        draft_norm_title = normalize_term(parsed.title)
        parent_norm_title = _extract_parent_law_norm(parsed.title) if amendment_mode else ""
        excluded_norms = {n for n in (draft_norm_title, parent_norm_title) if n}

        referenced_laws = [
            e.name
            for e in parsed.entities
            if e.entity_type == "REFERENCED_LAW" and normalize_term(e.name) not in excluded_norms
        ]
        if not referenced_laws:
            for ref in LAW_REF_RE.findall(body_only):
                cleaned_ref = re.sub(r"\s+", " ", ref).strip()
                cleaned_ref = re.sub(r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$", " тухай хууль", cleaned_ref)
                if normalize_term(cleaned_ref) not in excluded_norms and cleaned_ref not in referenced_laws:
                    referenced_laws.append(cleaned_ref)

        if not has_companion_mention and (has_new_regime_trigger or referenced_laws):
            trigger_pattern = PERMIT_FEE_SANCTION_RE if has_new_regime_trigger else LAW_REF_RE
            excerpt = self._pick_verbatim_excerpt(parsed, full_text, trigger_pattern, prefer_last=False)
            matched_url = ""
            if referenced_laws:
                matched_url = resolve_verified_legalinfo_url(referenced_laws[0])
            elif "зөвшөөрөл" in body_only.lower():
                matched_url = VERIFIED_LEGALINFO_URLS["зөвшөөрөл, мэдэгдлийн тухай хууль"]

            basis = (
                "Хууль тогтоомжийн тухай хуулийн 16 дугаар зүйлийн 16.3, "
                "40 дүгээр зүйлийн 40.1.4 дэх заалт"
            )
            basis_url = _legal_basis_url_for(basis)
            ref_note = (
                f" ({', '.join(referenced_laws[:3])} зэрэг хуультай холбогдсон)"
                if referenced_laws
                else ""
            )
            findings.append(
                LegalGapFinding(
                    gap_type="MISSING_COMPANION_AMENDMENT",
                    severity="HIGH" if has_new_regime_trigger else "MEDIUM",
                    title="Дагалдах хуулийн төсөл боловсруулах тухай дурдаагүй",
                    description=(
                        f"«{parsed.title}» төсөлд шинэ зөвшөөрөл, төлбөр/хураамж эсхүл хариуцлага тогтоосон, "
                        f"мөн хүчин төгөлдөр хуультай холбогдсон{ref_note} боловч холбогдох хуульд нэмэлт, "
                        "өөрчлөлт оруулах дагалдах хуулийн төслийн талаар дурдаагүй байна."
                    ),
                    missing_element=(
                        "Хүчин төгөлдөр хуульд нэмэлт, өөрчлөлт оруулах дагалдах хуулийн төсөл "
                        "(Зөвшөөрөл, мэдэгдлийн тухай хууль, Зөрчлийн тухай хууль, Улсын тэмдэгтийн хураамжийн тухай хууль г.м.)"
                    ),
                    recommendation=(
                        "Хууль тогтоомжийн тухай хуулийн 16.3, 40.1.4-т заасны дагуу өргөн мэдүүлэх "
                        "бүрдэлд дагалдах хуулиудад нэмэлт, өөрчлөлт оруулах тухай хуулийн төслүүдийг "
                        "хамт боловсруулж, тус бүрд нь дагаж мөрдөх хугацааны зүйл тусгах."
                    ),
                    legal_basis=basis,
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=matched_url or basis_url,
                    legal_basis_url=basis_url,
                    matched_act_url=matched_url,
                    criterion_code="ХТтХ-30 / ХЗДХС-84-Дагалдах хууль",
                )
            )

        if include_methodology:
            from ai.methodology_analyzer import MethodologyAnalyzer

            method_gaps = MethodologyAnalyzer().analyze_gaps(
                parsed,
                full_text=full_text,
                document_type=document_type,
                store=store,
            )
            seen = {(f.gap_type, f.missing_element) for f in findings}
            for mg in method_gaps:
                key = (mg.gap_type, mg.missing_element)
                if key not in seen:
                    seen.add(key)
                    findings.append(mg)

        return findings

    def analyze_methodology(
        self,
        parsed: ParsedActResult,
        full_text: str = "",
        document_type: str = "auto",
        store: Any = None,
        findings: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Compute deterministic v2.1 5D matrix, 7.3.6 mapping, delegated acts, and subordinate check."""
        from ai.methodology_analyzer import MethodologyAnalyzer

        return MethodologyAnalyzer().build_methodology_analysis(
            parsed,
            full_text=full_text,
            document_type=document_type,
            store=store,
            findings=findings,
        )

    async def analyze_with_llm(
        self,
        parsed: ParsedActResult,
        auditor: Any = None,
        max_items: int = 12,
        full_text: str = "",
        document_type: str = "auto",
        store: Any = None,
        include_methodology: bool = True,
    ) -> tuple[list[dict[str, str]], list[str]]:
        """Validate candidate gaps and enrich missing-clause explanations via fast LLM."""
        base_findings = self.analyze(
            parsed,
            full_text=full_text,
            include_methodology=include_methodology,
            document_type=document_type,
            store=store,
        )
        warnings: list[str] = []
        if not base_findings:
            return ([], warnings)

        limited = base_findings[: max(1, max_items)] if max_items > 0 else base_findings
        result_dicts = [f.to_dict() for f in limited]

        client = (
            (
                auditor.get_client()
                if hasattr(auditor, "get_client")
                else (getattr(auditor, "client", None) or getattr(auditor, "_client", None))
            )
            if auditor is not None
            else None
        )
        if client is None:
            if auditor is not None:
                msg = (
                    "Цоорхойн LLM баталгаажуулалт хийгдсэнгүй (API client тохируулаагүй тул "
                    "дүрэмд суурилсан үр дүн буцаалаа)."
                )
                logger.warning(msg)
                warnings.append(msg)
                if hasattr(auditor, "record_warning"):
                    auditor.record_warning(msg)
            return (result_dicts, warnings)

        use_two_tier = bool(getattr(auditor, "use_two_tier", True)) if auditor is not None else True
        ai_mode = str(getattr(auditor, "ai_mode", "cloud") or "cloud")
        primary_model = (
            getattr(auditor, "model", None)
            or os.getenv("LLM_MODEL")
            or "openai/gpt-5.4"
        )
        fast_model = (
            getattr(auditor, "fast_model", None)
            or os.getenv("LLM_FAST_MODEL")
            or primary_model
            or "google/gemini-2.5-flash-lite"
        )
        use_fast = use_two_tier and ai_mode == "cloud" and bool(fast_model)
        selected_model = str(fast_model if use_fast else primary_model)
        usage_tier = "tier1" if use_fast else "tier2"
        fallback_model = getattr(auditor, "fallback_model", None) or ""
        candidate_models: list[str] = [selected_model]
        if fallback_model and fallback_model not in candidate_models and ai_mode == "cloud":
            candidate_models.append(fallback_model)

        all_provs = [p for p in parsed.provisions if p.raw_text.strip()]
        referenced_articles: set[str] = set()
        for item in result_dicts:
            blob = f"{item.get('title', '')} {item.get('description', '')} {item.get('verbatim_source_text', '')}"
            for m in re.finditer(r"\b(\d+)(?:\.\d+)*\b", blob):
                referenced_articles.add(m.group(1))

        context_keywords = (
            "журам",
            "дүрэм",
            "аргачлал",
            "батална",
            "бүрэн эрх",
            "хариуцлага",
            "дагаж мөрдөнө",
            "дагалдах",
            "нэмэлт, өөрчлөлт",
            "шилжилт",
        )
        cross_ref_art_re = (
            re.compile(
                r"\b(?:" + "|".join(re.escape(a) for a in sorted(referenced_articles)) + r")\s*(?:дугаар|дүгээр|-р)\s+зүйл",
                re.IGNORECASE,
            )
            if referenced_articles
            else None
        )
        important_indices: set[int] = set(range(min(10, len(all_provs))))
        if len(all_provs) > 10:
            important_indices.update(range(max(0, len(all_provs) - 10), len(all_provs)))
        for idx_p, prov in enumerate(all_provs):
            low_t = prov.raw_text.lower()
            art_num = (prov.article_number or prov.provision_code.split(".")[0]).strip()
            if any(kw in low_t for kw in context_keywords):
                important_indices.add(idx_p)
            elif art_num and art_num in referenced_articles:
                important_indices.add(idx_p)
            elif cross_ref_art_re is not None and cross_ref_art_re.search(prov.raw_text):
                important_indices.add(idx_p)

        lines_buf: list[str] = []
        total_len = 0
        for idx_p in sorted(important_indices):
            prov = all_provs[idx_p]
            line = f"[{prov.provision_code}] {prov.raw_text.strip()}"
            if total_len + len(line) + 1 > 12000:
                if not lines_buf:
                    lines_buf.append(line[:12000])
                break
            lines_buf.append(line)
            total_len += len(line) + 1
        provisions_text = "\n".join(lines_buf)
        if not provisions_text and full_text:
            provisions_text = full_text[:12000]

        system_prompt = (
            "Та бол Монгол Улсын УИХ-ын Тамгын газрын хуулийн төсөл ба эрх зүйн актын бүтцийн шинжээч юм. "
            "Өгөгдсөн баримтын бүх холбогдох зүйл заалтад тулгуурлан урьдчилсан цоорхой/хийдэл (gap) жагсаалтыг "
            "шалгаж, ХТтХ 16.3, 28.3, 28.8.6, 29, 30 дугаар зүйл болон Захиргааны ерөнхий хуулийн 40.2.3, 40.3, "
            "ХЗДХС-84 шалгууруудад нийцүүлэн тайлбар ба зөвлөмжийг оновчтой тодотгоно уу.\n"
            "Шалгах хатуу дүрэм:\n"
            "- Төслийн БҮХ зүйлийг уялдуулж шалга: хэрэв нэг зүйлд (ж.нь 12.1.2) дурдсан дүрэм, журам, аргачлалыг "
            "батлах эрх хэмжээг өөр зүйлд (ж.нь 8.1.1-д «Засгийн газар / сайд / төрийн захиргааны төв байгууллага "
            "... дүрмийг батална» г.м.) аль хэдийн тодорхой олгосон бол MISSING_RULEMAKING_AUTHORITY дээр "
            '"is_valid": false гэж хас.\n'
            "- Харин шинэ зөвшөөрөл, хураамж, хариуцлага тогтоох эсхүл өөр хүчин төгөлдөр хуультай шууд холбогдох "
            "атлаа уг хуулийн төсөлд дагалдах нэмэлт, өөрчлөлтийн зүйл огт байхгүй бол "
            'MISSING_COMPANION_AMENDMENT-ийг "is_valid": true гэж үлдээ.\n'
            "- BROKEN_OR_REPEALED_CITATION, UNSANCTIONED_PROHIBITION (7.3.6 ба тэгш бус хариуцлага), "
            "MISSING_ME_MECHANISM, DECLARATORY_NO_PROCEDURE, MISSING_FUNDING_MECHANISM, "
            "AUTHORITY_TYPE_MISCLASSIFICATION, AMBIGUOUS_DRAFTING, MISSING_DELEGATION_BASIS (ЗЕХ 40.2.3) зэрэг "
            "v2.1 арга зүйн илэрцүүдийг эх бичвэрт бодитоор тусгагдсан бол хэвээр баталгаажуулж, эсрэг заалт нь "
            "өөр зүйлд тодорхой байвал тайлбартайгаар хас.\n"
            '- "description" болон "recommendation" талбарыг товч (тус бүр хамгийн ихдээ 2 өгүүлбэр) бичнэ үү.\n'
            "- Зөвхөн JSON объект буцаана уу: "
            '{"gaps": [{"gap_type": "...", "title": "...", "is_valid": true, "severity": "HIGH|MEDIUM|LOW", '
            '"description": "...", "recommendation": "..."}]}'
        )
        amendment_label = "Тийм" if is_amendment_bill(parsed, full_text) else "Үгүй"
        from llm_overlap_auditor import call_json_chat_completion, parse_json_object_list

        refined: list[dict[str, str]] = []
        batch_size = 6
        for start in range(0, len(result_dicts), batch_size):
            batch_dicts = result_dicts[start : start + batch_size]
            user_prompt = (
                f"Хуулийн төслийн нэр: {parsed.title}\n"
                f"Нэмэлт, өөрчлөлтийн төсөл эсэх: {amendment_label}\n\n"
                f"Төслийн эх заалтууд:\n{provisions_text or parsed.title}\n\n"
                f"Шалгах цоорхойн жагсаалт:\n{json.dumps(batch_dicts, ensure_ascii=False)}"
            )

            last_exc: Optional[Exception] = None
            last_model = selected_model
            batch_refined: Optional[list[dict[str, str]]] = None
            for try_model in candidate_models:
                last_model = try_model
                try:
                    resp = await call_json_chat_completion(
                        client,
                        model_name=try_model,
                        temperature=0.1,
                        max_tokens=6000,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        timeout=90.0,
                    )
                    if hasattr(auditor, "record_usage"):
                        auditor.record_usage(resp, tier=usage_tier)
                    raw_content = resp.choices[0].message.content or "{}"
                    llm_gaps = parse_json_object_list(raw_content, "gaps")

                    by_key = {
                        (str(item.get("gap_type") or ""), str(item.get("title") or "")): item
                        for item in llm_gaps
                    }
                    by_type = {str(item.get("gap_type") or ""): item for item in llm_gaps}
                    chunk_out: list[dict[str, str]] = []
                    for base_item in batch_dicts:
                        gtype = base_item["gap_type"]
                        gtitle = base_item.get("title", "")
                        update = by_key.get((gtype, gtitle)) or by_type.get(gtype)
                        if update is None:
                            chunk_out.append(base_item)
                            continue
                        if update.get("is_valid") is False:
                            continue
                        merged = dict(base_item)
                        if isinstance(update.get("title"), str) and update["title"].strip():
                            merged["title"] = update["title"].strip()
                        if isinstance(update.get("description"), str) and update["description"].strip():
                            merged["description"] = update["description"].strip()
                        if isinstance(update.get("recommendation"), str) and update["recommendation"].strip():
                            merged["recommendation"] = update["recommendation"].strip()
                        sev = str(update.get("severity") or "").upper().strip()
                        if sev in {"HIGH", "MEDIUM", "LOW"}:
                            merged["severity"] = sev
                        chunk_out.append(merged)
                    batch_refined = chunk_out
                    break
                except Exception as exc:
                    last_exc = exc

            if batch_refined is not None:
                refined.extend(batch_refined)
            else:
                msg = f"Цоорхойн LLM баталгаажуулалт амжилтгүй боллоо ({last_model}): {last_exc}"
                logger.warning(msg)
                warnings.append(msg)
                if hasattr(auditor, "record_warning"):
                    auditor.record_warning(msg, is_fallback=True)
                refined.extend(batch_dicts)

        return (refined, warnings)

    async def analyze_with_optional_llm(
        self,
        parsed: ParsedActResult,
        full_text: str = "",
        use_llm: Optional[bool] = None,
    ) -> list[LegalGapFinding]:
        """Run deterministic gap detection and optionally invoke an async LLM enrichment hook."""
        findings = self.analyze(parsed, full_text=full_text)
        should_use_llm = self.use_llm if use_llm is None else use_llm
        if should_use_llm and self.llm_enricher is not None:
            return await self.llm_enricher(findings, parsed, full_text)
        return findings
