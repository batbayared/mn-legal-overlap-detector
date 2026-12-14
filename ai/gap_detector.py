"""Mongolian Legislative Gap Detector grounded in the Law on Legislation (Хууль тогтоомжийн тухай хууль)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from mn_legal_overlap_mvp import LAW_REF_RE, ParsedActResult, normalize_term

PRELIMINARY_DISCLAIMER_MN = (
    "Анхааруулга: Энэхүү дүгнэлт нь урьдчилсан шинжилгээний лавлагаа бөгөөд "
    "албан ёсны хууль зүйн дүгнэлтийг орлохгүй; хуулийн шинжээч заавал хянаж баталгаажуулна."
)

KHTTKH_SOURCE_URL = "https://legalinfo.mn/mn/detail?lawId=11119"

VERIFIED_LEGALINFO_URLS: dict[str, str] = {
    "хууль тогтоомжийн тухай хууль": "https://legalinfo.mn/mn/detail?lawId=11119",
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
    """Return a verified legalinfo.mn URL from explicit input, law_id, or verified registry."""
    if explicit_url and re.match(r"^https?://(?:www\.)?legalinfo\.mn/mn/detail\?lawId=\d+", explicit_url.strip()):
        return explicit_url.strip()
    if law_id and re.fullmatch(r"\d+", str(law_id).strip()):
        return f"https://legalinfo.mn/mn/detail?lawId={str(law_id).strip()}"
    norm = normalize_term(law_title)
    for known_title, url in VERIFIED_LEGALINFO_URLS.items():
        if normalize_term(known_title) == norm or (norm and normalize_term(known_title) in norm):
            return url
    return KHTTKH_SOURCE_URL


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
            "disclaimer": self.disclaimer,
            "verbatim_source_text": self.verbatim_source_text,
            "source_url": self.source_url,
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

    def analyze(self, parsed: ParsedActResult, full_text: str = "") -> list[LegalGapFinding]:
        """Run deterministic Mongolian legislative gap checks against ХТтХ requirements."""
        combined = self._combined_text(parsed, full_text)
        findings: list[LegalGapFinding] = []

        # 1. MISSING_LIABILITY
        has_liability = any(pat.search(combined) for pat in LIABILITY_PATTERNS)
        if not has_liability:
            obligation_re = re.compile(r"(?:үүрэгтэй|хориглоно|шаардана|хэрэгжүүлнэ)", re.IGNORECASE)
            excerpt = self._pick_verbatim_excerpt(parsed, full_text, obligation_re, prefer_last=True)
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
                    legal_basis=(
                        "Хууль тогтоомжийн тухай хуулийн 28 дугаар зүйлийн 28.3 дахь хэсэг, "
                        "29 дүгээр зүйл"
                    ),
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=KHTTKH_SOURCE_URL,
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
                    legal_basis=(
                        "Хууль тогтоомжийн тухай хуулийн 28 дугаар зүйлийн 28.3 дахь хэсэг; "
                        "ЗГ-ын 2016 оны 59 дүгээр тогтоолын хавсралт (Аргачлал)-ын 5.2.1.5"
                    ),
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=KHTTKH_SOURCE_URL,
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
                    legal_basis=(
                        "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл; "
                        "Захиргааны ерөнхий хуулийн захиргааны хэм хэмжээний акт батлах эрх хэмжээний зарчим"
                    ),
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=ambiguous_rulemaking_prov.raw_text.strip(),
                    source_url=KHTTKH_SOURCE_URL,
                )
            )
        elif not has_any_rulemaking:
            excerpt = self._pick_verbatim_excerpt(parsed, full_text, RULEMAKING_MENTION_RE, prefer_last=False)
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
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=KHTTKH_SOURCE_URL,
                )
            )

        # 4. MISSING_TRANSITIONAL_EFFECTIVE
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
                    legal_basis=(
                        "Хууль тогтоомжийн тухай хуулийн 28 дугаар зүйлийн 28.3, 28.8.6 дахь заалт; "
                        "Аргачлалын 3.6.6"
                    ),
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=KHTTKH_SOURCE_URL,
                )
            )

        # 5. MISSING_COMPANION_AMENDMENT
        has_companion_mention = bool(COMPANION_MENTION_RE.search(combined))
        has_new_regime_trigger = bool(PERMIT_FEE_SANCTION_RE.search(combined))
        draft_norm_title = normalize_term(parsed.title)
        referenced_laws = [
            e.name
            for e in parsed.entities
            if e.entity_type == "REFERENCED_LAW" and normalize_term(e.name) != draft_norm_title
        ]
        if not referenced_laws:
            for ref in LAW_REF_RE.findall(combined):
                cleaned_ref = re.sub(r"\s+", " ", ref).strip()
                cleaned_ref = re.sub(r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$", " тухай хууль", cleaned_ref)
                if normalize_term(cleaned_ref) != draft_norm_title and cleaned_ref not in referenced_laws:
                    referenced_laws.append(cleaned_ref)

        if not has_companion_mention and (has_new_regime_trigger or referenced_laws):
            trigger_pattern = PERMIT_FEE_SANCTION_RE if has_new_regime_trigger else LAW_REF_RE
            excerpt = self._pick_verbatim_excerpt(parsed, full_text, trigger_pattern, prefer_last=False)
            target_url = KHTTKH_SOURCE_URL
            if referenced_laws:
                target_url = resolve_verified_legalinfo_url(referenced_laws[0])
            elif "зөвшөөрөл" in combined.lower():
                target_url = VERIFIED_LEGALINFO_URLS["зөвшөөрөл, мэдэгдлийн тухай хууль"]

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
                    legal_basis=(
                        "Хууль тогтоомжийн тухай хуулийн 16 дугаар зүйлийн 16.3, "
                        "40 дүгээр зүйлийн 40.1.4 дэх заалт"
                    ),
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=target_url,
                )
            )

        return findings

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
