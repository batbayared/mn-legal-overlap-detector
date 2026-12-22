"""Mongolian Parliamentary ZZS (Зарчмын зөрүүтэй санал) & Companion Amendment Generator."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    LegalGapFinding,
    resolve_verified_legalinfo_url,
)

logger = logging.getLogger(__name__)
_ANY_LAW_MENTION_RE = re.compile(
    r"([А-ЯӨҮЁ][А-ЯӨҮЁа-яөүё,\-\s]{3,80}\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?)"
)
_LAW_SUFFIX_RE = re.compile(r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$")


def _law_mention_in_context(mentioned: str, allowed_context: str) -> bool:
    """True if the cited law (or its tail starting at a capitalised word) appears in the context.

    _ANY_LAW_MENTION_RE also captures sentence words before the law name
    («Энэ харилцааг Зөрчлийн тухай хууль»), so try every capitalised start.
    """
    words = _LAW_SUFFIX_RE.sub("", mentioned.strip()).split()
    for i, w in enumerate(words):
        if w[:1].isupper():
            stem = " ".join(words[i:]).lower()
            if stem and stem in allowed_context:
                return True
    return not words


_STANDARD_BASIS_LAWS = (
    "хууль тогтоомжийн тухай хууль",
    "монгол улсын үндсэн хууль",
    "монгол улсын их хурлын чуулганы хуралдааны дэгийн тухай хууль",
    "зөвшөөрөл, мэдэгдлийн тухай хууль",
    "иргэний хууль",
    "эрүүгийн хууль",
    "зөрчлийн тухай хууль",
    "төрийн албаны тухай хууль",
    "захиргааны ерөнхий хууль",
    "захиргааны хэрэг шүүхэд хянан шийдвэрлэх тухай хууль",
    "нийтийн мэдээллийн ил тод байдлын тухай хууль",
    "улсын тэмдэгтийн хураамжийн тухай хууль",
)

ACTIONABLE_OVERLAP_TYPES = {
    "NORM_CONTRADICTION",
    "EXACT_DUPLICATE",
    "TERM_CONFLICT",
    "MANDATE_OVERLAP",
}


def _ordinal_dugaar(num_str: str) -> str:
    """Return grammatically correct Mongolian ordinal suffix ('дугаар' or 'дүгээр')."""
    digits = re.sub(r"\D", "", num_str)
    if not digits:
        return "дугаар"
    val = int(digits)
    if val % 10 in (1, 4, 9) or val % 100 in (40, 90):
        return "дүгээр"
    return "дугаар"


def _ordinal_dah(num_str: str) -> str:
    """Return grammatically correct Mongolian locative ordinal suffix ('дахь' or 'дэх')."""
    digits = re.sub(r"\D", "", num_str)
    if not digits:
        return "дахь"
    val = int(digits)
    if val % 10 in (1, 4, 9) or val % 100 in (40, 90):
        return "дэх"
    return "дахь"


def format_provision_accusative(provision_code: str, prefix: str = "Төслийн") -> str:
    """Format a provision code like '5.1', '3.1.1', or 'annex.5.10' into parliamentary accusative phrasing."""
    cleaned = provision_code.strip().rstrip(".")
    if not cleaned:
        return f"{prefix} холбогдох зүйлийг"
    low = cleaned.lower()
    if low == "annex":
        return f"{prefix} Хавсралтыг"
    if low.startswith("annex."):
        sub = cleaned.split(".", 1)[1].strip()
        if not sub:
            return f"{prefix} Хавсралтыг"
        last = sub.split(".")[-1]
        return f"{prefix} Хавсралтын {sub} {_ordinal_dah(last)} заалтыг"
    parts = [p for p in cleaned.split(".") if p]
    if not parts:
        return f"{prefix} холбогдох зүйлийг"
    art = parts[0]
    art_phrase = f"{art} {_ordinal_dugaar(art)} зүйлийн"
    if len(parts) == 1 or (len(parts) == 2 and parts[1] == "0"):
        return f"{prefix} {art} {_ordinal_dugaar(art)} зүйлийг"
    para = f"{parts[0]}.{parts[1]}"
    if len(parts) == 2:
        return f"{prefix} {art_phrase} {para} {_ordinal_dah(parts[1])} хэсгийг"
    clause = cleaned
    last = parts[-1]
    return (
        f"{prefix} {art_phrase} {para} {_ordinal_dah(parts[1])} хэсгийн "
        f"{clause} {_ordinal_dah(last)} заалтыг"
    )


def format_companion_bill_prefix(law_title: str) -> str:
    """Format '<Хүчин төгөлдөр хууль>-д нэмэлт, өөрчлөлт оруулах тухай хуулийн төсөл'."""
    title = law_title.strip()
    if title.lower().endswith("хууль"):
        dative = re.sub(r"хууль$", "хуульд", title, flags=re.IGNORECASE)
    else:
        dative = f"{title}-д"
    return f"{dative} нэмэлт, өөрчлөлт оруулах тухай хуулийн төслийн"


def _strip_leading_code(text: str) -> str:
    return re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", text).strip()


def _dative_law_ref(law_title: str) -> str:
    title = law_title.strip()
    if title.endswith("хууль"):
        return f"{title}-ийн"
    return f"{title}-ын"


@dataclass
class CompanionAmendmentProposal:
    """Parliamentary ZZS (Зарчмын зөрүүтэй санал) or Companion Law Amendment proposal."""

    proposal_type: str  # "DRAFT_ZZS" | "COMPANION_AMENDMENT"
    target_law_title: str
    target_article_code: str
    target_source_url: str
    verbatim_active_text: str
    draft_conflict_excerpt: str
    amendment_wording: str
    legal_justification: str
    disclaimer: str = PRELIMINARY_DISCLAIMER_MN

    @property
    def verbatim_source_text(self) -> str:
        """Alias satisfying uniform finding interface."""
        return self.verbatim_active_text or self.draft_conflict_excerpt

    @property
    def source_url(self) -> str:
        """Alias satisfying uniform finding interface."""
        return self.target_source_url

    def to_dict(self) -> dict[str, str]:
        """Serialize proposal to dictionary including standard audit fields."""
        return {
            "proposal_type": self.proposal_type,
            "target_law_title": self.target_law_title,
            "target_article_code": self.target_article_code,
            "target_source_url": self.target_source_url,
            "source_url": self.source_url,
            "verbatim_active_text": self.verbatim_active_text,
            "verbatim_source_text": self.verbatim_source_text,
            "draft_conflict_excerpt": self.draft_conflict_excerpt,
            "amendment_wording": self.amendment_wording,
            "legal_justification": self.legal_justification,
            "disclaimer": self.disclaimer,
        }


ZZSLLMEnricher = Callable[
    [list[CompanionAmendmentProposal], str, list[dict[str, Any]], Sequence[LegalGapFinding]],
    Awaitable[list[CompanionAmendmentProposal]],
]


def _parse_zzs_proposals_json(raw_content: str) -> list[dict[str, Any]]:
    """Parse ZZS LLM JSON output, salvaging complete proposal objects if truncated."""
    from llm_overlap_auditor import parse_json_object_list

    return parse_json_object_list(raw_content, "proposals")


class ZZSCompanionGenerator:
    """Generates Mongolian parliamentary ЗЗС and Companion Law Amendment proposals."""

    def __init__(
        self,
        use_llm: bool = False,
        llm_enricher: Optional[ZZSLLMEnricher] = None,
    ) -> None:
        self.use_llm = use_llm
        self.llm_enricher = llm_enricher

    def _build_draft_zzs_body(
        self,
        overlap_type: str,
        draft_code: str,
        active_title: str,
        active_code: str,
        suggested_revision: str,
        term_match: Optional[str] = None,
    ) -> str:
        clean_suggested = _strip_leading_code(suggested_revision or "")
        if (
            clean_suggested
            and clean_suggested != "Өөрчлөлт оруулах шаардлагагүй."
            and not clean_suggested.lower().startswith(("өөрчлөлт оруулах шаардлагагүй", "хууль:", "бүлэг:"))
        ):
            return clean_suggested

        law_ref = f"{_dative_law_ref(active_title)} {active_code}"
        if overlap_type == "TERM_CONFLICT":
            term_lbl = term_match or "холбогдох нэр томьёо"
            return (
                f'"{term_lbl}" гэдэг нэр томьёог {law_ref}-д заасан утгаар ойлгож, '
                "давхардуулан тодорхойлохгүй."
            )
        if overlap_type == "EXACT_DUPLICATE":
            return f"Энэ харилцааг {law_ref}-д заасны дагуу зохицуулна."
        if overlap_type == "MANDATE_OVERLAP":
            return (
                f"Эрх бүхий байгууллагын бүрэн эрх, чиг үүргийг {law_ref}-аар тогтоосон "
                "хэмжээ хязгаарт нийцүүлэн хэрэгжүүлж, давхардсан чиг үүргийг хасна."
            )
        # NORM_CONTRADICTION
        return (
            f"Хэм хэмжээ, хугацаа, зөвшөөрлийн нөхцөлийг {law_ref}-д заасан шаардлагад "
            "бүрэн нийцүүлэн мөрдөнө."
        )

    def _build_companion_body(
        self,
        overlap_type: str,
        draft_title: str,
        active_title: str,
        active_code: str,
        active_text: str,
        draft_text: str,
    ) -> str:
        active_clean = _strip_leading_code(active_text)
        draft_clean = _strip_leading_code(draft_text)
        if overlap_type == "NORM_CONTRADICTION":
            return (
                f"{active_clean} Харин «{draft_title}»-д тусгасан тусгай нөхцөл, хугацааг "
                "хэрэгжүүлэх тохиолдолд мөн хуульд заасан журмаар уялдуулан зохицуулна."
            )
        if overlap_type == "MANDATE_OVERLAP":
            return (
                f"{active_clean} «{draft_title}»-аар олгосон тусгай чиг үүргийг давхардуулахгүйгээр "
                "эрх бүхий байгууллагын чиг үүргийн хуваарилалтад уялдуулан хэрэгжүүлнэ."
            )
        if overlap_type == "TERM_CONFLICT":
            return (
                f"{active_clean} Мөн «{draft_title}»-ын хүрээнд хэрэглэх нэр томьёоны уялдааг "
                f"дараах байдлаар тодотгоно: {draft_clean}"
            )
        return (
            f"{active_clean} Энэ зүйлд заасан зохицуулалтыг «{draft_title}»-ын тусгай "
            "хэм хэмжээтэй уялдуулан хэрэглэнэ."
        )

    def _legal_justification(
        self,
        proposal_type: str,
        overlap_type: str,
        draft_title: str,
        draft_code: str,
        active_title: str,
        active_code: str,
    ) -> str:
        if proposal_type == "DRAFT_ZZS":
            return (
                f"Монгол Улсын Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйл (хүчин төгөлдөр "
                f"хуультай зөрчилдөхгүй, давхардуулахгүй, нэр томьёо нэг мөр байх) болон 30 дугаар "
                f"зүйлийн (өөр хуулиар зохицуулсан харилцаанд шууд ишлэл хийх) шаардлага, Монгол Улсын "
                f"Их Хурлын чуулганы хуралдааны дэгийн тухай хуулийн 4.1.4-т заасан зарчмын зөрүүтэй "
                f"саналын журмыг үндэслэн «{draft_title}» төслийн {draft_code} дахь заалт нь "
                f"«{active_title}»-ийн {active_code} ({overlap_type}) заалттай нийцэхгүй байгааг арилгав."
            )
        return (
            f"Монгол Улсын Хууль тогтоомжийн тухай хуулийн 16 дугаар зүйлийн 16.3 дахь хэсэг "
            f"(дагалдах нэмэлт, өөрчлөлтийн төслийг хамт боловсруулах), 28 дугаар зүйлийн 28.8.6 дахь "
            f"заалт (дагаж мөрдөх хугацаа), 40 дүгээр зүйлийн 40.1.4 дэх заалтыг тус тус үндэслэн "
            f"«{draft_title}» төслийн {draft_code} дахь зохицуулалтыг батлах тохиолдолд хүчин төгөлдөр "
            f"«{active_title}»-ийн {active_code} дахь заалттай ({overlap_type}) үүсэх зөрчил, "
            f"давхардлыг арилган хууль хоорондын уялдааг хангах зорилгоор дагалдах хуулийн төсөл боловсруулав."
        )

    def generate(
        self,
        draft_title: str,
        findings: list[dict[str, Any]],
        gaps: Sequence[LegalGapFinding] = (),
    ) -> list[CompanionAmendmentProposal]:
        """Generate ЗЗС draft amendments and companion law amendment proposals."""
        proposals: list[CompanionAmendmentProposal] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for f in findings:
            overlap_type = str(f.get("overlap_type") or "")
            if overlap_type not in ACTIONABLE_OVERLAP_TYPES:
                continue

            draft_code = str(f.get("draft_provision_code") or "1.1")
            active_title = str(f.get("matched_act_title") or "Холбогдох хүчин төгөлдөр хууль")
            active_code = str(f.get("matched_provision_code") or "1.1")
            verbatim_active = str(
                f.get("matched_raw_text")
                or f.get("verbatim_active_text")
                or f.get("matched_contextual_text")
                or ""
            ).strip()
            draft_excerpt = str(
                f.get("draft_raw_text")
                or f.get("draft_conflict_excerpt")
                or f.get("draft_contextual_text")
                or ""
            ).strip()
            if not verbatim_active:
                verbatim_active = draft_excerpt

            target_url = resolve_verified_legalinfo_url(
                law_title=active_title,
                explicit_url=f.get("matched_source_url") or f.get("source_url"),
                law_id=f.get("law_id"),
            )
            suggested_rev = str(f.get("suggested_draft_revision") or "")
            term_match = f.get("term_match")

            # 1. Төсөлд оруулах өөрчлөлт (Draft Amendment / ЗЗС)
            zzs_key = ("DRAFT_ZZS", draft_title, draft_code)
            if zzs_key not in seen_keys:
                seen_keys.add(zzs_key)
                new_body = self._build_draft_zzs_body(
                    overlap_type=overlap_type,
                    draft_code=draft_code,
                    active_title=active_title,
                    active_code=active_code,
                    suggested_revision=suggested_rev,
                    term_match=str(term_match) if term_match else None,
                )
                draft_loc = format_provision_accusative(draft_code, prefix="Төслийн")
                zzs_wording = f'«{draft_loc} "{new_body}" гэж өөрчлөн найруулах»'
                proposals.append(
                    CompanionAmendmentProposal(
                        proposal_type="DRAFT_ZZS",
                        target_law_title=draft_title,
                        target_article_code=draft_code,
                        target_source_url=target_url,
                        verbatim_active_text=verbatim_active,
                        draft_conflict_excerpt=draft_excerpt,
                        amendment_wording=zzs_wording,
                        legal_justification=self._legal_justification(
                            "DRAFT_ZZS",
                            overlap_type,
                            draft_title,
                            draft_code,
                            active_title,
                            active_code,
                        ),
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    )
                )

            # 2. Дагалдах хуулийн төсөл (Companion Law Amendment)
            # Appropriate when harmonizing the active conflicting law is warranted
            should_emit_companion = overlap_type in {
                "NORM_CONTRADICTION",
                "MANDATE_OVERLAP",
                "TERM_CONFLICT",
            } or bool(f.get("harmonize_active"))
            if should_emit_companion:
                comp_key = ("COMPANION_AMENDMENT", active_title, active_code)
                if comp_key not in seen_keys:
                    seen_keys.add(comp_key)
                    bill_prefix = format_companion_bill_prefix(active_title)
                    active_loc = format_provision_accusative(active_code, prefix=f"{active_title}-ийн")
                    comp_body = self._build_companion_body(
                        overlap_type=overlap_type,
                        draft_title=draft_title,
                        active_title=active_title,
                        active_code=active_code,
                        active_text=verbatim_active,
                        draft_text=draft_excerpt,
                    )
                    comp_wording = (
                        f'«{bill_prefix} 1 дүгээр зүйл. {active_loc} дараах байдлаар өөрчлөн найруулсугай: '
                        f'"{comp_body}". '
                        f"2 дугаар зүйл. Энэ хуулийг {draft_title} хүчин төгөлдөр болсон өдрөөс эхлэн дагаж мөрдөнө.»"
                    )
                    proposals.append(
                        CompanionAmendmentProposal(
                            proposal_type="COMPANION_AMENDMENT",
                            target_law_title=active_title,
                            target_article_code=active_code,
                            target_source_url=target_url,
                            verbatim_active_text=verbatim_active,
                            draft_conflict_excerpt=draft_excerpt,
                            amendment_wording=comp_wording,
                            legal_justification=self._legal_justification(
                                "COMPANION_AMENDMENT",
                                overlap_type,
                                draft_title,
                                draft_code,
                                active_title,
                                active_code,
                            ),
                            disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        )
                    )

        # 3. Generate ЗЗС / Companion proposals for structural LegalGapFindings
        for gap in gaps:
            if gap.gap_type == "MISSING_COMPANION_AMENDMENT":
                g_key = ("COMPANION_AMENDMENT", gap.gap_type, gap.source_url)
                if g_key in seen_keys:
                    continue
                seen_keys.add(g_key)
                target_law = "Холбогдох хүчин төгөлдөр хууль"
                if "16530780109311" in gap.source_url:
                    target_law = "Зөвшөөрөл, мэдэгдлийн тухай хууль"
                elif "8665" in gap.source_url:
                    target_law = "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль"
                elif "8935" in gap.source_url:
                    target_law = "Байгаль орчныг хамгаалах тухай хууль"
                bill_prefix = format_companion_bill_prefix(target_law)
                proposals.append(
                    CompanionAmendmentProposal(
                        proposal_type="COMPANION_AMENDMENT",
                        target_law_title=target_law,
                        target_article_code="Шинэ зүйл",
                        target_source_url=resolve_verified_legalinfo_url(target_law, explicit_url=gap.source_url),
                        verbatim_active_text=gap.verbatim_source_text or draft_title,
                        draft_conflict_excerpt=gap.verbatim_source_text or draft_title,
                        amendment_wording=(
                            f"«{bill_prefix} 1 дүгээр зүйл. {target_law}-ийн холбогдох хэсгийг «{draft_title}»-тай "
                            "уялдуулан нэмэлт, өөрчлөлт оруулсугай. "
                            f"2 дугаар зүйл. Энэ хуулийг {draft_title} хүчин төгөлдөр болсон өдрөөс эхлэн дагаж мөрдөнө.»"
                        ),
                        legal_justification=(
                            f"{gap.legal_basis}-ийг үндэслэн {gap.missing_element} шаардлагыг хангах зорилгоор "
                            "дагалдах хуулийн төсөл боловсруулах санал."
                        ),
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    )
                )
            else:
                g_key = ("DRAFT_ZZS", draft_title, gap.gap_type)
                if g_key in seen_keys:
                    continue
                seen_keys.add(g_key)
                proposals.append(
                    CompanionAmendmentProposal(
                        proposal_type="DRAFT_ZZS",
                        target_law_title=draft_title,
                        target_article_code="Нэмэлт зүйл",
                        target_source_url=resolve_verified_legalinfo_url(explicit_url=gap.source_url),
                        verbatim_active_text=gap.verbatim_source_text or draft_title,
                        draft_conflict_excerpt=gap.verbatim_source_text or draft_title,
                        amendment_wording=(
                            f'«Төслийн сүүлийн зүйлийн өмнө дор дурдсан агуулгатай зүйл нэмэх: "{gap.recommendation}"»'
                        ),
                        legal_justification=(
                            f"{gap.legal_basis}-ийг үндэслэн төсөлд орхигдсон «{gap.missing_element}»-ийг "
                            "нөхөн тусгах зарчмын зөрүүтэй санал."
                        ),
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    )
                )

        return proposals

    async def generate_with_optional_llm(
        self,
        draft_title: str,
        findings: list[dict[str, Any]],
        gaps: Sequence[LegalGapFinding] = (),
        use_llm: Optional[bool] = None,
    ) -> list[CompanionAmendmentProposal]:
        """Generate proposals deterministically and optionally enrich via async LLM hook."""
        proposals = self.generate(draft_title, findings, gaps=gaps)
        should_use_llm = self.use_llm if use_llm is None else use_llm
        if should_use_llm and self.llm_enricher is not None:
            return await self.llm_enricher(proposals, draft_title, findings, gaps)
        return proposals

    def _coerce_gap_findings(self, gap_findings: Sequence[Any]) -> list[LegalGapFinding]:
        converted: list[LegalGapFinding] = []
        for g in gap_findings:
            if isinstance(g, LegalGapFinding):
                converted.append(g)
            elif isinstance(g, dict):
                basis = str(g.get("legal_basis") or "Хууль тогтоомжийн тухай хуулийн 28, 29 дүгээр зүйл")
                converted.append(
                    LegalGapFinding(
                        gap_type=str(g.get("gap_type") or "MISSING_ELEMENT"),
                        severity=str(g.get("severity") or "MEDIUM"),
                        title=str(g.get("title") or ""),
                        description=str(g.get("description") or ""),
                        missing_element=str(g.get("missing_element") or g.get("title") or ""),
                        recommendation=str(g.get("recommendation") or ""),
                        legal_basis=basis,
                        disclaimer=str(g.get("disclaimer") or PRELIMINARY_DISCLAIMER_MN),
                        verbatim_source_text=str(g.get("verbatim_source_text") or ""),
                        source_url=str(g.get("source_url") or KHTTKH_SOURCE_URL),
                        legal_basis_url=str(g.get("legal_basis_url") or KHTTKH_SOURCE_URL),
                        matched_act_url=str(g.get("matched_act_url") or ""),
                    )
                )
        return converted

    def _proposal_to_bundle_item(self, prop: CompanionAmendmentProposal, draft_title: str) -> dict[str, str]:
        d = prop.to_dict()
        d["bill_title"] = draft_title
        d["provision_reference"] = prop.target_article_code
        d["redraft_proposal"] = prop.amendment_wording
        d["rationale"] = prop.legal_justification
        return d

    async def generate_with_llm(
        self,
        draft_title: str,
        findings: list[dict[str, Any]],
        gap_findings: list[dict[str, Any]],
        kg_insights: list[dict[str, Any]],
        auditor: Any = None,
        max_proposals: int = 8,
        use_llm: bool = True,
    ) -> tuple[dict[str, Any], list[str]]:
        """Generate grounded parliamentary ЗЗС bundle, enriched via 2-tier OpenRouter LLM when available."""
        converted_gaps = self._coerce_gap_findings(gap_findings)
        proposals = self.generate(draft_title, findings, gaps=converted_gaps)

        # Include KG mandate collision / cascade insights if not already represented
        existing_laws = {p.target_law_title for p in proposals}
        for ins in kg_insights:
            if not isinstance(ins, dict):
                continue
            itype = str(ins.get("insight_type") or "")
            if itype not in {"MANDATE_COLLISION", "CASCADE_IMPACT"}:
                continue
            involved = [str(x) for x in (ins.get("involved_laws") or []) if str(x).strip()]
            target_law = next((law for law in involved if law != draft_title), draft_title)
            if target_law in existing_laws and len(proposals) >= max(1, max_proposals):
                continue
            existing_laws.add(target_law)
            src_urls = [str(u) for u in (ins.get("source_urls") or []) if str(u).strip()]
            raw_url = str(ins.get("source_url") or (src_urls[0] if src_urls else ""))
            verified_url = resolve_verified_legalinfo_url(target_law, explicit_url=raw_url or None)
            verbatim = str(ins.get("verbatim_source_text") or ins.get("path_description") or draft_title).strip()
            rec = str(ins.get("recommendation") or "").strip()
            proposals.append(
                CompanionAmendmentProposal(
                    proposal_type="DRAFT_ZZS",
                    target_law_title=draft_title,
                    target_article_code="Бүрэн эрхийн зүйл",
                    target_source_url=verified_url,
                    verbatim_active_text=verbatim,
                    draft_conflict_excerpt=verbatim,
                    amendment_wording=(
                        f'«Төслийн холбогдох зүйлд: "{rec or "Эрх бүхий байгууллагын чиг үүргийг хүчин төгөлдөр хуультай давхардуулахгүйгээр зааглан тогтооно."}" гэж өөрчлөн найруулах»'
                    ),
                    legal_justification=(
                        "Монгол Улсын Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлд заасны дагуу "
                        f"{ins.get('agency_name') or 'төрийн байгууллага'}-ын «{ins.get('domain_label') or 'чиг үүрэг'}» "
                        "давхардлыг арилгав."
                    ),
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                )
            )

        cap = max(1, max_proposals) if max_proposals > 0 else len(proposals)
        selected = proposals[:cap]
        bundle_items = [self._proposal_to_bundle_item(p, draft_title) for p in selected]
        warnings: list[str] = []

        def _build_bundle(items: list[dict[str, str]], engine: str) -> dict[str, Any]:
            return {
                "draft_title": draft_title,
                "document_title": (
                    f"«{draft_title}»-д өргөн мэдүүлэх зарчмын зөрүүтэй санал болон "
                    "дагалдах хуулийн төслийн багц"
                ),
                "proposals": items,
                "draft_zzs": [x for x in items if x.get("proposal_type") == "DRAFT_ZZS"],
                "companion_amendments": [x for x in items if x.get("proposal_type") == "COMPANION_AMENDMENT"],
                "kg_summary_count": len(kg_insights),
                "engine": engine,
                "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            }

        if not bundle_items or not use_llm:
            return (_build_bundle(bundle_items, "deterministic"), warnings)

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
                    "ЗЗС-ийн LLM найруулга хийгдсэнгүй (API client тохируулаагүй тул "
                    "дүрэмд суурилсан загвар буцаалаа)."
                )
                logger.warning(msg)
                warnings.append(msg)
                if hasattr(auditor, "record_warning"):
                    auditor.record_warning(msg, is_fallback=True)
            return (_build_bundle(bundle_items, "deterministic_fallback"), warnings)

        # Build allowed-law context to block hallucinated citations in LLM wording
        context_parts = [draft_title, *_STANDARD_BASIS_LAWS]
        for f in findings:
            context_parts.extend(
                [
                    str(f.get("matched_act_title") or ""),
                    str(f.get("draft_raw_text") or ""),
                    str(f.get("matched_raw_text") or ""),
                ]
            )
        for g in converted_gaps:
            context_parts.extend([g.title, g.description, g.verbatim_source_text, g.legal_basis])
        for ins in kg_insights:
            if isinstance(ins, dict):
                context_parts.extend([str(x) for x in (ins.get("involved_laws") or [])])
                context_parts.append(str(ins.get("verbatim_source_text") or ""))
        allowed_context = re.sub(
            r"/\s*шинэчилсэн\s+найруулга\s*/",
            "",
            " ".join(context_parts).lower(),
        )

        fast_model = (
            getattr(auditor, "fast_model", None)
            or os.getenv("LLM_FAST_MODEL")
            or getattr(auditor, "model", None)
            or "google/gemini-2.5-flash-lite"
        )
        strong_model = getattr(auditor, "model", None) or fast_model
        fallback_model = getattr(auditor, "fallback_model", None) or ""
        ai_mode = getattr(auditor, "ai_mode", "cloud")
        use_two_tier = bool(getattr(auditor, "use_two_tier", True))

        system_prompt = (
            "Та бол Монгол Улсын Их Хурлын Тамгын газрын хуулийн төсөл боловсруулах ахлах хуульч юм. "
            "Өгөгдсөн эх заалтууд, зөрчил/давхардлын дүгнэлт, цоорхой болон KG чиг үүргийн давхцалд "
            "үндэслэн Монгол Улсын Их Хурлын чуулганы хуралдааны дэгийн тухай хууль болон Хууль тогтоомжийн "
            "тухай хуулийн 29, 30 дугаар зүйлд бүрэн нийцсэн «Зарчмын зөрүүтэй санал» (ЗЗС) болон дагалдах "
            "хуулийн томьёоллыг найруулна уу.\n"
            "Хатуу дүрэм:\n"
            "- Зөвхөн өгөгдсөн хуулийн нэрс ба ХТтХ 29-30-ийг ашигла; өөр хуулийн нэр бүү зохио.\n"
            '- "provision_reference" талбарт ЗӨВХӨН товч зүйл, хэсэг, заалтын дугаар '
            '(жишээ нь: "6.1", "29.13", "Хавсралт 5.10") бичнэ үү; урт тайлбар эсвэл хуулийн нэр бүү бич.\n'
            "- Томьёолол болон үндэслэлийг товч (redraft_proposal болон rationale тус бүр 1–3 өгүүлбэр), "
            "хууль зүйн оновчтой найруулгаар бичнэ үү.\n"
            "- Зөвхөн JSON объект буцаа: "
            '{"proposals": [{"index": 0, "provision_reference": "...", "redraft_proposal": "...", "rationale": "..."}]}'
        )
        kg_summary = [
            {
                "insight_type": ins.get("insight_type"),
                "agency_name": ins.get("agency_name"),
                "domain_label": ins.get("domain_label"),
                "involved_laws": ins.get("involved_laws"),
            }
            for ins in kg_insights[:5]
            if isinstance(ins, dict)
        ]

        async def _call_zzs_model(model_name: str, prompt_text: str, tier: str) -> list[dict[str, Any]]:
            from llm_overlap_auditor import call_json_chat_completion

            resp = await call_json_chat_completion(
                client,
                model_name=model_name,
                temperature=0.15,
                max_tokens=6000,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_text},
                ],
                timeout=90.0,
            )
            if hasattr(auditor, "record_usage"):
                auditor.record_usage(resp, tier=tier)
            raw_content = resp.choices[0].message.content or "{}"
            return _parse_zzs_proposals_json(raw_content)

        by_idx: dict[int, dict[str, Any]] = {}
        any_llm_succeeded = False

        can_two_tier = (
            use_two_tier
            and ai_mode == "cloud"
            and bool(fast_model)
            and bool(strong_model)
            and fast_model != strong_model
        )
        has_high = any(str(f.get("severity") or "").upper() == "HIGH" for f in findings) or any(
            g.severity == "HIGH" for g in converted_gaps
        )

        batch_size = 3
        total_items = len(bundle_items)
        for batch_num, start in enumerate(range(0, total_items, batch_size), start=1):
            batch_indices = range(start, min(start + batch_size, total_items))
            payload_input = {
                "draft_title": draft_title,
                "baseline_proposals": [
                    {
                        "index": idx,
                        "proposal_type": bundle_items[idx]["proposal_type"],
                        "target_law_title": bundle_items[idx]["target_law_title"],
                        "provision_reference": bundle_items[idx]["provision_reference"],
                        "verbatim_active_text": bundle_items[idx]["verbatim_active_text"][:500],
                        "draft_conflict_excerpt": bundle_items[idx]["draft_conflict_excerpt"][:500],
                        "baseline_redraft": bundle_items[idx]["redraft_proposal"],
                        "baseline_rationale": bundle_items[idx]["rationale"],
                    }
                    for idx in batch_indices
                ],
                "kg_insights_summary": kg_summary,
            }
            user_prompt = json.dumps(payload_input, ensure_ascii=False)

            batch_items_out: Optional[list[dict[str, Any]]] = None
            batch_errors: list[str] = []

            if can_two_tier:
                try:
                    tier1_items = await _call_zzs_model(fast_model, user_prompt, tier="tier1")
                    batch_items_out = tier1_items
                    if has_high:
                        verify_prompt = (
                            f"{user_prompt}\n\n"
                            f"Эхний шатны ЗЗС найруулга ({fast_model}):\n"
                            f"{json.dumps({'proposals': tier1_items}, ensure_ascii=False)}\n"
                            "Дээрх саналын зүйл заалт, ХТтХ 29-30-ын үндэслэлийг эцсийн байдлаар нягтлан сайжруулж JSON буцаа."
                        )
                        t2_errors: list[str] = []
                        for model_name in [strong_model, fallback_model]:
                            if not model_name:
                                continue
                            try:
                                batch_items_out = await _call_zzs_model(model_name, verify_prompt, tier="tier2")
                                break
                            except Exception as exc:
                                t2_errors.append(f"{model_name}: {exc}")
                        else:
                            warn = (
                                f"ЗЗС багц #{batch_num} Tier-2 баталгаажуулалт амжилтгүй ({'; '.join(t2_errors)}); "
                                f"Tier-1 ({fast_model}) найруулгыг хадгаллаа."
                            )
                            logger.warning(warn)
                            warnings.append(warn)
                            if hasattr(auditor, "record_warning"):
                                auditor.record_warning(warn, is_fallback=False)
                except Exception as exc:
                    batch_errors.append(f"{fast_model}: {exc}")

            if batch_items_out is None:
                for model_name in [strong_model, fallback_model]:
                    if not model_name:
                        continue
                    try:
                        batch_items_out = await _call_zzs_model(model_name, user_prompt, tier="tier2")
                        break
                    except Exception as exc:
                        batch_errors.append(f"{model_name}: {exc}")

            if batch_items_out is None and len(batch_indices) > 1:
                single_recovered: list[dict[str, Any]] = []
                single_errors: list[str] = []
                for idx in batch_indices:
                    single_payload = {
                        "draft_title": draft_title,
                        "baseline_proposals": [
                            {
                                "index": idx,
                                "proposal_type": bundle_items[idx]["proposal_type"],
                                "target_law_title": bundle_items[idx]["target_law_title"],
                                "provision_reference": bundle_items[idx]["provision_reference"],
                                "verbatim_active_text": bundle_items[idx]["verbatim_active_text"][:500],
                                "draft_conflict_excerpt": bundle_items[idx]["draft_conflict_excerpt"][:500],
                                "baseline_redraft": bundle_items[idx]["redraft_proposal"],
                                "baseline_rationale": bundle_items[idx]["rationale"],
                            }
                        ],
                        "kg_insights_summary": kg_summary,
                    }
                    single_prompt = json.dumps(single_payload, ensure_ascii=False)
                    item_ok: Optional[list[dict[str, Any]]] = None
                    item_errs: list[str] = []
                    for model_name in [strong_model, fallback_model]:
                        if not model_name:
                            continue
                        try:
                            item_ok = await _call_zzs_model(model_name, single_prompt, tier="tier2")
                            break
                        except Exception as exc:
                            item_errs.append(f"{model_name}: {exc}")
                    if item_ok:
                        for item in item_ok:
                            if isinstance(item, dict):
                                item.setdefault("index", idx)
                                single_recovered.append(item)
                    elif item_errs:
                        single_errors.append(f"#{idx + 1} ({'; '.join(item_errs)})")
                if single_recovered:
                    batch_items_out = single_recovered
                if single_errors and not single_recovered:
                    batch_errors = single_errors
                elif single_errors:
                    partial_warn = f"ЗЗС хэсэгчилсэн саналд LLM амжилтгүй: {'; '.join(single_errors)}"
                    logger.warning(partial_warn)
                    warnings.append(partial_warn)
                    if hasattr(auditor, "record_warning"):
                        auditor.record_warning(partial_warn, is_fallback=True)

            if batch_items_out is None:
                warn = (
                    f"ЗЗС багц #{batch_num}-ийн LLM найруулга амжилтгүй боллоо: "
                    f"{'; '.join(batch_errors) or 'unknown error'}"
                )
                logger.warning(warn)
                warnings.append(warn)
                if hasattr(auditor, "record_warning"):
                    auditor.record_warning(warn, is_fallback=True)
            else:
                any_llm_succeeded = True
                for pos, item in enumerate(batch_items_out):
                    if not isinstance(item, dict):
                        continue
                    raw_idx = item.get("index", start + pos)
                    try:
                        idx = int(raw_idx)
                    except (TypeError, ValueError):
                        idx = start + pos
                    by_idx[idx] = item

        if not any_llm_succeeded:
            return (_build_bundle(bundle_items, "deterministic_fallback"), warnings)

        enriched: list[dict[str, str]] = []
        for idx, base in enumerate(bundle_items):
            merged = dict(base)
            upd = by_idx.get(idx)
            if upd is not None:
                redraft = str(upd.get("redraft_proposal") or upd.get("amendment_wording") or "").strip()
                if redraft:
                    hallucinated = False
                    for mentioned in _ANY_LAW_MENTION_RE.findall(redraft):
                        if not _law_mention_in_context(mentioned, allowed_context):
                            hallucinated = True
                            warn = (
                                f"ЗЗС #{idx + 1} саналд эх баримтад байхгүй хууль "
                                f"(«{mentioned.strip()}») дурдсан тул "
                                "дүрэмд суурилсан томьёоллыг хадгаллаа."
                            )
                            logger.warning(warn)
                            warnings.append(warn)
                            break
                    if not hallucinated:
                        merged["amendment_wording"] = redraft
                        merged["redraft_proposal"] = redraft

                rationale = str(upd.get("rationale") or upd.get("legal_justification") or "").strip()
                if rationale:
                    merged["legal_justification"] = rationale
                    merged["rationale"] = rationale

                prov_ref = str(upd.get("provision_reference") or "").strip()
                if prov_ref and len(prov_ref) <= 48 and "—" not in prov_ref and "(" not in prov_ref:
                    merged["target_article_code"] = prov_ref
                    merged["provision_reference"] = prov_ref
            enriched.append(merged)

        return (_build_bundle(enriched, "llm"), warnings)
