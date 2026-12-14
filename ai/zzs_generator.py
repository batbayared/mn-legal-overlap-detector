"""Mongolian Parliamentary ZZS (Зарчмын зөрүүтэй санал) & Companion Amendment Generator."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from ai.gap_detector import (
    PRELIMINARY_DISCLAIMER_MN,
    LegalGapFinding,
    resolve_verified_legalinfo_url,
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
    """Format a provision code like '5.1' or '3.1.1' into parliamentary accusative phrasing."""
    cleaned = provision_code.strip().rstrip(".")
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
