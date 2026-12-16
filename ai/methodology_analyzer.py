"""Deterministic Mongolian legislative methodology analyzer (v2.1).

Grounds structural, citation, 7.3.6 prohibition-to-sanction, 5-dimension matrix,
and subordinate-act delegation checks in binding Mongolian statutes:
- Хууль тогтоомжийн тухай хууль (ХТтХ, 2015)
- ЗГ-ын 2016 оны 59 дүгээр тогтоолын хавсралт (Аргачлал)
- Захиргааны ерөнхий хууль (ЗЕХ, 2015) 40.2.3, 40.3
while attaching ХЗДХС-84 (2010) technical criterion codes for audit traceability.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    ZEKH_SOURCE_URL,
    LegalGapFinding,
    resolve_verified_legalinfo_url,
)
from mn_legal_overlap_mvp import LAW_REF_RE, ParsedActResult, ParsedProvision, normalize_term

DocumentType = Literal["law_draft", "subordinate_act"]

_SUBORDINATE_HINTS_RE = re.compile(
    r"(?:тушаал|тогтоол|журам|дүрэм|заавар|захирамж|захиргааны\s+хэм\s+хэмжээний\s+акт|"
    r"тушаах\s+нь|тогтоох\s+нь|сайдын\s+тушаал|засгийн\s+газрын\s+тогтоол)",
    re.IGNORECASE,
)
_LAW_DRAFT_TITLE_RE = re.compile(r"(?:хуулийн\s+төсөл|тухай\s+хууль|ерөнхий\s+хууль)$", re.IGNORECASE)

# --- Check 1: Citation patterns ---
_INTERNAL_ART_CLAUSE_RE = re.compile(
    r"энэ\s+хуулийн\s+(\d+)\s*(?:дугаар|дүгээр|-р)\s+зүйлийн\s+(\d+(?:\.\d+)*)",
    re.IGNORECASE,
)
_INTERNAL_DOT_LIST_RE = re.compile(
    r"энэ\s+хуулийн\s+((?:\d+\.\d+(?:\.\d+)*)(?:\s*(?:,|болон|ба|эсхүл|буюу)\s*\d+\.\d+(?:\.\d+)*)+)",
    re.IGNORECASE,
)
_INTERNAL_DOT_CODE_RE = re.compile(
    r"энэ\s+хуулийн\s+(\d+\.\d+(?:\.\d+)*)(?:\s*(?:дэх|дахь|дугаар|дүгээр|-р|-т|-д|-ийн|-ийг))?",
    re.IGNORECASE,
)
_AMBIGUOUS_CHARTER_REF_RE = re.compile(
    r"(?:^|[\s,;(])(?:дүрмийн|журмын)\s+(\d+)\s*(?:дугаар|дүгээр|-р)\s+зүйл",
    re.IGNORECASE,
)
_REPEAL_NOTE_RE = re.compile(r"(?:хүчингүй\s+болсон|хүчингүй\s+болсонд\s+тооцох)", re.IGNORECASE)

# --- Check 2: 7.3.6 Prohibition <-> Sanction ---
_PROHIBITION_RE = re.compile(r"(?:хориглоно|хориглох)", re.IGNORECASE)
_OBLIGATION_RE = re.compile(r"(?:үүрэгтэй|заавал\s+[а-яөүё]+(?:на|нэ|но|нө))", re.IGNORECASE)
_DEADLINE_OBLIGATION_RE = re.compile(
    r"\b\d+\s*(?:ажлын\s+)?(?:хоног|цаг|өдөр|сар)(?:т|ийн\s+дотор)\b"
    r"[^\n.]{0,120}(?:шийдвэрлэнэ|мэдэгдэнэ|хүргүүлнэ|тайлагнана|бүртгэнэ|олгоно|хянана|гаргана)",
    re.IGNORECASE,
)
_SANCTION_CLAUSE_RE = re.compile(
    r"(?:хариуцлага\s+хүлээлгэнэ|торгох|торгууль|шийтгэнэ|сахилгын\s+шийтгэл|"
    r"зөрчлийн\s+тухай\s+хуул|эрүүгийн\s+хуул|төрийн\s+албаны\s+тухай\s+хуул)",
    re.IGNORECASE,
)
_CATCHALL_SANCTION_RE = re.compile(r"энэ\s+(?:хуулийг|журмыг|дүрмийг)\s+зөрчсөн", re.IGNORECASE)
_PRIVATE_SANCTIONED_RE = re.compile(r"(?:хүн|иргэн|хуулийн\s+этгээд|гүйцэтгэгч|оролцогч)", re.IGNORECASE)
_STATE_SANCTIONED_RE = re.compile(
    r"(?:албан\s+тушаалтан|төрийн\s+албан\s+хаагч|төрийн\s+албаны\s+тухай\s+хуул|захиалагч\s+байгууллага)",
    re.IGNORECASE,
)
_STATE_ACTOR_DUTY_RE = re.compile(
    r"(?:яам|засгийн\s+газар|төрийн\s+захиргааны|агентлаг|эрх\s+бүхий\s+байгууллага|захиалагч)",
    re.IGNORECASE,
)

# --- Check 3: M&E ---
_ME_KEYWORDS_RE = re.compile(
    r"(?:хяналт[-\s]*шинжилгээ|үнэлгээ|хяналт\s+тави|улсын\s+хяналт|"
    r"тайлагна|аудит|мониторинг|хянан\s+шалга|хяналт\s+хэрэгжүүл)",
    re.IGNORECASE,
)
_INSTITUTIONAL_WORK_RE = re.compile(
    r"(?:бүрэн\s+эрх|чиг\s+үүрэг|хэрэгжүүлнэ|хөтөлбөр|олгоно|бүртгэнэ|шалгаруулна)",
    re.IGNORECASE,
)

# --- Check 4: Declaratory without procedure ---
_DECLARATORY_PHRASE_RE = re.compile(
    r"(?:төрийн\s+(?:хамгаалалтад|ивээлд|онцгой\s+анхааралд)\s+байна|"
    r"төрөөс\s+(?:бүх\s+талаар\s+)?дэмжинэ|дэмжлэг\s+үзүүлнэ|онцгой\s+анхаарна)",
    re.IGNORECASE,
)
_OPERATIONAL_PROC_RE = re.compile(
    r"(?:журмаар|журмыг|аргачлал|шалгуур|нөхцөл|хэмжээ|хугацаа|санхүүжүүл|тогтооно|хэлбэрээр|шийдвэрлэнэ)",
    re.IGNORECASE,
)

# --- Check 5: Funding / owner ---
_FUNDING_TRIGGER_RE = re.compile(
    r"(?:сан\s+байгуул|сан\s+бүрдүүл|зөвлөл\s+байгуул|хороо\s+байгуул|төв\s+байгуул|"
    r"хөтөлбөр\s+(?:батал|хэрэгжүүл)|тэтгэлэг|урамшуулал|нөхөн\s+олговор|санхүүгийн\s+дэмжлэг)",
    re.IGNORECASE,
)
_FUNDING_SOURCE_RE = re.compile(
    r"(?:улсын\s+төсөв|орон\s+нутгийн\s+төсөв|төсвөөс\s+санхүүжүүл|санхүүжилтийн\s+эх\s+үүсвэр|"
    r"төсвийн\s+тухай\s+хуул|хандив|зээл|тусламж|өөрийн\s+орлого|хураамжийн\s+орлого|санхүүжүүлнэ)",
    re.IGNORECASE,
)

# --- Check 6: Authority type misclassification ---
_DUTY_TITLE_RE = re.compile(r"(?:үүрэг|эрх,\s*үүрэг|эрх\s+ба\s+үүрэг)", re.IGNORECASE)
_PLENARY_TITLE_RE = re.compile(r"(?:бүрэн\s+эрх|чиг\s+үүрэг)", re.IGNORECASE)
_PLENARY_IN_CLAUSE_RE = re.compile(
    r"(?:бүрэн\s+эрхтэй|чиг\s+үүргийг\s+хэрэгжүүлнэ|улсын\s+хяналт\s+тавина|"
    r"хэм\s+хэмжээний\s+акт\s+батална|төрийн\s+бодлого\s+боловсруулна)",
    re.IGNORECASE,
)

# --- Check 7: Ambiguous drafting ---
_SHORT_NAME_DEF_RE = re.compile(
    r"цаашид\s+[«\"„'\(]?([А-ЯӨҮЁA-Z][А-ЯӨҮЁа-яөүёA-Za-z0-9\-\s]{1,36}?)[»\"”'\)]?\s+(?:гэх|гэнэ)",
)
_ARCHAIC_TERM_RE = re.compile(r"(?<![а-яөүёa-z])(?:пүүс|артель)(?:ийн|ийг|эд|ээр|ээс|үүд)?(?![а-яөүёa-z])", re.IGNORECASE)
_PLEONASM_RE = re.compile(r"манай\s+орны,?\s*эсвэл\s*монгол\s+улс", re.IGNORECASE)
_APPOINT_RE = re.compile(r"(?:томилно|томилох\b)", re.IGNORECASE)
_DISMISS_RE = re.compile(
    r"(?:чөлөөлнө|чөлөөлөх|огцруул|эргүүлэн\s+татах|дуусгавар\s+болох|татан\s+буулгах)",
    re.IGNORECASE,
)
_UNQUALIFIED_DOCTOR_RE = re.compile(
    r"\b\d+[-\s]*(?:аас|оос|ээс|өөс)\s+доошгүй\s+доктор(?:оор|ын)?(?![а-яөүё])",
    re.IGNORECASE,
)
_DOCTOR_QUALIFIER_RE = re.compile(r"(?:боловсролын\s+доктор|шинжлэх\s+ухааны\s+доктор|ph\.?\s*d|sc\.?\s*d)", re.IGNORECASE)
_VAGUE_THRESHOLD_RE = re.compile(r"(?:зохих\s+хэмжээгээр|боломжит\s+хугацаанд)", re.IGNORECASE)

# --- Check 8: Subordinate Act ЗЕХ 40.2.3 / 40.3 ---
_ENABLING_CLAUSE_RE = re.compile(
    r"([А-ЯӨҮЁа-яөүё,\-\s]{3,80}\s+хуулийн\s+(?:\d+\s*(?:дугаар|дүгээр|-р)\s+зүйлийн\s+\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*))",
    re.IGNORECASE,
)

# --- Delegated Acts Extraction ---
_DELEGATED_ACT_RE = re.compile(
    r"(жур(?:ам|мыг|маар|мын|амд)|дүр(?:эм|мийг|мээр|мийн|эмд)|"
    r"аргачлал(?:ыг|аар|ын)?|заав(?:ар|рыг|раар|рын)?|"
    r"үлгэрчилсэн\s+дүрэм|үнэлгээний\s+үзүүлэлт|жишиг\s+загвар)",
    re.IGNORECASE,
)
_DELEGATED_VERB_RE = re.compile(r"(?:батална|тогтооно|гаргана|мөрдүүлнэ)", re.IGNORECASE)
_DELEGATED_AUTHORITY_RE = re.compile(
    r"(Засгийн\s+газар|асуудал\s+эрхэлсэн\s+(?:Засгийн\s+газрын\s+гишүүн|сайд|төрийн\s+захиргааны\s+төв\s+байгууллага)|"
    r"Засгийн\s+газрын\s+гишүүн|төрийн\s+захиргааны\s+төв\s+байгууллага|Улсын\s+Их\s+Хурал|"
    r"иргэдийн\s+төлөөлөгчдийн\s+хурал|Засаг\s+дарга|Монголбанк|Санхүүгийн\s+зохицуулах\s+хороо)",
    re.IGNORECASE,
)

# --- 5-Dimension Matrix Matchers (ХЗДХС-84 / 3.1.3.б) ---
_D1_ACTIVITY_RE = re.compile(
    r"(?:зорилт|хамрах\s+хүрээ|үйл\s+ажиллагаа|харилцааг\s+зохицуулна|төрөл|хэлбэр|зарчим)",
    re.IGNORECASE,
)
_D2_ACTOR_STATUS_RE = re.compile(
    r"(?:эрх\s+зүйн\s+байдал|бүтэц|зохион\s+байгуулалт|оролцогч|гишүүнчлэл|ажилтан|байгууллагын\s+эрх)",
    re.IGNORECASE,
)
_D3_POWER_ALLOC_RE = re.compile(
    r"(?:бүрэн\s+эрх|чиг\s+үүрэг|эрх\s+хэмжээ|засгийн\s+газар|төрийн\s+захиргааны|улсын\s+их\s+хурал|засаг\s+дарга)",
    re.IGNORECASE,
)
_D4_FUNDING_RE = re.compile(
    r"(?:санхүүжилт|төсөв|хөрөнгө|сан\b|хураамж|төлбөр|урамшуулал|тэтгэлэг|хөрөнгө\s+оруулалт)",
    re.IGNORECASE,
)
_D5_ME_LIAB_RE = re.compile(
    r"(?:хяналт|үнэлгээ|мониторинг|тайлан|аудит|хариуцлага|зөрчил|торгууль|сахилга)",
    re.IGNORECASE,
)


def detect_document_type(
    title: str,
    full_text: str = "",
    requested: str = "auto",
) -> DocumentType:
    """Detect whether the draft is a parliamentary law bill ('law_draft') or subordinate act ('subordinate_act')."""
    req = (requested or "auto").strip().lower()
    if req == "subordinate_act":
        return "subordinate_act"
    if req == "law_draft":
        return "law_draft"

    head_title = (title or "").strip()
    head_text = "\n".join(line.strip() for line in (full_text or "").splitlines()[:8] if line.strip())[:700]

    # Explicit subordinate header/closing markers win when title isn't clearly a bill ("... хуулийн төсөл")
    if _LAW_DRAFT_TITLE_RE.search(head_title) and not _SUBORDINATE_HINTS_RE.search(head_title):
        return "law_draft"
    if _SUBORDINATE_HINTS_RE.search(head_title):
        return "subordinate_act"
    if _SUBORDINATE_HINTS_RE.search(head_text) and "хуулийн төсөл" not in head_title.lower():
        return "subordinate_act"
    return "law_draft"


def _combined_draft_text(parsed: ParsedActResult, full_text: str) -> str:
    parts = [parsed.title]
    for p in parsed.provisions:
        if p.chapter_title:
            parts.append(p.chapter_title)
        if p.article_title:
            parts.append(p.article_title)
        if p.raw_text:
            parts.append(p.raw_text)
    if full_text:
        parts.append(full_text)
    return "\n".join(parts)


def _fallback_excerpt(parsed: ParsedActResult, full_text: str) -> str:
    for p in parsed.provisions:
        if p.raw_text.strip():
            return p.raw_text.strip()
    if full_text.strip():
        lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
        if lines:
            return lines[0]
    return parsed.title.strip() or "Эх бичвэр"


def _build_known_codes(provisions: list[ParsedProvision]) -> tuple[set[str], set[str]]:
    """Return (known_codes, known_articles) including parent prefixes (e.g., 17.4 from 17.4.1)."""
    codes: set[str] = set()
    articles: set[str] = set()
    for p in provisions:
        code = (p.provision_code or "").strip().rstrip(".")
        if code:
            codes.add(code)
            parts = code.split(".")
            for i in range(1, len(parts) + 1):
                codes.add(".".join(parts[:i]))
            articles.add(parts[0])
        if p.article_number:
            articles.add(str(p.article_number).strip())
    return codes, articles


def _load_repealed_acts_map(store: Any) -> dict[str, dict[str, Any]]:
    """Collect repealed acts from store if available (read-only lookup)."""
    repealed: dict[str, dict[str, Any]] = {}
    if store is None:
        return repealed
    try:
        acts: list[dict[str, Any]] = []
        if hasattr(store, "list_acts"):
            acts = list(store.list_acts())
        elif hasattr(store, "get_existing_acts_map"):
            acts = list(store.get_existing_acts_map().values())
        for act in acts:
            status = str(act.get("status") or "").strip().lower()
            if status in {"repealed", "хүчингүй", "хүчингүй болсон", "inactive"}:
                title = str(act.get("title") or "").strip()
                norm = normalize_term(title)
                if norm:
                    repealed[norm] = act
    except Exception:
        return {}
    return repealed


def _extract_prohibition_sanction_rows(
    parsed: ParsedActResult,
) -> tuple[list[dict[str, Any]], list[ParsedProvision]]:
    """Identify prohibition/obligation provisions and match them against sanction clauses (Criterion 7.3.6)."""
    sanction_provs: list[ParsedProvision] = []
    for p in parsed.provisions:
        blob = f"{p.article_title} {p.raw_text}"
        if "хариуцлага" in (p.article_title or "").lower() or _SANCTION_CLAUSE_RE.search(blob):
            sanction_provs.append(p)

    catchall_sanction = next(
        (s for s in sanction_provs if _CATCHALL_SANCTION_RE.search(s.raw_text)),
        sanction_provs[0] if sanction_provs else None,
    )

    rows: list[dict[str, Any]] = []
    for p in parsed.provisions:
        if p in sanction_provs and not _PROHIBITION_RE.search(p.raw_text):
            continue
        raw = p.raw_text.strip()
        ob_type: Optional[str] = None
        if _PROHIBITION_RE.search(raw):
            ob_type = "PROHIBITION"
        elif _DEADLINE_OBLIGATION_RE.search(raw):
            ob_type = "DEADLINE"
        elif _OBLIGATION_RE.search(raw):
            ob_type = "OBLIGATION"
        if ob_type is None:
            continue

        code = (p.provision_code or "").strip().rstrip(".")
        linked_code: Optional[str] = None
        mapping_status = "unsanctioned"

        # 1. Explicit 1-to-1 reference inside a sanction provision
        for s in sanction_provs:
            s_text = s.raw_text
            if code and re.search(rf"(?<![\d.]){re.escape(code)}(?![\d.])", s_text):
                linked_code = s.provision_code
                mapping_status = "explicit_1to1"
                break
            art_part = code.split(".")[0] if code else ""
            if art_part and "." in code:
                sub_part = code.split(".", 1)[1]
                if re.search(
                    rf"{re.escape(art_part)}\s*(?:дугаар|дүгээр|-р)\s+зүйлийн\s+{re.escape(sub_part)}\b",
                    s_text,
                    re.IGNORECASE,
                ):
                    linked_code = s.provision_code
                    mapping_status = "explicit_1to1"
                    break

        # 2. General catch-all liability clause fallback
        if linked_code is None and catchall_sanction is not None:
            linked_code = catchall_sanction.provision_code
            mapping_status = "general_catchall"

        rows.append(
            {
                "provision_code": code or p.provision_code,
                "obligation_type": ob_type,
                "clause_excerpt": raw[:240],
                "linked_sanction_code": linked_code,
                "mapping_status": mapping_status,
                "criterion_code": "ХЗДХС-84 / 7.3.6",
            }
        )

    return rows, sanction_provs


def _extract_delegated_acts(parsed: ParsedActResult) -> list[dict[str, Any]]:
    """Extract subordinate rulemaking delegations (журам, дүрэм, аргачлал, үзүүлэлт) into a registry."""
    delegated: list[dict[str, Any]] = []
    for p in parsed.provisions:
        txt = p.raw_text.strip()
        if not txt:
            continue
        kind_m = _DELEGATED_ACT_RE.search(txt)
        if not kind_m or not _DELEGATED_VERB_RE.search(txt):
            continue
        raw_kind = kind_m.group(1).lower()
        norm_kind = (
            "журам"
            if raw_kind.startswith("жур")
            else (
                "дүрэм"
                if raw_kind.startswith("дүр")
                else ("аргачлал" if raw_kind.startswith("аргачлал") else ("заавар" if raw_kind.startswith("заав") else raw_kind))
            )
        )
        auth_m = _DELEGATED_AUTHORITY_RE.search(txt)
        delegated.append(
            {
                "provision_code": p.provision_code,
                "delegated_authority": auth_m.group(1) if auth_m else "Тодорхойгүй",
                "act_kind": norm_kind,
                "clause_excerpt": txt[:240],
                "has_clear_authority": bool(auth_m),
                "criterion_code": "ХЗДХС-84 / Дэд актын бүртгэл",
            }
        )
    return delegated


class MethodologyAnalyzer:
    """Deterministic v2.1 Mongolian legislative overlap, conflict, and gap analyzer."""

    def analyze_gaps(
        self,
        parsed: ParsedActResult,
        full_text: str = "",
        document_type: str = "auto",
        store: Any = None,
    ) -> list[LegalGapFinding]:
        """Run all 8 v2.1 deterministic methodology checks and return structured gap findings."""
        resolved_type = detect_document_type(parsed.title, full_text, requested=document_type)
        combined = _combined_draft_text(parsed, full_text)
        findings: list[LegalGapFinding] = []
        known_codes, known_articles = _build_known_codes(parsed.provisions)
        repealed_map = _load_repealed_acts_map(store)

        # ------------------------------------------------------------------
        # 1. BROKEN_OR_REPEALED_CITATION
        # ------------------------------------------------------------------
        broken_refs: list[tuple[str, str, str]] = []  # (ref_label, excerpt, reason)
        seen_ref_keys: set[str] = set()

        for p in parsed.provisions:
            txt = p.raw_text.strip()
            if not txt:
                continue

            # 1a. "энэ хуулийн 17 дугаар зүйлийн 17.4" or "... 4 дэх хэсэг"
            for m in _INTERNAL_ART_CLAUSE_RE.finditer(txt):
                art_num, sub = m.group(1), m.group(2)
                candidate_code = sub if sub.startswith(f"{art_num}.") else f"{art_num}.{sub}"
                if art_num not in known_articles or (candidate_code not in known_codes and sub not in known_codes):
                    key = f"int:{candidate_code}"
                    if key not in seen_ref_keys:
                        seen_ref_keys.add(key)
                        broken_refs.append(
                            (
                                f"энэ хуулийн {candidate_code}",
                                txt,
                                f"Төслийн {p.provision_code} дахь заалтад дурдсан «{m.group(0)}» ишлэл "
                                "уг баримтын бүтцэд олдохгүй буюу хүчингүй болсон заалт руу зааж байна.",
                            )
                        )

            # 1b. "энэ хуулийн 17.4", "энэ хуулийн 17.4 болон 3.5"
            dot_codes: list[str] = []
            for m_list in _INTERNAL_DOT_LIST_RE.finditer(txt):
                dot_codes.extend(re.findall(r"\d+\.\d+(?:\.\d+)*", m_list.group(1)))
            for m_single in _INTERNAL_DOT_CODE_RE.finditer(txt):
                dot_codes.append(m_single.group(1))
            for raw_code in dot_codes:
                ref_code = raw_code.rstrip(".")
                if ref_code == (p.provision_code or "").rstrip("."):
                    continue
                if ref_code not in known_codes:
                    key = f"dot:{ref_code}"
                    if key not in seen_ref_keys:
                        seen_ref_keys.add(key)
                        broken_refs.append(
                            (
                                f"энэ хуулийн {ref_code}",
                                txt,
                                f"Төслийн {p.provision_code} дахь заалт нь «энэ хуулийн {ref_code}» руу иш татсан боловч "
                                f"{ref_code} дугаар зүйл/заалт төсөлд огт байхгүй эсхүл хасагдсан байна.",
                            )
                        )

            # 1c. Ambiguous unnamed rule/charter citation ("дүрмийн 3 дугаар зүйл")
            for m in _AMBIGUOUS_CHARTER_REF_RE.finditer(txt):
                key = f"ambig:{m.group(0).lower()}"
                if key not in seen_ref_keys:
                    seen_ref_keys.add(key)
                    broken_refs.append(
                        (
                            m.group(0).strip(),
                            txt,
                            f"Төслийн {p.provision_code} дахь заалтад аль хууль/дүрэм болох нь "
                            f"тодорхойгүй «{m.group(0).strip()}» гэсэн бүрхэг ишлэл орсон байна.",
                        )
                    )

            # 1d. Repealed clause annotation still present alongside citation
            if _REPEAL_NOTE_RE.search(txt) and (_INTERNAL_DOT_CODE_RE.search(txt) or _INTERNAL_ART_CLAUSE_RE.search(txt)):
                key = f"repeal-inline:{p.provision_code}"
                if key not in seen_ref_keys:
                    seen_ref_keys.add(key)
                    broken_refs.append(
                        (
                            f"{p.provision_code} (хүчингүй болсон ишлэл)",
                            txt,
                            f"Төслийн {p.provision_code} дахь заалтад хүчингүй болсон заалтыг иш татсан тэмдэглэл илэрлээ.",
                        )
                    )

        # 1e. External repealed laws against store
        if repealed_map:
            for ref in LAW_REF_RE.findall(combined):
                cleaned_ref = re.sub(
                    r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
                    " тухай хууль",
                    re.sub(r"\s+", " ", ref).strip(),
                )
                norm = normalize_term(cleaned_ref)
                matched_rep = repealed_map.get(norm)
                if matched_rep is None:
                    for rep_norm, rep_act in repealed_map.items():
                        if norm and (norm in rep_norm or rep_norm in norm):
                            matched_rep = rep_act
                            break
                if matched_rep is not None:
                    rep_title = str(matched_rep.get("title") or cleaned_ref)
                    key = f"ext-repealed:{normalize_term(rep_title)}"
                    if key not in seen_ref_keys:
                        seen_ref_keys.add(key)
                        rep_url = resolve_verified_legalinfo_url(
                            rep_title,
                            explicit_url=matched_rep.get("source_url"),
                            law_id=matched_rep.get("law_id"),
                        ) or KHTTKH_SOURCE_URL
                        excerpt = next(
                            (p.raw_text.strip() for p in parsed.provisions if rep_title.split()[0].lower() in p.raw_text.lower()),
                            _fallback_excerpt(parsed, full_text),
                        )
                        findings.append(
                            LegalGapFinding(
                                gap_type="BROKEN_OR_REPEALED_CITATION",
                                severity="HIGH",
                                title=f"Хүчингүй болсон хуульд ишлэл хийсэн ({rep_title})",
                                description=(
                                    f"Төсөлд хүчингүй болсонд тооцогдсон «{rep_title}»-ийг эш татсан нь "
                                    "хууль хэрэглээний зөрчил, хүчин төгөлдөр бус үр дагавар үүсгэнэ."
                                ),
                                missing_element=f"Хүчин төгөлдөр хуулийн шинэчилсэн ишлэл ({rep_title}-ийн оронд)",
                                recommendation=(
                                    f"«{rep_title}» руу хийсэн ишлэлийг хасаж, одоо хүчин төгөлдөр үйлчилж буй "
                                    "холбогдох хуулийн нэр, зүйл, заалтаар солих."
                                ),
                                legal_basis="Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл; ЗЕХ-40.3",
                                disclaimer=PRELIMINARY_DISCLAIMER_MN,
                                verbatim_source_text=excerpt,
                                source_url=rep_url,
                                legal_basis_url=KHTTKH_SOURCE_URL,
                                matched_act_url=rep_url,
                                criterion_code="ХЗДХС-84 / 3.1.4 · ХТтХ-30",
                            )
                        )

        for ref_label, excerpt, reason in broken_refs[:4]:
            findings.append(
                LegalGapFinding(
                    gap_type="BROKEN_OR_REPEALED_CITATION",
                    severity="HIGH",
                    title=f"Буруу буюу байхгүй заалтын ишлэл ({ref_label})",
                    description=reason,
                    missing_element=f"Зөв дотоод/гадна ишлэл ({ref_label})",
                    recommendation=(
                        "Иш татаж буй зүйл, хэсэг, заалтын дугаарыг хүчин төгөлдөр бүтэцтэй тулган залруулах, "
                        "хэрэв хасагдсан/хүчингүй заалт бол холбогдох ишлэлийг шинэчлэх."
                    ),
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 30 дугаар зүйл; ЗГ-ын 2016 оны 59-р тогтоол",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=excerpt,
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / 3.1.4 · ХТтХ-30",
                )
            )

        # ------------------------------------------------------------------
        # 2. UNSANCTIONED_PROHIBITION (7.3.6 + Asymmetric State Accountability)
        # ------------------------------------------------------------------
        matrix_736, sanction_provs = _extract_prohibition_sanction_rows(parsed)
        unsanctioned_rows = [r for r in matrix_736 if r["mapping_status"] == "unsanctioned"]
        unsanctioned_prohib = [r for r in unsanctioned_rows if r["obligation_type"] == "PROHIBITION"]
        if unsanctioned_prohib or len(unsanctioned_rows) >= 1 and not sanction_provs:
            target_row = unsanctioned_prohib[0] if unsanctioned_prohib else unsanctioned_rows[0]
            provs_list = ", ".join(r["provision_code"] for r in unsanctioned_rows[:5])
            findings.append(
                LegalGapFinding(
                    gap_type="UNSANCTIONED_PROHIBITION",
                    severity="HIGH" if unsanctioned_prohib else "MEDIUM",
                    title="Хориглолт ба заавал биелүүлэх үүрэг хариуцлагын заалтаар баталгаажаагүй (7.3.6)",
                    description=(
                        f"Төслийн {provs_list} заалтад хориглолт буюу хугацаатай/заавал биелүүлэх үүрэг тогтоосон "
                        "боловч зөрчсөн тохиолдолд хүлээлгэх хариуцлагатай 1:1 уялдаа хийгдээгүй байна."
                    ),
                    missing_element=f"Хариуцлагын зүйлд тусгах {provs_list} заалтын 1:1 уялдаа",
                    recommendation=(
                        "Хариуцлагын зүйл болон Зөрчлийн тухай хуулийн нэмэлт, өөрчлөлтийн төсөлд хориглолт, "
                        f"үүрэг бүхий заалт ({provs_list}) тус бүрд тодорхой шийтгэл, хариуцлага ногдуулах заалт тусгах."
                    ),
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 28.3, 29 дүгээр зүйл (Шалгуур ХЗДХС-84 / 7.3.6)",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=target_row["clause_excerpt"],
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / 7.3.6",
                )
            )
        elif sanction_provs:
            sanction_blob = " ".join(s.raw_text for s in sanction_provs)
            has_state_duties = any(_STATE_ACTOR_DUTY_RE.search(r["clause_excerpt"]) for r in matrix_736) or bool(
                _STATE_ACTOR_DUTY_RE.search(combined) and any(r["obligation_type"] == "DEADLINE" for r in matrix_736)
            )
            if has_state_duties and _PRIVATE_SANCTIONED_RE.search(sanction_blob) and not _STATE_SANCTIONED_RE.search(sanction_blob):
                findings.append(
                    LegalGapFinding(
                        gap_type="UNSANCTIONED_PROHIBITION",
                        severity="MEDIUM",
                        title="Тэгш бус хариуцлага — төрийн албан тушаалтны хариуцлага орхигдсон",
                        description=(
                            "Хуулийн төсөлд иргэн, хуулийн этгээд, гүйцэтгэгчид хүлээлгэх хариуцлагыг тусгасан боловч "
                            "хугацаатай үүрэг, бүрэн эрх хэрэгжүүлэгч төрийн байгууллага, албан тушаалтанд хүлээлгэх "
                            "сахилгын болон Төрийн албаны тухай хуулийн хариуцлагыг тэгш тусгаагүй байна."
                        ),
                        missing_element="Төрийн албан тушаалтан / эрх бүхий этгээдэд хүлээлгэх хариуцлагын тэнцвэртэй заалт",
                        recommendation=(
                            "Хариуцлагын зүйлд «Энэ хуулийг зөрчсөн төрийн албан тушаалтны үйлдэл нь гэмт хэргийн шинжгүй бол "
                            "Төрийн албаны тухай хуульд заасан хариуцлага хүлээлгэнэ» гэсэн тэгш зохицуулалт нэмэх."
                        ),
                        legal_basis="Хууль тогтоомжийн тухай хуулийн 28.3, 29 дүгээр зүйл (Шалгуур ХЗДХС-84 / 7.3.6)",
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=sanction_provs[0].raw_text.strip(),
                        source_url=KHTTKH_SOURCE_URL,
                        legal_basis_url=KHTTKH_SOURCE_URL,
                        matched_act_url="",
                        criterion_code="ХЗДХС-84 / 7.3.6",
                    )
                )

        # ------------------------------------------------------------------
        # 3. MISSING_ME_MECHANISM (Monitoring & Evaluation)
        # ------------------------------------------------------------------
        if len(parsed.provisions) >= 3 and _INSTITUTIONAL_WORK_RE.search(combined) and not _ME_KEYWORDS_RE.search(combined):
            findings.append(
                LegalGapFinding(
                    gap_type="MISSING_ME_MECHANISM",
                    severity="MEDIUM",
                    title="Хяналт-шинжилгээ, үнэлгээ (ХШҮ) болон тайлагналын механизм дутуу",
                    description=(
                        f"«{parsed.title}» баримт бичигт чиг үүрэг, хөтөлбөр, үйл ажиллагааг тогтоосон боловч "
                        "хэрэгжилтэд хяналт-шинжилгээ, үнэлгээ (ХШҮ), аудит хийх, тайлагнах эрх зүйн механизм тусгаагүй байна."
                    ),
                    missing_element="Хэрэгжилтийн хяналт-шинжилгээ, үнэлгээ, тайлагналын зохицуулалт",
                    recommendation=(
                        "Хууль/актын хэрэгжилтэд хяналт-шинжилгээ, үнэлгээ хийх эрх бүхий этгээд, давтамж, "
                        "тайлагналын журмыг тусгай зүйл/хэсгээр нарийвчлан тусгах."
                    ),
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 28, 51 дүгээр зүйл; ЗГ-ын 2016 оны 59-р тогтоол",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=_fallback_excerpt(parsed, full_text),
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / 3.1.3.б-5",
                )
            )

        # ------------------------------------------------------------------
        # 4. DECLARATORY_NO_PROCEDURE
        # ------------------------------------------------------------------
        by_article: dict[str, str] = {}
        for p in parsed.provisions:
            art = (p.article_number or p.provision_code.split(".")[0]).strip()
            by_article[art] = f"{by_article.get(art, '')} {p.raw_text}".strip()

        for p in parsed.provisions:
            if _DECLARATORY_PHRASE_RE.search(p.raw_text):
                art = (p.article_number or p.provision_code.split(".")[0]).strip()
                art_blob = by_article.get(art, p.raw_text)
                if not _OPERATIONAL_PROC_RE.search(art_blob) and not _INTERNAL_DOT_CODE_RE.search(p.raw_text):
                    findings.append(
                        LegalGapFinding(
                            gap_type="DECLARATORY_NO_PROCEDURE",
                            severity="MEDIUM",
                            title=f"Хэрэгжих механизмгүй тунхаглалын шинжтэй заалт ({p.provision_code})",
                            description=(
                                f"Төслийн {p.provision_code} дахь заалт нь ерөнхий тунхаглалын шинжтэй байх бөгөөд "
                                "тухайн зүйлд хэрхэн хэрэгжүүлэх нөхцөл, журам, хариуцах субьектийг тодорхойлоогүй байна."
                            ),
                            missing_element="Тунхаглалын заалтыг хэрэгжүүлэх нарийвчилсан журам, нөхцөл, шалгуур",
                            recommendation=(
                                f"{p.provision_code} заалтыг хэрэгжүүлэх хэлбэр, санхүүжилт, шалгуур болон "
                                "хариуцах эрх бүхий этгээдийг холбогдох зүйлд тодорхой болгох эсвэл журамд шилжүүлэх."
                            ),
                            legal_basis="Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйл; ХЗДХС-84 (Хийдэл)",
                            disclaimer=PRELIMINARY_DISCLAIMER_MN,
                            verbatim_source_text=p.raw_text.strip(),
                            source_url=KHTTKH_SOURCE_URL,
                            legal_basis_url=KHTTKH_SOURCE_URL,
                            matched_act_url="",
                            criterion_code="ХЗДХС-84 / Хийдэл-Тунхаглал",
                        )
                    )
                    break

        # ------------------------------------------------------------------
        # 5. MISSING_FUNDING_MECHANISM
        # ------------------------------------------------------------------
        fund_trigger_prov = next((p for p in parsed.provisions if _FUNDING_TRIGGER_RE.search(p.raw_text)), None)
        if fund_trigger_prov is not None and not _FUNDING_SOURCE_RE.search(combined):
            findings.append(
                LegalGapFinding(
                    gap_type="MISSING_FUNDING_MECHANISM",
                    severity="HIGH",
                    title="Санхүүжилтийн эх үүсвэр, төсвийн зохицуулалт тодорхойгүй",
                    description=(
                        f"Төслийн {fund_trigger_prov.provision_code} заалтаар шинэ сан, бүтэц, хөтөлбөр эсвэл "
                        "урамшуулал/нөхөн олговор бий болгосон боловч санхүүжилтийн эх үүсвэр, зарцуулах журмыг тусгаагүй байна."
                    ),
                    missing_element="Санхүүжилтийн эх үүсвэр (улсын/орон нутгийн төсөв, бусад орлого) болон зарцуулалтын зохицуулалт",
                    recommendation=(
                        "Шинэ бүтэц, хөтөлбөр, дэмжлэгийг улсын төсөв эсхүл ямар эх үүсвэрээс хэрхэн санхүүжүүлэх, "
                        "хяналт тавихыг Төсвийн тухай хуульд нийцүүлэн тусгах."
                    ),
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 18, 28 дугаар зүйл; ЗГ-ын 2016 оны 59-р тогтоол",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=fund_trigger_prov.raw_text.strip(),
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / 3.1.3.б-4",
                )
            )

        # ------------------------------------------------------------------
        # 6. AUTHORITY_TYPE_MISCLASSIFICATION
        # ------------------------------------------------------------------
        for p in parsed.provisions:
            art_title_l = (p.article_title or "").lower()
            raw = p.raw_text.strip()
            has_duty_title = bool(_DUTY_TITLE_RE.search(art_title_l)) and not _PLENARY_TITLE_RE.search(art_title_l)
            inline_mix = bool(re.search(r"үүрэг(?:ийг)?\s*[:\-–]?\s*.*(?:бүрэн\s+эрхтэй|чиг\s+үүргийг\s+хэрэгжүүлнэ)", raw, re.IGNORECASE))
            if (has_duty_title and _PLENARY_IN_CLAUSE_RE.search(raw)) or inline_mix:
                findings.append(
                    LegalGapFinding(
                        gap_type="AUTHORITY_TYPE_MISCLASSIFICATION",
                        severity="MEDIUM",
                        title=f"Бүрэн эрх, чиг үүрэг ба эрх/үүргийн ангилал холилдсон ({p.provision_code})",
                        description=(
                            f"Төслийн {p.provision_code} дахь заалт («{p.article_title or 'Зүйл'}») нь субъектийн эрх, үүрэг "
                            "ангилал дотор захиргааны байгууллагын «бүрэн эрх», «чиг үүрэг»-ийн шинжтэй заалтыг хольж тусгасан байна."
                        ),
                        missing_element="Төрийн байгууллагын «бүрэн эрх / чиг үүрэг» ба бусад субъектийн «эрх / үүрэг»-ийн зөв ангилал",
                        recommendation=(
                            "Захиргааны байгууллагын чиг үүрэг, бүрэн эрхийг «... бүрэн эрх» зүйлд тусгаарлаж, "
                            "мэргэжлийн/эрдэм шинжилгээний/хувийн субъектийн зохицуулалтыг «эрх, үүрэг» хэлбэрээр ялган найруулах."
                        ),
                        legal_basis="Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл; ЗГ-ын 2016 оны 59-р тогтоол",
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=raw,
                        source_url=KHTTKH_SOURCE_URL,
                        legal_basis_url=KHTTKH_SOURCE_URL,
                        matched_act_url="",
                        criterion_code="ХЗДХС-84 / Эрх мэдлийн ангилал",
                    )
                )
                break

        # ------------------------------------------------------------------
        # 7. AMBIGUOUS_DRAFTING (5 concrete defects)
        # ------------------------------------------------------------------
        # 7a. Short-name / abbreviation conflict
        short_defs: list[tuple[str, ParsedProvision]] = []
        for p in parsed.provisions:
            for m in _SHORT_NAME_DEF_RE.finditer(p.raw_text):
                short_name = re.sub(r"\s+", " ", m.group(1)).strip()
                if short_name:
                    short_defs.append((short_name, p))
        if len(short_defs) >= 2:
            for i, (s1, p1) in enumerate(short_defs):
                for s2, p2 in short_defs[i + 1 :]:
                    s1_l, s2_l = s1.lower(), s2.lower()
                    if s1_l != s2_l and (s1_l in s2_l or s2_l in s1_l):
                        findings.append(
                            LegalGapFinding(
                                gap_type="AMBIGUOUS_DRAFTING",
                                severity="MEDIUM",
                                title=f"Товчилсон нэр томьёоны зөрүү («{s1}» ба «{s2}»)",
                                description=(
                                    f"Төслийн {p1.provision_code}-д «{s1}», харин {p2.provision_code}-д «{s2}» гэж "
                                    "нэг төрлийн субъектийг өөр товчилсон нэрээр тодорхойлсон нь нэр томьёоны зөрүү үүсгэж байна."
                                ),
                                missing_element=f"Нэг мөр товчилсон нэр томьёо («{s1}» / «{s2}»)",
                                recommendation=f"Баримт бичгийн туршид «{s1}» эсхүл «{s2}»-ийн аль нэгийг нэг мөр хэрэглэх.",
                                legal_basis="Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйлийн 29.1, 30 дугаар зүйл",
                                disclaimer=PRELIMINARY_DISCLAIMER_MN,
                                verbatim_source_text=f"{p1.raw_text.strip()} / {p2.raw_text.strip()}",
                                source_url=KHTTKH_SOURCE_URL,
                                legal_basis_url=KHTTKH_SOURCE_URL,
                                matched_act_url="",
                                criterion_code="ХЗДХС-84 / Найруулга ба Тодорхой бус байдал",
                            )
                        )
                        break

        # 7b. Archaic / non-statutory terms ("пүүс", "артель")
        archaic_prov = next((p for p in parsed.provisions if _ARCHAIC_TERM_RE.search(p.raw_text)), None)
        if archaic_prov is not None:
            m_arch = _ARCHAIC_TERM_RE.search(archaic_prov.raw_text)
            term_hit = m_arch.group(0) if m_arch else "хуучирсан нэр томьёо"
            findings.append(
                LegalGapFinding(
                    gap_type="AMBIGUOUS_DRAFTING",
                    severity="MEDIUM",
                    title=f"Хүчин төгөлдөр хуульд нийцэхгүй хуучирсан нэр томьёо («{term_hit}»)",
                    description=(
                        f"Төслийн {archaic_prov.provision_code} заалтад Монгол Улсын Иргэний хууль болон Компанийн тухай хуульд "
                        f"байхгүй «{term_hit}» гэсэн хуучирсан эрх зүйн этгээдийн нэр томьёо хэрэглэсэн байна."
                    ),
                    missing_element="Хүчин төгөлдөр Иргэний хуулийн хуулийн этгээдийн ангилалд нийцсэн нэр томьёо",
                    recommendation=f"«{term_hit}» гэдгийг Иргэний хуульд нийцүүлэн «хуулийн этгээд» эсхүл «аж ахуйн нэгж»-ээр солих.",
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=archaic_prov.raw_text.strip(),
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / Найруулга ба Тодорхой бус байдал",
                )
            )

        # 7c. Synonymous pleonasm or run-on "эсэх" defects
        pleonasm_prov = next(
            (
                p
                for p in parsed.provisions
                if _PLEONASM_RE.search(p.raw_text) or len(re.findall(r"\bэсэх\b", p.raw_text, re.IGNORECASE)) >= 3
            ),
            None,
        )
        if pleonasm_prov is not None:
            findings.append(
                LegalGapFinding(
                    gap_type="AMBIGUOUS_DRAFTING",
                    severity="LOW",
                    title=f"Ойролцоо утгын давхардал ба найруулгын доголдол ({pleonasm_prov.provision_code})",
                    description=(
                        f"Төслийн {pleonasm_prov.provision_code} заалтад нэг утгыг давхардуулсан эсхүл «эсэх» гэх мэт "
                        "нөхцөлийг олон давтан найруулгын хувьд бүрхэг өгүүлбэр бичсэн байна."
                    ),
                    missing_element="Хууль зүйн товч, тодорхой нэг мөр найруулга",
                    recommendation="Ойролцоо утгатай үг хэллэгийг цөөлж, заалтыг нэг утгаар ойлгогдох бүтэцтэй болгон засварлах.",
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 30 дугаар зүйлийн 30.1, 30.2",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=pleonasm_prov.raw_text.strip(),
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / Найруулга ба Тодорхой бус байдал",
                )
            )

        # 7d. Asymmetric lifecycle (appointment without dismissal)
        appoint_prov = next((p for p in parsed.provisions if _APPOINT_RE.search(p.raw_text)), None)
        if appoint_prov is not None and not _DISMISS_RE.search(combined):
            findings.append(
                LegalGapFinding(
                    gap_type="AMBIGUOUS_DRAFTING",
                    severity="MEDIUM",
                    title=f"Томилох журам байгаа ч чөлөөлөх, огцруулах зохицуулалт дутуу ({appoint_prov.provision_code})",
                    description=(
                        f"Төслийн {appoint_prov.provision_code}-д албан тушаалтан/бүрэлдэхүүнийг томилох тухай тусгасан боловч "
                        "бүрэн эрх дуусгавар болох, чөлөөлөх, огцруулах үндэслэл, журмыг огт зохицуулаагүй байна."
                    ),
                    missing_element="Албан тушаалтныг чөлөөлөх, эгүүлэн татах, бүрэн эрх дуусгавар болох журам",
                    recommendation="Томилох зохицуулалттай уялдуулан чөлөөлөх үндэслэл болон эрх бүхий этгээдийг нэмж тусгах.",
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 28, 29 дүгээр зүйл",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=appoint_prov.raw_text.strip(),
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / Найруулга ба Тодорхой бус байдал",
                )
            )

        # 7e. Unqualified ambiguous terms ("3-аас доошгүй доктороор" or vague thresholds)
        ambig_qual_prov = next(
            (
                p
                for p in parsed.provisions
                if (_UNQUALIFIED_DOCTOR_RE.search(p.raw_text) and not _DOCTOR_QUALIFIER_RE.search(p.raw_text))
                or _VAGUE_THRESHOLD_RE.search(p.raw_text)
            ),
            None,
        )
        if ambig_qual_prov is not None:
            findings.append(
                LegalGapFinding(
                    gap_type="AMBIGUOUS_DRAFTING",
                    severity="MEDIUM",
                    title=f"Хоёр утгатай буюу тодорхой бус шалгуур нэр томьёо ({ambig_qual_prov.provision_code})",
                    description=(
                        f"Төслийн {ambig_qual_prov.provision_code}-д хоёр өөрөөр тайлбарлагдах эрсдэлтэй тодорхой бус "
                        "шалгуур (ж.нь: боловсролын эсхүл шинжлэх ухааны доктор ялгаагүй «доктор», эсхүл хэмжигдэхгүй хугацаа/хэмжээ) тусгагдсан байна."
                    ),
                    missing_element="Шалгуур үзүүлэлтийн тодорхой, хэмжигдэхүйц тодорхойлолт",
                    recommendation="Боловсролын (Ph.D) эсхүл шинжлэх ухааны (Sc.D) доктор, болон тодорхой тоон шалгуурыг ялгаж бичих.",
                    legal_basis="Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйл",
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=ambig_qual_prov.raw_text.strip(),
                    source_url=KHTTKH_SOURCE_URL,
                    legal_basis_url=KHTTKH_SOURCE_URL,
                    matched_act_url="",
                    criterion_code="ХЗДХС-84 / Найруулга ба Тодорхой бус байдал",
                )
            )

        # ------------------------------------------------------------------
        # 8. MISSING_DELEGATION_BASIS (Subordinate Act mode — ЗЕХ 40.2.3 & 40.3)
        # ------------------------------------------------------------------
        if resolved_type == "subordinate_act":
            preamble = "\n".join(line for line in combined.splitlines()[:12])[:1400]
            enabling_refs = [m.group(1).strip() for m in _ENABLING_CLAUSE_RE.finditer(preamble)]
            if not enabling_refs:
                enabling_refs = [m.group(1).strip() for m in _ENABLING_CLAUSE_RE.finditer(combined[:1800])]

            if not enabling_refs:
                findings.append(
                    LegalGapFinding(
                        gap_type="MISSING_DELEGATION_BASIS",
                        severity="HIGH",
                        title="Захиргааны хэм хэмжээний актын хууль зүйн үндэслэл дутуу (ЗЕХ 40.2.3, 40.3)",
                        description=(
                            f"«{parsed.title}» дэд актын үндэслэх хэсэгт тухайн актыг батлах тусгайлан эрх олгосон "
                            "хуулийн нэр болон тодорхой зүйл, хэсэг, заалтыг иш татаж заагаагүй байна. "
                            "Захиргааны ерөнхий хуулийн 40.3-т зааснаар хуулийн тусгай зөвшөөрөлгүй хэм хэмжээ тогтоох эрхгүй."
                        ),
                        missing_element="Үндэслэх хэсэгт заах эрх олгосон хуулийн нэр, зүйл, заалтын ишлэл (ЗЕХ 40.2.3)",
                        recommendation=(
                            "Тогтоол/тушаалын удиртгал хэсэгт «... тухай хуулийн ... дугаар зүйлийн ... дахь хэсгийг "
                            "үндэслэн» гэсэн эрх олгосон тодорхой заалтыг заавал нэмэх."
                        ),
                        legal_basis="Захиргааны ерөнхий хуулийн 40 дүгээр зүйлийн 40.2.3, 40.3 дахь хэсэг; Хууль тогтоомжийн тухай хууль",
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=_fallback_excerpt(parsed, full_text),
                        source_url=ZEKH_SOURCE_URL,
                        legal_basis_url=ZEKH_SOURCE_URL,
                        matched_act_url="",
                        criterion_code="ЗЕХ-40.2.3 / ЗЕХ-40.3",
                    )
                )
            elif _REPEAL_NOTE_RE.search(preamble):
                findings.append(
                    LegalGapFinding(
                        gap_type="MISSING_DELEGATION_BASIS",
                        severity="HIGH",
                        title="Дэд актын үндэслэлд хүчингүй болсон хуулийн заалт иш татсан (ЗЕХ 40.2.3)",
                        description=(
                            "Эрх зүйн актын үндэслэл хэсэгт ишлэл авсан хуулийн заалт хүчингүй болсон тохиолдолд "
                            "тухайн дэд акт бүхэлдээ хууль зүйн хүчингүй болох эрсдэлтэй."
                        ),
                        missing_element="Хүчин төгөлдөр хуулийн шинэчилсэн эрх олгох заалт",
                        recommendation="Үндэслэх хэсгийн хүчингүй болсон ишлэлийг хасаж, хүчин төгөлдөр хуулийн заалтаар шинэчлэн найруулах.",
                        legal_basis="Захиргааны ерөнхий хуулийн 40 дүгээр зүйлийн 40.2.3, 40.3 дахь хэсэг",
                        disclaimer=PRELIMINARY_DISCLAIMER_MN,
                        verbatim_source_text=preamble[:320].strip(),
                        source_url=ZEKH_SOURCE_URL,
                        legal_basis_url=ZEKH_SOURCE_URL,
                        matched_act_url="",
                        criterion_code="ЗЕХ-40.2.3 / ЗЕХ-40.3",
                    )
                )

        return findings

    def build_methodology_analysis(
        self,
        parsed: ParsedActResult,
        full_text: str = "",
        document_type: str = "auto",
        store: Any = None,
        findings: Optional[list[dict[str, Any]]] = None,
        gap_findings: Optional[list[LegalGapFinding]] = None,
    ) -> dict[str, Any]:
        """Build 5-dimension matrix (3.1.3.б), 7.3.6 table, delegated acts registry, citation audit, and subordinate check."""
        resolved_type = detect_document_type(parsed.title, full_text, requested=document_type)
        combined = _combined_draft_text(parsed, full_text)
        known_codes, known_articles = _build_known_codes(parsed.provisions)
        matrix_736, sanction_provs = _extract_prohibition_sanction_rows(parsed)
        delegated_acts = _extract_delegated_acts(parsed)

        # Match provisions per dimension for 5-Dimension Matrix
        d1_provs = [p.provision_code for p in parsed.provisions if _D1_ACTIVITY_RE.search(f"{p.article_title} {p.raw_text}")]
        d2_provs = [p.provision_code for p in parsed.provisions if _D2_ACTOR_STATUS_RE.search(f"{p.article_title} {p.raw_text}")]
        d3_provs = [p.provision_code for p in parsed.provisions if _D3_POWER_ALLOC_RE.search(f"{p.article_title} {p.raw_text}")]
        d4_provs = [
            p.provision_code
            for p in parsed.provisions
            if _D4_FUNDING_RE.search(f"{p.article_title} {p.raw_text}") and _FUNDING_SOURCE_RE.search(p.raw_text)
        ]
        if not d4_provs:
            d4_partial = [p.provision_code for p in parsed.provisions if _D4_FUNDING_RE.search(f"{p.article_title} {p.raw_text}")]
        else:
            d4_partial = d4_provs
        d5_provs = [p.provision_code for p in parsed.provisions if _D5_ME_LIAB_RE.search(f"{p.article_title} {p.raw_text}")]

        def _rate(matched: list[str], *, strict_full: bool = True, has_me: bool = True) -> tuple[str, str, float]:
            if not matched:
                return ("missing", "Хуульчлаагүй", 0.0)
            if len(matched) >= 2 and strict_full and has_me:
                return ("covered", "Нарийвчлан хуульчилсан", 1.0)
            if strict_full and has_me and len(matched) == 1:
                return ("partial", "Дутагдалтай хуульчилсан", 0.65)
            return ("partial", "Хангалтгүй хуульчилсан", 0.4)

        d1_st, d1_lvl, d1_sc = _rate(d1_provs)
        d2_st, d2_lvl, d2_sc = _rate(d2_provs)
        d3_st, d3_lvl, d3_sc = _rate(d3_provs)
        d4_st, d4_lvl, d4_sc = _rate(d4_partial, strict_full=bool(d4_provs))
        d5_st, d5_lvl, d5_sc = _rate(
            d5_provs,
            strict_full=bool(sanction_provs),
            has_me=bool(_ME_KEYWORDS_RE.search(combined)),
        )

        matrix_5d = [
            {
                "dimension_id": "D1_ACTIVITY",
                "name_mn": "1. Үйл ажиллагаа ба зохицуулах харилцаа",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-1",
                "status": d1_st,
                "coverage_level_mn": d1_lvl,
                "matched_provisions": d1_provs[:12],
                "notes": "Зорилт, зарчим, үндсэн үйл ажиллагааны төрөл ба хамрах хүрээ."
                if d1_provs
                else "Зохицуулах үйл ажиллагааны хамрах хүрээ тодорхойгүй.",
            },
            {
                "dimension_id": "D2_ACTOR_STATUS",
                "name_mn": "2. Оролцогчдын эрх зүйн байдал ба бүтэц",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-2",
                "status": d2_st,
                "coverage_level_mn": d2_lvl,
                "matched_provisions": d2_provs[:12],
                "notes": "Захиргааны, мэргэжлийн болон оролцогч этгээдийн эрх зүйн байдал."
                if d2_provs
                else "Оролцогчдын эрх зүйн байдал, бүтэц тусгагдаагүй.",
            },
            {
                "dimension_id": "D3_POWER_ALLOCATION",
                "name_mn": "3. Эрх мэдлийн хуваарилалт (бүрэн эрх / эрх, үүрэг)",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-3",
                "status": d3_st,
                "coverage_level_mn": d3_lvl,
                "matched_provisions": d3_provs[:12],
                "notes": "УИХ, Засгийн газар, яам, орон нутгийн эрх мэдлийн зааг."
                if d3_provs
                else "Хэрэгжүүлэгч субъектүүдийн бүрэн эрхийн хуваарилалт байхгүй.",
            },
            {
                "dimension_id": "D4_FUNDING",
                "name_mn": "4. Санхүүжилтийн эх үүсвэр ба механизм",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-4",
                "status": d4_st,
                "coverage_level_mn": d4_lvl,
                "matched_provisions": d4_partial[:12],
                "notes": (
                    "Төсөв болон санхүүжилтийн тодорхой эх үүсвэртэй."
                    if d4_provs
                    else ("Санхүүгийн хамаарал дурдсан ч эх үүсвэр дутуу." if d4_partial else "Санхүүжилтийн зохицуулалтгүй.")
                ),
            },
            {
                "dimension_id": "D5_ME_LIABILITY",
                "name_mn": "5. Хяналт-шинжилгээ, үнэлгээ ба хариуцлага",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-5 · 7.3.6",
                "status": d5_st,
                "coverage_level_mn": d5_lvl,
                "matched_provisions": d5_provs[:12],
                "notes": "Хяналт-үнэлгээ ба хариуцлага хамт тусгагдсан."
                if (sanction_provs and _ME_KEYWORDS_RE.search(combined))
                else "ХШҮ эсхүл хариуцлагын тогтолцооны аль нэг нь дутуу.",
            },
        ]

        matrix_score_pct = round(((d1_sc + d2_sc + d3_sc + d4_sc + d5_sc) / 5.0) * 100.0, 1)

        # Citation audit summary
        all_internal_matches = list(_INTERNAL_ART_CLAUSE_RE.finditer(combined)) + list(_INTERNAL_DOT_CODE_RE.finditer(combined))
        broken_internal_list: list[dict[str, str]] = []
        for p in parsed.provisions:
            for m in _INTERNAL_DOT_CODE_RE.finditer(p.raw_text):
                rc = m.group(1).rstrip(".")
                if rc != (p.provision_code or "").rstrip(".") and rc not in known_codes:
                    broken_internal_list.append({"source_code": p.provision_code, "cited_code": rc})
            for m in _INTERNAL_ART_CLAUSE_RE.finditer(p.raw_text):
                art_num, sub = m.group(1), m.group(2)
                cand_c = sub if sub.startswith(f"{art_num}.") else f"{art_num}.{sub}"
                if art_num not in known_articles or (cand_c not in known_codes and sub not in known_codes):
                    broken_internal_list.append({"source_code": p.provision_code, "cited_code": cand_c})

        ext_refs = []
        for ref in LAW_REF_RE.findall(combined):
            cleaned_ref = re.sub(
                r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
                " тухай хууль",
                re.sub(r"\s+", " ", ref).strip(),
            )
            if cleaned_ref not in ext_refs:
                ext_refs.append(cleaned_ref)

        repealed_map = _load_repealed_acts_map(store)
        repealed_ext: list[dict[str, str]] = []
        for ref in ext_refs:
            norm = normalize_term(ref)
            rep = repealed_map.get(norm)
            if rep is not None:
                repealed_ext.append({"law_title": str(rep.get("title") or ref), "status": str(rep.get("status") or "repealed")})

        # Subordinate act summary
        preamble = "\n".join(line for line in combined.splitlines()[:12])[:1400]
        enabling_refs = [m.group(1).strip() for m in _ENABLING_CLAUSE_RE.finditer(preamble)]
        has_statutory_basis = bool(enabling_refs) and not _REPEAL_NOTE_RE.search(preamble)
        subordinate_check = {
            "is_subordinate_act": resolved_type == "subordinate_act",
            "has_statutory_basis": has_statutory_basis if resolved_type == "subordinate_act" else True,
            "cited_enabling_clauses": enabling_refs[:8],
            "zekh_40_compliant": has_statutory_basis if resolved_type == "subordinate_act" else None,
            "notes": (
                "ЗЕХ 40.2.3, 40.3-ын дагуу эрх олгосон хуулийн заалт тодорхой тусгагдсан."
                if (resolved_type == "subordinate_act" and has_statutory_basis)
                else (
                    "Дэд актын үндэслэл хэсэгт эрх олгосон хуулийн заалт дутуу буюу хүчингүй заалт иш татсан."
                    if resolved_type == "subordinate_act"
                    else "УИХ-аар хэлэлцэх хуулийн төсөл горим."
                )
            ),
        }

        return {
            "methodology_version": "v2.1 (ХТтХ 2015 + ЗГ-59 + ЗЕХ-40 + ХЗДХС-84)",
            "document_type": resolved_type,
            "matrix_5d": matrix_5d,
            "matrix_score_pct": matrix_score_pct,
            "prohibition_sanction_matrix": matrix_736,
            "delegated_acts": delegated_acts,
            "citation_audit": {
                "total_internal_refs": len(all_internal_matches),
                "broken_internal_refs": broken_internal_list,
                "external_law_refs": ext_refs,
                "repealed_external_refs": repealed_ext,
            },
            "subordinate_act_check": subordinate_check,
        }

    def analyze_all(
        self,
        parsed: ParsedActResult,
        full_text: str = "",
        document_type: str = "auto",
        store: Any = None,
        findings: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[list[LegalGapFinding], dict[str, Any]]:
        """Run both gap detection and structured methodology analysis."""
        gaps = self.analyze_gaps(parsed, full_text=full_text, document_type=document_type, store=store)
        analysis = self.build_methodology_analysis(
            parsed,
            full_text=full_text,
            document_type=document_type,
            store=store,
            findings=findings,
            gap_findings=gaps,
        )
        return gaps, analysis
