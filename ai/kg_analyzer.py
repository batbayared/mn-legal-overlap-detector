"""Multi-hop Knowledge Graph Analyzer for Mongolian Legislative Mandate Collisions & Cascade Impacts."""

from __future__ import annotations

import os
import re
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    resolve_verified_legalinfo_url,
)
from mn_legal_overlap_mvp import (
    LAW_REF_RE,
    STATE_ORGAN_PATTERNS,
    KGEdge,
    KGEntity,
    ParsedActResult,
    ParsedProvision,
    lexical_jaccard,
    normalize_term,
)

_TRUTHY = {"1", "true", "yes", "on"}


def kg_insights_enabled() -> bool:
    """Feature flag for the "Чиг үүргийн граф" (KG insights) step.

    Disabled by default; set KG_INSIGHTS_ENABLED=1/true/yes/on to re-enable.
    Read on every call so tests and runtime env changes take effect immediately.
    """
    return os.getenv("KG_INSIGHTS_ENABLED", "false").strip().lower() in _TRUTHY


# Canonical Mongolian State Organ Registry mapping canonical names to recognition aliases/prefixes.
# Specific sectoral ministries and independent regulators are ordered before generic organs so
# portfolio-qualified phrases resolve to the exact ministry rather than colliding generically.
MONGOLIAN_STATE_ORGANS: dict[str, tuple[str, ...]] = {
    # Legislative / Executive Apex
    "Монгол Улсын Их Хурал": (
        "монгол улсын их хурал",
        "улсын их хурал",
        "уих",
    ),
    "Монгол Улсын Засгийн газар": (
        "монгол улсын засгийн газар",
        "засгийн газар",
    ),
    "Монгол Улсын Ерөнхийлөгч": (
        "монгол улсын ерөнхийлөгч",
        "ерөнхийлөгч",
    ),
    # Key Independent Regulators & Agencies
    "Монголбанк": (
        "монголбанк",
        "төв банк",
    ),
    "Санхүүгийн зохицуулах хороо": (
        "санхүүгийн зохицуулах хороо",
        "сзх",
    ),
    "Татварын ерөнхий газар": (
        "татварын ерөнхий газар",
        "татварын алба",
        "татварын асуудал эрхэлсэн төрийн захиргааны байгууллага",
    ),
    "Гаалийн ерөнхий газар": (
        "гаалийн ерөнхий газар",
        "гаалийн байгууллага",
        "гаалийн асуудал эрхэлсэн төрийн захиргааны байгууллага",
    ),
    "Нийгмийн даатгалын ерөнхий газар": (
        "нийгмийн даатгалын ерөнхий газар",
        "нийгмийн даатгалын байгууллага",
    ),
    "Шударга өрсөлдөөн, хэрэглэгчийн төлөө газар": (
        "шударга өрсөлдөөн, хэрэглэгчийн төлөө газар",
        "өрсөлдөөний асуудал эрхэлсэн",
    ),
    "Авлигатай тэмцэх газар": (
        "авлигатай тэмцэх газар",
    ),
    "Харилцаа холбооны зохицуулах хороо": (
        "харилцаа холбооны зохицуулах хороо",
    ),
    "Хүний эрхийн Үндэсний Комисс": (
        "хүний эрхийн үндэсний комисс",
    ),
    "Цагдаагийн ерөнхий газар": (
        "цагдаагийн ерөнхий газар",
        "цагдаагийн байгууллага",
    ),
    "Улсын ерөнхий прокурорын газар": (
        "улсын ерөнхий прокурорын газар",
        "прокурорын байгууллага",
        "прокурор",
    ),
    "Шүүхийн ерөнхий зөвлөл": (
        "шүүхийн ерөнхий зөвлөл",
    ),
    "Оюуны өмчийн газар": (
        "оюуны өмчийн газар",
        "оюуны өмчийн байгууллага",
        "оюуны өмчийн асуудал эрхэлсэн төрийн захиргааны байгууллага",
    ),
    "Улсын бүртгэлийн ерөнхий газар": (
        "улсын бүртгэлийн ерөнхий газар",
        "улсын бүртгэлийн байгууллага",
        "улсын бүртгэлийн асуудал эрхэлсэн төрийн захиргааны байгууллага",
    ),
    # Sectoral Ministries
    "Сангийн яам": (
        "сангийн яам",
        "сангийн сайд",
        "сангийн асуудал эрхэлсэн",
        "төсвийн асуудал эрхэлсэн",
        "төсөв, санхүүгийн асуудал эрхэлсэн",
    ),
    "Хууль зүй, дотоод хэргийн яам": (
        "хууль зүй, дотоод хэргийн яам",
        "хууль зүйн асуудал эрхэлсэн",
        "дотоод хэргийн асуудал эрхэлсэн",
    ),
    "Байгаль орчин, уур амьсгалын өөрчлөлтийн яам": (
        "байгаль орчин, уур амьсгалын өөрчлөлтийн яам",
        "байгаль орчин, аялал жуулчлалын яам",
        "байгаль орчны яам",
        "байгаль орчны асуудал эрхэлсэн",
        "уур амьсгалын өөрчлөлтийн асуудал эрхэлсэн",
    ),
    "Эдийн засаг, хөгжлийн яам": (
        "эдийн засаг, хөгжлийн яам",
        "эдийн засгийн хөгжлийн асуудал эрхэлсэн",
        "хөгжлийн бодлого, төлөвлөлтийн асуудал эрхэлсэн",
    ),
    "Эрүүл мэндийн яам": (
        "эрүүл мэндийн яам",
        "эрүүл мэндийн асуудал эрхэлсэн",
    ),
    "Хөдөлмөр, нийгмийн хамгааллын яам": (
        "хөдөлмөр, нийгмийн хамгааллын яам",
        "гэр бүл, хөдөлмөр, нийгмийн хамгааллын яам",
        "хөдөлмөрийн асуудал эрхэлсэн",
        "нийгмийн хамгааллын асуудал эрхэлсэн",
    ),
    "Боловсролын яам": (
        "боловсролын яам",
        "боловсрол, шинжлэх ухааны яам",
        "боловсролын асуудал эрхэлсэн",
    ),
    "Уул уурхай, хүнд үйлдвэрийн яам": (
        "уул уурхай, хүнд үйлдвэрийн яам",
        "аж үйлдвэр, эрдэс баялгийн яам",
        "уул уурхайн асуудал эрхэлсэн",
        "эрдэс баялгийн асуудал эрхэлсэн",
        "аж үйлдвэрийн асуудал эрхэлсэн",
    ),
    "Эрчим хүчний яам": (
        "эрчим хүчний яам",
        "эрчим хүчний асуудал эрхэлсэн",
    ),
    "Зам, тээврийн яам": (
        "зам, тээврийн яам",
        "зам, тээврийн хөгжлийн яам",
        "зам, тээврийн асуудал эрхэлсэн",
        "авто замын асуудал эрхэлсэн",
    ),
    "Цахим хөгжил, инновац, харилцаа холбооны яам": (
        "цахим хөгжил, инновац, харилцаа холбооны яам",
        "цахим хөгжил, харилцаа холбооны яам",
        "цахим хөгжлийн асуудал эрхэлсэн",
        "харилцаа холбооны асуудал эрхэлсэн",
        "инновацын асуудал эрхэлсэн",
    ),
    "Хүнс, хөдөө аж ахуй, хөнгөн үйлдвэрийн яам": (
        "хүнс, хөдөө аж ахуй, хөнгөн үйлдвэрийн яам",
        "хүнс, хөдөө аж ахуйн асуудал эрхэлсэн",
        "хөдөө аж ахуйн асуудал эрхэлсэн",
        "хөнгөн үйлдвэрийн асуудал эрхэлсэн",
    ),
    "Батлан хамгаалах яам": (
        "батлан хамгаалах яам",
        "батлан хамгаалахын асуудал эрхэлсэн",
        "батлан хамгаалах асуудал эрхэлсэн",
    ),
    "Гадаад харилцааны яам": (
        "гадаад харилцааны яам",
        "гадаад харилцааны асуудал эрхэлсэн",
    ),
    # Local / Generic fallback organs (applied only when no portfolio prefix matches)
    "Төрийн захиргааны төв байгууллага": (
        "төрийн захиргааны төв байгууллага",
    ),
    "Төрийн захиргааны байгууллага": (
        "төрийн захиргааны байгууллага",
    ),
    "Засаг дарга": (
        "засаг дарга",
    ),
    "Иргэдийн Төлөөлөгчдийн Хурал": (
        "иргэдийн төлөөлөгчдийн хурал",
    ),
}

_GENERIC_ORGAN_NAMES = {
    "төрийн захиргааны төв байгууллага",
    "төрийн захиргааны байгууллага",
}
_NON_IMPLEMENTING_APEX = {
    "монгол улсын их хурал",
    "монгол улсын ерөнхийлөгч",
}

# Executive / implementing agencies eligible for Mandate Collision detection
IMPLEMENTING_AGENCY_NAMES = {
    normalize_term(name)
    for name in MONGOLIAN_STATE_ORGANS
    if normalize_term(name) not in _NON_IMPLEMENTING_APEX
}
IMPLEMENTING_AGENCY_NAMES.update(
    {
        "төрийн захиргааны төв байгууллага",
        "төрийн захиргааны байгууллага",
        "засгийн газар",
        "засаг дарга",
        "иргэдийн төлөөлөгчдийн хурал",
    }
)

_SPECIFIC_ORGAN_ORDER: list[str] = [
    name
    for name in MONGOLIAN_STATE_ORGANS
    if normalize_term(name) not in _GENERIC_ORGAN_NAMES
]
_SECTORAL_MINISTRY_NAMES: set[str] = {
    "Сангийн яам",
    "Хууль зүй, дотоод хэргийн яам",
    "Байгаль орчин, уур амьсгалын өөрчлөлтийн яам",
    "Эдийн засаг, хөгжлийн яам",
    "Эрүүл мэндийн яам",
    "Хөдөлмөр, нийгмийн хамгааллын яам",
    "Боловсролын яам",
    "Уул уурхай, хүнд үйлдвэрийн яам",
    "Эрчим хүчний яам",
    "Зам, тээврийн яам",
    "Цахим хөгжил, инновац, харилцаа холбооны яам",
    "Хүнс, хөдөө аж ахуй, хөнгөн үйлдвэрийн яам",
    "Батлан хамгаалах яам",
    "Гадаад харилцааны яам",
}

_SHORT_ALIAS_PATTERNS: dict[str, re.Pattern[str]] = {
    alias: re.compile(rf"(?<![А-ЯӨҮЁа-яөүё]){re.escape(alias)}(?![А-ЯӨҮЁа-яөүё])", re.IGNORECASE)
    for alias in ("уих", "сзх", "прокурор")
}
_CENTRAL_MINISTRY_RE = re.compile(r"төрийн\s+захиргааны\s+төв\s+байгууллага", re.IGNORECASE)
_ADMIN_AGENCY_RE = re.compile(r"(?<!төв\s)төрийн\s+захиргааны\s+байгууллага", re.IGNORECASE)
_ZASG_GAZAR_RE = re.compile(r"(?<![А-ЯӨҮЁа-яөүё])засгийн\s+газар(?![А-ЯӨҮЁа-яөүё])", re.IGNORECASE)


def _alias_matches_text(alias: str, low_text: str) -> bool:
    if alias in _SHORT_ALIAS_PATTERNS:
        return bool(_SHORT_ALIAS_PATTERNS[alias].search(low_text))
    if alias == "засгийн газар":
        return bool(_ZASG_GAZAR_RE.search(low_text))
    return alias in low_text


def canonicalize_organ_name(raw_name: str) -> str:
    """Map an organ alias or portfolio phrase to its canonical Mongolian state organ name."""
    cleaned = re.sub(r"\s+", " ", (raw_name or "")).strip()
    if not cleaned:
        return ""
    norm = normalize_term(cleaned)
    for canonical in _SPECIFIC_ORGAN_ORDER:
        if normalize_term(canonical) == norm:
            return canonical
    for canonical in _SPECIFIC_ORGAN_ORDER:
        for alias in MONGOLIAN_STATE_ORGANS[canonical]:
            if alias == norm or _alias_matches_text(alias, norm):
                return canonical
    for generic in ("Төрийн захиргааны төв байгууллага", "Төрийн захиргааны байгууллага"):
        if normalize_term(generic) == norm or normalize_term(generic) in norm:
            return generic
    return cleaned


def extract_organs_from_text(text: str) -> list[str]:
    """Extract canonical Mongolian state organs from a clause, matching specific portfolios first."""
    low = re.sub(r"\s+", " ", (text or "")).lower().strip()
    if not low:
        return []

    found: list[str] = []
    seen: set[str] = set()

    def _add(canonical: str) -> None:
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    # 1. Specific agencies, regulators, ministries, apex & local organs
    matched_ministry = False
    matched_specific_agency = False
    for canonical in _SPECIFIC_ORGAN_ORDER:
        aliases = MONGOLIAN_STATE_ORGANS[canonical]
        if any(_alias_matches_text(alias, low) for alias in aliases):
            _add(canonical)
            if canonical in _SECTORAL_MINISTRY_NAMES:
                matched_ministry = True
            elif normalize_term(canonical) not in {
                "монгол улсын их хурал",
                "монгол улсын засгийн газар",
                "монгол улсын ерөнхийлөгч",
                "засаг дарга",
                "иргэдийн төлөөлөгчдийн хурал",
            }:
                matched_specific_agency = True

    # 2. Generic "төрийн захиргааны төв байгууллага" ONLY when no portfolio qualifier precedes it
    for m in _CENTRAL_MINISTRY_RE.finditer(low):
        prefix_window = low[max(0, m.start() - 80) : m.start()]
        if "асуудал эрхэлсэн" in prefix_window or matched_ministry:
            continue
        _add("Төрийн захиргааны төв байгууллага")
        break

    # 3. Generic "төрийн захиргааны байгууллага" ONLY when not part of "... төв байгууллага" or specific agency
    for m in _ADMIN_AGENCY_RE.finditer(low):
        prefix_window = low[max(0, m.start() - 80) : m.start()]
        if "асуудал эрхэлсэн" in prefix_window and matched_specific_agency:
            continue
        _add("Төрийн захиргааны байгууллага")
        break

    # 4. Legacy fallback check for any STATE_ORGAN_PATTERNS not already covered
    for organ_name, organ_re in STATE_ORGAN_PATTERNS:
        if organ_re.search(text):
            canon = canonicalize_organ_name(organ_name)
            if normalize_term(canon) in _GENERIC_ORGAN_NAMES and (matched_ministry or "асуудал эрхэлсэн" in low):
                continue
            _add(canon)

    return found

DOMAIN_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "Байгаль орчин, экологи",
        (
            "байгаль орч",
            "байгалийн баялаг",
            "экологи",
            "нөхөн сэргээ",
            "байгаль орчинд нөлөөлөх",
            "бохирдол",
            "хог хаягдал",
            "усны",
            "ой",
        ),
    ),
    (
        "Тусгай зөвшөөрөл, мэдэгдэл",
        (
            "тусгай зөвшөөрөл",
            "энгийн зөвшөөрөл",
            "зөвшөөрөл",
            "мэдэгдэл",
            "лиценз",
            "гэрчилгээ",
        ),
    ),
    (
        "Хяналт шалгалт, мөрдүүлэлт",
        (
            "улсын хяналт",
            "хяналт тави",
            "хяналт шалгалт",
            "байцаагч",
            "хуулийн хэрэгжилт",
        ),
    ),
    (
        "Төсөв, санхүү, татвар",
        (
            "төсөв",
            "санхүү",
            "татвар",
            "хураамж",
            "төлбөр",
            "хөрөнгө оруулалт",
            "бонд",
            "зээл",
            "банк",
            "төлбөрийн систем",
            "үнэт цаас",
            "даатгал",
            "мөнгөний бодлого",
            "валют",
        ),
    ),
    (
        "Цахим засаглал, бүртгэл",
        (
            "цахим",
            "мэдээллийн сан",
            "бүртгэл",
            "кибер",
            "өгөгдөл",
            "платформ",
        ),
    ),
    (
        "Газар, хот байгуулалт, барилга",
        (
            "газрын",
            "газар эзэмш",
            "газар ашигл",
            "газар өмчл",
            "газар олго",
            "газрын тухай",
            "хот байгуулалт",
            "барилга",
            "кадастр",
            "төлөвлөлт",
        ),
    ),
    (
        "Уул уурхай, эрчим хүч, дэд бүтэц",
        (
            "уул уурхай",
            "ашигт малтмал",
            "эрчим хүч",
            "дэд бүтэц",
            "тээвэр",
            "зам",
        ),
    ),
    (
        "Эрүүл мэнд, хөдөлмөр, нийгмийн хамгаалал",
        (
            "эрүүл мэнд",
            "хөдөлмөр",
            "нийгмийн даатгал",
            "нийгмийн хамгаалал",
            "эмнэлэг",
        ),
    ),
    (
        "Боловсрол, шинжлэх ухаан, соёл",
        (
            "боловсрол",
            "шинжлэх ухаан",
            "соёл",
            "сургалт",
            "судалгаа",
        ),
    ),
]

ACTION_HINTS: tuple[str, ...] = (
    "хяналт",
    "зөвшөөрөл",
    "журам батал",
    "бүртгэх",
    "үнэлгээ",
    "бодлого",
    "хэрэгжүүл",
    "зохицуул",
    "нөхөн сэргээ",
)

HUB_LAW_HINTS = (
    "зөвшөөрөл, мэдэгдлийн тухай хууль",
    "зөвшөөрлийн тухай хууль",
    "байгаль орчныг хамгаалах тухай хууль",
    "төсвийн тухай хууль",
    "төрийн албаны тухай хууль",
    "зөрчлийн тухай хууль",
    "эрүүгийн хууль",
)
# Node titles are normalized with normalize_term (commas stripped), so compare against normalized hints.
_HUB_LAW_HINTS_NORM = tuple(normalize_term(h) for h in HUB_LAW_HINTS)


def _canonicalize_law_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name).strip()
    cleaned = re.sub(
        r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
        " тухай хууль",
        cleaned,
        flags=re.IGNORECASE,
    )
    return normalize_term(cleaned)


def extract_domain_labels(text: str, article_title: str = "") -> list[str]:
    """Extract functional regulatory domain labels from a Mongolian legal provision."""
    combined = f"{article_title} {text}".lower()
    # Prevent "Засгийн газар" from matching land-related keywords
    combined_for_domain = re.sub(r"засгийн\s+газ(?:ар|рын|арт|раас)", " ", combined)
    matched: list[str] = []
    for label, kws in DOMAIN_KEYWORDS:
        if any(kw in combined_for_domain for kw in kws):
            matched.append(label)
    if matched:
        return matched
    # Fallback: extract qualifier before "асуудал эрхэлсэн"
    qual = re.search(r"([а-яөүё\s]{3,45})\s+асуудал\s+эрхэлсэн", combined_for_domain)
    if qual:
        phrase = re.sub(r"\s+", " ", qual.group(1)).strip().capitalize()
        return [phrase]
    if article_title.strip():
        return [article_title.strip()]
    return ["Ерөнхий төрийн удирдлага"]


_TUKHAI_KHUUL_SUFFIX_RE = re.compile(r"\s+тухай\s+хууль$", re.IGNORECASE)


def _precompute_known_title_stems(
    known_titles: Optional[list[str]] = None,
) -> list[tuple[str, str, str]]:
    """Precompute deduplicated `(stem_lower, title_clean, norm)` tuples once per corpus batch."""
    stems: list[tuple[str, str, str]] = []
    seen_stems: set[str] = set()
    for title in list(known_titles or []) + list(HUB_LAW_HINTS):
        title_clean = title.strip()
        if not title_clean:
            continue
        stem = _TUKHAI_KHUUL_SUFFIX_RE.sub("", title_clean).strip().lower()
        if not stem or len(stem) < 4 or stem in seen_stems:
            continue
        seen_stems.add(stem)
        stems.append((stem, title_clean, _canonicalize_law_name(title_clean)))
    return stems


def _extract_law_references(
    text: str,
    known_titles: list[str] | None = None,
    *,
    precomputed_stems: Optional[list[tuple[str, str, str]]] = None,
) -> list[str]:
    """Extract referenced Mongolian law titles, including titles with commas like 'Зөвшөөрөл, мэдэгдлийн тухай хууль'."""
    found: list[str] = []
    seen_norms: set[str] = set()
    low = text.lower()
    if "хуул" not in low:
        return found

    stems = (
        precomputed_stems
        if precomputed_stems is not None
        else _precompute_known_title_stems(known_titles)
    )

    # 1. Exact stem match against known active/hub law titles (C-speed substring pre-filter)
    for stem_low, title_clean, norm in stems:
        if stem_low in low and "тухай хуул" in low:
            if f"{stem_low} тухай хуул" in low or re.search(rf"{re.escape(stem_low)}\s+тухай\s+хуул", low):
                if norm not in seen_norms:
                    seen_norms.add(norm)
                    found.append(title_clean)
        elif stem_low in low and re.search(rf"{re.escape(stem_low)}\s+тухай\s+хуул", low):
            if norm not in seen_norms:
                seen_norms.add(norm)
                found.append(title_clean)

    # 2. Regex extraction splitting on conjunctions so adjacent laws are not merged
    for segment in re.split(r"\s+(?:болон|эсхүл|ба|мөн)\s+", text):
        for ref_match in LAW_REF_RE.findall(segment):
            ref_clean = re.sub(r"\s+", " ", ref_match).strip()
            ref_clean = re.sub(
                r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
                " тухай хууль",
                ref_clean,
            )
            norm = _canonicalize_law_name(ref_clean)
            if norm not in seen_norms:
                seen_norms.add(norm)
                found.append(ref_clean)
    return found


def _extract_action_tags(text: str) -> set[str]:
    low = text.lower()
    return {hint for hint in ACTION_HINTS if hint in low}


@dataclass
class KGOverlapInsight:
    """Knowledge-graph insight for mandate collisions or multi-hop cascade impacts."""

    insight_type: str  # "MANDATE_COLLISION" | "CASCADE_IMPACT"
    severity: str
    agency_name: str
    domain_label: str
    involved_laws: list[str]
    path_description: str
    recommendation: str
    source_urls: list[str]
    disclaimer: str = PRELIMINARY_DISCLAIMER_MN
    verbatim_source_text: str = ""
    source_url: str = KHTTKH_SOURCE_URL
    # Structured graph for UI diagrams: {"nodes": [{id, label, kind}], "edges": [{source, target, relation, provision_code}]}
    # kind ∈ {"draft", "active", "agency", "hub", "downstream"}
    graph: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize KG insight to dictionary."""
        return {
            "insight_type": self.insight_type,
            "severity": self.severity,
            "agency_name": self.agency_name,
            "domain_label": self.domain_label,
            "involved_laws": list(self.involved_laws),
            "path_description": self.path_description,
            "recommendation": self.recommendation,
            "source_urls": list(self.source_urls),
            "disclaimer": self.disclaimer,
            "verbatim_source_text": self.verbatim_source_text,
            "source_url": self.source_url,
            "graph": {
                "nodes": [dict(n) for n in self.graph.get("nodes", [])],
                "edges": [dict(e) for e in self.graph.get("edges", [])],
            }
            if self.graph
            else {},
        }


class _InsightGraphBuilder:
    """Collects deduplicated nodes/edges for one KG insight (nodes deduped by normalized title)."""

    def __init__(self) -> None:
        self.nodes: list[dict[str, str]] = []
        self.edges: list[dict[str, str]] = []
        self._ids: dict[str, str] = {}
        self._edge_keys: set[tuple[str, str, str]] = set()

    def node(self, label: str, kind: str) -> str:
        if kind == "agency":
            key = "agency:" + re.sub(r"\s+", " ", label).strip().lower()
        else:
            key = "law:" + (_canonicalize_law_name(label) or label)
        if key in self._ids:
            return self._ids[key]
        node_id = f"n{len(self.nodes)}"
        self._ids[key] = node_id
        self.nodes.append({"id": node_id, "label": label, "kind": kind})
        return node_id

    def edge(self, source: str, target: str, relation: str, provision_code: str = "") -> None:
        ekey = (source, target, relation)
        if source == target or ekey in self._edge_keys:
            return
        self._edge_keys.add(ekey)
        self.edges.append(
            {"source": source, "target": target, "relation": relation, "provision_code": provision_code or ""}
        )

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes), "edges": list(self.edges)}


@dataclass
class _NormalizedActNode:
    title: str
    norm_title: str
    source_url: str
    is_draft: bool
    provisions: dict[str, ParsedProvision] = field(default_factory=dict)
    mandates: list[dict[str, Any]] = field(default_factory=list)
    references: list[dict[str, Any]] = field(default_factory=list)
    defined_terms: set[str] = field(default_factory=set)


KGLLMEnricher = Callable[
    [list[KGOverlapInsight], ParsedActResult, list[dict[str, Any]]],
    Awaitable[list[KGOverlapInsight]],
]


def extract_act_kg_entities_and_edges(
    parsed: ParsedActResult,
    known_titles: Optional[list[str]] = None,
) -> tuple[list[KGEntity], list[KGEdge]]:
    """Extract canonical state organ & referenced-law KG entities and edges for a parsed act."""
    entities_by_norm: dict[str, KGEntity] = {}
    edges: list[KGEdge] = []
    seen_edges: set[tuple[str, str, Optional[str]]] = set()

    def _get_or_create(name: str, entity_type: str) -> KGEntity:
        canonical = canonicalize_organ_name(name) if entity_type == "STATE_ORGAN" else name.strip()
        norm = normalize_term(canonical)
        if norm not in entities_by_norm:
            entities_by_norm[norm] = KGEntity(
                id=str(uuid.uuid4()),
                name=canonical,
                normalized_name=norm,
                entity_type=entity_type,
            )
        return entities_by_norm[norm]

    act_entity = _get_or_create(parsed.title or "Тодорхойгүй хууль", "LEGISLATIVE_ACT")
    act_norm = _canonicalize_law_name(parsed.title or "")

    for prov in parsed.provisions:
        for organ_name in extract_organs_from_text(prov.raw_text):
            org_ent = _get_or_create(organ_name, "STATE_ORGAN")
            ekey = ("ASSIGNS_MANDATE_TO", org_ent.normalized_name, prov.id)
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append(
                    KGEdge(
                        id=str(uuid.uuid4()),
                        source_entity_id=act_entity.id,
                        target_entity_id=org_ent.id,
                        relation_type="ASSIGNS_MANDATE_TO",
                        provision_id=prov.id,
                    )
                )

        for ref_title in _extract_law_references(prov.raw_text, known_titles=known_titles):
            if _canonicalize_law_name(ref_title) == act_norm:
                continue
            ref_ent = _get_or_create(ref_title, "REFERENCED_LAW")
            ekey = ("REFERENCES_LAW", ref_ent.normalized_name, prov.id)
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append(
                    KGEdge(
                        id=str(uuid.uuid4()),
                        source_entity_id=act_entity.id,
                        target_entity_id=ref_ent.id,
                        relation_type="REFERENCES_LAW",
                        provision_id=prov.id,
                    )
                )

    # Preserve pre-existing non-provision entities/edges (e.g. DB-loaded graphs without raw provisions)
    old_ent_by_id = {e.id: e for e in parsed.entities}
    for edge in parsed.edges:
        old_target = old_ent_by_id.get(edge.target_entity_id)
        if old_target is None:
            continue
        if edge.relation_type in {"ASSIGNS_MANDATE_TO", "MANDATE", "HAS_MANDATE", "ASSIGNED_TO"}:
            canon = canonicalize_organ_name(old_target.name)
            if normalize_term(canon) in _GENERIC_ORGAN_NAMES and any(
                e_prov == edge.provision_id and rel == "ASSIGNS_MANDATE_TO"
                for rel, _, e_prov in seen_edges
            ):
                continue
            org_ent = _get_or_create(canon, "STATE_ORGAN")
            ekey = ("ASSIGNS_MANDATE_TO", org_ent.normalized_name, edge.provision_id or "")
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append(
                    KGEdge(
                        id=edge.id or str(uuid.uuid4()),
                        source_entity_id=act_entity.id,
                        target_entity_id=org_ent.id,
                        relation_type="ASSIGNS_MANDATE_TO",
                        provision_id=edge.provision_id,
                    )
                )
        elif edge.relation_type in {"REFERENCES_LAW", "REFERENCES", "REQUIRES", "AMENDS", "DEPENDS_ON"}:
            ref_ent = _get_or_create(old_target.name, "REFERENCED_LAW")
            ekey = ("REFERENCES_LAW", ref_ent.normalized_name, edge.provision_id or "")
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append(
                    KGEdge(
                        id=edge.id or str(uuid.uuid4()),
                        source_entity_id=act_entity.id,
                        target_entity_id=ref_ent.id,
                        relation_type="REFERENCES_LAW",
                        provision_id=edge.provision_id,
                    )
                )

    return (list(entities_by_norm.values()), edges)


class KnowledgeGraphAnalyzer:
    """Multi-hop Knowledge Graph analyzer for mandate collisions and cascade impacts."""

    def __init__(
        self,
        use_llm: bool = False,
        llm_enricher: Optional[KGLLMEnricher] = None,
    ) -> None:
        self.use_llm = use_llm
        self.llm_enricher = llm_enricher

    def _normalize_parsed_act(
        self,
        parsed: ParsedActResult,
        source_url: str,
        is_draft: bool,
        known_titles: Optional[list[str]] = None,
        edge_metadata: Optional[dict[str, dict[str, str]]] = None,
        *,
        precomputed_stems: Optional[list[tuple[str, str, str]]] = None,
    ) -> _NormalizedActNode:
        norm_title = _canonicalize_law_name(parsed.title)
        node = _NormalizedActNode(
            title=parsed.title,
            norm_title=norm_title,
            source_url=source_url,
            is_draft=is_draft,
            defined_terms={d.normalized_term for d in parsed.definitions if d.normalized_term},
        )
        for prov in parsed.provisions:
            node.provisions[prov.id] = prov

        ent_by_id: dict[str, KGEntity] = {e.id: e for e in parsed.entities}
        seen_mandates: set[tuple[str, str]] = set()
        seen_refs: set[tuple[str, str]] = set()

        # Pre-compute specific canonical organs extracted from each provision so generic
        # legacy edges ("Төрийн захиргааны төв байгууллага") don't shadow sectoral ministries.
        prov_specific_organs: dict[str, list[str]] = {}
        for prov in parsed.provisions:
            organs = extract_organs_from_text(prov.raw_text)
            prov_specific_organs[prov.id] = organs
            for organ_name in organs:
                norm_ag = normalize_term(organ_name)
                key = (norm_ag, prov.provision_code or prov.raw_text[:60])
                if key not in seen_mandates:
                    seen_mandates.add(key)
                    node.mandates.append(
                        {
                            "agency_name": organ_name,
                            "norm_agency": norm_ag,
                            "provision_code": prov.provision_code,
                            "raw_text": prov.raw_text,
                            "article_title": prov.article_title,
                            "domains": extract_domain_labels(prov.raw_text, prov.article_title),
                            "actions": _extract_action_tags(prov.raw_text),
                            "domain_unspecified": False,
                        }
                    )
            for ref_clean in _extract_law_references(
                prov.raw_text,
                known_titles=known_titles,
                precomputed_stems=precomputed_stems,
            ):
                ref_norm = _canonicalize_law_name(ref_clean)
                if ref_norm and ref_norm != norm_title:
                    key = (ref_norm, prov.provision_code or prov.raw_text[:60])
                    if key not in seen_refs:
                        seen_refs.add(key)
                        node.references.append(
                            {
                                "target_title": ref_clean,
                                "target_norm": ref_norm,
                                "provision_code": prov.provision_code,
                                "raw_text": prov.raw_text,
                            }
                        )

        edge_meta_map = edge_metadata or {}
        mandate_rels = {"ASSIGNS_MANDATE_TO", "MANDATE", "HAS_MANDATE", "ASSIGNED_TO"}
        ref_rels = {"REFERENCES_LAW", "REFERENCES", "REQUIRES", "AMENDS", "DEPENDS_ON"}

        for edge in parsed.edges:
            meta = edge_meta_map.get(edge.id, {})
            source = ent_by_id.get(edge.source_entity_id)
            target = ent_by_id.get(edge.target_entity_id)
            rel_upper = (edge.relation_type or "").upper().strip()

            edge_prov: Optional[ParsedProvision] = node.provisions.get(edge.provision_id or "")
            prov_code = (edge_prov.provision_code if edge_prov else "") or meta.get("provision_code", "")
            raw_text = edge_prov.raw_text if edge_prov else ""
            art_title = edge_prov.article_title if edge_prov else ""
            explicit_domain = meta.get("domain", "").strip()

            if rel_upper in mandate_rels:
                # Support both (Law) -> [ASSIGNS_MANDATE_TO] -> (Organ) and (Organ) -> [MANDATE] -> (Domain)
                organ_entity: Optional[KGEntity] = target
                domain_from_target = ""
                if (
                    source is not None
                    and source.entity_type == "STATE_ORGAN"
                    and (target is None or target.entity_type != "STATE_ORGAN")
                ):
                    organ_entity = source
                    if target is not None:
                        domain_from_target = target.name
                elif target is None:
                    continue

                if organ_entity is None:
                    continue

                canon_ag = canonicalize_organ_name(organ_entity.name)
                norm_ag = normalize_term(canon_ag)

                # Skip legacy generic organ edge if provision-level canonical extraction found a specific organ
                if (
                    norm_ag in _GENERIC_ORGAN_NAMES
                    and edge_prov is not None
                    and any(normalize_term(o) not in _GENERIC_ORGAN_NAMES for o in prov_specific_organs.get(edge_prov.id, []))
                ):
                    continue

                domain_seed = explicit_domain or domain_from_target
                if domain_seed:
                    domains = list(
                        dict.fromkeys(
                            [domain_seed] + extract_domain_labels(f"{domain_seed} {raw_text}", art_title or parsed.title)
                        )
                    )
                    domain_unspecified = False
                elif raw_text or art_title:
                    domains = extract_domain_labels(raw_text, art_title)
                    domain_unspecified = False
                else:
                    # DB pre-indexed act without raw provisions: infer from act title if possible
                    domains = extract_domain_labels(parsed.title, parsed.title)
                    domain_unspecified = domains == ["Ерөнхий төрийн удирдлага"]

                key = (norm_ag, prov_code or explicit_domain or raw_text[:60])
                if key not in seen_mandates:
                    seen_mandates.add(key)
                    node.mandates.append(
                        {
                            "agency_name": canon_ag,
                            "norm_agency": norm_ag,
                            "provision_code": prov_code,
                            "raw_text": raw_text,
                            "article_title": art_title,
                            "domains": domains,
                            "actions": _extract_action_tags(f"{raw_text} {explicit_domain}"),
                            "domain_unspecified": domain_unspecified,
                        }
                    )
            elif rel_upper in ref_rels:
                if target is None:
                    continue
                ref_norm = _canonicalize_law_name(target.name)
                if ref_norm and ref_norm != norm_title:
                    key = (ref_norm, prov_code or raw_text[:60])
                    if key not in seen_refs:
                        seen_refs.add(key)
                        node.references.append(
                            {
                                "target_title": target.name,
                                "target_norm": ref_norm,
                                "provision_code": prov_code,
                                "raw_text": raw_text,
                            }
                        )

        return node

    def _normalize_act_dict(
        self,
        item: dict[str, Any],
        known_titles: Optional[list[str]] = None,
        *,
        precomputed_stems: Optional[list[tuple[str, str, str]]] = None,
    ) -> _NormalizedActNode:
        title = str(item.get("title") or item.get("act_title") or "Тодорхойгүй хууль").strip()
        src_url = resolve_verified_legalinfo_url(
            law_title=title,
            explicit_url=item.get("source_url") or item.get("url"),
            law_id=item.get("law_id"),
        )
        parsed_obj = item.get("parsed")
        if isinstance(parsed_obj, ParsedActResult):
            return self._normalize_parsed_act(
                parsed_obj,
                src_url,
                is_draft=False,
                known_titles=known_titles,
                precomputed_stems=precomputed_stems,
            )

        provisions: list[ParsedProvision] = []
        for idx, raw_p in enumerate(item.get("provisions") or [], start=1):
            if isinstance(raw_p, ParsedProvision):
                provisions.append(raw_p)
            elif isinstance(raw_p, dict):
                provisions.append(
                    ParsedProvision(
                        id=str(raw_p.get("id") or f"p-{idx}-{uuid.uuid4().hex[:6]}"),
                        provision_code=str(raw_p.get("provision_code") or f"{idx}.1"),
                        hierarchy_level=str(raw_p.get("hierarchy_level") or "paragraph"),
                        chapter_title=str(raw_p.get("chapter_title") or ""),
                        article_number=str(raw_p.get("article_number") or str(idx)),
                        article_title=str(raw_p.get("article_title") or ""),
                        paragraph_number=str(raw_p.get("paragraph_number") or ""),
                        raw_text=str(raw_p.get("raw_text") or raw_p.get("text") or ""),
                        contextual_text=str(raw_p.get("contextual_text") or raw_p.get("raw_text") or ""),
                    )
                )

        entities: list[KGEntity] = []
        ent_by_id: dict[str, KGEntity] = {}
        ent_by_norm: dict[str, KGEntity] = {}

        def _register_entity(ent: KGEntity) -> KGEntity:
            if ent.id not in ent_by_id:
                entities.append(ent)
                ent_by_id[ent.id] = ent
            if ent.normalized_name and ent.normalized_name not in ent_by_norm:
                ent_by_norm[ent.normalized_name] = ent
            return ent

        for idx, raw_e in enumerate(item.get("entities") or [], start=1):
            if isinstance(raw_e, KGEntity):
                _register_entity(raw_e)
            elif isinstance(raw_e, dict):
                name = str(raw_e.get("name") or "").strip()
                norm_name = str(raw_e.get("normalized_name") or normalize_term(name))
                ent_id = str(raw_e.get("id") or f"e-{idx}-{norm_name or idx}")
                _register_entity(
                    KGEntity(
                        id=ent_id,
                        name=name,
                        normalized_name=norm_name,
                        entity_type=str(raw_e.get("entity_type") or "STATE_ORGAN"),
                    )
                )

        edges: list[KGEdge] = []
        edge_metadata: dict[str, dict[str, str]] = {}
        for idx, raw_edge in enumerate(item.get("edges") or [], start=1):
            if isinstance(raw_edge, KGEdge):
                edges.append(raw_edge)
            elif isinstance(raw_edge, dict):
                edge_id = str(raw_edge.get("id") or f"edge-{idx}")
                rel_type = str(raw_edge.get("relation_type") or "")
                rel_upper = rel_type.upper().strip()

                src_id = str(raw_edge.get("source_entity_id") or "")
                src_name = str(raw_edge.get("source_name") or "").strip()
                if (not src_id or src_id not in ent_by_id) and src_name:
                    src_norm = normalize_term(src_name)
                    matched_src = ent_by_norm.get(src_norm)
                    if matched_src is None:
                        inferred_src_type = (
                            "LEGISLATIVE_ACT"
                            if _canonicalize_law_name(src_name) == _canonicalize_law_name(title)
                            else "STATE_ORGAN"
                        )
                        matched_src = _register_entity(
                            KGEntity(
                                id=src_id or f"e-src-{idx}-{uuid.uuid4().hex[:6]}",
                                name=src_name,
                                normalized_name=src_norm,
                                entity_type=inferred_src_type,
                            )
                        )
                    src_id = matched_src.id

                tgt_id = str(raw_edge.get("target_entity_id") or "")
                tgt_name = str(raw_edge.get("target_name") or "").strip()
                if (not tgt_id or tgt_id not in ent_by_id) and tgt_name:
                    tgt_norm = normalize_term(tgt_name)
                    matched_tgt = ent_by_norm.get(tgt_norm)
                    if matched_tgt is None:
                        inferred_tgt_type = (
                            "REFERENCED_LAW"
                            if rel_upper in {"REFERENCES_LAW", "REFERENCES", "REQUIRES", "AMENDS", "DEPENDS_ON"}
                            else "STATE_ORGAN"
                        )
                        matched_tgt = _register_entity(
                            KGEntity(
                                id=tgt_id or f"e-tgt-{idx}-{uuid.uuid4().hex[:6]}",
                                name=tgt_name,
                                normalized_name=tgt_norm,
                                entity_type=inferred_tgt_type,
                            )
                        )
                    tgt_id = matched_tgt.id

                edges.append(
                    KGEdge(
                        id=edge_id,
                        source_entity_id=src_id,
                        target_entity_id=tgt_id,
                        relation_type=rel_type,
                        provision_id=raw_edge.get("provision_id"),
                    )
                )
                edge_metadata[edge_id] = {
                    "domain": str(raw_edge.get("domain") or ""),
                    "provision_code": str(raw_edge.get("provision_code") or ""),
                }

        synthetic_parsed = ParsedActResult(
            title=title,
            provisions=provisions,
            entities=entities,
            edges=edges,
        )
        node = self._normalize_parsed_act(
            synthetic_parsed,
            src_url,
            is_draft=False,
            known_titles=known_titles,
            edge_metadata=edge_metadata,
            precomputed_stems=precomputed_stems,
        )

        # Support shorthand mandates & referenced_laws fields in active_acts_graph
        for m in item.get("mandates") or []:
            if isinstance(m, str):
                ag_name = m
                m_text = ""
                m_code = ""
                m_domains = [title]
            elif isinstance(m, dict):
                ag_name = str(m.get("agency_name") or m.get("agency") or "")
                m_text = str(m.get("raw_text") or m.get("text") or "")
                m_code = str(m.get("provision_code") or "")
                m_domains = (
                    [str(m["domain"])]
                    if m.get("domain")
                    else extract_domain_labels(m_text, str(m.get("article_title") or ""))
                )
            else:
                continue
            if ag_name:
                canon_ag = canonicalize_organ_name(ag_name)
                node.mandates.append(
                    {
                        "agency_name": canon_ag,
                        "norm_agency": normalize_term(canon_ag),
                        "provision_code": m_code,
                        "raw_text": m_text,
                        "article_title": "",
                        "domains": m_domains,
                        "actions": _extract_action_tags(m_text),
                        "domain_unspecified": False,
                    }
                )

        for ref in item.get("referenced_laws") or item.get("references") or []:
            if isinstance(ref, str):
                r_title = ref
                r_code = ""
                r_text = ""
            elif isinstance(ref, dict):
                r_title = str(ref.get("law_title") or ref.get("title") or ref.get("target_title") or "")
                r_code = str(ref.get("provision_code") or "")
                r_text = str(ref.get("raw_text") or "")
            else:
                continue
            r_norm = _canonicalize_law_name(r_title)
            if r_norm and r_norm != node.norm_title:
                if not any(existing["target_norm"] == r_norm for existing in node.references):
                    node.references.append(
                        {
                            "target_title": r_title,
                            "target_norm": r_norm,
                            "provision_code": r_code,
                            "raw_text": r_text,
                        }
                    )

        for defn in item.get("definitions") or []:
            if isinstance(defn, dict) and defn.get("term"):
                node.defined_terms.add(normalize_term(str(defn["term"])))
            elif isinstance(defn, str):
                node.defined_terms.add(normalize_term(defn))

        return node

    def analyze(
        self,
        draft_parsed: ParsedActResult,
        active_acts_graph: list[dict[str, Any]],
        overlap_findings: Optional[list[dict[str, Any]]] = None,
    ) -> list[KGOverlapInsight]:
        """Build multi-hop KG over draft + active laws and detect mandate collisions & cascade impacts."""
        known_titles = [
            str(a.get("title") or a.get("act_title") or "")
            for a in active_acts_graph
            if a.get("title") or a.get("act_title")
        ]
        precomputed_stems = _precompute_known_title_stems(known_titles)
        draft_node = self._normalize_parsed_act(
            draft_parsed,
            source_url=KHTTKH_SOURCE_URL,
            is_draft=True,
            known_titles=known_titles,
            precomputed_stems=precomputed_stems,
        )
        active_nodes: list[_NormalizedActNode] = [
            self._normalize_act_dict(act_dict, known_titles=known_titles, precomputed_stems=precomputed_stems)
            for act_dict in active_acts_graph
        ]
        node_by_norm: dict[str, _NormalizedActNode] = {n.norm_title: n for n in active_nodes}

        active_mandates_by_agency: dict[str, list[tuple[_NormalizedActNode, dict[str, Any]]]] = defaultdict(list)
        for a_node in active_nodes:
            for a_m in a_node.mandates:
                active_mandates_by_agency[a_m["norm_agency"]].append((a_node, a_m))

        insights: list[KGOverlapInsight] = []

        # ------------------------------------------------------------------
        # 1. Mandate Collision Detection (Draft vs Active Laws)
        # ------------------------------------------------------------------
        # Group collisions by (norm_agency, shared_domain)
        collision_groups: dict[tuple[str, str], dict[str, Any]] = {}

        for d_m in draft_node.mandates:
            norm_ag = d_m["norm_agency"]
            if norm_ag not in IMPLEMENTING_AGENCY_NAMES:
                continue

            d_subj = d_m["raw_text"].lower().replace(norm_ag, " ")
            for a_node, a_m in active_mandates_by_agency.get(norm_ag, ()):
                shared_domains = [d for d in d_m["domains"] if d in a_m["domains"]]
                # Strip agency name before measuring subject-matter lexical similarity
                a_subj = a_m["raw_text"].lower().replace(a_m["norm_agency"], " ")
                lex = lexical_jaccard(d_subj, a_subj) if (d_subj.strip() and a_subj.strip()) else 0.0
                shared_actions = d_m["actions"] & a_m["actions"]
                fallback_domain = "Ерөнхий төрийн удирдлага"
                both_specific = (
                    fallback_domain not in d_m["domains"]
                    and fallback_domain not in a_m["domains"]
                )
                allow_unscoped_regulator = (
                    bool(a_m.get("domain_unspecified"))
                    and norm_ag not in _GENERIC_ORGAN_NAMES
                    and norm_ag not in {"монгол улсын засгийн газар", "засгийн газар", "засаг дарга"}
                )
                if both_specific and not shared_domains:
                    continue
                if not shared_domains and not allow_unscoped_regulator and lex < 0.25:
                    continue

                domain_label = shared_domains[0] if shared_domains else d_m["domains"][0]
                group_key = (norm_ag, domain_label)
                entry = collision_groups.setdefault(
                    group_key,
                    {
                        "agency_name": d_m["agency_name"],
                        "domain_label": domain_label,
                        "draft_mandate": d_m,
                        "active_hits": [],
                        "seen_acts": set(),
                    },
                )
                if a_node.norm_title not in entry["seen_acts"]:
                    entry["seen_acts"].add(a_node.norm_title)
                    entry["active_hits"].append((a_node, a_m, lex, bool(shared_actions)))

        for entry in collision_groups.values():
            d_m = entry["draft_mandate"]
            active_hits = entry["active_hits"]
            involved_laws = [draft_node.title] + [a_node.title for a_node, _, _, _ in active_hits]
            source_urls = list(
                dict.fromkeys(a_node.source_url for a_node, _, _, _ in active_hits if a_node.source_url)
            )

            path_parts = [
                f"«{draft_node.title}» ({d_m['provision_code'] or 'төсөл'}) "
                f"--[ASSIGNS_MANDATE_TO ({entry['domain_label']})]--> ({entry['agency_name']})"
            ]
            excerpt_parts = []
            if d_m["raw_text"]:
                excerpt_parts.append(f"[Төсөл {d_m['provision_code']}]: {d_m['raw_text']}")

            any_high = len(active_hits) >= 2
            for a_node, a_m, lex, has_shared_action in active_hits:
                if lex >= 0.22 or has_shared_action:
                    any_high = True
                path_parts.append(
                    f"({entry['agency_name']}) <--[ASSIGNS_MANDATE_TO ({entry['domain_label']})]-- "
                    f"«{a_node.title}» ({a_m['provision_code'] or 'заалт'})"
                )
                if a_m["raw_text"]:
                    excerpt_parts.append(f"[{a_node.title} {a_m['provision_code']}]: {a_m['raw_text']}")

            if not excerpt_parts:
                excerpt_parts.append(f"«{draft_node.title}» -> {entry['agency_name']}")

            col_graph = _InsightGraphBuilder()
            draft_id = col_graph.node(draft_node.title, "draft")
            agency_id = col_graph.node(entry["agency_name"], "agency")
            col_graph.edge(draft_id, agency_id, "ASSIGNS_MANDATE_TO", d_m["provision_code"] or "")
            for a_node, a_m, _, _ in active_hits:
                act_id = col_graph.node(a_node.title, "active")
                col_graph.edge(act_id, agency_id, "ASSIGNS_MANDATE_TO", a_m["provision_code"] or "")

            insights.append(
                KGOverlapInsight(
                    insight_type="MANDATE_COLLISION",
                    severity="HIGH" if any_high else "MEDIUM",
                    agency_name=entry["agency_name"],
                    domain_label=entry["domain_label"],
                    involved_laws=involved_laws,
                    path_description=" | ".join(path_parts),
                    recommendation=(
                        f"«{entry['agency_name']}»-ын «{entry['domain_label']}» чиглэлийн бүрэн эрхийг "
                        f"хүчин төгөлдөр {', '.join(a.title for a, _, _, _ in active_hits)}-тай давхардуулахгүйн тулд "
                        "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлд нийцүүлэн чиг үүргийг зааглах, "
                        "эсхүл дагалдах хуулийн төслөөр бүрэн эрхийг уялдуулах."
                    ),
                    source_urls=source_urls,
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=" | ".join(excerpt_parts),
                    source_url=source_urls[0] if source_urls else KHTTKH_SOURCE_URL,
                    graph=col_graph.to_dict(),
                )
            )

        # ------------------------------------------------------------------
        # 2. Multi-hop Cascade Impact Detection
        # ------------------------------------------------------------------
        forward_refs: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        reverse_refs: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

        for a_node in active_nodes:
            for ref in a_node.references:
                t_norm = ref["target_norm"]
                forward_refs[a_node.norm_title].append((t_norm, ref["provision_code"], ref["raw_text"]))
                reverse_refs[t_norm].append((a_node.norm_title, ref["provision_code"], ref["raw_text"]))

        # Identify directly impacted/referenced active laws from the draft
        direct_impacts: dict[str, dict[str, Any]] = {}

        def _register_direct(act_norm: str, relation: str, excerpt: str, code: str) -> None:
            if act_norm not in node_by_norm:
                return
            existing = direct_impacts.get(act_norm)
            if existing is None or relation == "ALTERS_OR_CONTRADICTS":
                direct_impacts[act_norm] = {
                    "relation": relation,
                    "excerpt": excerpt,
                    "code": code,
                }

        # (a) Explicit REFERENCES_LAW from draft
        for ref in draft_node.references:
            _register_direct(
                ref["target_norm"],
                "REFERENCES_LAW",
                ref["raw_text"],
                ref["provision_code"],
            )

        # (b) Draft title or overlap findings altering/contradicting a hub/active law
        draft_norm_title = draft_node.norm_title
        draft_text_all = " ".join(p.raw_text for p in draft_parsed.provisions).lower()
        for a_node in active_nodes:
            stem = re.sub(r"\s+тухай\s+хууль$", "", a_node.norm_title).strip()
            if stem and len(stem) >= 5 and stem in draft_norm_title and a_node.norm_title != draft_norm_title:
                first_txt = next(iter(draft_node.provisions.values())).raw_text if draft_node.provisions else draft_node.title
                _register_direct(a_node.norm_title, "ALTERS_OR_CONTRADICTS", first_txt, "")

            # Shared statutory definitions or explicit norm tension with hub laws
            if draft_node.defined_terms & a_node.defined_terms:
                first_txt = next(iter(draft_node.provisions.values())).raw_text if draft_node.provisions else draft_node.title
                _register_direct(a_node.norm_title, "ALTERS_OR_CONTRADICTS", first_txt, "")

            # Domain-level contradiction/impact on hub laws (e.g. permit/environment hub laws)
            if any(hub in a_node.norm_title for hub in _HUB_LAW_HINTS_NORM):
                if "зөвшөөрөл" in a_node.norm_title and ("тусгай зөвшөөрөл" in draft_text_all or "зөвшөөрөл" in draft_text_all):
                    prov_hit = next(
                        (p for p in draft_parsed.provisions if "зөвшөөрөл" in p.raw_text.lower()),
                        None,
                    )
                    if prov_hit:
                        _register_direct(
                            a_node.norm_title,
                            "ALTERS_OR_CONTRADICTS",
                            prov_hit.raw_text,
                            prov_hit.provision_code,
                        )
                elif "байгаль орч" in a_node.norm_title and "байгаль орч" in draft_text_all:
                    prov_hit = next(
                        (p for p in draft_parsed.provisions if "байгаль орч" in p.raw_text.lower()),
                        None,
                    )
                    if prov_hit:
                        _register_direct(
                            a_node.norm_title,
                            "ALTERS_OR_CONTRADICTS",
                            prov_hit.raw_text,
                            prov_hit.provision_code,
                        )

        if overlap_findings:
            for f in overlap_findings:
                otype = str(f.get("overlap_type") or "")
                if otype in {"NORM_CONTRADICTION", "EXACT_DUPLICATE", "TERM_CONFLICT", "MANDATE_OVERLAP"}:
                    m_title = str(f.get("matched_act_title") or "")
                    m_norm = _canonicalize_law_name(m_title)
                    _register_direct(
                        m_norm,
                        "ALTERS_OR_CONTRADICTS",
                        str(f.get("draft_raw_text") or f.get("matched_raw_text") or ""),
                        str(f.get("draft_provision_code") or ""),
                    )

        # Traverse 2-hop+ cascade impacts from each directly impacted act
        for hub_norm, impact_info in direct_impacts.items():
            hub_node = node_by_norm[hub_norm]

            # Reverse BFS: acts that reference/depend on the impacted hub law (Act <- Dependent1 <- Dependent2)
            downstream_chains: list[list[str]] = []
            visited_rev: set[str] = {hub_norm, draft_norm_title}
            queue: deque[tuple[str, list[str]]] = deque([(hub_norm, [hub_node.title])])
            dependent_excerpts: list[str] = []
            # Provision code in the referencing law, keyed by (referencing title, referenced title)
            ref_codes: dict[tuple[str, str], str] = {}

            while queue:
                curr_norm, chain = queue.popleft()
                if len(chain) >= 4:
                    continue
                for dep_norm, dep_code, dep_raw in reverse_refs.get(curr_norm, []):
                    if dep_norm in visited_rev:
                        continue
                    visited_rev.add(dep_norm)
                    dep_node = node_by_norm.get(dep_norm)
                    dep_title = dep_node.title if dep_node else dep_norm
                    new_chain = chain + [dep_title]
                    ref_codes[(dep_title, chain[-1])] = dep_code or ""
                    downstream_chains.append(new_chain)
                    if dep_raw:
                        dependent_excerpts.append(f"[{dep_title} {dep_code}]: {dep_raw}")
                    queue.append((dep_norm, new_chain))

            # Forward BFS: transitive references (Draft -> Hub -> Target2)
            transitive_chains: list[list[str]] = []
            visited_fwd: set[str] = {hub_norm, draft_norm_title}
            fwd_queue: deque[tuple[str, list[str]]] = deque([(hub_norm, [hub_node.title])])
            while fwd_queue:
                curr_norm, chain = fwd_queue.popleft()
                if len(chain) >= 4:
                    continue
                for tgt_norm, tgt_code, tgt_raw in forward_refs.get(curr_norm, []):
                    if tgt_norm in visited_fwd:
                        continue
                    visited_fwd.add(tgt_norm)
                    tgt_node = node_by_norm.get(tgt_norm)
                    tgt_title = tgt_node.title if tgt_node else tgt_norm
                    new_chain = chain + [tgt_title]
                    ref_codes[(chain[-1], tgt_title)] = tgt_code or ""
                    transitive_chains.append(new_chain)
                    if tgt_raw:
                        dependent_excerpts.append(f"[{hub_node.title} {tgt_code}]: {tgt_raw}")
                    fwd_queue.append((tgt_norm, new_chain))

            if not downstream_chains and not transitive_chains:
                continue

            cascade_laws: list[str] = [draft_node.title, hub_node.title]
            for ch in downstream_chains + transitive_chains:
                for title in ch:
                    if title not in cascade_laws:
                        cascade_laws.append(title)

            cascade_urls: list[str] = []
            for title in cascade_laws[1:]:
                n = node_by_norm.get(_canonicalize_law_name(title))
                url = n.source_url if n else resolve_verified_legalinfo_url(title)
                if url and url not in cascade_urls:
                    cascade_urls.append(url)

            path_segments: list[str] = []
            rel_label = impact_info["relation"]
            for ch in downstream_chains:
                path_segments.append(
                    f"«{draft_node.title}» --[{rel_label}]--> «{ch[0]}» "
                    + " ".join(f"<--[REFERENCES_LAW]-- «{nxt}»" for nxt in ch[1:])
                )
            for ch in transitive_chains:
                path_segments.append(
                    f"«{draft_node.title}» --[{rel_label}]--> «{ch[0]}» "
                    + " ".join(f"--[REFERENCES_LAW]--> «{nxt}»" for nxt in ch[1:])
                )

            cas_graph = _InsightGraphBuilder()
            cas_draft_id = cas_graph.node(draft_node.title, "draft")
            hub_id = cas_graph.node(hub_node.title, "hub")
            cas_graph.edge(cas_draft_id, hub_id, rel_label, impact_info["code"] or "")
            for ch in downstream_chains:
                # Downstream law references the previous law in the chain: source = referencing law
                for prev_title, nxt_title in zip(ch, ch[1:]):
                    prev_id = cas_graph.node(prev_title, "downstream")
                    nxt_id = cas_graph.node(nxt_title, "downstream")
                    cas_graph.edge(nxt_id, prev_id, "REFERENCES_LAW", ref_codes.get((nxt_title, prev_title), ""))
            for ch in transitive_chains:
                for prev_title, nxt_title in zip(ch, ch[1:]):
                    prev_id = cas_graph.node(prev_title, "downstream")
                    nxt_id = cas_graph.node(nxt_title, "downstream")
                    cas_graph.edge(prev_id, nxt_id, "REFERENCES_LAW", ref_codes.get((prev_title, nxt_title), ""))

            domain_labels = extract_domain_labels(
                f"{hub_node.title} {impact_info['excerpt']}",
                hub_node.title,
            )
            excerpt_parts = []
            if impact_info["excerpt"]:
                code_lbl = impact_info["code"] or "төсөл"
                excerpt_parts.append(f"[Төсөл {code_lbl}]: {impact_info['excerpt']}")
            excerpt_parts.extend(dependent_excerpts[:3])
            verbatim = " | ".join(excerpt_parts) if excerpt_parts else draft_node.title

            is_high = rel_label == "ALTERS_OR_CONTRADICTS" or bool(downstream_chains)
            downstream_names = [ch[-1] for ch in downstream_chains]
            insights.append(
                KGOverlapInsight(
                    insight_type="CASCADE_IMPACT",
                    severity="HIGH" if is_high else "MEDIUM",
                    agency_name="Холбогдох төрийн байгууллага / Хууль хоорондын уялдаа",
                    domain_label=domain_labels[0],
                    involved_laws=cascade_laws,
                    path_description=" ; ".join(path_segments),
                    recommendation=(
                        f"Төсөл нь суурь/зангилаа хууль болох «{hub_node.title}»-д нөлөөлж байгаа тул "
                        f"түүнээс иш татан хамаардаг {', '.join(downstream_names or [c[-1] for c in transitive_chains])} "
                        "зэрэг хуульд олон шатлалт дам нөлөөлөл үүсэх эрсдэлтэй. Хууль тогтоомжийн тухай хуулийн "
                        "16.3, 29 дүгээр зүйлийн дагуу дагалдах хуулийн уялдааг хамт шалгаж шийдвэрлэх."
                    ),
                    source_urls=cascade_urls,
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=verbatim,
                    source_url=cascade_urls[0] if cascade_urls else hub_node.source_url,
                    graph=cas_graph.to_dict(),
                )
            )

        return insights

    async def analyze_with_optional_llm(
        self,
        draft_parsed: ParsedActResult,
        active_acts_graph: list[dict[str, Any]],
        overlap_findings: Optional[list[dict[str, Any]]] = None,
        use_llm: Optional[bool] = None,
    ) -> list[KGOverlapInsight]:
        """Run deterministic KG analysis and optionally invoke an async LLM enrichment hook."""
        insights = self.analyze(draft_parsed, active_acts_graph, overlap_findings=overlap_findings)
        should_use_llm = self.use_llm if use_llm is None else use_llm
        if should_use_llm and self.llm_enricher is not None:
            return await self.llm_enricher(insights, draft_parsed, active_acts_graph)
        return insights


LegislativeKGAnalyzer = KnowledgeGraphAnalyzer
