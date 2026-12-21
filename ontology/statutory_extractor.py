"""Deterministic Mongolian statutory ontology extractor (0 MNT).

Shared by:
- `ontology/mn_legal_plugin.py` (`ontology-anything` Protocol 1 CLI strategy)
- `scripts/build_corpus_ontology.py` (720-law corpus ontology builder)
- `ai/ontology_engine.py` (fallback & provision-aligned canonicalization)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

CANONICAL_STATE_ORGANS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Монгол Улсын Их Хурал": (
        "хууль_тогтоох",
        ("монгол улсын их хурал", "улсын их хурал", "уих"),
    ),
    "Монгол Улсын Засгийн газар": (
        "гүйцэтгэх",
        ("монгол улсын засгийн газар", "засгийн газар"),
    ),
    "Монгол Улсын Ерөнхийлөгч": (
        "гүйцэтгэх",
        ("монгол улсын ерөнхийлөгч", "ерөнхийлөгч"),
    ),
    "Монголбанк": ("бие_даасан", ("монголбанк", "төв банк")),
    "Санхүүгийн зохицуулах хороо": ("бие_даасан", ("санхүүгийн зохицуулах хороо", "сзх")),
    "Татварын ерөнхий газар": (
        "гүйцэтгэх",
        ("татварын ерөнхий газар", "татварын алба", "татварын асуудал эрхэлсэн төрийн захиргааны байгууллага"),
    ),
    "Гаалийн ерөнхий газар": (
        "гүйцэтгэх",
        ("гаалийн ерөнхий газар", "гаалийн байгууллага", "гаалийн асуудал эрхэлсэн төрийн захиргааны байгууллага"),
    ),
    "Нийгмийн даатгалын ерөнхий газар": (
        "гүйцэтгэх",
        ("нийгмийн даатгалын ерөнхий газар", "нийгмийн даатгалын байгууллага"),
    ),
    "Шударга өрсөлдөөн, хэрэглэгчийн төлөө газар": (
        "бие_даасан",
        ("шударга өрсөлдөөн, хэрэглэгчийн төлөө газар", "өрсөлдөөний асуудал эрхэлсэн"),
    ),
    "Авлигатай тэмцэх газар": ("бие_даасан", ("авлигатай тэмцэх газар",)),
    "Харилцаа холбооны зохицуулах хороо": ("бие_даасан", ("харилцаа холбооны зохицуулах хороо",)),
    "Хүний эрхийн Үндэсний Комисс": ("бие_даасан", ("хүний эрхийн үндэсний комисс",)),
    "Цагдаагийн ерөнхий газар": ("гүйцэтгэх", ("цагдаагийн ерөнхий газар", "цагдаагийн байгууллага")),
    "Улсын ерөнхий прокурорын газар": (
        "бие_даасан",
        ("улсын ерөнхий прокурорын газар", "прокурорын байгууллага", "прокурор"),
    ),
    "Шүүхийн ерөнхий зөвлөл": ("бие_даасан", ("шүүхийн ерөнхий зөвлөл",)),
    "Оюуны өмчийн газар": (
        "гүйцэтгэх",
        ("оюуны өмчийн газар", "оюуны өмчийн байгууллага", "оюуны өмчийн асуудал эрхэлсэн төрийн захиргааны байгууллага"),
    ),
    "Улсын бүртгэлийн ерөнхий газар": (
        "гүйцэтгэх",
        (
            "улсын бүртгэлийн ерөнхий газар",
            "улсын бүртгэлийн байгууллага",
            "улсын бүртгэлийн асуудал эрхэлсэн төрийн захиргааны байгууллага",
        ),
    ),
    "Сангийн яам": (
        "салбарын_яам",
        ("сангийн яам", "сангийн сайд", "сангийн асуудал эрхэлсэн", "төсвийн асуудал эрхэлсэн", "төсөв, санхүүгийн асуудал эрхэлсэн"),
    ),
    "Хууль зүй, дотоод хэргийн яам": (
        "салбарын_яам",
        ("хууль зүй, дотоод хэргийн яам", "хууль зүйн асуудал эрхэлсэн", "дотоод хэргийн асуудал эрхэлсэн"),
    ),
    "Байгаль орчин, уур амьсгалын өөрчлөлтийн яам": (
        "салбарын_яам",
        (
            "байгаль орчин, уур амьсгалын өөрчлөлтийн яам",
            "байгаль орчин, аялал жуулчлалын яам",
            "байгаль орчны яам",
            "байгаль орчны асуудал эрхэлсэн",
            "уур амьсгалын өөрчлөлтийн асуудал эрхэлсэн",
        ),
    ),
    "Эдийн засаг, хөгжлийн яам": (
        "салбарын_яам",
        ("эдийн засаг, хөгжлийн яам", "эдийн засгийн хөгжлийн асуудал эрхэлсэн", "хөгжлийн бодлого, төлөвлөлтийн асуудал эрхэлсэн"),
    ),
    "Эрүүл мэндийн яам": ("салбарын_яам", ("эрүүл мэндийн яам", "эрүүл мэндийн асуудал эрхэлсэн")),
    "Хөдөлмөр, нийгмийн хамгааллын яам": (
        "салбарын_яам",
        (
            "хөдөлмөр, нийгмийн хамгааллын яам",
            "гэр бүл, хөдөлмөр, нийгмийн хамгааллын яам",
            "хөдөлмөрийн асуудал эрхэлсэн",
            "нийгмийн хамгааллын асуудал эрхэлсэн",
        ),
    ),
    "Боловсролын яам": ("салбарын_яам", ("боловсролын яам", "боловсрол, шинжлэх ухааны яам", "боловсролын асуудал эрхэлсэн")),
    "Уул уурхай, хүнд үйлдвэрийн яам": (
        "салбарын_яам",
        (
            "уул уурхай, хүнд үйлдвэрийн яам",
            "аж үйлдвэр, эрдэс баялгийн яам",
            "уул уурхайн асуудал эрхэлсэн",
            "эрдэс баялгийн асуудал эрхэлсэн",
            "аж үйлдвэрийн асуудал эрхэлсэн",
        ),
    ),
    "Эрчим хүчний яам": ("салбарын_яам", ("эрчим хүчний яам", "эрчим хүчний асуудал эрхэлсэн")),
    "Зам, тээврийн яам": (
        "салбарын_яам",
        ("зам, тээврийн яам", "зам, тээврийн хөгжлийн яам", "зам, тээврийн асуудал эрхэлсэн", "авто замын асуудал эрхэлсэн"),
    ),
    "Цахим хөгжил, инновац, харилцаа холбооны яам": (
        "салбарын_яам",
        (
            "цахим хөгжил, инновац, харилцаа холбооны яам",
            "цахим хөгжил, харилцаа холбооны яам",
            "цахим хөгжлийн асуудал эрхэлсэн",
            "харилцаа холбооны асуудал эрхэлсэн",
            "инновацын асуудал эрхэлсэн",
        ),
    ),
    "Хүнс, хөдөө аж ахуй, хөнгөн үйлдвэрийн яам": (
        "салбарын_яам",
        (
            "хүнс, хөдөө аж ахуй, хөнгөн үйлдвэрийн яам",
            "хүнс, хөдөө аж ахуйн асуудал эрхэлсэн",
            "хөдөө аж ахуйн асуудал эрхэлсэн",
            "хөнгөн үйлдвэрийн асуудал эрхэлсэн",
        ),
    ),
    "Батлан хамгаалах яам": (
        "салбарын_яам",
        ("батлан хамгаалах яам", "батлан хамгаалахын асуудал эрхэлсэн", "батлан хамгаалах асуудал эрхэлсэн"),
    ),
    "Гадаад харилцааны яам": ("салбарын_яам", ("гадаад харилцааны яам", "гадаад харилцааны асуудал эрхэлсэн")),
    "Засаг дарга": ("орон_нутаг", ("засаг дарга",)),
    "Иргэдийн Төлөөлөгчдийн Хурал": ("орон_нутаг", ("иргэдийн төлөөлөгчдийн хурал",)),
    "Төрийн захиргааны төв байгууллага": ("гүйцэтгэх", ("төрийн захиргааны төв байгууллага",)),
    "Төрийн захиргааны байгууллага": ("гүйцэтгэх", ("төрийн захиргааны байгууллага",)),
}

_GENERIC_ORGAN_KEYS = {
    "Төрийн захиргааны төв байгууллага",
    "Төрийн захиргааны байгууллага",
}
_SECTORAL_MINISTRIES = {
    name for name, (lvl, _) in CANONICAL_STATE_ORGANS.items() if lvl == "салбарын_яам"
}
_SHORT_WORD_BOUNDARY_RE: dict[str, re.Pattern[str]] = {
    alias: re.compile(rf"(?<![А-ЯӨҮЁа-яөүё]){re.escape(alias)}(?![А-ЯӨҮЁа-яөүё])", re.IGNORECASE)
    for alias in ("уих", "сзх", "прокурор")
}
_ZASG_GAZAR_RE = re.compile(r"(?<![А-ЯӨҮЁа-яөүё])засгийн\s+газар(?![А-ЯӨҮЁа-яөүё])", re.IGNORECASE)
_CENTRAL_MINISTRY_RE = re.compile(r"төрийн\s+захиргааны\s+төв\s+байгууллага", re.IGNORECASE)
_ADMIN_AGENCY_RE = re.compile(r"(?<!төв\s)төрийн\s+захиргааны\s+байгууллага", re.IGNORECASE)

_LAW_REF_RE = re.compile(
    r"([А-ЯӨҮЁ][А-ЯӨҮЁа-яөүё0-9,\-\s]{2,75}\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас|иас)?)"
)
_KNOWN_CODE_LAWS_RE = re.compile(
    r"(Монгол\s+Улсын\s+Үндсэн\s+хуул(?:ь|ийн|ийг|ид)|"
    r"Иргэний\s+хуул(?:ь|ийн|ийг|ид)|"
    r"Эрүүгийн\s+хуул(?:ь|ийн|ийг|ид)|"
    r"Зөрчлийн\s+тухай\s+хуул(?:ь|ийн|ийг|ид)|"
    r"Захиргааны\s+ерөнхий\s+хуул(?:ь|ийн|ийг|ид)|"
    r"Хөдөлмөрийн\s+тухай\s+хуул(?:ь|ийн|ийг|ид))",
    re.IGNORECASE,
)
_DEFINITION_RE = re.compile(r"[\"“«]([^\"”»]{2,100})[\"”»]\s+(?:гэж|гэдэгт)\s+(.+)", re.IGNORECASE)
_DEFINITION_NOISE_RE = re.compile(r"(?:хуулиар\s+(?:өөрчлөлт|өөрчлөн|нэмсэн)|хүчингүй\s+болсонд)", re.IGNORECASE)
_PROHIBITION_RE = re.compile(r"(?:хориглоно|зөвшөөрөхгүй|үл\s+болно)", re.IGNORECASE)
_SANCTION_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("Зөрчлийн тухай хуулийн хариуцлага", "зөрчил", re.compile(r"зөрчлийн\s+тухай\s+хуул", re.IGNORECASE)),
    ("Эрүүгийн хариуцлага", "эрүүгийн", re.compile(r"эрүүгийн\s+хуул", re.IGNORECASE)),
    (
        "Төрийн албаны сахилгын хариуцлага",
        "сахилга",
        re.compile(r"(?:төрийн\s+албаны\s+тухай\s+хуул|сахилгын\s+шийтгэл)", re.IGNORECASE),
    ),
    (
        "Хуульд заасан хариуцлага, торгууль",
        "торгууль",
        re.compile(r"(?:хариуцлага\s+хүлээлгэнэ|торгох|торгууль|нөхөн\s+төлүүл)", re.IGNORECASE),
    ),
)

_PERMIT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("тусгай зөвшөөрөл", "тусгай_зөвшөөрөл", re.compile(r"тусгай\s+зөвшөөр(?:өл|лийг|лийн|лөөр|өлтэй)", re.IGNORECASE)),
    ("энгийн зөвшөөрөл", "энгийн_зөвшөөрөл", re.compile(r"энгийн\s+зөвшөөр(?:өл|лийг|лийн|лөөр|өлтэй)", re.IGNORECASE)),
    ("гэрчилгээ", "гэрчилгээ", re.compile(r"(?:гэрчилгээ|лиценз)(?:г|ийн|ээр|тэй)?", re.IGNORECASE)),
    ("улсын бүртгэл", "бүртгэл", re.compile(r"улсын\s+бүртгэл(?:д|ийн|ийг|ээр)?", re.IGNORECASE)),
    ("мэдэгдэл, бүртгэл", "мэдэгдэл", re.compile(r"мэдэгд(?:эл|лээр|лийг)\s+(?:бүртг|гарга|өг)", re.IGNORECASE)),
)
_PERMIT_ISSUE_VERB_RE = re.compile(
    r"(?:олгоно|олгох|сунгана|түдгэлзүүл|хүчингүй\s+болго|бүртгэнэ|баталгаажуул)",
    re.IGNORECASE,
)

_DELEGATED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("журам", re.compile(r"жур(?:ам|мыг|маар|мын|амд)", re.IGNORECASE)),
    ("дүрэм", re.compile(r"дүр(?:эм|мийг|мээр|мийн|эмд)", re.IGNORECASE)),
    ("аргачлал", re.compile(r"аргачлал(?:ыг|аар|ын)?", re.IGNORECASE)),
    ("стандарт", re.compile(r"стандарт(?:ыг|аар|ын)?", re.IGNORECASE)),
    ("заавар", re.compile(r"заав(?:ар|рыг|раар|рын)?", re.IGNORECASE)),
    ("жагсаалт", re.compile(r"жагсаалт(?:ыг|аар|ын)?", re.IGNORECASE)),
)
_DELEGATED_VERB_RE = re.compile(r"(?:батална|батлах|тогтооно|тогтоох|мөрдүүлнэ)", re.IGNORECASE)

_COMPETENCE_SPECS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "Тусгай зөвшөөрөл олгох, сунгах, хүчингүй болгох",
        "олгох/хянах",
        "зөвшөөрөл",
        re.compile(r"(?:тусгай\s+)?зөвшөөр(?:өл|лийг)\s+(?:олго|сунга|түдгэлзүүл|хүчингүй)", re.IGNORECASE),
    ),
    (
        "Журам, дүрэм, аргачлал батлах",
        "батлах",
        "хэм_хэмжээ",
        re.compile(r"(?:журам|дүрэм|аргачлал|заавар|жагсаалт)(?:ыг|ийг)?\s+(?:батална|батлах|шинэчилнэ)", re.IGNORECASE),
    ),
    (
        "Улсын хяналт, шалгалт хэрэгжүүлэх",
        "хянах",
        "хяналт",
        re.compile(r"(?:улсын\s+хяналт|хяналт\s+тави|хянан\s+шалга|хяналт\s+хэрэгжүүл)", re.IGNORECASE),
    ),
    (
        "Улсын бүртгэл, мэдээллийн сан хөтлөх",
        "бүртгэх",
        "бүртгэл",
        re.compile(r"(?:бүртгэл\s+хөтл|мэдээллийн\s+сан\s+(?:бүрдүүл|хөтл)|бүртгэж\s+баталгаажуул)", re.IGNORECASE),
    ),
    (
        "Төлбөр, хураамж, тариф тогтоох",
        "тогтоох",
        "санхүү",
        re.compile(r"(?:төлбөр|хураамж|тариф|үнэ|хэмжээ)(?:ийг|ыг)?\s+(?:тогтооно|тогтоох|батална)", re.IGNORECASE),
    ),
    (
        "Төрийн бодлого, хөтөлбөр боловсруулах",
        "боловсруулах",
        "бодлого",
        re.compile(r"(?:бодлого|хөтөлбөр|стратеги|төлөвлөгөө)(?:ийг|ыг)?\s+(?:боловсруул|хэрэгжүүл|батал)", re.IGNORECASE),
    ),
    (
        "Тайлан, мэдээлэл гаргуулах, ХШҮ хийх",
        "үнэлэх",
        "хшү",
        re.compile(r"(?:хяналт[-\s]*шинжилгээ|мониторинг|тайлан(?:г)?\s+(?:гарга|хүргүүл|хяна))", re.IGNORECASE),
    ),
    (
        "Санхүүжилт, татаас, нөхөн олговор олгох",
        "санхүүжүүлэх",
        "төсөв",
        re.compile(r"(?:санхүүжүүлнэ|татаас\s+олго|нөхөн\s+олговор\s+олго|төсвөөс\s+санхүүжүүл)", re.IGNORECASE),
    ),
    (
        "Торгууль, захиргааны шийтгэл оногдуулах",
        "шийтгэх",
        "хариуцлага",
        re.compile(r"(?:шийтгэл\s+оногдуул|торгох|албадан\s+гүйцэтгүүл)", re.IGNORECASE),
    ),
)

_PROV_LINE_RE = re.compile(r"^\s*(?:\[\s*§?\s*)?(\d+(?:\.\d+)*)\s*(?:\]\s*)?(?:\.|\)|$|\s)")
_HEADER_TITLE_RE = re.compile(r"^\s*ХУУЛИЙН\s+НЭР\s*:\s*(.+)$", re.IGNORECASE)
_SLASH_REVISION_RE = re.compile(r"\s*/[^/]+/\s*$")


def normalize_entity_name(text: str) -> str:
    cleaned = re.sub(r"[\"'“”«».,;:()]", "", (text or "").lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def normalize_act_title(title: str) -> str:
    cleaned = re.sub(r"\s+", " ", (title or "")).strip()
    cleaned = _SLASH_REVISION_RE.sub("", cleaned).strip()
    cleaned = re.sub(
        r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)$",
        " тухай хууль",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)$", " хууль", cleaned, flags=re.IGNORECASE)
    return normalize_entity_name(cleaned)


def make_canonical_key(entity_type: str, name: str) -> str:
    norm = normalize_act_title(name) if entity_type == "LegalAct" else normalize_entity_name(name)
    return f"{entity_type}:{norm}"


def is_numeric_budget_noise(text: str) -> bool:
    """Skip pure numeric budget annex rows that lack statutory structure."""
    s = (text or "").strip()
    if len(s) < 12:
        return True
    digits = sum(1 for ch in s if ch.isdigit())
    letters = sum(1 for ch in s if ("а" <= ch.lower() <= "я") or ch.lower() in {"ө", "ү", "ё"})
    if letters < 10:
        return True
    if digits > letters * 1.1 and "зүйл" not in s.lower() and "хууль" not in s.lower():
        return True
    return False


def _find_exact_quote(haystack: str, candidates: Sequence[str]) -> str:
    for c in candidates:
        c_clean = (c or "").strip()
        if c_clean and c_clean in haystack:
            return c_clean
    return ""


def _clause_snippet(text: str, max_len: int = 220) -> str:
    s = (text or "").strip()
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    space_idx = cut.rfind(" ")
    if space_idx > 40:
        return cut[:space_idx]
    return cut


def _extract_organs_from_clause(text: str) -> list[tuple[str, str, str]]:
    """Return list of (canonical_name, organ_level, verbatim_quote)."""
    low = text.lower()
    results: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    matched_ministry = False
    matched_specific_agency = False

    for canonical, (level, aliases) in CANONICAL_STATE_ORGANS.items():
        if canonical in _GENERIC_ORGAN_KEYS:
            continue
        matched_quote = ""
        for alias in aliases:
            if alias in _SHORT_WORD_BOUNDARY_RE:
                m = _SHORT_WORD_BOUNDARY_RE[alias].search(text)
                if m:
                    matched_quote = m.group(0)
                    break
            elif alias == "засгийн газар":
                m = _ZASG_GAZAR_RE.search(text)
                if m:
                    matched_quote = m.group(0)
                    break
            else:
                idx = low.find(alias)
                if idx >= 0:
                    matched_quote = text[idx : idx + len(alias)]
                    break
        if matched_quote and canonical not in seen:
            seen.add(canonical)
            results.append((canonical, level, matched_quote))
            if level == "салбарын_яам":
                matched_ministry = True
            elif level == "бие_даасан" or canonical not in {
                "Монгол Улсын Их Хурал",
                "Монгол Улсын Засгийн газар",
                "Монгол Улсын Ерөнхийлөгч",
                "Засаг дарга",
                "Иргэдийн Төлөөлөгчдийн Хурал",
            }:
                matched_specific_agency = True

    for m in _CENTRAL_MINISTRY_RE.finditer(text):
        prefix_window = low[max(0, m.start() - 80) : m.start()]
        if "асуудал эрхэлсэн" in prefix_window or matched_ministry:
            continue
        canonical = "Төрийн захиргааны төв байгууллага"
        if canonical not in seen:
            seen.add(canonical)
            results.append((canonical, "гүйцэтгэх", m.group(0)))

    for m in _ADMIN_AGENCY_RE.finditer(text):
        prefix_window = low[max(0, m.start() - 95) : m.start()]
        if "асуудал эрхэлсэн" in prefix_window or matched_specific_agency:
            continue
        canonical = "Төрийн захиргааны байгууллага"
        if canonical not in seen:
            seen.add(canonical)
            results.append((canonical, "гүйцэтгэх", m.group(0)))

    return results


def _normalize_prohibition_name(text: str, provision_code: str) -> str:
    cleaned = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", text).strip()
    words = [
        w
        for w in re.findall(r"[А-ЯӨҮЁа-яөүёA-Za-z0-9\-]{3,}", cleaned.lower())
        if w not in {"энэ", "хуульд", "хуулийн", "заасан", "дагуу", "бусад", "болон", "эсхүл", "талаар", "бүх"}
    ]
    stem = " ".join(words[:4]) if words else (provision_code or "хориглолт")
    return f"Хориглолт: {stem}"


def _clean_ref_law_display(raw_match: str) -> str:
    s = re.sub(r"\s+", " ", raw_match).strip(" ,.;:()\"'“”«»")
    s = re.sub(
        r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)$",
        " тухай хууль",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)$", " хууль", s, flags=re.IGNORECASE)
    return s


@dataclass
class ExtractedOntologyBundle:
    entities: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    mentions: list[dict[str, Any]] = field(default_factory=list)


def extract_statutory_ontology_from_provisions(
    *,
    act_title: str,
    provisions: Sequence[dict[str, Any] | Any],
    definitions: Sequence[dict[str, Any] | Any] = (),
    act_type: str = "Хууль",
    sector: Optional[str] = None,
    law_id: Optional[str] = None,
) -> ExtractedOntologyBundle:
    """Extract canonical ontology entities, relations, and mentions from parsed provisions."""
    entities_by_key: dict[str, dict[str, Any]] = {}
    relations_out: list[dict[str, Any]] = []
    seen_relations: set[tuple[str, str, str, str]] = set()
    mentions_out: list[dict[str, Any]] = []
    seen_mentions: set[tuple[str, str]] = set()

    def _get(obj: Any, attr: str, default: Any = "") -> Any:
        if isinstance(obj, dict):
            return obj.get(attr, default)
        return getattr(obj, attr, default)

    def ensure_entity(
        entity_type: str,
        name: str,
        properties: Optional[dict[str, Any]] = None,
        evidence: str = "",
        char_start: Optional[int] = None,
        char_end: Optional[int] = None,
    ) -> str:
        clean_name = re.sub(r"\s+", " ", (name or "")).strip()
        if not clean_name:
            clean_name = "Тодорхойгүй"
        norm = normalize_act_title(clean_name) if entity_type == "LegalAct" else normalize_entity_name(clean_name)
        ckey = f"{entity_type}:{norm}"
        if ckey not in entities_by_key:
            props = {"name": clean_name}
            if properties:
                for k, v in properties.items():
                    if v is not None and v != "":
                        props[k] = v
            entities_by_key[ckey] = {
                "canonical_key": ckey,
                "entity_type": entity_type,
                "name": clean_name,
                "normalized_name": norm,
                "properties": props,
                "evidence": evidence or clean_name,
                "char_start": char_start,
                "char_end": char_end,
            }
        return ckey

    def add_mention(
        canonical_key: str,
        provision_id: Optional[str],
        provision_code: str,
        evidence: str,
    ) -> None:
        mkey = (canonical_key, str(provision_id or provision_code or ""))
        if mkey in seen_mentions:
            return
        seen_mentions.add(mkey)
        mentions_out.append(
            {
                "canonical_key": canonical_key,
                "provision_id": provision_id,
                "provision_code": provision_code,
                "evidence_quote": evidence[:320],
                "verified": True,
            }
        )

    def add_relation(
        rel_type: str,
        src_key: str,
        tgt_key: str,
        provision_id: Optional[str],
        provision_code: str,
        evidence: str,
        locator: str = "",
    ) -> None:
        if src_key == tgt_key:
            return
        rkey = (rel_type, src_key, tgt_key, str(provision_code or ""))
        if rkey in seen_relations:
            return
        seen_relations.add(rkey)
        relations_out.append(
            {
                "relation_type": rel_type,
                "source_key": src_key,
                "target_key": tgt_key,
                "provision_id": provision_id,
                "provision_code": provision_code,
                "evidence_quote": evidence[:380],
                "locator": locator or (f"Зүйл/заалт {provision_code}" if provision_code else ""),
                "confidence": 1.0,
                "verified": True,
                "strategy": "mn_legal_statutory",
            }
        )

    safe_act_type = act_type if act_type in {"Хууль", "Тогтоол", "Дэд акт", "Хуулийн төсөл", "Олон улсын гэрээ"} else "Хууль"
    root_props: dict[str, Any] = {"act_type": safe_act_type}
    if sector:
        root_props["sector"] = sector
    if law_id:
        root_props["law_id"] = law_id
    root_title = (act_title or "Хуулийн төсөл").strip()
    root_key = ensure_entity("LegalAct", root_title, properties=root_props, evidence=root_title)
    root_norm = normalize_act_title(root_title)
    root_mention_recorded = False

    # Index known definitions first
    defs_by_prov: dict[str, list[tuple[str, str]]] = {}
    for d in definitions:
        term = str(_get(d, "term", "")).strip()
        def_text = str(_get(d, "definition_text", "")).strip()
        pid = str(_get(d, "provision_id", "") or "")
        if term and len(term) >= 2:
            defs_by_prov.setdefault(pid, []).append((term, def_text))

    prohibitions_by_article: dict[str, list[tuple[str, Optional[str], str, str]]] = {}
    sanctions_by_article: dict[str, list[tuple[str, Optional[str], str, str]]] = {}

    for prov in provisions:
        pid_raw = _get(prov, "id", None)
        prov_id: Optional[str] = str(pid_raw) if pid_raw else None
        pcode = str(_get(prov, "provision_code", "") or "")
        art_num = str(_get(prov, "article_number", "") or pcode.split(".")[0])
        raw_text = str(_get(prov, "raw_text", "") or "").strip()
        if not raw_text or is_numeric_budget_noise(raw_text):
            continue

        evidence = _clause_snippet(raw_text)
        if not root_mention_recorded:
            add_mention(root_key, prov_id, pcode, evidence)
            root_mention_recorded = True

        # 1. Referenced laws (CITES_ACT)
        for rx in (_LAW_REF_RE, _KNOWN_CODE_LAWS_RE):
            for m in rx.finditer(raw_text):
                raw_cite = m.group(1)
                clean_cite = _clean_ref_law_display(raw_cite)
                if not clean_cite or len(clean_cite) < 6:
                    continue
                cite_norm = normalize_act_title(clean_cite)
                if not cite_norm or cite_norm == root_norm:
                    continue
                cite_key = ensure_entity(
                    "LegalAct",
                    clean_cite,
                    properties={"act_type": "Хууль"},
                    evidence=raw_cite.strip(),
                )
                add_mention(cite_key, prov_id, pcode, raw_cite.strip())
                add_relation("CITES_ACT", root_key, cite_key, prov_id, pcode, evidence)

        # 2. Defined terms (DEFINES_TERM)
        prov_defs = defs_by_prov.get(prov_id or "", [])
        if not prov_defs and not _DEFINITION_NOISE_RE.search(raw_text):
            m_def = _DEFINITION_RE.search(raw_text)
            if m_def:
                prov_defs = [(m_def.group(1).strip(), m_def.group(2).strip())]
        for term, def_txt in prov_defs:
            term_quote = _find_exact_quote(raw_text, [term]) or evidence
            tkey = ensure_entity(
                "LegalTerm",
                term,
                properties={"definition_excerpt": (def_txt or raw_text)[:180]},
                evidence=term_quote,
            )
            add_mention(tkey, prov_id, pcode, evidence)
            add_relation("DEFINES_TERM", root_key, tkey, prov_id, pcode, evidence)

        # 3. State organs (ASSIGNS_COMPETENCE)
        organs = _extract_organs_from_clause(raw_text)
        organ_keys: list[str] = []
        for canonical_org, organ_level, org_quote in organs:
            okey = ensure_entity(
                "StateOrgan",
                canonical_org,
                properties={"organ_level": organ_level},
                evidence=org_quote,
            )
            organ_keys.append(okey)
            add_mention(okey, prov_id, pcode, org_quote)
            add_relation("ASSIGNS_COMPETENCE", root_key, okey, prov_id, pcode, evidence)

        # 4. Competences (EXERCISES_COMPETENCE)
        if organ_keys:
            for comp_name, action_verb, scope, comp_re in _COMPETENCE_SPECS:
                m_comp = comp_re.search(raw_text)
                if m_comp:
                    ckey = ensure_entity(
                        "Competence",
                        comp_name,
                        properties={"action_verb": action_verb, "domain_scope": scope},
                        evidence=m_comp.group(0),
                    )
                    add_mention(ckey, prov_id, pcode, evidence)
                    for okey in organ_keys:
                        add_relation("EXERCISES_COMPETENCE", okey, ckey, prov_id, pcode, evidence)

        # 5. Permits / Licenses (REQUIRES_PERMIT + ISSUES_PERMIT)
        for permit_label, permit_kind, permit_re in _PERMIT_PATTERNS:
            m_perm = permit_re.search(raw_text)
            if m_perm:
                pkey = ensure_entity(
                    "PermitLicense",
                    permit_label,
                    properties={"permit_kind": permit_kind},
                    evidence=m_perm.group(0),
                )
                add_mention(pkey, prov_id, pcode, evidence)
                add_relation("REQUIRES_PERMIT", root_key, pkey, prov_id, pcode, evidence)
                if organ_keys and _PERMIT_ISSUE_VERB_RE.search(raw_text):
                    for okey in organ_keys:
                        add_relation("ISSUES_PERMIT", okey, pkey, prov_id, pcode, evidence)

        # 6. Delegated rulemaking acts (DELEGATES_RULEMAKING)
        if organ_keys and _DELEGATED_VERB_RE.search(raw_text):
            for del_kind, del_re in _DELEGATED_PATTERNS:
                m_del = del_re.search(raw_text)
                if m_del:
                    del_name = f"{del_kind}: {_clause_snippet(raw_text, 64)}"
                    dkey = ensure_entity(
                        "DelegatedAct",
                        del_name,
                        properties={"act_kind": del_kind},
                        evidence=m_del.group(0),
                    )
                    add_mention(dkey, prov_id, pcode, evidence)
                    for okey in organ_keys:
                        add_relation("DELEGATES_RULEMAKING", okey, dkey, prov_id, pcode, evidence)
                    break

        # 7. Prohibitions & Sanctions (IMPOSES_PROHIBITION + SANCTIONS_PROHIBITION)
        m_proh = _PROHIBITION_RE.search(raw_text)
        if m_proh:
            proh_name = _normalize_prohibition_name(raw_text, pcode)
            pr_key = ensure_entity(
                "Prohibition",
                proh_name,
                properties={"provision_code": pcode},
                evidence=m_proh.group(0),
            )
            add_mention(pr_key, prov_id, pcode, evidence)
            add_relation("IMPOSES_PROHIBITION", root_key, pr_key, prov_id, pcode, evidence)
            prohibitions_by_article.setdefault(art_num, []).append((pr_key, prov_id, pcode, evidence))

        for sanc_name, sanc_kind, sanc_re in _SANCTION_PATTERNS:
            m_sanc = sanc_re.search(raw_text)
            if m_sanc:
                s_key = ensure_entity(
                    "Sanction",
                    sanc_name,
                    properties={"sanction_kind": sanc_kind},
                    evidence=m_sanc.group(0),
                )
                add_mention(s_key, prov_id, pcode, evidence)
                sanctions_by_article.setdefault(art_num, []).append((s_key, prov_id, pcode, evidence))
                break

    # Link Sanctions to Prohibitions within the same article
    for art_num, pr_list in prohibitions_by_article.items():
        sanc_list = sanctions_by_article.get(art_num) or []
        if not sanc_list:
            continue
        s_key, _spid, spcode, sev = sanc_list[0]
        for pr_key, ppid, ppcode, pev in pr_list:
            add_relation("SANCTIONS_PROHIBITION", s_key, pr_key, ppid, ppcode or spcode, pev or sev)

    return ExtractedOntologyBundle(
        entities=list(entities_by_key.values()),
        relations=relations_out,
        mentions=mentions_out,
    )


def extract_for_plugin_chunks(request: dict[str, Any]) -> dict[str, Any]:
    """Implement `ontology-anything` Protocol 1 on stdin JSON request."""
    chunks = request.get("chunks") or []
    filename = str(request.get("filename") or "draft.txt")
    source_title = request.get("source_title")
    entities_by_key: dict[str, dict[str, Any]] = {}
    relations_out: list[dict[str, Any]] = []
    seen_rel: set[tuple[str, str, str, str]] = set()

    # Determine act title from explicit source_title or first chunk header line
    act_title = str(source_title or "").strip()
    if not act_title and chunks:
        first_text = str(chunks[0].get("text") or "")
        for ln in first_text.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            m_hdr = _HEADER_TITLE_RE.match(ln_s)
            if m_hdr:
                act_title = m_hdr.group(1).strip()
                break
            act_title = ln_s[:120]
            break
    if not act_title:
        act_title = filename.rsplit(".", 1)[0]

    for ch in chunks:
        chunk_id = int(ch.get("chunk_id", 0))
        text = str(ch.get("text") or "")
        if not text.strip():
            continue
        base_start = int((ch.get("provenance") or {}).get("char_start") or 0)

        # Split chunk into clause lines tracking provision code
        pseudo_provs: list[dict[str, Any]] = []
        current_art = "1"
        for line_idx, raw_ln in enumerate(text.splitlines()):
            ln = raw_ln.strip()
            if not ln:
                continue
            m_art = re.match(r"^(\d+)\s*(?:дүгээр|дугаар|-р)\s+зүйл", ln, re.IGNORECASE)
            if m_art:
                current_art = m_art.group(1)
            m_p = _PROV_LINE_RE.match(ln)
            pcode = m_p.group(1) if m_p else f"{current_art}.{line_idx + 1}"
            pseudo_provs.append(
                {
                    "id": f"c{chunk_id}_l{line_idx}",
                    "provision_code": pcode,
                    "article_number": pcode.split(".")[0],
                    "raw_text": ln,
                }
            )

        bundle = extract_statutory_ontology_from_provisions(
            act_title=act_title,
            provisions=pseudo_provs,
            act_type="Хуулийн төсөл",
        )

        # Guarantee every emitted entity & relation quote is a verbatim substring of `text`!
        first_verbatim_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), text[:80])
        for ent in bundle.entities:
            ckey = ent["canonical_key"]
            ev = str(ent.get("evidence") or "")
            if not ev or ev not in text:
                ev = first_verbatim_line[:220]
            pos = text.find(ev)
            if ckey not in entities_by_key:
                eid = f"e_{len(entities_by_key)}"
                prov_obj: dict[str, Any] = {"chunk_id": chunk_id, "evidence": ev}
                if pos >= 0:
                    prov_obj["char_start"] = base_start + pos
                    prov_obj["char_end"] = base_start + pos + len(ev)
                entities_by_key[ckey] = {
                    "id": eid,
                    "type": ent["entity_type"],
                    "properties": ent["properties"],
                    "provenance": [prov_obj],
                    "_canonical_key": ckey,
                }

        for rel in bundle.relations:
            src_ent = entities_by_key.get(rel["source_key"])
            tgt_ent = entities_by_key.get(rel["target_key"])
            if not src_ent or not tgt_ent:
                continue
            ev = str(rel.get("evidence_quote") or "")
            if not ev or ev not in text:
                ev = first_verbatim_line[:240]
            rkey = (rel["relation_type"], src_ent["id"], tgt_ent["id"], rel.get("provision_code") or "")
            if rkey in seen_rel:
                continue
            seen_rel.add(rkey)
            relations_out.append(
                {
                    "type": rel["relation_type"],
                    "source_id": src_ent["id"],
                    "target_id": tgt_ent["id"],
                    "chunk_id": chunk_id,
                    "evidence": ev,
                }
            )

    clean_entities = [
        {k: v for k, v in ent.items() if k != "_canonical_key"}
        for ent in entities_by_key.values()
    ]
    return {
        "entities": clean_entities,
        "relations": relations_out,
        "meta": {"model_used": "mn_legal_statutory", "cost_usd": 0.0, "ai_calls": 0},
    }
