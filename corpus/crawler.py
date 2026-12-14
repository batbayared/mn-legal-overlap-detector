"""Legalinfo.mn catalog crawler, metadata extractor, and content hashing utilities."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import httpx
from bs4 import BeautifulSoup, Tag

from corpus.sector_classifier import classify_legal_sector
from legalinfo_cleaner import (
    ADOPTED_DATE_PATTERN,
    DEFAULT_HEADERS,
    CleanedAct,
    clean_legalinfo_html,
    extract_law_id,
    fetch_legalinfo_html,
)

ACT_TYPES: dict[str, dict[str, str]] = {
    "Хууль": {"code": "1", "label": "Монгол Улсын хууль"},
    "УИХ-ын тогтоол": {"code": "2", "label": "Улсын Их Хурлын тогтоол"},
    "Засгийн газрын тогтоол": {"code": "3", "label": "Засгийн газрын тогтоол"},
    "Олон улсын гэрээ": {"code": "4", "label": "Олон улсын гэрээ"},
}

REPEALED_MARKERS: tuple[str, ...] = (
    "хүчингүй болсонд тооцсон",
    "хүчингүй болсон",
    "үйлчлэл зогссон",
)

_EFFECTIVE_MN_DATE_RE = re.compile(
    r"(\d{4}\s+оны\s+\d{1,2}\s*(?:дугаар|дүгээр)\s+сарын\s+\d{1,2}(?:-?(?:ны|ний|наас|нээс|ноос|нөөс))?(?:\s+өд(?:өр|рөөс))?)"
    r"(?:(?!\d{4}\s+оны)[^.\n]){0,55}?дагаж\s+мөрдөнө",
    re.IGNORECASE,
)

_EFFECTIVE_ISO_RE = re.compile(
    r"(\d{4}[-./]\d{1,2}[-./]\d{1,2})(?:(?!\d{4}[-./]\d{1,2})[^.\n]){0,50}?(?:дагаж\s+мөрдөнө|хүчин\s+төгөлдөр)",
    re.IGNORECASE,
)

_EFFECTIVE_LABEL_RE = re.compile(
    r"(?:Дагаж\s+мөрдөх|Хүчин\s+төгөлдөр\s+болох)\s*(?:огноо)?\s*[:：]\s*"
    r"(\d{4}\s+оны\s+\d{1,2}\s*(?:дугаар|дүгээр)\s+сарын\s+\d{1,2}(?:-?(?:ны|ний))?(?:\s+өдөр)?|\d{4}[-./]\d{1,2}[-./]\d{1,2})",
    re.IGNORECASE,
)

_ADOPTED_LABEL_RE = re.compile(
    r"(?:Батлагдсан|Баталсан)\s*(?:огноо)?\s*[:：]\s*"
    r"(\d{4}\s+оны\s+\d{1,2}\s*(?:дугаар|дүгээр)\s+сарын\s+\d{1,2}(?:-?(?:ны|ний))?(?:\s+өдөр)?|\d{4}[-./]\d{1,2}[-./]\d{1,2})",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


@dataclass
class LegalinfoCatalogEntry:
    """Metadata record for an act discovered from Legalinfo.mn."""

    law_id: str
    title: str
    act_type: str
    source_url: str
    status: str = "active"  # "active" | "repealed"
    adopted_date: Optional[str] = None
    effective_date: Optional[str] = None
    sector: str = "Бусад"


@dataclass
class CrawledActDocument:
    """Fetched and cleaned Legalinfo.mn legislative act ready for parsing/syncing."""

    entry: LegalinfoCatalogEntry
    cleaned: CleanedAct
    content_hash: str
    raw_html: str = ""


def canonical_legalinfo_url(law_id: str) -> str:
    """Return canonical Legalinfo.mn detail URL for a numeric or string lawId."""
    return f"https://legalinfo.mn/mn/detail?lawId={str(law_id).strip()}"


def compute_content_hash(clean_text: str) -> str:
    """Compute deterministic SHA-256 hex digest of normalized legislative text."""
    normalized = re.sub(r"\s+", " ", (clean_text or "").strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def detect_act_status(text: str) -> str:
    """Detect whether an act or catalog row is 'repealed' or 'active'."""
    lowered = re.sub(r"\s+", " ", (text or "").lower())
    for marker in REPEALED_MARKERS:
        if marker in lowered:
            return "repealed"
    return "active"


def extract_effective_date(text: str) -> Optional[str]:
    """Extract the 'дагаж мөрдөнө' effective date from act text or metadata."""
    if not text:
        return None
    flat = re.sub(r"\s+", " ", text)

    label_match = _EFFECTIVE_LABEL_RE.search(flat)
    if label_match:
        return label_match.group(1).strip()

    mn_match = _EFFECTIVE_MN_DATE_RE.search(flat)
    if mn_match:
        raw_date = re.sub(r"\s+", " ", mn_match.group(1)).strip()
        raw_date = re.sub(r"\s+өдрөөс$", " өдөр", raw_date)
        raw_date = re.sub(r"-(?:наас|нээс|ноос|нөөс)$", "", raw_date)
        return raw_date

    iso_match = _EFFECTIVE_ISO_RE.search(flat)
    if iso_match:
        return iso_match.group(1).strip()

    return None


def extract_adopted_date(text: str) -> Optional[str]:
    """Extract adoption date from Mongolian text or ISO date labels."""
    if not text:
        return None
    flat = re.sub(r"\s+", " ", text)

    label_match = _ADOPTED_LABEL_RE.search(flat)
    if label_match:
        return label_match.group(1).strip()

    mn_match = ADOPTED_DATE_PATTERN.search(flat)
    if mn_match:
        return re.sub(r"\s+", " ", mn_match.group(1)).strip()

    iso_match = _ISO_DATE_RE.search(flat)
    if iso_match:
        return iso_match.group(1).strip()

    return None


def _extract_container_text(anchor: Tag) -> str:
    parent = anchor.find_parent(["tr", "li", "article"])
    if parent is None:
        parent = anchor.find_parent("div")
    if parent is None:
        return re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
    return re.sub(r"\s+", " ", parent.get_text(" ", strip=True)).strip()


class LegalinfoCrawler:
    """Catalog discoverer and act fetcher for Legalinfo.mn."""

    base_url = "https://legalinfo.mn"

    def __init__(
        self,
        timeout: float = 30.0,
        fetch_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.timeout = timeout
        self._fetch_fn = fetch_fn

    @staticmethod
    def compute_content_hash(clean_text: str) -> str:
        """Compute SHA-256 content hash for clean statutory text."""
        return compute_content_hash(clean_text)

    def _get_html(self, url: str) -> str:
        if self._fetch_fn is not None:
            return self._fetch_fn(url)
        with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=self.timeout) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.text

    def _build_catalog_page_url(self, act_type: str, page: int) -> str:
        meta = ACT_TYPES.get(act_type, ACT_TYPES["Хууль"])
        return f"{self.base_url}/mn/law?lawType={meta['code']}&page={page}"

    def discover_catalog_from_html(
        self,
        html: str,
        act_type: str = "Хууль",
    ) -> list[LegalinfoCatalogEntry]:
        """Parse a Legalinfo.mn catalog/search HTML page into deduplicated catalog entries."""
        if not html:
            return []

        soup = BeautifulSoup(html, "lxml")
        entries_by_id: dict[str, LegalinfoCatalogEntry] = {}

        for anchor in soup.find_all("a", href=True):
            href = str(anchor["href"]).strip()
            if "lawId=" not in href:
                continue
            law_id = extract_law_id(href)
            if not law_id:
                continue

            raw_title = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
            if not raw_title or raw_title.lower() in ("хэвлэх", "дэлгэрэнгүй", "үзэх"):
                continue

            row_text = _extract_container_text(anchor)
            status = detect_act_status(row_text)
            adopted_date = extract_adopted_date(row_text)
            effective_date = extract_effective_date(row_text)
            sector = classify_legal_sector(raw_title, row_text)

            entry = LegalinfoCatalogEntry(
                law_id=law_id,
                title=raw_title,
                act_type=act_type,
                source_url=canonical_legalinfo_url(law_id),
                status=status,
                adopted_date=adopted_date,
                effective_date=effective_date,
                sector=sector,
            )

            existing = entries_by_id.get(law_id)
            if existing is None:
                entries_by_id[law_id] = entry
            else:
                # Merge richer metadata if another anchor in the page points to the same lawId
                if len(entry.title) > len(existing.title):
                    existing.title = entry.title
                if entry.status == "repealed":
                    existing.status = "repealed"
                if not existing.adopted_date and entry.adopted_date:
                    existing.adopted_date = entry.adopted_date
                if not existing.effective_date and entry.effective_date:
                    existing.effective_date = entry.effective_date

        return list(entries_by_id.values())

    def discover_catalog(
        self,
        max_pages_per_type: int = 40,
        act_types: Optional[Sequence[str]] = None,
    ) -> list[LegalinfoCatalogEntry]:
        """Crawl Legalinfo.mn catalog pages across Laws, Resolutions, and Treaties."""
        target_types = list(act_types) if act_types is not None else list(ACT_TYPES.keys())
        discovered: dict[str, LegalinfoCatalogEntry] = {}

        for act_type in target_types:
            if act_type not in ACT_TYPES:
                raise ValueError(f"Unsupported act_type: {act_type!r}")
            for page in range(1, max_pages_per_type + 1):
                url = self._build_catalog_page_url(act_type, page)
                html = self._get_html(url)
                page_entries = self.discover_catalog_from_html(html, act_type=act_type)
                if not page_entries:
                    break
                new_count = 0
                for entry in page_entries:
                    if entry.law_id not in discovered:
                        discovered[entry.law_id] = entry
                        new_count += 1
                if new_count == 0:
                    break

        return list(discovered.values())

    def fetch_and_clean_act(
        self,
        entry: LegalinfoCatalogEntry,
        html: Optional[str] = None,
    ) -> CrawledActDocument:
        """Fetch (or accept) a Legalinfo detail HTML page, clean text, enrich metadata, and hash."""
        canonical_url = canonical_legalinfo_url(entry.law_id)
        if html is None:
            if self._fetch_fn is not None:
                html = self._fetch_fn(canonical_url)
            else:
                html = fetch_legalinfo_html(canonical_url, use_playwright_fallback=False, timeout=self.timeout)

        cleaned = clean_legalinfo_html(
            html,
            source_url=canonical_url,
            keep_tables=False,
            title_override=entry.title or None,
            act_type=entry.act_type,
        )

        # Inspect metadata/header/status banners in HTML + tail of clean text for status & effective date
        soup = BeautifulSoup(html, "lxml")
        status_banner_text = " ".join(
            el.get_text(" ", strip=True)
            for el in soup.select(".status, .act-status, .badge, .law-status, .law-meta, .detail-header")
        )
        head_text = cleaned.clean_text[:1200]
        tail_text = cleaned.clean_text[-1500:] if len(cleaned.clean_text) > 1500 else cleaned.clean_text

        status = entry.status
        if detect_act_status(status_banner_text) == "repealed" or detect_act_status(head_text[:400]) == "repealed":
            status = "repealed"

        adopted_date = entry.adopted_date or cleaned.adopted_date or extract_adopted_date(status_banner_text + " " + head_text)
        effective_date = (
            entry.effective_date
            or extract_effective_date(status_banner_text)
            or extract_effective_date(tail_text)
            or extract_effective_date(cleaned.clean_text)
        )
        sector = classify_legal_sector(cleaned.title, cleaned.clean_text[:2500])

        enriched_entry = LegalinfoCatalogEntry(
            law_id=entry.law_id,
            title=cleaned.title or entry.title,
            act_type=entry.act_type,
            source_url=canonical_url,
            status=status,
            adopted_date=adopted_date,
            effective_date=effective_date,
            sector=sector,
        )

        content_hash = compute_content_hash(cleaned.clean_text)
        return CrawledActDocument(
            entry=enriched_entry,
            cleaned=cleaned,
            content_hash=content_hash,
            raw_html=html,
        )
