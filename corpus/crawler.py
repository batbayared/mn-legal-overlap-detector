"""Legalinfo.mn catalog crawler, metadata extractor, and content hashing utilities."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence
from urllib.parse import parse_qs, urlparse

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
    "Хууль": {"code": "1", "category_id": "27", "label": "Монгол Улсын хууль"},
    "УИХ-ын тогтоол": {"code": "2", "category_id": "28", "label": "Улсын Их Хурлын тогтоол"},
    "Засгийн газрын тогтоол": {"code": "3", "category_id": "29", "label": "Засгийн газрын тогтоол"},
    "Олон улсын гэрээ": {"code": "4", "category_id": "30", "label": "Олон улсын гэрээ"},
}

REPEALED_MARKERS: tuple[str, ...] = (
    "хүчингүй болсонд тооцсон",
    "хүчингүй болсон",
    "үйлчлэл зогссон",
)

_REPEALED_STATUS_RE = re.compile(
    r"(?:хүчингүй\s+болсонд\s+тооцсон|хүчингүй\s+болсон(?!д\s+тооцох)|үйлчлэл\s+зогссон)",
    re.IGNORECASE,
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
    enacted_date: Optional[str] = None
    effective_date: Optional[str] = None
    sector: str = "Бусад"
    amendments: list[dict[str, str]] = field(default_factory=list)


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


def _normalize_cyrillic_lookalikes(text: str) -> str:
    """Normalize common Latin-in-Cyrillic lookalikes (e.g. 'y' -> 'ү' in older Legalinfo text)."""
    return (text or "").replace("y", "ү").replace("Y", "Ү")


def detect_act_status(text: str) -> str:
    """Detect whether an act or catalog row is 'repealed' or 'active'."""
    lowered = _normalize_cyrillic_lookalikes(re.sub(r"\s+", " ", (text or "").lower()))
    if _REPEALED_STATUS_RE.search(lowered):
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
    parent = _find_catalog_row_container(anchor)
    return re.sub(r"\s+", " ", parent.get_text(" ", strip=True)).strip()


def _find_catalog_row_container(anchor: Tag) -> Tag:
    table_or_list = anchor.find_parent(["tr", "li", "article"])
    if table_or_list is not None:
        return table_or_list

    for parent in anchor.parents:
        if getattr(parent, "name", None) != "div":
            continue
        if parent.select_one('[data-block="enacteddate"], [data-block="enforcementdate"]') is not None:
            return parent
        classes = " ".join(parent.get("class") or [])
        if re.search(r"\b(?:row|item|list-item|law-item|act-item|card)\b", classes, re.IGNORECASE):
            return parent

    fallback = anchor.find_parent("div")
    return fallback if fallback is not None else anchor


def _clean_block_date(container: Tag, block_name: str) -> Optional[str]:
    block = container.select_one(f'[data-block="{block_name}"]')
    if block is None:
        return None
    val = re.sub(r"\s+", " ", block.get_text(" ", strip=True)).strip()
    if not val or val in {"-", "—", "–", "N/A"}:
        return None
    return val


def _is_secondary_tab_link(href: str) -> bool:
    parsed = urlparse(href)
    qs = parse_qs(parsed.query)
    if "type" in qs:
        return True
    return bool(re.search(r"[?&]type=\d+", href, re.IGNORECASE))


class LegalinfoCrawler:
    """Catalog discoverer and act fetcher for Legalinfo.mn."""

    base_url = "https://legalinfo.mn"

    def __init__(
        self,
        timeout: float = 30.0,
        fetch_fn: Optional[Callable[[str], str]] = None,
        post_fn: Optional[Callable[[str, dict[str, str]], dict[str, Any]]] = None,
    ) -> None:
        self.timeout = timeout
        self._fetch_fn = fetch_fn
        self._post_fn = post_fn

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

    def _post_ajax_list(
        self,
        category_id: str,
        page: int,
        isactive: str = "1",
        isvalid: str = "1",
        request_delay_s: float = 0.25,
    ) -> dict[str, Any]:
        """POST to Legalinfo.mn /mn/ajaxList/ with polite exponential backoff on transient failures."""
        url = f"{self.base_url}/mn/ajaxList/"
        payload = {
            "filtercategorytypeid": str(category_id),
            "isactive": str(isactive),
            "isvalid": str(isvalid),
            "page": str(page),
        }
        headers = {
            **DEFAULT_HEADERS,
            "X-Requested-With": "XMLHttpRequest",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        }

        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                if self._post_fn is not None:
                    data = self._post_fn(url, payload)
                    return data if isinstance(data, dict) else {}

                with httpx.Client(headers=headers, follow_redirects=True, timeout=self.timeout) as client:
                    resp = client.post(url, data=payload)
                    if resp.status_code == 429 or 500 <= resp.status_code < 600:
                        if attempt < 2:
                            backoff = max(0.05, request_delay_s) * (2**attempt)
                            time.sleep(backoff)
                            continue
                    resp.raise_for_status()
                    data = resp.json()
                    return data if isinstance(data, dict) else {}
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < 2:
                    backoff = max(0.05, request_delay_s) * (2**attempt)
                    time.sleep(backoff)
                    continue
                raise
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if (exc.response.status_code == 429 or 500 <= exc.response.status_code < 600) and attempt < 2:
                    backoff = max(0.05, request_delay_s) * (2**attempt)
                    time.sleep(backoff)
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        return {}

    def _build_catalog_page_url(self, act_type: str, page: int) -> str:
        meta = ACT_TYPES.get(act_type, ACT_TYPES["Хууль"])
        return f"{self.base_url}/mn/law?lawType={meta['code']}&page={page}"

    def _resolve_act_type_for_category(self, category_id: str) -> str:
        cat_str = str(category_id)
        for name, meta in ACT_TYPES.items():
            if meta.get("category_id") == cat_str:
                return name
        return "Хууль"

    def discover_catalog_from_html(
        self,
        html: str,
        act_type: str = "Хууль",
        default_status: Optional[str] = None,
    ) -> list[LegalinfoCatalogEntry]:
        """Parse a Legalinfo.mn catalog/ajaxList HTML fragment into deduplicated catalog entries."""
        if not html:
            return []

        soup = BeautifulSoup(html, "lxml")
        entries_by_id: dict[str, LegalinfoCatalogEntry] = {}
        is_act_name_by_id: dict[str, bool] = {}

        # Prefer primary act-name anchors first so secondary links in the same row don't override titles
        act_name_anchors = soup.select('a.act-name[href*="lawId="]')
        all_anchors = act_name_anchors + [
            a for a in soup.find_all("a", href=True) if a not in act_name_anchors
        ]

        for anchor in all_anchors:
            href = str(anchor["href"]).strip()
            if "lawId=" not in href or _is_secondary_tab_link(href):
                continue
            law_id = extract_law_id(href)
            if not law_id:
                continue

            raw_classes = anchor.get("class")
            anchor_classes: list[str] = list(raw_classes) if isinstance(raw_classes, (list, tuple)) else []
            is_act_name = "act-name" in anchor_classes
            if law_id in entries_by_id and is_act_name_by_id.get(law_id) and not is_act_name:
                continue

            raw_title = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
            if not raw_title or raw_title.lower() in ("хэвлэх", "дэлгэрэнгүй", "үзэх"):
                continue

            row_container = _find_catalog_row_container(anchor)
            row_text = re.sub(r"\s+", " ", row_container.get_text(" ", strip=True)).strip()

            if default_status == "repealed":
                status = "repealed"
            else:
                status = detect_act_status(f"{raw_title} {row_text}")

            enacted_date = _clean_block_date(row_container, "enacteddate")
            enforcement_date = _clean_block_date(row_container, "enforcementdate")

            adopted_date = extract_adopted_date(row_text) or enacted_date
            effective_date = enforcement_date or extract_effective_date(row_text)
            sector = classify_legal_sector(raw_title, row_text)

            entry = LegalinfoCatalogEntry(
                law_id=law_id,
                title=raw_title,
                act_type=act_type,
                source_url=canonical_legalinfo_url(law_id),
                status=status,
                adopted_date=adopted_date,
                enacted_date=enacted_date,
                effective_date=effective_date,
                sector=sector,
            )

            existing = entries_by_id.get(law_id)
            if existing is None:
                entries_by_id[law_id] = entry
                is_act_name_by_id[law_id] = is_act_name
            else:
                if (is_act_name and not is_act_name_by_id.get(law_id)) or len(entry.title) > len(existing.title):
                    existing.title = entry.title
                if is_act_name:
                    is_act_name_by_id[law_id] = True
                if entry.status == "repealed":
                    existing.status = "repealed"
                if not existing.enacted_date and entry.enacted_date:
                    existing.enacted_date = entry.enacted_date
                if not existing.adopted_date and entry.adopted_date:
                    existing.adopted_date = entry.adopted_date
                if not existing.effective_date and entry.effective_date:
                    existing.effective_date = entry.effective_date

        return list(entries_by_id.values())

    def discover_catalog(
        self,
        act_types: Optional[Sequence[str]] = None,
        max_pages: int = 40,
        category_id: Optional[str] = None,
        include_repealed: bool = False,
        max_entries: Optional[int] = None,
        request_delay_s: float = 0.25,
        max_pages_per_type: Optional[int] = None,
    ) -> list[LegalinfoCatalogEntry]:
        """Crawl Legalinfo.mn catalog via POST /mn/ajaxList/ (or legacy fetch_fn if supplied)."""
        effective_max_pages = max_pages_per_type if max_pages_per_type is not None else max_pages
        discovered: dict[str, LegalinfoCatalogEntry] = {}

        # Backward-compatible path for unit tests supplying 1-arg GET fetch_fn without category_id/post_fn
        if self._fetch_fn is not None and self._post_fn is None and category_id is None:
            target_types = list(act_types) if act_types is not None else list(ACT_TYPES.keys())
            for act_type in target_types:
                if act_type not in ACT_TYPES:
                    raise ValueError(f"Unsupported act_type: {act_type!r}")
                for page in range(1, effective_max_pages + 1):
                    url = self._build_catalog_page_url(act_type, page)
                    html = self._fetch_fn(url)
                    page_entries = self.discover_catalog_from_html(html, act_type=act_type)
                    if not page_entries:
                        break
                    new_count = 0
                    for entry in page_entries:
                        if entry.law_id not in discovered:
                            discovered[entry.law_id] = entry
                            new_count += 1
                            if max_entries is not None and len(discovered) >= max_entries:
                                return list(discovered.values())[:max_entries]
                    if new_count == 0:
                        break
            return list(discovered.values())

        # Real POST /mn/ajaxList/ crawl path
        if category_id is not None:
            resolved_type = (
                list(act_types)[0]
                if act_types
                else self._resolve_act_type_for_category(category_id)
            )
            crawl_targets: list[tuple[str, str]] = [(resolved_type, str(category_id))]
        elif act_types is not None:
            crawl_targets = []
            for act_type in act_types:
                if act_type not in ACT_TYPES:
                    raise ValueError(f"Unsupported act_type: {act_type!r}")
                crawl_targets.append((act_type, ACT_TYPES[act_type].get("category_id", "27")))
        else:
            crawl_targets = [("Хууль", "27")]

        isactive_modes = ["1", "0"] if include_repealed else ["1"]
        made_request = False

        for act_type, cat_id in crawl_targets:
            for isactive_flag in isactive_modes:
                default_status = "repealed" if isactive_flag == "0" else "active"
                for page in range(1, effective_max_pages + 1):
                    if max_entries is not None and len(discovered) >= max_entries:
                        return list(discovered.values())[:max_entries]

                    if made_request and request_delay_s > 0:
                        time.sleep(request_delay_s)
                    made_request = True

                    payload = self._post_ajax_list(
                        category_id=cat_id,
                        page=page,
                        isactive=isactive_flag,
                        isvalid="1",
                        request_delay_s=request_delay_s,
                    )
                    html_chunk = str(payload.get("Html") or "")
                    page_entries = self.discover_catalog_from_html(
                        html_chunk,
                        act_type=act_type,
                        default_status=default_status,
                    )
                    if not page_entries:
                        break

                    new_count = 0
                    for entry in page_entries:
                        if entry.law_id not in discovered:
                            discovered[entry.law_id] = entry
                            new_count += 1
                            if max_entries is not None and len(discovered) >= max_entries:
                                return list(discovered.values())[:max_entries]
                    if new_count == 0:
                        break

        if max_entries is not None:
            return list(discovered.values())[:max_entries]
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

        # Check repealed markers ONLY on entry.status, <title>, .nom-header-top / breadcrumb,
        # and cleaned header lines (clean_lines[:5]) — NEVER on full raw HTML or sidebar .sub-menu.
        soup = BeautifulSoup(html, "lxml")
        title_text = soup.title.get_text(" ", strip=True) if soup.title else ""
        # Notice .nom-header-top wraps the entire body text on legalinfo.mn (~50KB+),
        # so take ONLY the leading 300 chars of banner/breadcrumb blocks.
        header_banner_text = " ".join(
            el.get_text(" ", strip=True)[:300]
            for el in soup.select(".nom-header-top, .breadcrumb, nav[aria-label='breadcrumb']")
            if not el.find_parent(class_="sub-menu")
        )
        clean_lines = cleaned.clean_text.splitlines()
        clean_header_text = "\n".join(clean_lines[:5])
        tail_text = cleaned.clean_text[-1500:] if len(cleaned.clean_text) > 1500 else cleaned.clean_text

        status = "repealed" if entry.status == "repealed" else "active"
        if (
            detect_act_status(title_text) == "repealed"
            or detect_act_status(header_banner_text) == "repealed"
            or detect_act_status(clean_header_text) == "repealed"
        ):
            status = "repealed"

        # Also check if a top-level whole-law repeal footnote was stripped from the very top of the act
        if status == "active":
            for am in cleaned.amendments[:2]:
                note_norm = _normalize_cyrillic_lookalikes(am.get("note", "").lower())
                if "энэ хуулийг" in note_norm and any(m in note_norm for m in REPEALED_MARKERS):
                    status = "repealed"
                    break

        enacted_date = entry.enacted_date or cleaned.adopted_date or extract_adopted_date(
            f"{header_banner_text} {clean_header_text}"
        )
        adopted_date = (
            entry.adopted_date
            or cleaned.adopted_date
            or entry.enacted_date
            or extract_adopted_date(f"{header_banner_text} {clean_header_text}")
        )
        effective_date = (
            entry.effective_date
            or extract_effective_date(header_banner_text)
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
            enacted_date=enacted_date,
            effective_date=effective_date,
            sector=sector,
            amendments=list(cleaned.amendments),
        )

        content_hash = compute_content_hash(cleaned.clean_text)
        return CrawledActDocument(
            entry=enriched_entry,
            cleaned=cleaned,
            content_hash=content_hash,
            raw_html=html,
        )
