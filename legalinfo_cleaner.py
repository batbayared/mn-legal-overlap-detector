"""Legalinfo.mn HTML & DOCX scraper and text normalizer for Mongolian legislation."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup
from docx import Document

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "mn,en-US;q=0.9,en;q=0.8",
}

HEADER_NOISE_PATTERNS = [
    re.compile(r"^\s*МОНГОЛ УЛСЫН ХУУЛЬ\s*$", re.IGNORECASE),
    re.compile(r"^\s*МОНГОЛ УЛСЫН ХУУЛИЙН ТӨСӨЛ\s*$", re.IGNORECASE),
    re.compile(r"^\s*ТӨРИЙН СҮЛД\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:Төрийн ордон,\s*)?Улаанбаатар хот\s*$", re.IGNORECASE),
    re.compile(r"^\s*Дугаар\s+[А-ЯӨҮЁA-Z0-9\-/]+\s*$", re.IGNORECASE),
    re.compile(
        r"^\s*\d{4}\s+оны\s+\d{1,2}\s*(?:дугаар|дүгээр)?\s*сарын\s+\d{1,2}(?:-?(?:ны|ний))?\s+өдөр\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*/Шинэчилсэн найруулга/\s*$", re.IGNORECASE),
    re.compile(r"^\s*Хэвлэх\s*$", re.IGNORECASE),
]

SIGNATURE_CUTOFF_PATTERN = re.compile(
    r"^\s*(?:МОНГОЛ УЛСЫН ИХ ХУРЛЫН ДАРГА|МОНГОЛ УЛСЫН ЕРӨНХИЙ САЙД|"
    r"МОНГОЛ УЛСЫН ЕРӨНХИЙЛӨГЧ|ГАРЫН ҮСЭГ)\b",
    re.IGNORECASE,
)

# Matches standalone `/Энэ .../` amendment notes (including quoted-clause notes like `/Энэ "1.30, 1.31" дэх заалтыг .../`)
AMENDMENT_LINE_PATTERN = re.compile(
    r"^\s*/\s*Энэ\s+(?:[\"“«][^/\n]{1,60}[\"”»]\s+)?(?:дахь|дэх|хэсгийг|хэсэгт|хэсгийн|заалтыг|заалтад|заалтын|"
    r"зүйлийг|зүйлд|зүйлийн|бүлгийг|бүлэгт|бүлгийн|хуулийг|хуульд|хуулийн|өгүүлбэрийг|нэр томьёог|тайлбарыг|"
    r"[^/\n]{0,120}(?:хуулиар\s+(?:өөрчлөлт|өөрчлөн|нэмсэн|хассан|хүчингүй)|дагаж мөрдөнө))[^/\n]*(?:/.*)?$",
    re.IGNORECASE,
)

INLINE_AMENDMENT_PATTERN = re.compile(
    r"/\s*Энэ\s+[^/\n]{5,450}?(?:хуулиар\s+(?:өөрчлөлт|өөрчлөн|нэмсэн|хассан|хүчингүй)|"
    r"өөрчлөн\s+найруулсан|нэмэлт\s+оруулсан|хүчингүй\s+болсонд)[^/\n]{0,120}/?",
    re.IGNORECASE,
)

PAREN_AMENDMENT_LINE_PATTERN = re.compile(
    r"^\s*\(\s*Энэ\s+[^()\n]{5,450}?(?:хуулиар\s+(?:өөрчлөлт|өөрчлөн|нэмсэн|хассан|хүчингүй)|"
    r"өөрчлөлт\s+оруулсан|өөрчлөн\s+найруулсан|нэмэлт\s+оруулсан|хүчингүй\s+болсонд|"
    r"дагаж\s+мөрдөнө)[^()\n]{0,120}\)\.?\s*$",
    re.IGNORECASE,
)

PAREN_INLINE_AMENDMENT_PATTERN = re.compile(
    r"\(\s*Энэ\s+[^()\n]{5,450}?(?:хуулиар\s+(?:өөрчлөлт|өөрчлөн|нэмсэн|хассан|хүчингүй)|"
    r"өөрчлөлт\s+оруулсан|өөрчлөн\s+найруулсан|нэмэлт\s+оруулсан|хүчингүй\s+болсонд)[^()\n]{0,120}\)\.?",
    re.IGNORECASE,
)

STRAY_AMENDMENT_TAIL_PATTERN = re.compile(r"(?:\bнэмсэн\s*\./|/\s*$|^\s*нэмсэн\s*\.)", re.IGNORECASE)

ADOPTED_DATE_PATTERN = re.compile(
    r"(\d{4}\s+оны\s+\d{1,2}\s*(?:дугаар|дүгээр)\s+сарын\s+\d{1,2}-?(?:ны|ний)\s+өдөр)"
)

AMENDMENT_DATE_PATTERN = re.compile(
    r"(\d{4}\s+оны\s+\d{1,2}\s*(?:дугаар|дүгээр)?\s*сарын\s+\d{1,2}"
    r"(?:-?(?:ны|ний))?(?:\s+өд(?:өр|рийн))?|\d{4}-\d{2}-\d{2})"
)


@dataclass
class CleanedAct:
    """Normalized legislative act ready for structural parsing."""

    title: str
    act_type: str
    source_url: str
    law_id: Optional[str]
    adopted_date: Optional[str]
    clean_text: str
    raw_length: int
    clean_length: int
    stripped_footnotes: int
    stripped_tables: int
    amendments: list[dict[str, str]] = field(default_factory=list)


def extract_law_id(url: str) -> Optional[str]:
    """Extract numeric lawId parameter from a Legalinfo.mn URL."""
    if not url:
        return None
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    if "lawId" in qs and qs["lawId"]:
        return qs["lawId"][0].strip()
    match = re.search(r"lawId=(\d+)", url)
    return match.group(1) if match else None


def _extract_amendment_date(note: str) -> str:
    """Extract normalized date string from an amendment footnote."""
    match = AMENDMENT_DATE_PATTERN.search(note)
    if not match:
        return ""
    date_str = re.sub(r"\s+", " ", match.group(1)).strip()
    return re.sub(r"\s+өдрийн$", " өдөр", date_str)


def _record_amendment(
    raw_note: str,
    amendments: list[dict[str, str]],
    seen_notes: set[str],
) -> None:
    """Normalize and deduplicate an extracted amendment footnote record."""
    clean_note = re.sub(r"\s+", " ", raw_note).strip()
    if not clean_note or clean_note in seen_notes:
        return
    seen_notes.add(clean_note)
    amendments.append(
        {
            "date": _extract_amendment_date(clean_note),
            "note": clean_note,
        }
    )


def _clean_raw_legal_text_with_amendments(text: str) -> tuple[str, int, list[dict[str, str]]]:
    """Normalize whitespace, capture/strip footnotes, and split inline provisions."""
    if not text:
        return "", 0, []

    normalized = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\xa0", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
    )
    # Collapse horizontal runs of spaces/tabs per line
    normalized = re.sub(r"[ \t]+", " ", normalized)

    stripped_footnotes = 0
    amendments: list[dict[str, str]] = []
    seen_notes: set[str] = set()
    kept_lines: list[str] = []

    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Truncate official signatures / footers once reached
        if SIGNATURE_CUTOFF_PATTERN.match(line):
            break

        # Remove amendment footnotes on standalone lines
        if AMENDMENT_LINE_PATTERN.match(line) or PAREN_AMENDMENT_LINE_PATTERN.match(line):
            _record_amendment(line, amendments, seen_notes)
            stripped_footnotes += 1
            continue

        # Remove inline amendment footnotes inside a line
        inline_matches = INLINE_AMENDMENT_PATTERN.findall(line)
        paren_matches = PAREN_INLINE_AMENDMENT_PATTERN.findall(line)
        if inline_matches or paren_matches:
            for match in inline_matches:
                _record_amendment(match, amendments, seen_notes)
            for match in paren_matches:
                _record_amendment(match, amendments, seen_notes)
            stripped_footnotes += len(inline_matches) + len(paren_matches)
            line = INLINE_AMENDMENT_PATTERN.sub(" ", line)
            line = PAREN_INLINE_AMENDMENT_PATTERN.sub(" ", line).strip()
            line = STRAY_AMENDMENT_TAIL_PATTERN.sub(" ", line).strip()
            line = re.sub(r"\s{2,}", " ", line)
            if not line:
                continue

        # Remove document header noise lines
        if any(pat.match(line) for pat in HEADER_NOISE_PATTERNS):
            continue

        kept_lines.append(line)

    joined = "\n".join(kept_lines)

    # Split inline articles (e.g., "... 2 дугаар зүйл. ...") onto distinct lines
    joined = re.sub(
        r"(?<!^)(?<!\n)\s+(?=\d+(?:\.\d+)?\s*(?:дүгээр|дугаар|-р)\s+зүйл\.)",
        "\n",
        joined,
    )
    # Split inline numbered clauses/paragraphs onto distinct lines (safe against mid-sentence cross-refs like 3.1.6-д or 4.1.1,)
    joined = re.sub(
        r"(?<!^)(?<!\n)\s+(?=\d+(?:\.\d+){1,3}\.(?!\d)\s*[А-ЯӨҮЁA-Z\"“«(])",
        "\n",
        joined,
    )
    # Split 1995-era Mongolian slash subclauses (e.g., "... 1/... 2/...") onto distinct lines
    joined = re.sub(
        r"(?<=[;:.])\s+(?=\d{1,2}/\s*[А-ЯӨҮЁа-яөүё\"“«])",
        "\n",
        joined,
    )

    final_lines = [ln.strip() for ln in joined.splitlines() if ln.strip()]
    return "\n".join(final_lines), stripped_footnotes, amendments


def clean_raw_legal_text(text: str) -> tuple[str, int]:
    """Normalize whitespace, strip headers/signatures/footnotes, and split inline provisions."""
    cleaned_text, stripped_footnotes, _ = _clean_raw_legal_text_with_amendments(text)
    return cleaned_text, stripped_footnotes


def _extract_title_and_date(raw_text: str, soup: Optional[BeautifulSoup] = None) -> tuple[str, Optional[str]]:
    adopted_date: Optional[str] = None
    date_match = ADOPTED_DATE_PATTERN.search(raw_text[:1200])
    if date_match:
        adopted_date = re.sub(r"\s+", " ", date_match.group(1)).strip()

    title = ""
    if soup is not None and soup.title and soup.title.string:
        candidate = re.sub(r"\s+", " ", soup.title.string).strip()
        candidate = re.sub(r"\s*/[^/]+/\s*$", "", candidate).strip()
        if candidate and "эрх зүйн акт" not in candidate.lower():
            title = candidate

    if not title:
        for line in raw_text.splitlines()[:25]:
            ln = line.strip()
            if not ln or any(pat.match(ln) for pat in HEADER_NOISE_PATTERNS):
                continue
            if "бүлэг" in ln.lower() or "зүйл." in ln.lower():
                break
            if len(ln) >= 6:
                title = ln
                break

    if title and "тухай" in title.lower() and not title.lower().endswith("хууль"):
        title = f"{title} хууль"

    return title or "Тодорхойгүй хууль тогтоомжийн акт", adopted_date


def fetch_legalinfo_html(
    url: str,
    use_playwright_fallback: bool = True,
    timeout: float = 30.0,
) -> str:
    """Fetch HTML from Legalinfo.mn via httpx, with optional Playwright fallback."""
    html = ""
    last_exc: Optional[Exception] = None
    with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=timeout) as client:
        for _ in range(2):
            try:
                resp = client.get(url)
                resp.raise_for_status()
                html = resp.text
                if "зүйл" in html.lower() or "maincontenter" in html.lower():
                    return html
            except Exception as exc:
                last_exc = exc

    if use_playwright_fallback:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                try:
                    page = browser.new_page()
                    page.goto(url, wait_until="networkidle", timeout=int(timeout * 1000))
                    html = page.content()
                finally:
                    browser.close()
            if html:
                return html
        except Exception:
            pass

    if html:
        return html
    if last_exc:
        raise last_exc
    raise RuntimeError(f"Failed to fetch HTML from {url}")


def clean_legalinfo_html(
    html: str,
    source_url: str = "",
    keep_tables: bool = False,
    title_override: Optional[str] = None,
    act_type: str = "Хууль",
) -> CleanedAct:
    """Clean Legalinfo.mn HTML into structured normalized statutory text."""
    soup = BeautifulSoup(html, "lxml")

    main_candidates = soup.select(".maincontenter")
    if main_candidates:
        container = max(main_candidates, key=lambda el: len(el.get_text(" ", strip=True)))
    else:
        container = (
            soup.select_one(".tab-content")
            or soup.select_one("article")
            or soup.body
            or soup
        )

    for tag in container.select("script, style, nav, header, footer, button, .print"):
        tag.decompose()

    # Remove standalone "Хэвлэх" anchor/span buttons
    for tag in container.find_all(["a", "span", "div"]):
        if tag.get_text(" ", strip=True) == "Хэвлэх" and len(list(tag.descendants)) <= 3:
            tag.decompose()

    stripped_tables = 0
    if not keep_tables:
        for tbl in container.find_all("table"):
            stripped_tables += 1
            tbl.decompose()

    # Extract text per block element so inline <a>/<span> cross-references stay on the same line
    block_lines: list[str] = []
    block_tags = container.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "div"])
    for tag in block_tags:
        if tag.name == "div" and tag.find(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "div"]):
            continue
        txt = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if txt:
            block_lines.append(txt)

    raw_text = "\n".join(block_lines) if block_lines else container.get_text("\n", strip=True)
    title, adopted_date = _extract_title_and_date(raw_text, soup=soup)
    if title_override:
        title = title_override.strip()

    clean_text, stripped_footnotes, amendments = _clean_raw_legal_text_with_amendments(raw_text)

    # Remove leading title/subtitle echoes if they appear right before Chapter/Article 1
    lines = clean_text.splitlines()
    if lines and title and lines[0].strip().lower().rstrip(" хууль") == title.lower().rstrip(" хууль"):
        lines = lines[1:]
    clean_text = "\n".join(lines)

    return CleanedAct(
        title=title,
        act_type=act_type,
        source_url=source_url,
        law_id=extract_law_id(source_url),
        adopted_date=adopted_date,
        clean_text=clean_text,
        raw_length=len(raw_text),
        clean_length=len(clean_text),
        stripped_footnotes=stripped_footnotes,
        stripped_tables=stripped_tables,
        amendments=amendments,
    )


def clean_docx_bytes(
    content: bytes,
    filename: str = "",
    keep_tables: bool = False,
    title_override: Optional[str] = None,
    act_type: str = "Хуулийн төсөл",
) -> CleanedAct:
    """Extract and clean Mongolian statutory text from a .docx binary payload."""
    doc = Document(io.BytesIO(content))
    parts: list[str] = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)

    stripped_tables = len(doc.tables) if not keep_tables else 0
    if keep_tables:
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)

    raw_text = "\n".join(parts)
    title, adopted_date = _extract_title_and_date(raw_text, soup=None)
    if title_override:
        title = title_override.strip()
    elif filename and title == "Тодорхойгүй хууль тогтоомжийн акт":
        title = Path(filename).stem.replace("_", " ")

    clean_text, stripped_footnotes, amendments = _clean_raw_legal_text_with_amendments(raw_text)
    return CleanedAct(
        title=title,
        act_type=act_type,
        source_url=filename,
        law_id=None,
        adopted_date=adopted_date,
        clean_text=clean_text,
        raw_length=len(raw_text),
        clean_length=len(clean_text),
        stripped_footnotes=stripped_footnotes,
        stripped_tables=stripped_tables,
        amendments=amendments,
    )


def clean_docx_file(
    path: str | Path,
    keep_tables: bool = False,
    title_override: Optional[str] = None,
    act_type: str = "Хуулийн төсөл",
) -> CleanedAct:
    """Read and clean a local .docx file."""
    p = Path(path)
    return clean_docx_bytes(
        p.read_bytes(),
        filename=p.name,
        keep_tables=keep_tables,
        title_override=title_override,
        act_type=act_type,
    )
