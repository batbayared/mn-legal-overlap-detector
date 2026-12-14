"""Extended Mongolian Legal Parser supporting Roman chapters, lettered subclauses, and annex tables."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

from bs4 import BeautifulSoup, Tag

from legalinfo_cleaner import clean_legalinfo_html
from mn_legal_overlap_mvp import (
    ARTICLE_RE,
    CLAUSE_RE,
    DEFINITION_NOISE_RE,
    DEFINITION_RE,
    LAW_REF_RE,
    PARAGRAPH_RE,
    SINGLE_NUM_RE,
    SLASH_CLAUSE_RE,
    STATE_ORGAN_PATTERNS,
    KGEdge,
    KGEntity,
    MongolianLegalParser,
    ParsedActResult,
    ParsedDefinition,
    ParsedProvision,
    normalize_term,
)

ROMAN_NUMERAL_VALID_RE = re.compile(
    r"^M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$"
)

EXTENDED_CHAPTER_RE = re.compile(
    r"^(?P<prefix>[А-ЯӨҮЁ]+(?:ДУГААР|ДҮГЭЭР)|\d+\s*(?:дүгээр|дугаар|-р)|[IVXLCDM]{1,7})\s+БҮЛЭГ(?P<rest>.*)$",
    re.IGNORECASE,
)

LETTER_SUBCLAUSE_RE = re.compile(r"^([А-ЯӨҮЁа-яөүё])[/)](?:\s*(.+))$")

ANNEX_HEADING_RE = re.compile(
    r"^(?:(?:.*?\s+)?(?:\d+\s*(?:дугаар|дүгээр|-р)\s+)?хавсралт(?:\s*[-–—.:№]|\s+\d+)?.*)$",
    re.IGNORECASE,
)


@dataclass
class ExtractedAnnexTable:
    """Structured table extracted from a statutory Хавсралт (annex)."""

    title: str
    table_type: str  # "special_license_list" | "tax_rate_schedule" | "fee_schedule" | "general_annex"
    headers: list[str]
    rows: list[dict[str, str]]


@dataclass
class ExtendedParsedActResult(ParsedActResult):
    """ParsedActResult extended with extracted structured annex tables."""

    annex_tables: list[ExtractedAnnexTable] = field(default_factory=list)


def _is_chapter_line(line: str) -> tuple[bool, bool]:
    """Return (is_chapter, has_inline_subtitle) for Mongolian numbered and Roman numeral chapters."""
    match = EXTENDED_CHAPTER_RE.match(line.strip())
    if not match:
        return False, False
    prefix = match.group("prefix").strip()
    rest = match.group("rest").strip()

    # Validate Roman numeral tokens so ordinary short words never match
    if re.fullmatch(r"[IVXLCDM]+", prefix, re.IGNORECASE):
        if not ROMAN_NUMERAL_VALID_RE.match(prefix.upper()):
            return False, False

    cleaned_rest = re.sub(r"^[.:—–\-\s]+", "", rest).strip()
    has_inline_subtitle = len(cleaned_rest) >= 2
    return True, has_inline_subtitle


def _classify_annex_table_type(title: str, headers: list[str], sample_rows: list[dict[str, str]]) -> str:
    sample_cells = " ".join(
        val for row in sample_rows[:5] for val in row.values() if val
    )
    combined = f"{title} {' '.join(headers)} {sample_cells}".lower()

    if any(kw in combined for kw in ("тусгай зөвшөөрөл", "зөвшөөрлийн төрөл", "зөвшөөрөл олгох", "лиценз")):
        return "special_license_list"
    if any(kw in combined for kw in ("татвар", "татварын хувь", "албан татвар", "нөат", "гааль", "тариф")):
        return "tax_rate_schedule"
    if any(kw in combined for kw in ("хураамж", "төлбөрийн хэмжээ", "торгууль")):
        return "fee_schedule"
    if "хувь хэмжээ" in combined:
        return "tax_rate_schedule"
    return "general_annex"


def _deduplicate_headers(raw_headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for idx, hdr in enumerate(raw_headers, start=1):
        clean = re.sub(r"\s+", " ", hdr).strip()
        if not clean:
            clean = f"col_{idx}"
        count = seen.get(clean, 0) + 1
        seen[clean] = count
        out.append(clean if count == 1 else f"{clean} ({count})")
    return out


def _is_substantive_row(cells: list[str], headers: list[str]) -> bool:
    non_empty = [c.strip() for c in cells if c.strip() and not re.fullmatch(r"[-–—_=|]+", c.strip())]
    if not non_empty:
        return False
    # Skip repeated header rows inside tbody
    if len(cells) == len(headers) and all(
        c.strip().lower() == h.strip().lower() for c, h in zip(cells, headers)
    ):
        return False
    # At least one cell should contain real content (2+ Cyrillic/Latin/digit chars beyond just a row index)
    if len(non_empty) == 1 and re.fullmatch(r"\d{1,4}\.?", non_empty[0]):
        return False
    meaningful = [c for c in non_empty if len(re.findall(r"[А-ЯӨҮЁа-яөүёA-Za-z0-9]", c)) >= 2]
    return bool(meaningful)


def _rows_to_dicts(headers: list[str], raw_rows: list[list[str]]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for cells in raw_rows:
        if not _is_substantive_row(cells, headers):
            continue
        padded = list(cells) + [""] * max(0, len(headers) - len(cells))
        row_dict: dict[str, str] = {}
        for col_idx, val in enumerate(padded):
            key = headers[col_idx] if col_idx < len(headers) else f"col_{col_idx + 1}"
            row_dict[key] = val.strip()
        records.append(row_dict)
    return records


def _find_preceding_annex_title(table_tag: Tag, table_idx: int) -> str:
    caption = table_tag.find("caption")
    if caption:
        cap_txt = re.sub(r"\s+", " ", caption.get_text(" ", strip=True)).strip()
        if cap_txt and cap_txt != "Хэвлэх":
            return cap_txt

    candidates: list[str] = []
    for prev in table_tag.find_all_previous(["p", "h1", "h2", "h3", "h4", "h5", "h6", "div", "strong"], limit=10):
        # Ignore elements that wrap the table itself
        if table_tag in prev.descendants:
            continue
        txt = re.sub(r"\s+", " ", prev.get_text(" ", strip=True)).strip()
        if not txt or txt == "Хэвлэх":
            continue
        if len(txt) > 260:
            continue
        candidates.append(txt)
        if ANNEX_HEADING_RE.match(txt) or "хавсралт" in txt.lower():
            # Include one following subtitle line if it sits between Хавсралт heading and table
            if len(candidates) >= 2 and "хавсралт" not in candidates[0].lower() and len(candidates[0]) <= 140:
                return f"{txt} — {candidates[0]}"
            return txt

    if candidates:
        first = candidates[0]
        if len(first) <= 140 and not re.match(r"^\d+\.\d+\.", first):
            return f"Хавсралт {table_idx} — {first}"
    return f"Хавсралт {table_idx}"


def extract_annex_tables_from_html(html: str, act_title: str = "") -> list[ExtractedAnnexTable]:
    """Extract structured Хавсралт tables (license lists, tax rate schedules, etc.) from Legalinfo HTML."""
    if not html:
        return []
    soup = BeautifulSoup(html, "lxml")
    main_candidates = soup.select(".maincontenter")
    if main_candidates:
        container = max(main_candidates, key=lambda el: len(el.get_text(" ", strip=True)))
    else:
        container = soup.select_one(".tab-content") or soup.select_one("article") or soup.body or soup

    tables: list[ExtractedAnnexTable] = []
    for tbl_idx, table_tag in enumerate(container.find_all("table"), start=1):
        tr_tags = table_tag.find_all("tr")
        if not tr_tags:
            continue

        extracted_rows: list[list[str]] = []
        first_row_has_th = False
        for r_i, tr in enumerate(tr_tags):
            cells = tr.find_all(["th", "td"])
            cell_texts = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)).strip() for c in cells]
            if not any(cell_texts):
                continue
            if r_i == 0 and tr.find("th") is not None:
                first_row_has_th = True
            extracted_rows.append(cell_texts)

        if not extracted_rows:
            continue

        if first_row_has_th or len(extracted_rows) >= 2:
            raw_headers = extracted_rows[0]
            data_rows = extracted_rows[1:]
        else:
            raw_headers = [f"col_{i + 1}" for i in range(len(extracted_rows[0]))]
            data_rows = extracted_rows

        headers = _deduplicate_headers(raw_headers)
        row_dicts = _rows_to_dicts(headers, data_rows)
        if not row_dicts:
            continue

        title = _find_preceding_annex_title(table_tag, tbl_idx)
        table_type = _classify_annex_table_type(title, headers, row_dicts)
        tables.append(
            ExtractedAnnexTable(
                title=title,
                table_type=table_type,
                headers=headers,
                rows=row_dicts,
            )
        )

    return tables


def _split_text_table_row(line: str, delimiter: str) -> list[str]:
    stripped = line.strip()
    if delimiter == "|":
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        return [c.strip() for c in stripped.split("|")]
    return [c.strip() for c in stripped.split(delimiter)]


def _is_markdown_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.strip()) or not c.strip() for c in cells)


def _extract_annex_tables_from_lines(lines: list[str]) -> tuple[list[ExtractedAnnexTable], set[int]]:
    """Extract pipe/tab annex tables from lines and return (tables, consumed_line_indices)."""
    tables: list[ExtractedAnnexTable] = []
    consumed: set[int] = set()
    n = len(lines)
    i = 0
    current_annex_title = ""

    while i < n:
        ln = lines[i].strip()
        if ANNEX_HEADING_RE.match(ln):
            current_annex_title = ln
            # Check if next line is an annex subtitle before table
            if i + 1 < n and "|" not in lines[i + 1] and "\t" not in lines[i + 1]:
                nxt = lines[i + 1].strip()
                if nxt and not ARTICLE_RE.match(nxt) and not PARAGRAPH_RE.match(nxt) and len(nxt) <= 140:
                    current_annex_title = f"{ln} — {nxt}"
                    consumed.add(i)
                    consumed.add(i + 1)
                    i += 2
                    continue
            consumed.add(i)
            i += 1
            continue

        delimiter: Optional[str] = None
        if "|" in ln and ln.count("|") >= 1:
            delimiter = "|"
        elif "\t" in ln:
            delimiter = "\t"

        if delimiter is not None:
            block_indices: list[int] = []
            raw_matrix: list[list[str]] = []
            j = i
            while j < n:
                cand = lines[j].strip()
                if delimiter == "|" and "|" in cand:
                    cells = _split_text_table_row(cand, "|")
                elif delimiter == "\t" and "\t" in cand:
                    cells = _split_text_table_row(cand, "\t")
                else:
                    break
                block_indices.append(j)
                if not _is_markdown_separator_row(cells):
                    raw_matrix.append(cells)
                j += 1

            if len(raw_matrix) >= 2:
                headers = _deduplicate_headers(raw_matrix[0])
                row_dicts = _rows_to_dicts(headers, raw_matrix[1:])
                if row_dicts:
                    title = current_annex_title or f"Хавсралт {len(tables) + 1}"
                    table_type = _classify_annex_table_type(title, headers, row_dicts)
                    tables.append(
                        ExtractedAnnexTable(
                            title=title,
                            table_type=table_type,
                            headers=headers,
                            rows=row_dicts,
                        )
                    )
                    consumed.update(block_indices)
                    current_annex_title = ""
            i = j
            continue

        i += 1

    return tables, consumed


def extract_annex_tables_from_text(text: str, act_title: str = "") -> list[ExtractedAnnexTable]:
    """Extract structured Хавсралт tables from pipe- or tab-delimited text."""
    if not text:
        return []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tables, _ = _extract_annex_tables_from_lines(lines)
    return tables


def annex_tables_to_provisions(tables: list[ExtractedAnnexTable], act_title: str) -> list[ParsedProvision]:
    """Convert extracted annex table rows into searchable ParsedProvision records."""
    provisions: list[ParsedProvision] = []
    for table_idx, table in enumerate(tables, start=1):
        for row_idx, row in enumerate(table.rows, start=1):
            raw_text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
            if not raw_text:
                continue
            code = f"annex.{table_idx}.{row_idx}"
            contextual_text = (
                f"[Хууль: {act_title}][Хавсралт: {table.title}] "
                f"[{table.table_type}] {raw_text}"
            )
            provisions.append(
                ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="annex_row",
                    chapter_title=table.title,
                    article_number=f"annex.{table_idx}",
                    article_title=table.title,
                    paragraph_number=str(row_idx),
                    raw_text=raw_text,
                    contextual_text=contextual_text,
                )
            )
    return provisions


class ExtendedMongolianLegalParser(MongolianLegalParser):
    """Extended Mongolian structural parser with Roman chapters, lettered subclauses, and annex tables."""

    @staticmethod
    def _preprocess_text(clean_text: str) -> str:
        text = clean_text
        # Split inline Roman chapters onto their own lines
        text = re.sub(
            r"(?<!^)(?<!\n)\s+(?=[IVXLCDM]{1,7}\s+БҮЛЭГ\b)",
            "\n",
            text,
        )
        # Split inline Cyrillic lettered subclauses (а/, б/, а), б)) after sentence delimiters
        text = re.sub(
            r"(?<=[;:.])\s+(?=[а-яөүё][/)](?:\s*[А-ЯӨҮЁа-яөүё\"“«0-9]))",
            "\n",
            text,
        )
        return text

    def parse(self, clean_text: str, act_title: str) -> ExtendedParsedActResult:
        preprocessed = self._preprocess_text(clean_text)
        lines = [ln.strip() for ln in preprocessed.splitlines() if ln.strip()]

        annex_tables, consumed_annex_indices = _extract_annex_tables_from_lines(lines)

        provisions: list[ParsedProvision] = []
        definitions: list[ParsedDefinition] = []
        entities_by_norm: dict[str, KGEntity] = {}
        edges: list[KGEdge] = []

        current_chapter = ""
        expect_chapter_subtitle = False
        current_article_num = ""
        current_article_title = ""
        current_paragraph_num = ""
        current_paragraph_text = ""
        current_clause_num = ""
        current_clause_text = ""
        last_prov: Optional[ParsedProvision] = None

        def get_or_create_entity(name: str, entity_type: str) -> KGEntity:
            norm = normalize_term(name)
            if norm not in entities_by_norm:
                entities_by_norm[norm] = KGEntity(
                    id=str(uuid.uuid4()),
                    name=name.strip(),
                    normalized_name=norm,
                    entity_type=entity_type,
                )
            return entities_by_norm[norm]

        act_entity = get_or_create_entity(act_title, "LEGISLATIVE_ACT")

        def build_context(
            chap: str,
            art_num: str,
            art_title: str,
            para_num: str,
            para_text: str,
            clause_num: str,
            clause_text: str,
            raw: str,
            level: str,
        ) -> str:
            prefixes = [f"[Хууль: {act_title}]"]
            if chap:
                prefixes.append(f"[Бүлэг: {chap}]")
            if art_num:
                art_label = f"{art_num}-р зүйл"
                if art_title:
                    art_label += f": {art_title}"
                prefixes.append(f"[{art_label}]")
            if level in ("clause", "subclause") and para_num and para_text:
                prefixes.append(f"[Хэсэг {para_num}: {para_text[:180]}]")
            if level == "subclause" and clause_num and clause_text:
                prefixes.append(f"[Заалт {clause_num}: {clause_text[:160]}]")
            return " ".join(prefixes) + " " + raw

        for idx, line in enumerate(lines):
            if idx in consumed_annex_indices:
                last_prov = None
                continue

            is_chap, has_inline_sub = _is_chapter_line(line)
            if is_chap:
                current_chapter = line
                expect_chapter_subtitle = not has_inline_sub
                current_paragraph_num = ""
                current_paragraph_text = ""
                current_clause_num = ""
                current_clause_text = ""
                last_prov = None
                continue

            if expect_chapter_subtitle:
                expect_chapter_subtitle = False
                if (
                    not ARTICLE_RE.match(line)
                    and not PARAGRAPH_RE.match(line)
                    and not CLAUSE_RE.match(line)
                    and not LETTER_SUBCLAUSE_RE.match(line)
                    and not ANNEX_HEADING_RE.match(line)
                ):
                    current_chapter = f"{current_chapter} — {line}"
                    continue

            art_match = ARTICLE_RE.match(line)
            if art_match:
                current_article_num = art_match.group(1).strip()
                rest = art_match.group(2).strip()
                if len(rest) > 120 and "." in rest:
                    current_article_title = rest.split(".")[0][:80]
                    prov = ParsedProvision(
                        id=str(uuid.uuid4()),
                        provision_code=f"{current_article_num}.0",
                        hierarchy_level="article",
                        chapter_title=current_chapter,
                        article_number=current_article_num,
                        article_title=current_article_title,
                        paragraph_number="",
                        raw_text=line,
                        contextual_text=build_context(
                            current_chapter,
                            current_article_num,
                            current_article_title,
                            "",
                            "",
                            "",
                            "",
                            line,
                            "article",
                        ),
                    )
                    provisions.append(prov)
                    last_prov = prov
                else:
                    current_article_title = rest.rstrip(".")
                    last_prov = None
                current_paragraph_num = ""
                current_paragraph_text = ""
                current_clause_num = ""
                current_clause_text = ""
                continue

            clause_match = CLAUSE_RE.match(line)
            if clause_match:
                code = clause_match.group(1).strip()
                body = clause_match.group(2).strip()
                if len(re.findall(r"[А-ЯӨҮЁа-яөүё]", body)) < 2:
                    continue
                art_from_code = code.split(".")[0]
                if not current_article_num:
                    current_article_num = art_from_code
                current_clause_num = code
                current_clause_text = body
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="clause",
                    chapter_title=current_chapter,
                    article_number=current_article_num or art_from_code,
                    article_title=current_article_title,
                    paragraph_number=current_paragraph_num,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num or art_from_code,
                        current_article_title,
                        current_paragraph_num,
                        current_paragraph_text,
                        "",
                        "",
                        line,
                        "clause",
                    ),
                )
                provisions.append(prov)
                last_prov = prov
                continue

            slash_match = SLASH_CLAUSE_RE.match(line)
            if slash_match and (current_paragraph_num or current_article_num):
                sub_num = slash_match.group(1).strip()
                body = slash_match.group(2).strip()
                if len(re.findall(r"[А-ЯӨҮЁа-яөүё]", body)) >= 2:
                    parent_code = current_paragraph_num or current_article_num
                    code = f"{parent_code}.{sub_num}"
                    current_clause_num = code
                    current_clause_text = body
                    prov = ParsedProvision(
                        id=str(uuid.uuid4()),
                        provision_code=code,
                        hierarchy_level="clause",
                        chapter_title=current_chapter,
                        article_number=current_article_num or parent_code.split(".")[0],
                        article_title=current_article_title,
                        paragraph_number=current_paragraph_num,
                        raw_text=line,
                        contextual_text=build_context(
                            current_chapter,
                            current_article_num or parent_code.split(".")[0],
                            current_article_title,
                            current_paragraph_num,
                            current_paragraph_text,
                            "",
                            "",
                            line,
                            "clause",
                        ),
                    )
                    provisions.append(prov)
                    last_prov = prov
                continue

            letter_match = LETTER_SUBCLAUSE_RE.match(line)
            if letter_match and (current_clause_num or current_paragraph_num or current_article_num):
                letter = letter_match.group(1).strip().lower()
                body = letter_match.group(2).strip()
                if len(re.findall(r"[А-ЯӨҮЁа-яөүё]", body)) >= 2:
                    parent_code = current_clause_num or current_paragraph_num or current_article_num
                    code = f"{parent_code}.{letter}"
                    prov = ParsedProvision(
                        id=str(uuid.uuid4()),
                        provision_code=code,
                        hierarchy_level="subclause",
                        chapter_title=current_chapter,
                        article_number=current_article_num or parent_code.split(".")[0],
                        article_title=current_article_title,
                        paragraph_number=current_paragraph_num,
                        raw_text=line,
                        contextual_text=build_context(
                            current_chapter,
                            current_article_num or parent_code.split(".")[0],
                            current_article_title,
                            current_paragraph_num,
                            current_paragraph_text,
                            current_clause_num,
                            current_clause_text,
                            line,
                            "subclause",
                        ),
                    )
                    provisions.append(prov)
                    last_prov = prov
                continue

            para_match = PARAGRAPH_RE.match(line)
            if para_match:
                raw_code = para_match.group(1).strip()
                body = para_match.group(2).strip()
                if "." in current_article_num:
                    code = f"{current_article_num}.{raw_code}"
                    level = "clause"
                    para_num = current_paragraph_num
                    para_txt = current_paragraph_text
                    current_clause_num = code
                    current_clause_text = body
                else:
                    art_from_code = raw_code.split(".")[0]
                    if not current_article_num:
                        current_article_num = art_from_code
                    code = raw_code
                    level = "paragraph"
                    current_paragraph_num = code
                    current_paragraph_text = body
                    current_clause_num = ""
                    current_clause_text = ""
                    para_num = code
                    para_txt = body
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level=level,
                    chapter_title=current_chapter,
                    article_number=current_article_num,
                    article_title=current_article_title,
                    paragraph_number=para_num,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num,
                        current_article_title,
                        para_num,
                        para_txt,
                        "",
                        "",
                        line,
                        level,
                    ),
                )
                provisions.append(prov)
                last_prov = prov
                continue

            single_match = SINGLE_NUM_RE.match(line)
            if single_match and current_article_num:
                sub_num = single_match.group(1).strip()
                body = single_match.group(2).strip()
                code = f"{current_article_num}.{sub_num}"
                current_paragraph_num = code
                current_paragraph_text = body
                current_clause_num = ""
                current_clause_text = ""
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="paragraph",
                    chapter_title=current_chapter,
                    article_number=current_article_num,
                    article_title=current_article_title,
                    paragraph_number=code,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num,
                        current_article_title,
                        code,
                        body,
                        "",
                        "",
                        line,
                        "paragraph",
                    ),
                )
                provisions.append(prov)
                last_prov = prov
                continue

            if last_prov is not None:
                last_prov.raw_text = f"{last_prov.raw_text} {line}".strip()
                last_prov.contextual_text = f"{last_prov.contextual_text} {line}".strip()
                if last_prov.hierarchy_level == "paragraph":
                    current_paragraph_text = f"{current_paragraph_text} {line}".strip()
                elif last_prov.hierarchy_level == "clause":
                    current_clause_text = f"{current_clause_text} {line}".strip()
            elif current_article_num and len(line) >= 20:
                code = f"{current_article_num}.1"
                current_paragraph_num = code
                current_paragraph_text = line
                current_clause_num = ""
                current_clause_text = ""
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="paragraph",
                    chapter_title=current_chapter,
                    article_number=current_article_num,
                    article_title=current_article_title,
                    paragraph_number=code,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num,
                        current_article_title,
                        code,
                        line,
                        "",
                        "",
                        line,
                        "paragraph",
                    ),
                )
                provisions.append(prov)
                last_prov = prov

        # Append structured annex rows as searchable provisions
        if annex_tables:
            provisions.extend(annex_tables_to_provisions(annex_tables, act_title))

        # Post-pass: extract statutory definitions & KG entities/edges
        for prov in provisions:
            def_match = DEFINITION_RE.search(prov.raw_text)
            if def_match:
                term = def_match.group(1).strip()
                def_text = def_match.group(2).strip()
                norm_term = normalize_term(term)
                if len(norm_term) >= 2 and not DEFINITION_NOISE_RE.search(def_text[:120]):
                    definitions.append(
                        ParsedDefinition(
                            id=str(uuid.uuid4()),
                            provision_id=prov.id,
                            term=term,
                            normalized_term=norm_term,
                            definition_text=def_text,
                        )
                    )

            for organ_name, organ_re in STATE_ORGAN_PATTERNS:
                if organ_re.search(prov.raw_text):
                    ent = get_or_create_entity(organ_name, "STATE_ORGAN")
                    edges.append(
                        KGEdge(
                            id=str(uuid.uuid4()),
                            source_entity_id=act_entity.id,
                            target_entity_id=ent.id,
                            relation_type="ASSIGNS_MANDATE_TO",
                            provision_id=prov.id,
                        )
                    )

            for ref_match in LAW_REF_RE.findall(prov.raw_text):
                ref_name = re.sub(r"\s+", " ", ref_match).strip()
                ref_name = re.sub(r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$", " тухай хууль", ref_name)
                if normalize_term(ref_name) != normalize_term(act_title):
                    ref_ent = get_or_create_entity(ref_name, "REFERENCED_LAW")
                    edges.append(
                        KGEdge(
                            id=str(uuid.uuid4()),
                            source_entity_id=act_entity.id,
                            target_entity_id=ref_ent.id,
                            relation_type="REFERENCES_LAW",
                            provision_id=prov.id,
                        )
                    )

        return ExtendedParsedActResult(
            title=act_title,
            provisions=provisions,
            definitions=definitions,
            entities=list(entities_by_norm.values()),
            edges=edges,
            annex_tables=annex_tables,
        )

    def parse_html(
        self,
        html: str,
        source_url: str = "",
        title_override: Optional[str] = None,
        act_type: str = "Хууль",
    ) -> ExtendedParsedActResult:
        """Clean Legalinfo HTML, parse statutory hierarchy, and extract annex tables."""
        cleaned = clean_legalinfo_html(
            html,
            source_url=source_url,
            keep_tables=False,
            title_override=title_override,
            act_type=act_type,
        )
        result = self.parse(cleaned.clean_text, cleaned.title)
        html_tables = extract_annex_tables_from_html(html, act_title=cleaned.title)
        if html_tables:
            result.annex_tables.extend(html_tables)
            result.provisions.extend(annex_tables_to_provisions(html_tables, cleaned.title))
        return result
