"""OOXML redline DOCX generator injecting Word Comments and Track Changes (<w:del> / <w:ins>)."""

from __future__ import annotations

import copy
import io
import re
import zipfile
from datetime import datetime, timezone
from typing import Any, Optional

from lxml import etree

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, resolve_verified_legalinfo_url
from security.validators import validate_uploaded_document

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

COMMENTS_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"
COMMENTS_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments"

W = f"{{{W_NS}}}"
XML_SPACE = f"{{{XML_NS}}}space"


def _safe_parser() -> etree.XMLParser:
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        dtd_validation=False,
        load_dtd=False,
        huge_tree=False,
    )


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _para_text(p_elem: etree._Element) -> str:
    texts = p_elem.xpath(".//w:t/text()", namespaces={"w": W_NS})
    return _norm_ws("".join(str(t) for t in texts))


def _find_matching_paragraph(
    paragraphs: list[tuple[etree._Element, str]],
    finding: dict[str, Any],
) -> Optional[etree._Element]:
    draft_raw = _norm_ws(str(finding.get("draft_raw_text") or ""))
    draft_code = str(finding.get("draft_provision_code") or "").strip()

    if draft_raw:
        # 1. Exact or substring match on full draft_raw_text
        for p_elem, p_txt in paragraphs:
            if p_txt and (draft_raw in p_txt or p_txt in draft_raw):
                return p_elem

        # 2. Match without leading provision number (e.g. "4.1. ...")
        stripped_raw = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", draft_raw).strip()
        if len(stripped_raw) >= 15:
            snippet = stripped_raw[:60]
            for p_elem, p_txt in paragraphs:
                if snippet in p_txt:
                    return p_elem

    if draft_code:
        code_re = re.compile(rf"^\s*{re.escape(draft_code)}(?:\.|\s|$)")
        for p_elem, p_txt in paragraphs:
            if code_re.match(p_txt):
                return p_elem
        bound_re = re.compile(rf"(?<!\d){re.escape(draft_code)}(?!\d)")
        for p_elem, p_txt in paragraphs:
            if bound_re.search(p_txt):
                return p_elem

    return None


def _build_comment_element(
    comment_id: int,
    author: str,
    iso_date: str,
    finding: dict[str, Any],
    unmatched_reason: Optional[str] = None,
) -> etree._Element:
    sev = str(finding.get("severity") or "MEDIUM")
    otype = str(finding.get("overlap_type") or "OVERLAP")
    m_act = str(finding.get("matched_act_title") or finding.get("matched_law") or "-")
    m_code = str(finding.get("matched_provision_code") or "-")
    d_raw = str(finding.get("draft_raw_text") or finding.get("draft_text") or finding.get("draft_clause") or "-")
    m_raw = str(finding.get("matched_raw_text") or "-")
    reasoning = str(finding.get("legal_reasoning") or "-")
    suggested = str(finding.get("suggested_draft_revision") or "-")
    explicit_url = finding.get("matched_source_url") or finding.get("source_url")
    verified_url = resolve_verified_legalinfo_url(
        law_title=m_act,
        explicit_url=str(explicit_url) if explicit_url else None,
    )

    comment = etree.Element(f"{W}comment")
    comment.set(f"{W}id", str(comment_id))
    comment.set(f"{W}author", author)
    comment.set(f"{W}date", iso_date)
    comment.set(f"{W}initials", "AI")

    lines = [
        f"[{sev}] {otype} — {m_act} ({m_code})",
    ]
    if unmatched_reason:
        lines.append(unmatched_reason)
    lines.extend(
        [
            f"Төслийн эх бичвэр: {d_raw}",
            f"Хүчин төгөлдөр эх бичвэр: {m_raw}",
            f"Хууль зүйн үндэслэл: {reasoning}",
            f"Санал болгож буй найруулга: {suggested}",
            f"Эх сурвалж (legalinfo.mn): {verified_url}",
            PRELIMINARY_DISCLAIMER_MN,
        ]
    )
    for line in lines:
        p = etree.SubElement(comment, f"{W}p")
        r = etree.SubElement(p, f"{W}r")
        t = etree.SubElement(r, f"{W}t")
        t.set(XML_SPACE, "preserve")
        t.text = line
    return comment


def _apply_redline_to_paragraph(
    p_elem: etree._Element,
    comment_id: int,
    rev_id_start: int,
    author: str,
    iso_date: str,
    finding: dict[str, Any],
    already_redlined: bool,
) -> int:
    """Attach Word comment range/reference and <w:del>/<w:ins> track changes to a paragraph.

    Returns the next available revision id.
    """
    p_pr = p_elem.find(f"{W}pPr")
    first_run = p_elem.find(f"{W}r")
    template_r_pr = first_run.find(f"{W}rPr") if first_run is not None else None
    existing_text = _para_text(p_elem)

    if not already_redlined:
        # Remove existing content runs while keeping <w:pPr>
        for child in list(p_elem):
            if child is not p_pr:
                p_elem.remove(child)

        insert_pos = 1 if p_pr is not None else 0

        c_start = etree.Element(f"{W}commentRangeStart")
        c_start.set(f"{W}id", str(comment_id))
        p_elem.insert(insert_pos, c_start)
        insert_pos += 1

        # <w:del> wrapping original/conflicting draft text
        deleted_text = existing_text or str(finding.get("draft_raw_text") or "")
        del_el = etree.Element(f"{W}del")
        del_el.set(f"{W}id", str(rev_id_start))
        del_el.set(f"{W}author", author)
        del_el.set(f"{W}date", iso_date)
        del_run = etree.SubElement(del_el, f"{W}r")
        if template_r_pr is not None:
            del_run.append(copy.deepcopy(template_r_pr))
        del_txt = etree.SubElement(del_run, f"{W}delText")
        del_txt.set(XML_SPACE, "preserve")
        del_txt.text = deleted_text
        p_elem.insert(insert_pos, del_el)
        insert_pos += 1

        # <w:ins> with suggested_draft_revision
        suggested = str(finding.get("suggested_draft_revision") or "").strip()
        if not suggested:
            suggested = f"[Хянаж засварлах шаардлагатай: {finding.get('violated_law_article') or finding.get('matched_act_title', '')}]"
        ins_el = etree.Element(f"{W}ins")
        ins_el.set(f"{W}id", str(rev_id_start + 1))
        ins_el.set(f"{W}author", author)
        ins_el.set(f"{W}date", iso_date)
        ins_run = etree.SubElement(ins_el, f"{W}r")
        if template_r_pr is not None:
            ins_run.append(copy.deepcopy(template_r_pr))
        ins_txt = etree.SubElement(ins_run, f"{W}t")
        ins_txt.set(XML_SPACE, "preserve")
        ins_txt.text = f" {suggested}" if deleted_text else suggested
        p_elem.insert(insert_pos, ins_el)
        insert_pos += 1

        c_end = etree.Element(f"{W}commentRangeEnd")
        c_end.set(f"{W}id", str(comment_id))
        p_elem.insert(insert_pos, c_end)
        insert_pos += 1

        ref_run = etree.Element(f"{W}r")
        ref_el = etree.SubElement(ref_run, f"{W}commentReference")
        ref_el.set(f"{W}id", str(comment_id))
        p_elem.insert(insert_pos, ref_run)
        return rev_id_start + 2

    # Paragraph already has track changes from a previous finding: append comment range + ref cleanly
    insert_pos = 1 if p_pr is not None else 0
    c_start = etree.Element(f"{W}commentRangeStart")
    c_start.set(f"{W}id", str(comment_id))
    p_elem.insert(insert_pos, c_start)

    c_end = etree.Element(f"{W}commentRangeEnd")
    c_end.set(f"{W}id", str(comment_id))
    p_elem.append(c_end)

    ref_run = etree.Element(f"{W}r")
    ref_el = etree.SubElement(ref_run, f"{W}commentReference")
    ref_el.set(f"{W}id", str(comment_id))
    p_elem.append(ref_run)
    return rev_id_start


def _ensure_comments_content_type(ct_bytes: bytes, parser: etree.XMLParser) -> bytes:
    root = etree.fromstring(ct_bytes, parser=parser)
    for override in root.findall(f"{{{CT_NS}}}Override"):
        if override.get("PartName") == "/word/comments.xml":
            return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    new_ov = etree.SubElement(root, f"{{{CT_NS}}}Override")
    new_ov.set("PartName", "/word/comments.xml")
    new_ov.set("ContentType", COMMENTS_CONTENT_TYPE)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _ensure_comments_relationship(rels_bytes: bytes, parser: etree.XMLParser) -> bytes:
    root = etree.fromstring(rels_bytes, parser=parser)
    existing_ids: set[str] = set()
    for rel in root.findall(f"{{{REL_NS}}}Relationship"):
        rid = rel.get("Id")
        if rid:
            existing_ids.add(rid)
        if rel.get("Type") == COMMENTS_REL_TYPE:
            return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    idx = 1
    while f"rId{idx}" in existing_ids:
        idx += 1
    new_rel = etree.SubElement(root, f"{{{REL_NS}}}Relationship")
    new_rel.set("Id", f"rId{idx}")
    new_rel.set("Type", COMMENTS_REL_TYPE)
    new_rel.set("Target", "comments.xml")
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _insert_into_body(body: etree._Element, elem: etree._Element) -> None:
    """Append an element to <w:body> right before <w:sectPr> if present."""
    sect_pr = body.find(f"{W}sectPr")
    if sect_pr is not None:
        body.insert(list(body).index(sect_pr), elem)
    else:
        body.append(elem)


def _append_unmatched_section(
    body: etree._Element,
    comments_root: etree._Element,
    unmatched_findings: list[dict[str, Any]],
    next_cid: int,
    author: str,
    iso_date: str,
) -> int:
    """Append a non-destructive appendix section for findings that could not be matched to any paragraph."""
    heading_p = etree.Element(f"{W}p")
    p_pr = etree.SubElement(heading_p, f"{W}pPr")
    spacing = etree.SubElement(p_pr, f"{W}spacing")
    spacing.set(f"{W}before", "240")
    spacing.set(f"{W}after", "120")
    heading_r = etree.SubElement(heading_p, f"{W}r")
    r_pr = etree.SubElement(heading_r, f"{W}rPr")
    etree.SubElement(r_pr, f"{W}b")
    heading_t = etree.SubElement(heading_r, f"{W}t")
    heading_t.set(XML_SPACE, "preserve")
    heading_t.text = "Шууд холбох боломжгүй / Хавсралт санал"
    _insert_into_body(body, heading_p)

    for finding in unmatched_findings:
        cid = next_cid
        next_cid += 1
        comment_el = _build_comment_element(
            comment_id=cid,
            author=author,
            iso_date=iso_date,
            finding=finding,
            unmatched_reason=(
                "Шалтгаан: Энэхүү заалтыг эх баримт бичгийн догол мөртэй шууд тааруулах "
                "боломжгүй байсан тул хавсралт санал хэлбэрээр оруулав."
            ),
        )
        comments_root.append(comment_el)

        sev = str(finding.get("severity") or "MEDIUM")
        draft_clause = str(finding.get("draft_provision_code") or finding.get("draft_clause") or "").strip()
        draft_text = str(finding.get("draft_raw_text") or finding.get("draft_text") or "").strip()
        matched_law = str(finding.get("matched_act_title") or finding.get("matched_law") or "-").strip()

        if draft_clause and draft_text and not draft_text.startswith(draft_clause):
            line_text = f"[{sev}] {draft_clause} — {draft_text} (Холбогдох хууль: {matched_law})"
        elif draft_text:
            line_text = f"[{sev}] {draft_text} (Холбогдох хууль: {matched_law})"
        elif draft_clause:
            line_text = f"[{sev}] {draft_clause} (Холбогдох хууль: {matched_law})"
        else:
            line_text = f"[{sev}] Холбогдох хууль: {matched_law}"

        p = etree.Element(f"{W}p")
        c_start = etree.SubElement(p, f"{W}commentRangeStart")
        c_start.set(f"{W}id", str(cid))

        r = etree.SubElement(p, f"{W}r")
        t = etree.SubElement(r, f"{W}t")
        t.set(XML_SPACE, "preserve")
        t.text = line_text

        c_end = etree.SubElement(p, f"{W}commentRangeEnd")
        c_end.set(f"{W}id", str(cid))

        ref_run = etree.SubElement(p, f"{W}r")
        ref_el = etree.SubElement(ref_run, f"{W}commentReference")
        ref_el.set(f"{W}id", str(cid))

        _insert_into_body(body, p)

    return next_cid


def generate_redline_docx(
    original_docx: bytes,
    findings: list[dict[str, Any]],
    author: str = "MN Legal AI Auditor",
) -> bytes:
    """Preserve an uploaded DOCX and inject OOXML Comments and Track Changes (<w:del>/<w:ins>)."""
    validate_uploaded_document(original_docx, filename="original.docx")
    parser = _safe_parser()
    iso_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with zipfile.ZipFile(io.BytesIO(original_docx), "r") as zf_in:
        entries: dict[str, bytes] = {info.filename: zf_in.read(info.filename) for info in zf_in.infolist()}

    doc_root = etree.fromstring(entries["word/document.xml"], parser=parser)
    body = doc_root.find(f"{W}body")
    if body is None:
        raise ValueError("DOCX word/document.xml дотор <w:body> олдсонгүй.")

    # Prepare or reuse word/comments.xml
    if "word/comments.xml" in entries:
        comments_root = etree.fromstring(entries["word/comments.xml"], parser=parser)
        existing_cids = [
            int(c.get(f"{W}id"))
            for c in comments_root.findall(f"{W}comment")
            if (c.get(f"{W}id") or "").isdigit()
        ]
        next_cid = (max(existing_cids) + 1) if existing_cids else 1
    else:
        comments_root = etree.Element(f"{W}comments", nsmap={"w": W_NS})
        next_cid = 1

    # Gather body paragraphs with normalized text
    body_paragraphs: list[tuple[etree._Element, str]] = [
        (p, _para_text(p)) for p in body.findall(f".//{W}p")
    ]
    non_empty_paras = [(p, txt) for p, txt in body_paragraphs if txt]

    rev_id = 100
    redlined_paras: set[int] = set()
    unmatched_findings: list[dict[str, Any]] = []

    for finding in findings:
        matched_p = _find_matching_paragraph(non_empty_paras, finding)
        if matched_p is None:
            unmatched_findings.append(finding)
            continue

        cid = next_cid
        next_cid += 1
        comment_el = _build_comment_element(
            comment_id=cid,
            author=author,
            iso_date=iso_date,
            finding=finding,
        )
        comments_root.append(comment_el)

        p_key = id(matched_p)
        rev_id = _apply_redline_to_paragraph(
            p_elem=matched_p,
            comment_id=cid,
            rev_id_start=rev_id,
            author=author,
            iso_date=iso_date,
            finding=finding,
            already_redlined=(p_key in redlined_paras),
        )
        redlined_paras.add(p_key)

    if unmatched_findings:
        next_cid = _append_unmatched_section(
            body=body,
            comments_root=comments_root,
            unmatched_findings=unmatched_findings,
            next_cid=next_cid,
            author=author,
            iso_date=iso_date,
        )

    entries["word/document.xml"] = etree.tostring(
        doc_root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    entries["word/comments.xml"] = etree.tostring(
        comments_root, xml_declaration=True, encoding="UTF-8", standalone=True
    )

    if "[Content_Types].xml" in entries:
        entries["[Content_Types].xml"] = _ensure_comments_content_type(entries["[Content_Types].xml"], parser)

    rels_path = "word/_rels/document.xml.rels"
    if rels_path in entries:
        entries[rels_path] = _ensure_comments_relationship(entries[rels_path], parser)
    else:
        rels_root = etree.Element(f"{{{REL_NS}}}Relationships", nsmap={None: REL_NS})
        rel = etree.SubElement(rels_root, f"{{{REL_NS}}}Relationship")
        rel.set("Id", "rId1")
        rel.set("Type", COMMENTS_REL_TYPE)
        rel.set("Target", "comments.xml")
        entries[rels_path] = etree.tostring(rels_root, xml_declaration=True, encoding="UTF-8", standalone=True)

    # Enable trackRevisions flag in word/settings.xml if present
    if "word/settings.xml" in entries:
        settings_root = etree.fromstring(entries["word/settings.xml"], parser=parser)
        if settings_root.find(f"{W}trackRevisions") is None:
            settings_root.insert(0, etree.Element(f"{W}trackRevisions"))
            entries["word/settings.xml"] = etree.tostring(
                settings_root, xml_declaration=True, encoding="UTF-8", standalone=True
            )

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf_out:
        for fname, data in entries.items():
            zf_out.writestr(fname, data)
    return out_buf.getvalue()
