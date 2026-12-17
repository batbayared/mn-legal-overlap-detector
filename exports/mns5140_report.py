"""MNS 5140-2021 compliant official DOCX and Unicode-Cyrillic PDF audit report generators."""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Any, Optional
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, resolve_verified_legalinfo_url
from ai.kg_analyzer import kg_insights_enabled

# Usable content width for A4 (210mm) with MNS 5140-2021 margins (left 30mm, right 15mm)
CONTENT_WIDTH_MM = 165.0
DEFAULT_ORG_NAME = "Хууль зүйн дүгнэлтийн төсөл (Урьдчилсан AI шинжилгээ)"

REGULAR_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)

BOLD_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
)

_REGISTERED_PDF_FONTS: Optional[tuple[str, str]] = None


def _format_mn_date(raw_date: Optional[str] = None) -> str:
    if raw_date and str(raw_date).strip():
        return str(raw_date).strip()
    now = datetime.now()
    return f"{now:%Y} оны {now:%m} дугаар сарын {now:%d}-ны өдөр"


def _resolve_finding_url(item: dict[str, Any], title_key: str = "matched_act_title") -> str:
    explicit = (
        item.get("matched_source_url")
        or item.get("source_url")
        or item.get("target_source_url")
        or ""
    )
    return resolve_verified_legalinfo_url(
        law_title=str(item.get(title_key) or item.get("target_law_title") or ""),
        explicit_url=str(explicit) if explicit else None,
        law_id=str(item.get("law_id")) if item.get("law_id") else None,
    )


def _extract_report_context(
    audit_report: dict[str, Any],
    org_name: str = DEFAULT_ORG_NAME,
    registration_no: str = "",
) -> dict[str, Any]:
    findings = list(audit_report.get("findings") or [])
    gaps = list(audit_report.get("gaps") or [])
    report_features = audit_report.get("features") or {}
    kg_enabled = kg_insights_enabled() and report_features.get("kg_insights", True) is not False
    kg_insights = list(audit_report.get("kg_insights") or []) if kg_enabled else []
    zzs_proposals = list(audit_report.get("zzs_proposals") or [])
    summary = dict(audit_report.get("summary") or {})
    document_type = str(audit_report.get("document_type") or "law_draft").strip()
    methodology_analysis = dict(audit_report.get("methodology_analysis") or {})

    total_findings = int(summary.get("total_findings", len(findings)))
    high_cnt = int(summary.get("high_severity", sum(1 for f in findings if f.get("severity") == "HIGH")))
    med_cnt = int(summary.get("medium_severity", sum(1 for f in findings if f.get("severity") == "MEDIUM")))
    low_cnt = int(summary.get("low_severity", sum(1 for f in findings if f.get("severity") == "LOW")))

    explicit_org = str(audit_report.get("org_name") or "").strip()
    if org_name and org_name != DEFAULT_ORG_NAME:
        resolved_org = org_name.strip()
    else:
        resolved_org = explicit_org or (org_name.strip() if org_name else "") or DEFAULT_ORG_NAME

    report_date = _format_mn_date(audit_report.get("report_date"))
    reg_no = str(audit_report.get("registration_no") or registration_no or "").strip()
    draft_title = str(audit_report.get("draft_title") or "Хуулийн төсөл").strip()
    filename = str(audit_report.get("filename") or "draft.docx").strip()
    disclaimer = str(audit_report.get("disclaimer") or PRELIMINARY_DISCLAIMER_MN).strip()
    if PRELIMINARY_DISCLAIMER_MN not in disclaimer:
        disclaimer = f"{PRELIMINARY_DISCLAIMER_MN}\n{disclaimer}".strip()

    kpi_rows = [
        ("Төслийн нийт зүйл, заалт", str(summary.get("total_draft_provisions", "-"))),
        ("Шинжилсэн заалтын хос", str(summary.get("candidate_pairs_evaluated", len(findings)))),
        ("Илэрсэн давхардал, зөрчил (нийт)", str(total_findings)),
        ("Өндөр / Дунд / Бага эрсдэл", f"{high_cnt} / {med_cnt} / {low_cnt}"),
        (
            "Төрлөөр (Давхардал / Бүрэн эрх / Зөрчил / Нэр томьёо)",
            (
                f"{summary.get('exact_duplicate', sum(1 for f in findings if f.get('overlap_type') == 'EXACT_DUPLICATE'))} / "
                f"{summary.get('mandate_overlap', sum(1 for f in findings if f.get('overlap_type') == 'MANDATE_OVERLAP'))} / "
                f"{summary.get('norm_contradiction', sum(1 for f in findings if f.get('overlap_type') == 'NORM_CONTRADICTION'))} / "
                f"{summary.get('term_conflict', sum(1 for f in findings if f.get('overlap_type') == 'TERM_CONFLICT'))}"
            ),
        ),
        ("Хууль зүйн хийдэл (Legal Gaps)", str(summary.get("gaps_detected", len(gaps)))),
        ("ЗЗС болон дагалдах хуулийн санал", str(summary.get("zzs_proposals_count", len(zzs_proposals)))),
    ]
    if kg_enabled:
        kpi_rows.insert(
            -1, ("Мэдлэгийн граф (KG) дүн шинжилгээ", str(summary.get("kg_insights_count", len(kg_insights))))
        )
    if methodology_analysis:
        doc_type_mn = "Захиргааны хэм хэмжээний дэд акт" if document_type == "subordinate_act" else "Хуулийн төсөл (УИХ)"
        kpi_rows.append(("Баримт бичгийн төрөл / 5-хэмжээст оноо", f"{doc_type_mn} / {methodology_analysis.get('matrix_score_pct', 0)}%"))

    return {
        "org_name": resolved_org,
        "report_date": report_date,
        "reg_no": reg_no,
        "draft_title": draft_title,
        "filename": filename,
        "disclaimer": disclaimer,
        "kpi_rows": kpi_rows,
        "findings": findings,
        "gaps": gaps,
        "kg_insights": kg_insights,
        "kg_enabled": kg_enabled,
        # Section numerals shift when the KG section (III) is omitted.
        "sec_zzs": "IV" if kg_enabled else "III",
        "sec_method": "V" if kg_enabled else "IV",
        "zzs_proposals": zzs_proposals,
        "document_type": document_type,
        "methodology_analysis": methodology_analysis,
    }


def _set_run_font_arial(run: Any, size_pt: int = 12, bold: bool = False, color: Optional[RGBColor] = None) -> None:
    run.font.name = "Arial"
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        r_fonts.set(qn(f"w:{attr}"), "Arial")


def _add_mn_paragraph(
    doc: Any,
    text: str = "",
    size_pt: int = 12,
    bold: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.LEFT,
    space_before: int = 0,
    space_after: int = 4,
    color: Optional[RGBColor] = None,
) -> Any:
    para = doc.add_paragraph()
    para.alignment = align
    pf = para.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if text:
        run = para.add_run(text)
        _set_run_font_arial(run, size_pt=size_pt, bold=bold, color=color)
    return para


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shading)


def _set_cell_borders(cell: Any, color_hex: str = "B45309", sz: str = "8") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
        f"</w:tcBorders>"
    )
    tc_pr.append(borders)


def _write_cell_text(
    cell: Any,
    label: str,
    value: str = "",
    size_pt: int = 11,
    bold_label: bool = True,
    fill_hex: Optional[str] = None,
    color: Optional[RGBColor] = None,
) -> None:
    cell.text = ""
    para = cell.paragraphs[0]
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_before = Pt(2)
    para.paragraph_format.space_after = Pt(2)
    if label:
        r_lbl = para.add_run(label)
        _set_run_font_arial(r_lbl, size_pt=size_pt, bold=bold_label, color=color)
    if value:
        r_val = para.add_run(value)
        _set_run_font_arial(r_val, size_pt=size_pt, bold=False, color=color)
    if fill_hex:
        _set_cell_shading(cell, fill_hex)


def generate_mns5140_docx(
    audit_report: dict[str, Any],
    org_name: str = DEFAULT_ORG_NAME,
    registration_no: str = "",
) -> bytes:
    """Generate an MNS 5140-2021 compliant official DOCX legislative audit report."""
    ctx = _extract_report_context(audit_report, org_name=org_name, registration_no=registration_no)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(20)
    section.bottom_margin = Mm(20)
    section.left_margin = Mm(30)
    section.right_margin = Mm(15)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Arial"
    normal_style.font.size = Pt(12)
    normal_style.paragraph_format.line_spacing = 1.5
    r_pr = normal_style.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        r_fonts.set(qn(f"w:{attr}"), "Arial")

    # Official MNS 5140-2021 Header
    _add_mn_paragraph(
        doc,
        ctx["org_name"].upper(),
        size_pt=12,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=4,
    )

    meta_tbl = doc.add_table(rows=1, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_tbl.autofit = False
    meta_tbl.columns[0].width = Mm(85)
    meta_tbl.columns[1].width = Mm(80)
    _write_cell_text(meta_tbl.cell(0, 0), ctx["report_date"], size_pt=11, bold_label=False)
    right_cell = meta_tbl.cell(0, 1)
    reg_text = f"Бүртгэлийн №: {ctx['reg_no']}" if ctx["reg_no"] else "Бүртгэлийн №: ____"
    _write_cell_text(right_cell, reg_text, size_pt=11, bold_label=True)
    right_cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT

    _add_mn_paragraph(
        doc,
        "ТӨСЛИЙН ХУУЛЬ ЗҮЙН ДАВХАРДАЛ, ЗӨРЧЛИЙН ДҮГНЭЛТ",
        size_pt=14,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=8,
        space_after=6,
    )
    _add_mn_paragraph(doc, f"Хяналт хийсэн төсөл: {ctx['draft_title']}", size_pt=12, bold=True, space_after=2)
    _add_mn_paragraph(doc, f"Эх баримт бичиг: {ctx['filename']}", size_pt=11, bold=False, space_after=6)

    # Prominent Preliminary-Analysis Disclaimer Box
    disc_tbl = doc.add_table(rows=1, cols=1)
    disc_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    disc_tbl.autofit = False
    disc_tbl.columns[0].width = Mm(CONTENT_WIDTH_MM)
    disc_cell = disc_tbl.cell(0, 0)
    _set_cell_borders(disc_cell, color_hex="B45309", sz="10")
    _write_cell_text(
        disc_cell,
        "УРЬДЧИЛСАН ШИНЖИЛГЭЭНИЙ АНХААРУУЛГА: ",
        ctx["disclaimer"],
        size_pt=11,
        bold_label=True,
        fill_hex="FEF3C7",
        color=RGBColor(0x78, 0x35, 0x0F),
    )

    # KPI Summary Table
    _add_mn_paragraph(
        doc,
        "ЕРӨНХИЙ ҮЗҮҮЛЭЛТ (KPI ХУРААНГУЙ)",
        size_pt=12,
        bold=True,
        space_before=10,
        space_after=4,
    )
    kpi_tbl = doc.add_table(rows=1, cols=2)
    kpi_tbl.style = "Table Grid"
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpi_tbl.autofit = False
    kpi_tbl.columns[0].width = Mm(105)
    kpi_tbl.columns[1].width = Mm(60)
    _write_cell_text(kpi_tbl.cell(0, 0), "Шалгуур үзүүлэлт", size_pt=11, bold_label=True, fill_hex="E2E8F0")
    _write_cell_text(kpi_tbl.cell(0, 1), "Утга / Тоо", size_pt=11, bold_label=True, fill_hex="E2E8F0")
    for k_label, k_val in ctx["kpi_rows"]:
        row_cells = kpi_tbl.add_row().cells
        _write_cell_text(row_cells[0], k_label, size_pt=11, bold_label=False)
        _write_cell_text(row_cells[1], k_val, size_pt=11, bold_label=True)

    # I. Overlap Findings
    _add_mn_paragraph(
        doc,
        "I. ХУУЛЬ ЗҮЙН ДАВХАРДАЛ, ЗӨРЧЛИЙН ДЭЛГЭРЭНГҮЙ ИЛРҮҮЛЭЛТ",
        size_pt=12,
        bold=True,
        space_before=12,
        space_after=4,
    )
    if not ctx["findings"]:
        _add_mn_paragraph(doc, "Давхардал, зөрчил илрээгүй болно.", size_pt=12)
    else:
        for idx, f in enumerate(ctx["findings"], start=1):
            sev = str(f.get("severity") or "MEDIUM")
            otype = str(f.get("overlap_type") or "OVERLAP")
            d_code = str(f.get("draft_provision_code") or "-")
            m_act = str(f.get("matched_act_title") or "-")
            m_code = str(f.get("matched_provision_code") or "-")
            url = _resolve_finding_url(f)

            crit_suffix = f" [{f.get('criterion_code')}]" if f.get("criterion_code") else ""
            _add_mn_paragraph(
                doc,
                f"{idx}. [{sev}] {otype}{crit_suffix} — Төслийн {d_code} ↔ {m_act} ({m_code})",
                size_pt=12,
                bold=True,
                space_before=6,
                space_after=2,
            )

            detail_tbl = doc.add_table(rows=6, cols=2)
            detail_tbl.style = "Table Grid"
            detail_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            detail_tbl.autofit = False
            detail_tbl.columns[0].width = Mm(45)
            detail_tbl.columns[1].width = Mm(120)

            rows_data = [
                ("Төслийн эх бичвэр (Verbatim)", str(f.get("draft_raw_text") or "-")),
                ("Хүчин төгөлдөр хуулийн эх бичвэр (Verbatim)", str(f.get("matched_raw_text") or "-")),
                ("Албан ёсны эх сурвалж (legalinfo.mn)", url),
                ("Зөрчигдөж буй заалт", str(f.get("violated_law_article") or f"{m_act} ({m_code})")),
                ("Хууль зүйн үндэслэл", str(f.get("legal_reasoning") or "-")),
                ("Санал болгож буй найруулга", str(f.get("suggested_draft_revision") or "-")),
            ]
            for r_idx, (lbl, val) in enumerate(rows_data):
                cells = detail_tbl.rows[r_idx].cells
                _write_cell_text(cells[0], lbl, size_pt=10, bold_label=True, fill_hex="F8FAFC")
                _write_cell_text(cells[1], val, size_pt=10, bold_label=False)

    # II. Legal Gaps
    _add_mn_paragraph(
        doc,
        "II. ХУУЛЬ ЗҮЙН ХИЙДЭЛ БА ДУТУУ ЗОХИЦУУЛАЛТ (LEGAL GAPS)",
        size_pt=12,
        bold=True,
        space_before=12,
        space_after=4,
    )
    if not ctx["gaps"]:
        _add_mn_paragraph(doc, "Зохицуулалтын дутуу хийдэл бүртгэгдээгүй болно.", size_pt=12)
    else:
        for idx, g in enumerate(ctx["gaps"], start=1):
            g_url = _resolve_finding_url(g, title_key="legal_basis")
            g_crit = f" ({g.get('criterion_code')})" if g.get("criterion_code") else ""
            _add_mn_paragraph(
                doc,
                f"{idx}. [{g.get('severity', 'MEDIUM')}] {g.get('gap_type', 'GAP')}{g_crit} — {g.get('title', '')}",
                size_pt=12,
                bold=True,
                space_before=4,
                space_after=2,
            )
            _add_mn_paragraph(doc, f"Тайлбар: {g.get('description', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Дутуу бүрдэл: {g.get('missing_element', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Хууль зүйн үндэслэл: {g.get('legal_basis', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Эх сурвалжийн текст (Verbatim): {g.get('verbatim_source_text', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Эх сурвалж: {g_url}", size_pt=11)
            _add_mn_paragraph(doc, f"Зөвлөмж: {g.get('recommendation', '-')}", size_pt=11)

    # III. KG Insights (feature-flagged)
    if ctx["kg_enabled"]:
        _add_mn_paragraph(
            doc,
            "III. МЭДЛЭГИЙН ГРАФЫН (KG) БҮРЭН ЭРХИЙН ОГТЛОЛЦОЛ БА НӨЛӨӨЛӨЛ",
            size_pt=12,
            bold=True,
            space_before=12,
            space_after=4,
        )
        if not ctx["kg_insights"]:
            _add_mn_paragraph(doc, "Мэдлэгийн графын нэмэлт огтлолцол илрээгүй болно.", size_pt=12)
        else:
            for idx, kg in enumerate(ctx["kg_insights"], start=1):
                urls = list(kg.get("source_urls") or [])
                primary_url = _resolve_finding_url(kg)
                if primary_url not in urls:
                    urls.insert(0, primary_url)
                _add_mn_paragraph(
                    doc,
                    f"{idx}. [{kg.get('severity', 'MEDIUM')}] {kg.get('insight_type', 'KG')} — "
                    f"{kg.get('agency_name', '')} ({kg.get('domain_label', '')})",
                    size_pt=12,
                    bold=True,
                    space_before=4,
                    space_after=2,
                )
                _add_mn_paragraph(
                    doc,
                    f"Оролцогч хуулиуд: {', '.join(kg.get('involved_laws') or []) or '-'}",
                    size_pt=11,
                )
                _add_mn_paragraph(doc, f"Замын дүн шинжилгээ: {kg.get('path_description', '-')}", size_pt=11)
                _add_mn_paragraph(doc, f"Эх бичвэр (Verbatim): {kg.get('verbatim_source_text', '-')}", size_pt=11)
                _add_mn_paragraph(doc, f"Эх сурвалж: {', '.join(urls)}", size_pt=11)
                _add_mn_paragraph(doc, f"Зөвлөмж: {kg.get('recommendation', '-')}", size_pt=11)

    # IV. ZZS / Companion Law Proposals
    _add_mn_paragraph(
        doc,
        f"{ctx['sec_zzs']}. ЗАРЧМЫН ЗӨРҮҮТЭЙ САНАЛ (ЗЗС) БОЛОН ДАГАЛДАХ ХУУЛИЙН САНАЛ",
        size_pt=12,
        bold=True,
        space_before=12,
        space_after=4,
    )
    if not ctx["zzs_proposals"]:
        _add_mn_paragraph(doc, "Зарчмын зөрүүтэй санал боловсруулах шаардлага үүсээгүй болно.", size_pt=12)
    else:
        for idx, z in enumerate(ctx["zzs_proposals"], start=1):
            z_url = _resolve_finding_url(z, title_key="target_law_title")
            _add_mn_paragraph(
                doc,
                f"{idx}. [{z.get('proposal_type', 'DRAFT_ZZS')}] {z.get('target_law_title', '')} "
                f"({z.get('target_article_code', '-')})",
                size_pt=12,
                bold=True,
                space_before=4,
                space_after=2,
            )
            _add_mn_paragraph(
                doc,
                f"Хүчин төгөлдөр эх бичвэр (Verbatim): {z.get('verbatim_active_text') or z.get('verbatim_source_text') or '-'}",
                size_pt=11,
            )
            _add_mn_paragraph(doc, f"Төслийн давхардах хэсэг: {z.get('draft_conflict_excerpt', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Саналын томьёолол: {z.get('amendment_wording', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Үндэслэл: {z.get('legal_justification', '-')}", size_pt=11)
            _add_mn_paragraph(doc, f"Эх сурвалж: {z_url}", size_pt=11)

    # V. 5-Dimension Matrix, 7.3.6 Prohibition-Sanction Mapping & Delegated Acts
    method = ctx.get("methodology_analysis") or {}
    matrix_5d = list(method.get("matrix_5d") or [])
    matrix_736 = list(method.get("prohibition_sanction_matrix") or [])
    delegated_acts = list(method.get("delegated_acts") or [])
    sub_check = dict(method.get("subordinate_act_check") or {})
    if matrix_5d or matrix_736 or delegated_acts:
        _add_mn_paragraph(
            doc,
            f"{ctx['sec_method']}. АРГА ЗҮЙН 5-ХЭМЖЭЭСТ МАТРИЦ, 7.3.6 ТУЛГАЛТ БА ДЭД АКТЫН БҮРТГЭЛ",
            size_pt=12,
            bold=True,
            space_before=12,
            space_after=4,
        )
        _add_mn_paragraph(
            doc,
            f"Аргачлалын хувилбар: {method.get('methodology_version', 'v2.1')} | 5-хэмжээст оноо: {method.get('matrix_score_pct', 0)}%",
            size_pt=11,
            bold=True,
            space_after=4,
        )
        if sub_check.get("is_subordinate_act"):
            _add_mn_paragraph(
                doc,
                f"Дэд актын шалгалт (ЗЕХ 40.2.3/40.3): {sub_check.get('notes', '')}",
                size_pt=11,
                space_after=4,
            )

        if matrix_5d:
            _add_mn_paragraph(doc, "5.1. Таван хэмжээст агуулгын үнэлгээний матриц (ХЗДХС-84 / 3.1.3.б)", size_pt=11, bold=True)
            m_tbl = doc.add_table(rows=1, cols=4)
            m_tbl.style = "Table Grid"
            m_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            m_tbl.autofit = False
            m_widths = [Mm(52), Mm(38), Mm(25), Mm(50)]
            for idx_c, w in enumerate(m_widths):
                m_tbl.columns[idx_c].width = w
            headers_m = ("Хэмжээс / Шалгуур", "Түвшин", "Заалтууд", "Дүгнэлт")
            for idx_c, hdr in enumerate(headers_m):
                _write_cell_text(m_tbl.cell(0, idx_c), hdr, size_pt=10, bold_label=True, fill_hex="E2E8F0")
            for row in matrix_5d:
                rc = m_tbl.add_row().cells
                _write_cell_text(rc[0], f"{row.get('name_mn', '')}\n({row.get('criterion_code', '')})", size_pt=10, bold_label=True)
                _write_cell_text(rc[1], str(row.get("coverage_level_mn") or "-"), size_pt=10, bold_label=False)
                _write_cell_text(rc[2], ", ".join(row.get("matched_provisions") or []) or "-", size_pt=10, bold_label=False)
                _write_cell_text(rc[3], str(row.get("notes") or "-"), size_pt=10, bold_label=False)

        if matrix_736:
            _add_mn_paragraph(doc, "5.2. Хориглолт, үүрэг ба хариуцлагын 1:1 тулгалт (ХЗДХС-84 / 7.3.6)", size_pt=11, bold=True, space_before=6)
            p_tbl = doc.add_table(rows=1, cols=4)
            p_tbl.style = "Table Grid"
            p_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            p_tbl.autofit = False
            for idx_c, w in enumerate([Mm(25), Mm(35), Mm(30), Mm(75)]):
                p_tbl.columns[idx_c].width = w
            for idx_c, hdr in enumerate(("Заалт", "Төрөл", "Хариуцлага", "Үр дүн / Эх бичвэр")):
                _write_cell_text(p_tbl.cell(0, idx_c), hdr, size_pt=10, bold_label=True, fill_hex="E2E8F0")
            for row in matrix_736[:25]:
                rc = p_tbl.add_row().cells
                _write_cell_text(rc[0], str(row.get("provision_code") or "-"), size_pt=10, bold_label=True)
                _write_cell_text(rc[1], str(row.get("obligation_type") or "-"), size_pt=10, bold_label=False)
                _write_cell_text(rc[2], str(row.get("linked_sanction_code") or "Байхгүй"), size_pt=10, bold_label=False)
                _write_cell_text(rc[3], f"[{row.get('mapping_status')}] {row.get('clause_excerpt', '')}", size_pt=10, bold_label=False)

        if delegated_acts:
            _add_mn_paragraph(doc, "5.3. Эрх шилжүүлсэн дэд актын бүртгэл", size_pt=11, bold=True, space_before=6)
            d_tbl = doc.add_table(rows=1, cols=4)
            d_tbl.style = "Table Grid"
            d_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            d_tbl.autofit = False
            for idx_c, w in enumerate([Mm(25), Mm(30), Mm(45), Mm(65)]):
                d_tbl.columns[idx_c].width = w
            for idx_c, hdr in enumerate(("Заалт", "Актын төрөл", "Батлах этгээд", "Заалтын утга")):
                _write_cell_text(d_tbl.cell(0, idx_c), hdr, size_pt=10, bold_label=True, fill_hex="E2E8F0")
            for row in delegated_acts[:25]:
                rc = d_tbl.add_row().cells
                _write_cell_text(rc[0], str(row.get("provision_code") or "-"), size_pt=10, bold_label=True)
                _write_cell_text(rc[1], str(row.get("act_kind") or "-"), size_pt=10, bold_label=False)
                _write_cell_text(rc[2], str(row.get("delegated_authority") or "-"), size_pt=10, bold_label=False)
                _write_cell_text(rc[3], str(row.get("clause_excerpt") or "-"), size_pt=10, bold_label=False)

    # Closing disclaimer reminder
    _add_mn_paragraph(doc, ctx["disclaimer"], size_pt=10, bold=True, space_before=10, space_after=2)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _ensure_cyrillic_pdf_fonts() -> tuple[str, str]:
    """Locate and register Unicode Cyrillic TTF fonts for ReportLab."""
    global _REGISTERED_PDF_FONTS
    if _REGISTERED_PDF_FONTS is not None:
        return _REGISTERED_PDF_FONTS

    reg_path = next((p for p in REGULAR_FONT_CANDIDATES if os.path.isfile(p)), None)
    if reg_path is None:
        raise RuntimeError(
            "Unicode Cyrillic TTF font not found on system. Checked: " + ", ".join(REGULAR_FONT_CANDIDATES)
        )

    bold_path = next((p for p in BOLD_FONT_CANDIDATES if os.path.isfile(p)), reg_path)

    reg_name = "MNCyrillic"
    bold_name = "MNCyrillicBold"

    if reg_name not in pdfmetrics.getRegisteredFontNames():
        if reg_path.lower().endswith(".ttc"):
            pdfmetrics.registerFont(TTFont(reg_name, reg_path, subfontIndex=0))
        else:
            pdfmetrics.registerFont(TTFont(reg_name, reg_path))

    if bold_name not in pdfmetrics.getRegisteredFontNames():
        if bold_path.lower().endswith(".ttc"):
            pdfmetrics.registerFont(TTFont(bold_name, bold_path, subfontIndex=0))
        else:
            pdfmetrics.registerFont(TTFont(bold_name, bold_path))

    pdfmetrics.registerFontFamily(
        "MNCyrillic",
        normal="MNCyrillic",
        bold="MNCyrillicBold",
        italic="MNCyrillic",
        boldItalic="MNCyrillicBold",
    )

    _REGISTERED_PDF_FONTS = (reg_name, bold_name)
    return _REGISTERED_PDF_FONTS


def _esc(val: Any) -> str:
    return escape(str(val if val is not None else ""))


def generate_mns5140_pdf(
    audit_report: dict[str, Any],
    org_name: str = DEFAULT_ORG_NAME,
    registration_no: str = "",
) -> bytes:
    """Generate a Unicode-Cyrillic ReportLab PDF compliant with MNS 5140-2021."""
    ctx = _extract_report_context(audit_report, org_name=org_name, registration_no=registration_no)
    font_reg, font_bold = _ensure_cyrillic_pdf_fonts()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        leftMargin=30 * mm,
        rightMargin=15 * mm,
        title=f"MNS 5140-2021 Дүгнэлт — {ctx['draft_title']}",
    )

    style_org = ParagraphStyle(
        "MNOrg",
        fontName=font_bold,
        fontSize=12,
        leading=18,
        alignment=TA_CENTER,
        spaceAfter=4,
    )
    style_title = ParagraphStyle(
        "MNTitle",
        fontName=font_bold,
        fontSize=13,
        leading=19.5,
        alignment=TA_CENTER,
        spaceBefore=6,
        spaceAfter=6,
    )
    style_h2 = ParagraphStyle(
        "MNH2",
        fontName=font_bold,
        fontSize=11.5,
        leading=17,
        alignment=TA_LEFT,
        spaceBefore=10,
        spaceAfter=4,
    )
    style_body = ParagraphStyle(
        "MNBody",
        fontName=font_reg,
        fontSize=10.5,
        leading=15.5,
        alignment=TA_JUSTIFY,
        spaceAfter=3,
    )
    style_small = ParagraphStyle(
        "MNSmall",
        fontName=font_reg,
        fontSize=9.5,
        leading=14,
        alignment=TA_LEFT,
        spaceAfter=2,
    )
    style_disc = ParagraphStyle(
        "MNDisc",
        fontName=font_bold,
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#78350F"),
        alignment=TA_LEFT,
    )

    story: list[Any] = [
        Paragraph(_esc(ctx["org_name"].upper()), style_org),
    ]

    reg_html = f"<b>Бүртгэлийн №:</b> {_esc(ctx['reg_no'])}" if ctx["reg_no"] else "<b>Бүртгэлийн №:</b> ____"
    meta_tbl = Table(
        [
            [
                Paragraph(_esc(ctx["report_date"]), style_small),
                Paragraph(reg_html, style_small),
            ]
        ],
        colWidths=[85 * mm, 80 * mm],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Paragraph("ТӨСЛИЙН ХУУЛЬ ЗҮЙН ДАВХАРДАЛ, ЗӨРЧЛИЙН ДҮГНЭЛТ", style_title))
    story.append(Paragraph(f"<b>Хяналт хийсэн төсөл:</b> {_esc(ctx['draft_title'])}", style_body))
    story.append(Paragraph(f"<b>Эх баримт бичиг:</b> {_esc(ctx['filename'])}", style_body))
    story.append(Spacer(1, 4 * mm))

    # Prominent Disclaimer Box
    disc_tbl = Table(
        [[Paragraph(f"УРЬДЧИЛСАН ШИНЖИЛГЭЭНИЙ АНХААРУУЛГА: {_esc(ctx['disclaimer'])}", style_disc)]],
        colWidths=[CONTENT_WIDTH_MM * mm],
    )
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#B45309")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disc_tbl)
    story.append(Spacer(1, 4 * mm))

    # KPI Summary Table
    story.append(Paragraph("ЕРӨНХИЙ ҮЗҮҮЛЭЛТ (KPI ХУРААНГУЙ)", style_h2))
    kpi_data = [
        [
            Paragraph("<b>Шалгуур үзүүлэлт</b>", style_small),
            Paragraph("<b>Утга / Тоо</b>", style_small),
        ]
    ]
    for k_lbl, k_val in ctx["kpi_rows"]:
        kpi_data.append(
            [
                Paragraph(_esc(k_lbl), style_small),
                Paragraph(f"<b>{_esc(k_val)}</b>", style_small),
            ]
        )
    kpi_tbl = Table(kpi_data, colWidths=[105 * mm, 60 * mm])
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94A3B8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(kpi_tbl)

    # I. Findings
    story.append(Paragraph("I. ХУУЛЬ ЗҮЙН ДАВХАРДАЛ, ЗӨРЧЛИЙН ДЭЛГЭРЭНГҮЙ ИЛРҮҮЛЭЛТ", style_h2))
    if not ctx["findings"]:
        story.append(Paragraph("Давхардал, зөрчил илрээгүй болно.", style_body))
    else:
        for idx, f in enumerate(ctx["findings"], start=1):
            sev = f.get("severity") or "MEDIUM"
            otype = f.get("overlap_type") or "OVERLAP"
            d_code = f.get("draft_provision_code") or "-"
            m_act = f.get("matched_act_title") or "-"
            m_code = f.get("matched_provision_code") or "-"
            url = _resolve_finding_url(f)

            crit_suffix = f" [{_esc(f.get('criterion_code'))}]" if f.get("criterion_code") else ""
            story.append(
                Paragraph(
                    f"<b>{idx}. [{_esc(sev)}] {_esc(otype)}{crit_suffix} — Төслийн {_esc(d_code)} ↔ {_esc(m_act)} ({_esc(m_code)})</b>",
                    style_body,
                )
            )
            f_rows = [
                [Paragraph("<b>Төслийн эх бичвэр (Verbatim)</b>", style_small), Paragraph(_esc(f.get("draft_raw_text") or "-"), style_small)],
                [Paragraph("<b>Хүчин төгөлдөр эх бичвэр (Verbatim)</b>", style_small), Paragraph(_esc(f.get("matched_raw_text") or "-"), style_small)],
                [Paragraph("<b>Эх сурвалж (legalinfo.mn)</b>", style_small), Paragraph(_esc(url), style_small)],
                [Paragraph("<b>Зөрчигдөж буй заалт</b>", style_small), Paragraph(_esc(f.get("violated_law_article") or "-"), style_small)],
                [Paragraph("<b>Хууль зүйн үндэслэл</b>", style_small), Paragraph(_esc(f.get("legal_reasoning") or "-"), style_small)],
                [Paragraph("<b>Санал болгож буй найруулга</b>", style_small), Paragraph(_esc(f.get("suggested_draft_revision") or "-"), style_small)],
            ]
            f_tbl = Table(f_rows, colWidths=[48 * mm, 117 * mm])
            f_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(f_tbl)
            story.append(Spacer(1, 3 * mm))

    # II. Legal Gaps
    story.append(Paragraph("II. ХУУЛЬ ЗҮЙН ХИЙДЭЛ БА ДУТУУ ЗОХИЦУУЛАЛТ (LEGAL GAPS)", style_h2))
    if not ctx["gaps"]:
        story.append(Paragraph("Зохицуулалтын дутуу хийдэл бүртгэгдээгүй болно.", style_body))
    else:
        for idx, g in enumerate(ctx["gaps"], start=1):
            g_url = _resolve_finding_url(g, title_key="legal_basis")
            g_crit = f" ({_esc(g.get('criterion_code'))})" if g.get("criterion_code") else ""
            story.append(
                Paragraph(
                    f"<b>{idx}. [{_esc(g.get('severity', 'MEDIUM'))}] {_esc(g.get('gap_type', 'GAP'))}{g_crit} — {_esc(g.get('title', ''))}</b>",
                    style_body,
                )
            )
            story.append(Paragraph(f"<b>Тайлбар:</b> {_esc(g.get('description', '-'))}", style_small))
            story.append(Paragraph(f"<b>Дутуу бүрдэл:</b> {_esc(g.get('missing_element', '-'))}", style_small))
            story.append(Paragraph(f"<b>Хууль зүйн үндэслэл:</b> {_esc(g.get('legal_basis', '-'))}", style_small))
            story.append(Paragraph(f"<b>Эх сурвалжийн текст (Verbatim):</b> {_esc(g.get('verbatim_source_text', '-'))}", style_small))
            story.append(Paragraph(f"<b>Эх сурвалж:</b> {_esc(g_url)}", style_small))
            story.append(Paragraph(f"<b>Зөвлөмж:</b> {_esc(g.get('recommendation', '-'))}", style_small))

    # III. KG Insights (feature-flagged)
    if ctx["kg_enabled"]:
        story.append(Paragraph("III. МЭДЛЭГИЙН ГРАФЫН (KG) БҮРЭН ЭРХИЙН ОГТЛОЛЦОЛ БА НӨЛӨӨЛӨЛ", style_h2))
        if not ctx["kg_insights"]:
            story.append(Paragraph("Мэдлэгийн графын нэмэлт огтлолцол илрээгүй болно.", style_body))
        else:
            for idx, kg in enumerate(ctx["kg_insights"], start=1):
                urls = list(kg.get("source_urls") or [])
                primary_url = _resolve_finding_url(kg)
                if primary_url not in urls:
                    urls.insert(0, primary_url)
                story.append(
                    Paragraph(
                        f"<b>{idx}. [{_esc(kg.get('severity', 'MEDIUM'))}] {_esc(kg.get('insight_type', 'KG'))} — "
                        f"{_esc(kg.get('agency_name', ''))} ({_esc(kg.get('domain_label', ''))})</b>",
                        style_body,
                    )
                )
                story.append(Paragraph(f"<b>Оролцогч хуулиуд:</b> {_esc(', '.join(kg.get('involved_laws') or []) or '-')}", style_small))
                story.append(Paragraph(f"<b>Замын дүн шинжилгээ:</b> {_esc(kg.get('path_description', '-'))}", style_small))
                story.append(Paragraph(f"<b>Эх бичвэр (Verbatim):</b> {_esc(kg.get('verbatim_source_text', '-'))}", style_small))
                story.append(Paragraph(f"<b>Эх сурвалж:</b> {_esc(', '.join(urls))}", style_small))
                story.append(Paragraph(f"<b>Зөвлөмж:</b> {_esc(kg.get('recommendation', '-'))}", style_small))

    # IV. ZZS / Companion Law Proposals
    story.append(Paragraph(f"{ctx['sec_zzs']}. ЗАРЧМЫН ЗӨРҮҮТЭЙ САНАЛ (ЗЗС) БОЛОН ДАГАЛДАХ ХУУЛИЙН САНАЛ", style_h2))
    if not ctx["zzs_proposals"]:
        story.append(Paragraph("Зарчмын зөрүүтэй санал боловсруулах шаардлага үүсээгүй болно.", style_body))
    else:
        for idx, z in enumerate(ctx["zzs_proposals"], start=1):
            z_url = _resolve_finding_url(z, title_key="target_law_title")
            story.append(
                Paragraph(
                    f"<b>{idx}. [{_esc(z.get('proposal_type', 'DRAFT_ZZS'))}] {_esc(z.get('target_law_title', ''))} "
                    f"({_esc(z.get('target_article_code', '-'))})</b>",
                    style_body,
                )
            )
            verbatim_active = z.get("verbatim_active_text") or z.get("verbatim_source_text") or "-"
            story.append(Paragraph(f"<b>Хүчин төгөлдөр эх бичвэр (Verbatim):</b> {_esc(verbatim_active)}", style_small))
            story.append(Paragraph(f"<b>Төслийн давхардах хэсэг:</b> {_esc(z.get('draft_conflict_excerpt', '-'))}", style_small))
            story.append(Paragraph(f"<b>Саналын томьёолол:</b> {_esc(z.get('amendment_wording', '-'))}", style_small))
            story.append(Paragraph(f"<b>Үндэслэл:</b> {_esc(z.get('legal_justification', '-'))}", style_small))
            story.append(Paragraph(f"<b>Эх сурвалж:</b> {_esc(z_url)}", style_small))

    # V. Methodology Matrix & 7.3.6
    method = ctx.get("methodology_analysis") or {}
    matrix_5d = list(method.get("matrix_5d") or [])
    matrix_736 = list(method.get("prohibition_sanction_matrix") or [])
    delegated_acts = list(method.get("delegated_acts") or [])
    sub_check = dict(method.get("subordinate_act_check") or {})
    if matrix_5d or matrix_736 or delegated_acts:
        story.append(Paragraph(f"{ctx['sec_method']}. АРГА ЗҮЙН 5-ХЭМЖЭЭСТ МАТРИЦ, 7.3.6 ТУЛГАЛТ БА ДЭД АКТЫН БҮРТГЭЛ", style_h2))
        story.append(
            Paragraph(
                f"<b>Аргачлал:</b> {_esc(method.get('methodology_version', 'v2.1'))} | "
                f"<b>5-хэмжээст оноо:</b> {_esc(method.get('matrix_score_pct', 0))}%",
                style_small,
            )
        )
        if sub_check.get("is_subordinate_act"):
            story.append(Paragraph(f"<b>Дэд актын шалгалт (ЗЕХ 40.2.3/40.3):</b> {_esc(sub_check.get('notes', ''))}", style_small))

        if matrix_5d:
            m_data = [[
                Paragraph("<b>Хэмжээс</b>", style_small),
                Paragraph("<b>Үнэлгээ</b>", style_small),
                Paragraph("<b>Заалтууд</b>", style_small),
                Paragraph("<b>Дүгнэлт</b>", style_small),
            ]]
            for row in matrix_5d:
                m_data.append([
                    Paragraph(f"{_esc(row.get('name_mn', ''))}<br/><i>{_esc(row.get('criterion_code', ''))}</i>", style_small),
                    Paragraph(f"<b>{_esc(row.get('coverage_level_mn', '-'))}</b>", style_small),
                    Paragraph(_esc(", ".join(row.get("matched_provisions") or []) or "-"), style_small),
                    Paragraph(_esc(row.get("notes") or "-"), style_small),
                ])
            m_pdf_tbl = Table(m_data, colWidths=[50 * mm, 38 * mm, 27 * mm, 50 * mm])
            m_pdf_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94A3B8")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(Spacer(1, 2 * mm))
            story.append(m_pdf_tbl)

        if matrix_736:
            story.append(Spacer(1, 3 * mm))
            story.append(Paragraph("<b>5.2. Хориглолт/үүрэг ↔ Хариуцлагын 1:1 тулгалт (ХЗДХС-84 / 7.3.6)</b>", style_small))
            p_data = [[
                Paragraph("<b>Заалт</b>", style_small),
                Paragraph("<b>Төрөл</b>", style_small),
                Paragraph("<b>Хариуцлага</b>", style_small),
                Paragraph("<b>Төлөв ба утга</b>", style_small),
            ]]
            for row in matrix_736[:25]:
                p_data.append([
                    Paragraph(_esc(row.get("provision_code") or "-"), style_small),
                    Paragraph(_esc(row.get("obligation_type") or "-"), style_small),
                    Paragraph(_esc(row.get("linked_sanction_code") or "Байхгүй"), style_small),
                    Paragraph(_esc(f"[{row.get('mapping_status')}] {row.get('clause_excerpt', '')}"), style_small),
                ])
            p_pdf_tbl = Table(p_data, colWidths=[22 * mm, 32 * mm, 28 * mm, 83 * mm])
            p_pdf_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94A3B8")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(p_pdf_tbl)

        if delegated_acts:
            story.append(Spacer(1, 3 * mm))
            story.append(Paragraph("<b>5.3. Эрх шилжүүлсэн дэд актын бүртгэл</b>", style_small))
            d_data = [[
                Paragraph("<b>Заалт</b>", style_small),
                Paragraph("<b>Төрөл</b>", style_small),
                Paragraph("<b>Батлах этгээд</b>", style_small),
                Paragraph("<b>Утга</b>", style_small),
            ]]
            for row in delegated_acts[:25]:
                d_data.append([
                    Paragraph(_esc(row.get("provision_code") or "-"), style_small),
                    Paragraph(_esc(row.get("act_kind") or "-"), style_small),
                    Paragraph(_esc(row.get("delegated_authority") or "-"), style_small),
                    Paragraph(_esc(row.get("clause_excerpt") or "-"), style_small),
                ])
            d_pdf_tbl = Table(d_data, colWidths=[22 * mm, 28 * mm, 45 * mm, 70 * mm])
            d_pdf_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94A3B8")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(d_pdf_tbl)

    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(_esc(ctx["disclaimer"]), style_disc))

    doc.build(story)
    return buf.getvalue()
