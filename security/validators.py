"""Strict upload validation for DOCX and PDF legal documents (magic bytes, zip-bomb, anti-XXE)."""

from __future__ import annotations

import io
import logging
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from lxml import etree
from pypdf import PdfReader

logger = logging.getLogger(__name__)

MAX_ZIP_ENTRIES = 500
MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_COMPRESSION_RATIO = 100.0

DOCX_MAGIC = b"PK\x03\x04"
PDF_MAGIC = b"%PDF-"
XXE_FORBIDDEN_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)

# OCR fallback for scanned (image-only) PDF pages
OCR_MIN_TEXT_CHARS = 20  # pages with fewer non-space chars than this are OCR'd
OCR_DPI = 300
OCR_PREFERRED_LANGS = ("mon", "rus", "eng")
OCR_PAGE_TIMEOUT_SECONDS = 120
DEFAULT_PDF_OCR_MAX_PAGES = 60


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails security or format validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def _safe_xml_parser() -> etree.XMLParser:
    """Create a hardened lxml XMLParser with XXE, DTD, network, and huge_tree disabled."""
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        dtd_validation=False,
        load_dtd=False,
        huge_tree=False,
    )


def _validate_docx_bytes(content: bytes) -> None:
    if not content.startswith(DOCX_MAGIC):
        raise DocumentValidationError(
            "DOCX файлын magic bytes (PK\\x03\\x04) буруу байна.",
            status_code=415,
        )

    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(content), "r")
    except zipfile.BadZipFile as exc:
        raise DocumentValidationError(f"DOCX ZIP бүтэц гэмтэлтэй байна: {exc}", status_code=400) from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        if not infos:
            raise DocumentValidationError("DOCX архив хоосон байна.", status_code=400)
        if len(infos) > MAX_ZIP_ENTRIES:
            raise DocumentValidationError(
                f"DOCX архив дахь файлын тоо ({len(infos)}) зөвшөөрөгдөх хязгаар ({MAX_ZIP_ENTRIES})-аас хэтэрлээ.",
                status_code=400,
            )

        total_uncompressed = 0
        total_compressed = 0
        names: set[str] = set()

        for info in infos:
            # Guard against zip slip / path traversal
            posix_parts = PurePosixPath(info.filename).parts
            if ".." in posix_parts or info.filename.startswith("/"):
                raise DocumentValidationError(
                    f"DOCX архив дотор аюултай файлын зам илэрлээ: {info.filename}",
                    status_code=400,
                )
            names.add(info.filename)
            total_uncompressed += max(0, int(info.file_size))
            total_compressed += max(0, int(info.compress_size))

            if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                raise DocumentValidationError(
                    "DOCX задалсан нийт хэмжээ 50MB хязгаараас хэтэрлээ (ZIP bomb эрсдэл).",
                    status_code=413,
                )

            if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_COMPRESSION_RATIO:
                raise DocumentValidationError(
                    f"DOCX дотор сэжигтэй шахалтын харьцаа илэрлээ ({info.filename}).",
                    status_code=413,
                )

        effective_compressed = max(total_compressed, len(content), 1)
        if (total_uncompressed / effective_compressed) > MAX_COMPRESSION_RATIO:
            raise DocumentValidationError(
                "DOCX файлын нийт шахалтын харьцаа зөвшөөрөгдөх хязгаараас хэтэрлээ (ZIP bomb эрсдэл).",
                status_code=413,
            )

        if "word/document.xml" not in names:
            raise DocumentValidationError(
                "Хүчинтэй DOCX баримт биш байна (word/document.xml олдсонгүй).",
                status_code=400,
            )

        parser = _safe_xml_parser()
        for info in infos:
            lower_name = info.filename.lower()
            if not (lower_name.endswith(".xml") or lower_name.endswith(".rels")):
                continue
            try:
                raw_xml = zf.read(info)
            except Exception as exc:
                raise DocumentValidationError(
                    f"DOCX доторх {info.filename} файлыг уншиж чадсангүй: {exc}",
                    status_code=400,
                ) from exc

            if XXE_FORBIDDEN_RE.search(raw_xml):
                raise DocumentValidationError(
                    f"Аюултай XML бүтэц (DOCTYPE/ENTITY - XXE) илэрлээ: {info.filename}",
                    status_code=400,
                )

            try:
                etree.fromstring(raw_xml, parser=parser)
            except etree.XMLSyntaxError as exc:
                raise DocumentValidationError(
                    f"DOCX доторх XML бүтэц буруу байна ({info.filename}): {exc}",
                    status_code=400,
                ) from exc


def _validate_pdf_bytes(content: bytes) -> PdfReader:
    if not content.startswith(PDF_MAGIC):
        raise DocumentValidationError(
            "PDF файлын magic bytes (%PDF-) буруу байна.",
            status_code=415,
        )
    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
        num_pages = len(reader.pages)
    except Exception as exc:
        raise DocumentValidationError(f"PDF файлыг уншиж чадсангүй: {exc}", status_code=400) from exc

    if num_pages < 1:
        raise DocumentValidationError("PDF баримт бичигт хуудас олдсонгүй.", status_code=400)
    return reader


def validate_uploaded_document(
    content: bytes,
    filename: str,
    max_bytes: int = 10 * 1024 * 1024,
) -> Literal["docx", "pdf"]:
    """Validate uploaded .docx or .pdf bytes (size, magic bytes, zip-bomb, XXE, PDF structure)."""
    if not content:
        raise DocumentValidationError("Хоосон файл илгээх боломжгүй.", status_code=400)

    if len(content) > max_bytes:
        raise DocumentValidationError(
            f"Файлын хэмжээ ({len(content)} байт) зөвшөөрөгдөх дээд хязгаар ({max_bytes} байт)-аас хэтэрлээ.",
            status_code=413,
        )

    ext = Path(filename or "").suffix.lower()
    if ext == ".docx":
        _validate_docx_bytes(content)
        return "docx"
    if ext == ".pdf":
        _validate_pdf_bytes(content)
        return "pdf"

    raise DocumentValidationError(
        f"Дэмжигдээгүй файлын формат ({ext or 'тодорхойгүй'}). Зөвхөн .docx болон .pdf файл зөвшөөрнө.",
        status_code=415,
    )


def extract_pdf_text(
    content: bytes,
    filename: str = "document.pdf",
    max_bytes: int = 10 * 1024 * 1024,
) -> str:
    """Validate a PDF upload and extract cleaned page text using pypdf, with OCR fallback for scanned pages."""
    doc_kind = validate_uploaded_document(content, filename=filename, max_bytes=max_bytes)
    if doc_kind != "pdf":
        raise DocumentValidationError("PDF файл шаардлагатай.", status_code=415)

    reader = _validate_pdf_bytes(content)
    page_texts: list[str] = []
    for page in reader.pages:
        raw_text = page.extract_text() or ""
        page_texts.append(_clean_page_text(raw_text))

    if _pdf_ocr_enabled():
        candidates = [i for i, text in enumerate(page_texts) if _non_space_len(text) < OCR_MIN_TEXT_CHARS]
        max_pages = _pdf_ocr_max_pages()
        if len(candidates) > max_pages:
            logger.warning(
                "PDF OCR: %d pages lack a text layer; only the first %d are OCR'd (PDF_OCR_MAX_PAGES).",
                len(candidates),
                max_pages,
            )
            candidates = candidates[:max_pages]
        if candidates:
            ocr_texts = _ocr_pdf_pages(content, candidates)
            for idx, ocr_raw in ocr_texts.items():
                ocr_clean = _clean_page_text(ocr_raw)
                if _non_space_len(ocr_clean) > _non_space_len(page_texts[idx]):
                    page_texts[idx] = ocr_clean

    return "\n\n".join(text for text in page_texts if text)


OCR_ESTIMATED_SECONDS_PER_PAGE = 4


def inspect_pdf_text_layer(
    content: bytes,
    filename: str = "document.pdf",
    max_bytes: int = 10 * 1024 * 1024,
) -> dict[str, Any]:
    """Count PDF pages and how many would be OCR'd by extract_pdf_text (pypdf only, no OCR is run)."""
    doc_kind = validate_uploaded_document(content, filename=filename, max_bytes=max_bytes)
    if doc_kind != "pdf":
        raise DocumentValidationError("PDF файл шаардлагатай.", status_code=415)

    reader = _validate_pdf_bytes(content)
    pages = len(reader.pages)
    ocr_enabled = _pdf_ocr_enabled()
    ocr_pages = 0
    if ocr_enabled:
        candidates = sum(
            1 for page in reader.pages if _non_space_len(_clean_page_text(page.extract_text() or "")) < OCR_MIN_TEXT_CHARS
        )
        ocr_pages = min(candidates, _pdf_ocr_max_pages())
    return {
        "pages": pages,
        "ocr_pages": ocr_pages,
        "ocr_enabled": ocr_enabled,
        "estimated_seconds": ocr_pages * OCR_ESTIMATED_SECONDS_PER_PAGE,
    }


def _clean_page_text(raw_text: str) -> str:
    return re.sub(r"[ \t]+", " ", raw_text).strip()


def _non_space_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _pdf_ocr_enabled() -> bool:
    return os.getenv("PDF_OCR_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


def _pdf_ocr_max_pages() -> int:
    raw = os.getenv("PDF_OCR_MAX_PAGES", "").strip()
    if not raw:
        return DEFAULT_PDF_OCR_MAX_PAGES
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid PDF_OCR_MAX_PAGES=%r; using default %d.", raw, DEFAULT_PDF_OCR_MAX_PAGES)
        return DEFAULT_PDF_OCR_MAX_PAGES


def _ocr_pdf_pages(content: bytes, page_indexes: list[int]) -> dict[int, str]:
    """OCR the given 0-based PDF pages with PyMuPDF + Tesseract; returns {} if OCR is unavailable."""
    try:
        import pymupdf
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        logger.warning("PDF OCR unavailable (pymupdf/pytesseract/Pillow not installed): %s", exc)
        return {}

    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # TesseractNotFoundError, broken install, etc.
        logger.warning("PDF OCR unavailable (tesseract binary not usable): %s", exc)
        return {}
    langs = [lang for lang in OCR_PREFERRED_LANGS if lang in installed]
    if not langs:
        logger.warning("PDF OCR unavailable: none of %s tesseract languages installed.", "+".join(OCR_PREFERRED_LANGS))
        return {}
    if "mon" not in langs:
        logger.warning("PDF OCR: tesseract 'mon' language missing; falling back to %s.", "+".join(langs))
    lang = "+".join(langs)

    results: dict[int, str] = {}
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        logger.warning("PDF OCR: PyMuPDF could not open the document: %s", exc)
        return {}
    with doc:
        for idx in page_indexes:
            if idx < 0 or idx >= doc.page_count:
                continue
            try:
                pix = doc[idx].get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY, alpha=False)
                image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                results[idx] = pytesseract.image_to_string(image, lang=lang, timeout=OCR_PAGE_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.warning("PDF OCR failed on page %d: %s", idx + 1, exc)
    return results
