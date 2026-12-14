"""Strict upload validation for DOCX and PDF legal documents (magic bytes, zip-bomb, anti-XXE)."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Literal

from lxml import etree
from pypdf import PdfReader

MAX_ZIP_ENTRIES = 500
MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_COMPRESSION_RATIO = 100.0

DOCX_MAGIC = b"PK\x03\x04"
PDF_MAGIC = b"%PDF-"
XXE_FORBIDDEN_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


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
    """Validate a PDF upload and extract cleaned page text using pypdf."""
    doc_kind = validate_uploaded_document(content, filename=filename, max_bytes=max_bytes)
    if doc_kind != "pdf":
        raise DocumentValidationError("PDF файл шаардлагатай.", status_code=415)

    reader = _validate_pdf_bytes(content)
    pages_text: list[str] = []
    for page in reader.pages:
        raw_text = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw_text).strip()
        if cleaned:
            pages_text.append(cleaned)
    return "\n\n".join(pages_text)
