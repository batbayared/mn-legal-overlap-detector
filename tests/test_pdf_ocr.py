"""OCR fallback for scanned (image-only) PDF uploads in security.validators.extract_pdf_text."""

from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

import pytest
from pypdf import PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import security.validators as validators
from security.validators import extract_pdf_text


def _pdf_with_pages(pages: list[str | None]) -> bytes:
    """Build a PDF where each entry is page text (text layer) or None (blank / image-only page)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        if text:
            c.setFont("Helvetica", 12)
            c.drawString(72, 750, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def _blank_pdf(num_pages: int = 1) -> bytes:
    buf = io.BytesIO()
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _ocr_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PDF_OCR_ENABLED", raising=False)
    monkeypatch.delenv("PDF_OCR_MAX_PAGES", raising=False)


def test_text_pdf_skips_ocr(monkeypatch: pytest.MonkeyPatch):
    def _fail(content: bytes, page_indexes: list[int]) -> dict[int, str]:
        raise AssertionError("OCR must not run for pages that already have a text layer")

    monkeypatch.setattr(validators, "_ocr_pdf_pages", _fail)
    pdf = _pdf_with_pages(["Article 1. Purpose of this law is to regulate relations."])
    assert "Purpose of this law" in extract_pdf_text(pdf, "text.pdf")


def test_empty_text_page_triggers_ocr_and_keeps_page_order(monkeypatch: pytest.MonkeyPatch):
    calls: list[list[int]] = []

    def _fake_ocr(content: bytes, page_indexes: list[int]) -> dict[int, str]:
        calls.append(list(page_indexes))
        return {1: "1 дүгээр зүйл.   Хуулийн зорилт\n"}

    monkeypatch.setattr(validators, "_ocr_pdf_pages", _fake_ocr)
    pdf = _pdf_with_pages(["Page one has a real text layer here.", None, "Page three also has a text layer."])
    text = extract_pdf_text(pdf, "mixed.pdf")

    assert calls == [[1]]
    parts = text.split("\n\n")
    assert len(parts) == 3
    assert "Page one" in parts[0]
    assert parts[1] == "1 дүгээр зүйл. Хуулийн зорилт"
    assert "Page three" in parts[2]


def test_ocr_disabled_via_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_OCR_ENABLED", "false")

    def _fail(content: bytes, page_indexes: list[int]) -> dict[int, str]:
        raise AssertionError("OCR must not run when PDF_OCR_ENABLED=false")

    monkeypatch.setattr(validators, "_ocr_pdf_pages", _fail)
    assert extract_pdf_text(_blank_pdf(), "scan.pdf") == ""


def test_ocr_page_cap_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_OCR_MAX_PAGES", "2")
    calls: list[list[int]] = []

    def _fake_ocr(content: bytes, page_indexes: list[int]) -> dict[int, str]:
        calls.append(list(page_indexes))
        return {}

    monkeypatch.setattr(validators, "_ocr_pdf_pages", _fake_ocr)
    assert extract_pdf_text(_blank_pdf(3), "scan.pdf") == ""
    assert calls == [[0, 1]]


def test_ocr_unavailable_libraries_returns_empty_without_error(monkeypatch: pytest.MonkeyPatch):
    # A None entry in sys.modules makes `import pymupdf` raise ImportError.
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    assert extract_pdf_text(_blank_pdf(), "scan.pdf") == ""


def test_ocr_missing_tesseract_binary_returns_empty_without_error(monkeypatch: pytest.MonkeyPatch):
    pytesseract = pytest.importorskip("pytesseract")
    pytest.importorskip("pymupdf")

    def _not_found(*args: object, **kwargs: object) -> list[str]:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "get_languages", _not_found)
    assert extract_pdf_text(_blank_pdf(), "scan.pdf") == ""


def test_ocr_language_string_degrades_to_installed_languages(monkeypatch: pytest.MonkeyPatch):
    pytesseract = pytest.importorskip("pytesseract")
    pytest.importorskip("pymupdf")
    used_langs: list[str] = []

    def _fake_image_to_string(image: object, lang: str = "", **kwargs: object) -> str:
        used_langs.append(lang)
        return "1 дүгээр зүйл. Хуулийн зорилт"

    monkeypatch.setattr(pytesseract, "get_languages", lambda *a, **k: ["eng", "osd", "rus"])
    monkeypatch.setattr(pytesseract, "image_to_string", _fake_image_to_string)
    assert extract_pdf_text(_blank_pdf(), "scan.pdf") == "1 дүгээр зүйл. Хуулийн зорилт"
    assert used_langs == ["rus+eng"]


def _tesseract_has_eng() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pymupdf  # noqa: F401
        import pytesseract
    except ImportError:
        return False
    try:
        return "eng" in pytesseract.get_languages(config="")
    except Exception:
        return False


@pytest.mark.skipif(not _tesseract_has_eng(), reason="tesseract with 'eng' language and pymupdf not available")
def test_real_ocr_on_image_only_pdf():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (2480, 600), "white")
    draw = ImageDraw.Draw(image)
    try:
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.truetype("DejaVuSans.ttf", 72)
    except OSError:
        font = ImageFont.load_default(size=72)
    draw.text((100, 200), "Article 1. Purpose of the Law", fill="black", font=font)
    buf = io.BytesIO()
    image.save(buf, format="PDF", resolution=300)

    text = extract_pdf_text(buf.getvalue(), "scan.pdf")
    assert "Purpose" in text


# ---------------------------------------------------------------------------
# inspect_pdf_text_layer + POST /api/v1/drafts/pdf/inspect (fast pre-check, no OCR)
# ---------------------------------------------------------------------------


def _no_ocr(content: bytes, page_indexes: list[int]) -> dict[int, str]:
    raise AssertionError("inspect must never run OCR")


def test_inspect_text_pdf_has_no_ocr_pages(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(validators, "_ocr_pdf_pages", _no_ocr)
    pdf = _pdf_with_pages(["Article 1. Purpose of this law is to regulate relations.", "Article 2. Scope of this law."])
    assert validators.inspect_pdf_text_layer(pdf, "text.pdf") == {
        "pages": 2,
        "ocr_pages": 0,
        "ocr_enabled": True,
        "estimated_seconds": 0,
    }


def test_inspect_image_only_pdf_counts_all_pages(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(validators, "_ocr_pdf_pages", _no_ocr)
    info = validators.inspect_pdf_text_layer(_blank_pdf(3), "scan.pdf")
    assert info["pages"] == 3
    assert info["ocr_pages"] == 3
    assert info["estimated_seconds"] == 3 * validators.OCR_ESTIMATED_SECONDS_PER_PAGE


def test_inspect_ocr_disabled_reports_zero(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_OCR_ENABLED", "false")
    info = validators.inspect_pdf_text_layer(_blank_pdf(2), "scan.pdf")
    assert info == {"pages": 2, "ocr_pages": 0, "ocr_enabled": False, "estimated_seconds": 0}


def test_inspect_ocr_pages_capped_by_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PDF_OCR_MAX_PAGES", "2")
    info = validators.inspect_pdf_text_layer(_blank_pdf(5), "scan.pdf")
    assert info["pages"] == 5
    assert info["ocr_pages"] == 2


def test_inspect_rejects_non_pdf():
    with pytest.raises(validators.DocumentValidationError):
        validators.inspect_pdf_text_layer(b"not a pdf", "scan.pdf")


def test_inspect_endpoint_auth_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from main import app, init_runtime

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'inspect_api.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("DEV_SEED_USERS", "true")
    monkeypatch.setenv("DEV_SEED_PASSWORD", "test-pass-123")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-key-at-least-32-bytes")
    monkeypatch.setattr(validators, "_ocr_pdf_pages", _no_ocr)
    init_runtime()
    client = TestClient(app)
    url = "/api/v1/drafts/pdf/inspect"

    r_unauth = client.post(url, files={"file": ("scan.pdf", _blank_pdf(2), "application/pdf")})
    assert r_unauth.status_code == 401

    token = client.post("/api/v1/auth/login", json={"username": "reader", "password": "test-pass-123"}).json()[
        "access_token"
    ]
    hdr = {"Authorization": f"Bearer {token}"}

    r_scan = client.post(url, headers=hdr, files={"file": ("scan.pdf", _blank_pdf(2), "application/pdf")})
    assert r_scan.status_code == 200
    assert r_scan.json() == {
        "pages": 2,
        "ocr_pages": 2,
        "ocr_enabled": True,
        "estimated_seconds": 2 * validators.OCR_ESTIMATED_SECONDS_PER_PAGE,
    }

    text_pdf = _pdf_with_pages(["Article 1. Purpose of this law is to regulate relations."])
    r_text = client.post(url, headers=hdr, files={"file": ("text.pdf", text_pdf, "application/pdf")})
    assert r_text.status_code == 200
    assert r_text.json()["ocr_pages"] == 0

    r_bad = client.post(url, headers=hdr, files={"file": ("scan.pdf", b"not a pdf", "application/pdf")})
    assert r_bad.status_code == 415
