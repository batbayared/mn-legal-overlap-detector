"""Generate realistic Mongolian .docx draft legislation fixtures grounded in indexed active laws."""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

from docx import Document
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _lookup_sample_provisions(db_path: Path) -> dict[str, str]:
    """Fetch snippets from ingested active laws if present, for verification logs."""
    out: dict[str, str] = {}
    if not db_path.exists():
        return out
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT a.law_id, p.provision_code, p.raw_text
            FROM legal_provisions p
            JOIN legal_acts a ON p.act_id = a.id
            WHERE a.is_draft = 0
              AND (
                (a.law_id = '8665' AND p.provision_code IN ('3.1.1', '7.1', '7.2', '8.1'))
                OR (a.law_id = '16530780109311' AND p.provision_code IN ('5.1', '5.2', '5.3', '1.3'))
                OR (a.law_id = '8935' AND p.provision_code IN ('15.1', '16.1', '17.1'))
              )
            """
        ).fetchall()
        for law_id, code, txt in rows:
            out[f"{law_id}:{code}"] = txt
    finally:
        conn.close()
    return out


def _save_docx(path: Path, paragraphs: list[str]) -> None:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))


def main() -> None:
    load_dotenv(ROOT / ".env")
    db_path = ROOT / "data" / "mn_legal.db"
    found = _lookup_sample_provisions(db_path)
    print(f"Found {len(found)} reference active provisions in {db_path}")
    for k, v in found.items():
        print(f"  [{k}] {v[:120]}")

    # 1. Mixed test draft containing EXACT_DUPLICATE, NORM_CONTRADICTION, TERM_CONFLICT, MANDATE_OVERLAP, and clean provisions
    test_draft = [
        "МОНГОЛ УЛСЫН ХУУЛИЙН ТӨСӨЛ",
        "НОГООН ҮЙЛДВЭРЛЭЛ БА ХӨРӨНГӨ ОРУУЛАЛТЫН ЗӨВШӨӨРЛИЙН ТУХАЙ",
        "НЭГДҮГЭЭР БҮЛЭГ",
        "НИЙТЛЭГ ҮНДЭСЛЭЛ",
        "1 дүгээр зүйл. Хуулийн зорилт",
        "1.1. Энэ хуулийн зорилт нь сайн дурын ногоон санхүүжилт болон дижитал нүүрстөрөгчийн бүртгэлийн эрх зүйн орчныг бүрдүүлэхэд оршино.",
        "2 дугаар зүйл. Хуулийн нэр томьёоны тодорхойлолт",
        "2.1. Энэ хуульд хэрэглэсэн дараах нэр томьёог дор дурдсан утгаар ойлгоно:",
        # Intentional TERM_CONFLICT with lawId=8665 (3.1.1 "төсөл")
        '2.1.1. "төсөл" гэж зөвхөн улсын төсвийн хөрөнгө оруулалтаар хэрэгжүүлэх 5 тэрбум төгрөгөөс дээш өртөгтэй барилга угсралтын ажлыг ойлгоно.',
        # Intentional clean novel definition (NO_OVERLAP)
        '2.1.2. "дижитал нүүрстөрөгчийн кредит" гэж блокчэйн дээр бүртгэгдсэн хүлэмжийн хийн бууралтын баталгаажсан нэгжийг хэлнэ.',
        "ХОЁРДУГААР БҮЛЭГ",
        "БАЙГАЛЬ ОРЧНЫ ҮНЭЛГЭЭ БА ЗӨВШӨӨРӨЛ",
        "3 дугаар зүйл. Байгаль орчинд нөлөөлөх байдлын үнэлгээ",
        # Intentional EXACT_DUPLICATE with lawId=8665 (7.1 / EIA obligation)
        "3.1. Шинээр байгуулах болон ажиллаж байгаа үйлдвэр, үйлчилгээ, уул уурхай, барилга байгууламжийг шинэчлэх, өргөтгөх төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
        # Intentional verbatim EXACT_DUPLICATE with lawId=8665 Art 19.1
        "3.2. Энэ хуулийг зөрчсөн албан тушаалтны үйлдэл нь гэмт хэргийн шинжгүй бол Төрийн албаны тухай хуульд заасан хариуцлага хүлээлгэнэ.",
        "4 дүгээр зүйл. Эрх бүхий байгууллагын бүрэн эрх",
        # Intentional MANDATE_OVERLAP with lawId=8935 (Environmental protection central state body mandate)
        "4.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь байгаль орчныг хамгаалах, байгалийн баялгийг зохистой ашиглах, нөхөн сэргээх болон улсын хяналт хэрэгжүүлэх чиг үүргийг дангаар эрхэлнэ.",
        "5 дугаар зүйл. Тусгай зөвшөөрөл ба мэдэгдэл",
        # Intentional NORM_CONTRADICTION with lawId=16530780109311 (Зөвшөөрөлгүй үйл ажиллагаа хориглох, хугацаа)
        "5.1. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг ажлын 3 хоногийн дотор шийдвэрлэх бөгөөд хариу ирээгүй тохиолдолд аж ахуйн нэгж тусгай зөвшөөрөлгүйгээр зөвшөөрөлтэй үйл ажиллагаа эрхлэхийг зөвшөөрнө.",
        "6 дугаар зүйл. Сайн дурын ногоон бондын бүртгэл",
        # Clean novel provision (NO_OVERLAP)
        "6.1. Олон улсын ногоон бондын зах зээлд оролцогч хувийн хэвшлийн байгууллага сайн дурын үндсэн дээр дижитал нүүрстөрөгчийн кредитийн тайланг цахим санд нийтэлж болно.",
    ]
    _save_docx(ROOT / "samples" / "test_draft_law.docx", test_draft)

    # 2. Clean amendment draft (using proper direct citations per Articles 29-30)
    clean_draft = [
        "МОНГОЛ УЛСЫН ХУУЛИЙН ТӨСӨЛ",
        "ДИЖИТАЛ НӨХӨРЛӨЛИЙН НОГООН БҮРТГЭЛИЙН ТУХАЙ",
        "НЭГДҮГЭЭР БҮЛЭГ",
        "НИЙТЛЭГ ҮНДЭСЛЭЛ",
        "1 дүгээр зүйл. Хуулийн зорилт",
        "1.1. Энэ хуулийн зорилт нь сайн дурын дижитал нүүрстөрөгчийн бүртгэлийн цахим платформ ажиллуулах харилцааг зохицуулахад оршино.",
        "2 дугаар зүйл. Бусад хуультай уялдуулах ишлэл",
        "2.1. Байгаль орчинд нөлөөлөх байдлын үнэлгээ хийхтэй холбогдсон харилцааг Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулиар зохицуулна.",
        "2.2. Зөвшөөрөл олгох журам болон хугацааг Зөвшөөрөл, мэдэгдлийн тухай хуулиар зохицуулна.",
    ]
    _save_docx(ROOT / "samples" / "clean_amendment_draft.docx", clean_draft)
    print("Generated samples/test_draft_law.docx and samples/clean_amendment_draft.docx")


if __name__ == "__main__":
    main()
