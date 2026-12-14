"""Fetch and index real active Mongolian laws from Legalinfo.mn into the legislative store."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legalinfo_cleaner import clean_legalinfo_html, fetch_legalinfo_html
from mn_legal_overlap_mvp import (
    AdaptiveEmbeddingProvider,
    MongolianLegalParser,
    create_legal_store,
)

REAL_LAWS = [
    {
        "url": "https://legalinfo.mn/mn/detail?lawId=8665",
        "title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
        "act_type": "Хууль",
    },
    {
        "url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
        "title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
        "act_type": "Хууль",
    },
    {
        "url": "https://legalinfo.mn/mn/detail?lawId=8935",
        "title": "Байгаль орчныг хамгаалах тухай хууль",
        "act_type": "Хууль",
    },
]


def main() -> None:
    load_dotenv(ROOT / ".env")
    store = create_legal_store(os.getenv("DATABASE_URL"))
    parser = MongolianLegalParser()
    embedder = AdaptiveEmbeddingProvider()

    print(f"Store backend: {store.backend_name}")
    print(f"Embedding engine: {embedder.active_mode} / {embedder.active_model} (Free RAM: {embedder.available_ram_gb()} GB)")

    for law in REAL_LAWS:
        print(f"\nFetching {law['url']} ...")
        html = fetch_legalinfo_html(law["url"], use_playwright_fallback=False, timeout=30.0)
        cleaned = clean_legalinfo_html(
            html,
            source_url=law["url"],
            keep_tables=False,
            title_override=law["title"],
            act_type=law["act_type"],
        )
        parsed = parser.parse(cleaned.clean_text, cleaned.title)
        print(
            f"  Cleaned: raw={cleaned.raw_length} -> clean={cleaned.clean_length} chars | "
            f"footnotes={cleaned.stripped_footnotes}, tables={cleaned.stripped_tables}"
        )
        print(
            f"  Parsed: {len(parsed.provisions)} provisions, {len(parsed.definitions)} definitions, "
            f"{len(parsed.entities)} KG entities"
        )
        embeddings = embedder.embed_texts([p.contextual_text for p in parsed.provisions])
        act_id = store.upsert_act(
            parsed=parsed,
            embeddings=embeddings,
            act_type=cleaned.act_type,
            source_url=cleaned.source_url,
            law_id=cleaned.law_id,
            adopted_date=cleaned.adopted_date,
            is_draft=False,
        )
        print(f"  Indexed act_id={act_id}")

    print("\n=== FINAL STORE STATS ===")
    print(store.stats())


if __name__ == "__main__":
    main()
