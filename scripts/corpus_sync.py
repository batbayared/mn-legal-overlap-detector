"""CLI for Legalinfo.mn corpus synchronization, cost estimation, and offline fixture runs."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.crawler import CrawledActDocument, LegalinfoCrawler  # noqa: E402
from corpus.incremental_sync import IncrementalSyncEngine, estimate_bulk_indexing_cost  # noqa: E402
from mn_legal_overlap_mvp import AdaptiveEmbeddingProvider, SQLiteLegalStore, create_legal_store  # noqa: E402

OFFLINE_CATALOG_HTML = """
<html>
  <body>
    <table class="law-catalog">
      <tr>
        <td><a href="/mn/detail?lawId=16530780109311">Зөвшөөрөл, мэдэгдлийн тухай хууль</a></td>
        <td>2022 оны 6 дугаар сарын 17-ны өдөр</td>
        <td>Хүчин төгөлдөр</td>
      </tr>
      <tr>
        <td><a href="/mn/detail?lawId=990001">Аж ахуйн үйл ажиллагааны тусгай зөвшөөрлийн тухай хууль</a></td>
        <td>2001 оны 2 дугаар сарын 1-ний өдөр</td>
        <td>Хүчингүй болсонд тооцсон</td>
      </tr>
      <tr>
        <td><a href="/mn/detail?lawId=990002">Татварын хувь хэмжээ тогтоох тухай Улсын Их Хурлын тогтоол</a></td>
        <td>2024 оны 1 дүгээр сарын 10-ны өдөр</td>
        <td>2024 оны 2 дугаар сарын 1-ний өдрөөс эхлэн дагаж мөрдөнө</td>
      </tr>
    </table>
  </body>
</html>
"""

OFFLINE_DETAIL_HTML: dict[str, str] = {
    "16530780109311": """
    <html>
      <head><title>Зөвшөөрөл, мэдэгдлийн тухай хууль</title></head>
      <body>
        <div class="maincontenter">
          <p>МОНГОЛ УЛСЫН ХУУЛЬ</p>
          <p>2022 оны 6 дугаар сарын 17-ны өдөр</p>
          <p>I БҮЛЭГ</p>
          <p>НИЙТЛЭГ ҮНДЭСЛЭЛ</p>
          <p>1 дүгээр зүйл. Хуулийн зорилт</p>
          <p>1.1. Энэ хуулийн зорилт нь зөвшөөрөл олгох, мэдэгдэл бүртгэх харилцааг зохицуулахад оршино.</p>
          <p>IV БҮЛЭГ</p>
          <p>ТУСГАЙ ЗӨВШӨӨРЛИЙН ШААРДЛАГА</p>
          <p>5 дугаар зүйл. Тусгай зөвшөөрөл олгох</p>
          <p>5.1. Тусгай зөвшөөрөл хүсэгч дараах шаардлагыг хангана:</p>
          <p>а/ Монгол Улсад бүртгэлтэй хуулийн этгээд байх;</p>
          <p>б/ татварын хугацаа хэтэрсэн өргүй байх.</p>
          <p>15 дугаар зүйл. Хууль хүчин төгөлдөр болох</p>
          <p>15.1. Энэ хуулийг 2023 оны 1 дүгээр сарын 1-ний өдрөөс эхлэн дагаж мөрдөнө.</p>
          <p>1 дүгээр хавсралт. Тусгай зөвшөөрлийн жагсаалт</p>
          <table>
            <thead>
              <tr><th>№</th><th>Зөвшөөрлийн төрөл</th><th>Эрх бүхий байгууллага</th></tr>
            </thead>
            <tbody>
              <tr><td>1</td><td>Байгаль орчны нөлөөллийн үнэлгээ хийх</td><td>Байгаль орчны яам</td></tr>
              <tr><td>2</td><td>Цацрагийн үүсгүүр ашиглах</td><td>Цөмийн энергийн комисс</td></tr>
            </tbody>
          </table>
        </div>
      </body>
    </html>
    """,
    "990001": """
    <html>
      <head><title>Аж ахуйн үйл ажиллагааны тусгай зөвшөөрлийн тухай хууль</title></head>
      <body>
        <div class="maincontenter">
          <div class="status">Хүчингүй болсонд тооцсон</div>
          <p>1 дүгээр зүйл. Хуулийн зорилт</p>
          <p>1.1. Хуучин зохицуулалт.</p>
        </div>
      </body>
    </html>
    """,
    "990002": """
    <html>
      <head><title>Татварын хувь хэмжээ тогтоох тухай</title></head>
      <body>
        <div class="maincontenter">
          <p>2024 оны 1 дүгээр сарын 10-ны өдөр</p>
          <p>1 дүгээр зүйл. Татварын хувь хэмжээ</p>
          <p>1.1. Энэ тогтоолыг 2024 оны 2 дугаар сарын 1-ний өдрөөс эхлэн дагаж мөрдөнө.</p>
          <p>Хавсралт 1. Татварын хувь хэмжээ</p>
          <table>
            <tr><th>Төрөл</th><th>Хувь хэмжээ</th></tr>
            <tr><td>Аж ахуйн нэгжийн орлогын албан татвар</td><td>10%</td></tr>
            <tr><td>Нэмэгдсэн өртгийн албан татвар</td><td>10%</td></tr>
          </table>
        </div>
      </body>
    </html>
    """,
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synchronize Legalinfo.mn legislative corpus with cost guards and incremental hashing."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check and parse acts without writing to the database or calling paid APIs.",
    )
    parser.add_argument(
        "--estimate-cost",
        action="store_true",
        help="Print OpenRouter bulk indexing cost estimate and exit without making API calls.",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="Run against offline sample Legalinfo HTML fixtures using mock embeddings (0 cost).",
    )
    parser.add_argument(
        "--cron",
        action="store_true",
        help="Incremental scheduled check mode; refuses paid bulk runs unless --approve-paid-bulk is passed.",
    )
    parser.add_argument(
        "--approve-paid-bulk",
        action="store_true",
        help="Explicit human approval to execute paid OpenRouter bulk indexing calls.",
    )
    parser.add_argument(
        "--num-acts",
        type=int,
        default=800,
        help="Act count used for --estimate-cost calculation (default: 800).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=40,
        help="Max catalog pages per act type during live crawl (default: 40).",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional database URL (defaults to temporary SQLite in --fixtures mode).",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=None,
        help="Optional JSON file path for incremental sync hash/version state.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def run_fixture_sync(args: argparse.Namespace) -> int:
    crawler = LegalinfoCrawler()
    entries = crawler.discover_catalog_from_html(OFFLINE_CATALOG_HTML, act_type="Хууль")
    for entry in entries:
        if entry.law_id == "990002":
            entry.act_type = "УИХ-ын тогтоол"

    docs: list[CrawledActDocument] = [
        crawler.fetch_and_clean_act(entry, html=OFFLINE_DETAIL_HTML[entry.law_id])
        for entry in entries
    ]

    embedder = AdaptiveEmbeddingProvider(provider="mock")
    if args.db_url:
        store = create_legal_store(args.db_url)
        engine = IncrementalSyncEngine(
            store=store,
            embedder=embedder,
            state_path=args.state_file,
        )
        report = engine.sync(docs, dry_run=args.dry_run)
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SQLiteLegalStore(Path(tmp_dir) / "fixture_corpus.db")
            engine = IncrementalSyncEngine(
                store=store,
                embedder=embedder,
                state_path=args.state_file,
            )
            report = engine.sync(docs, dry_run=args.dry_run)

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"[FIXTURES] checked={report.total_checked} inserted={report.inserted} "
            f"updated={report.updated} skipped={report.skipped_unchanged} "
            f"repealed={report.repealed} errors={report.errors} dry_run={report.dry_run}"
        )
        for item in report.items:
            print(
                f"  - {item.law_id} ({item.sector}) [{item.status}] v{item.version}: "
                f"{item.title} | provs={item.provisions_count} annexes={item.annex_tables_count}"
            )
    return 0 if report.errors == 0 else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.estimate_cost:
        estimate = estimate_bulk_indexing_cost(num_acts=args.num_acts)
        if args.json:
            print(json.dumps(estimate, ensure_ascii=False, indent=2))
        else:
            print(estimate["approval_message"])
            print(json.dumps(estimate, ensure_ascii=False, indent=2))
        return 0

    if args.fixtures:
        return run_fixture_sync(args)

    # Safety guard: refuse paid OpenRouter bulk sync unless --dry-run or --approve-paid-bulk is passed
    embedder = AdaptiveEmbeddingProvider(provider="mock" if args.dry_run else None)
    if not args.dry_run and embedder.active_mode == "openrouter" and not args.approve_paid_bulk:
        estimate = estimate_bulk_indexing_cost(num_acts=args.num_acts)
        payload = {
            "status": "refused_paid_bulk",
            "reason": "Paid OpenRouter bulk execution requires explicit --approve-paid-bulk flag.",
            "cron_mode": bool(args.cron),
            "cost_estimate": estimate,
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print("REFUSED: Paid OpenRouter bulk run blocked without --approve-paid-bulk.")
            print(estimate["approval_message"])
        return 2

    if args.cron and not args.dry_run and not args.approve_paid_bulk:
        estimate = estimate_bulk_indexing_cost(num_acts=args.num_acts)
        print("REFUSED: --cron bulk run requires --dry-run, --fixtures, or --approve-paid-bulk.")
        print(estimate["approval_message"])
        return 2

    crawler = LegalinfoCrawler()
    entries = crawler.discover_catalog(max_pages_per_type=args.max_pages)
    docs = [crawler.fetch_and_clean_act(entry) for entry in entries]

    store = None if args.dry_run else create_legal_store(args.db_url)
    engine = IncrementalSyncEngine(
        store=store,
        embedder=embedder,
        state_path=args.state_file,
    )
    report = engine.sync(
        docs,
        dry_run=args.dry_run,
        approve_paid_bulk=args.approve_paid_bulk,
    )

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"[SYNC] checked={report.total_checked} inserted={report.inserted} "
            f"updated={report.updated} skipped={report.skipped_unchanged} "
            f"repealed={report.repealed} errors={report.errors}"
        )
    return 0 if report.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
