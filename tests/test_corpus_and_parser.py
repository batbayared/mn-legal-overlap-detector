"""Cost-free unit and integration tests for Legalinfo corpus crawler, classifier, parser, and sync engine."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.crawler import (  # noqa: E402
    ACT_TYPES,
    LegalinfoCatalogEntry,
    LegalinfoCrawler,
    canonical_legalinfo_url,
    compute_content_hash,
    detect_act_status,
    extract_effective_date,
)
from corpus.extended_parser import (  # noqa: E402
    ExtendedMongolianLegalParser,
    ExtractedAnnexTable,
    annex_tables_to_provisions,
    extract_annex_tables_from_html,
    extract_annex_tables_from_text,
)
from corpus.incremental_sync import (  # noqa: E402
    BudgetExceededError,
    IncrementalSyncEngine,
    SyncCandidateAct,
    estimate_bulk_indexing_cost,
)
from corpus.sector_classifier import LEGAL_SECTORS, classify_legal_sector  # noqa: E402
from legalinfo_cleaner import clean_legalinfo_html  # noqa: E402
from mn_legal_overlap_mvp import (  # noqa: E402
    AdaptiveEmbeddingProvider,
    MongolianLegalParser,
    ParsedActResult,
    SQLiteLegalStore,
)
from scripts import corpus_sync  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Sector Classifier Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "sample_text", "expected_sector"),
    [
        ("Байгаль орчныг хамгаалах тухай хууль", "Ой, ус, ан амьтныг хамгаалах", "Байгаль орчин"),
        ("Зөвшөөрөл, мэдэгдлийн тухай хууль", "Тусгай зөвшөөрөл олгох журам", "Зөвшөөрөл ба бизнес"),
        ("Татварын ерөнхий хууль", "Албан татвар төлөгчийн бүртгэл ба төсвийн орлого", "Татвар ба санхүү"),
        ("Төрийн албаны тухай хууль", "Захиргааны ерөнхий болон шүүхийн хяналт", "Төрийн алба ба эрх зүй"),
        ("Хөдөлмөрийн тухай хууль", "Нийгмийн даатгал, тэтгэвэр, цалин хөлс", "Хөдөлмөр ба нийгмийн хамгаалалт"),
        ("Эрүүл мэндийн тухай хууль", "Эмнэлгийн тусламж, боловсрол шинжлэх ухаан", "Эрүүл мэнд ба боловсрол"),
        ("Ашигт малтмалын тухай хууль", "Уул уурхай, эрчим хүч, авто замын дэд бүтэц", "Дэд бүтэц ба уул уурхай"),
        (
            "Олон улсын гэрээ соёрхон батлах тухай хууль",
            "Конвенц болон дипломат харилцааны протокол",
            "Гадаад харилцаа ба гэрээ",
        ),
        ("Онцгой тэмдэглэлт өдрийн тухай", "Ойн баяр тэмдэглэх тухай ерөнхий заалт", "Бусад"),
    ],
)
def test_sector_classifier_maps_all_canonical_domains(title: str, sample_text: str, expected_sector: str):
    sector = classify_legal_sector(title, sample_text)
    assert sector == expected_sector
    assert sector in LEGAL_SECTORS


# ---------------------------------------------------------------------------
# 2. Extended Parser Tests (Roman chapters, lettered subclauses, annex tables)
# ---------------------------------------------------------------------------


def test_extended_parser_roman_numeral_chapters_and_compatibility():
    text = (
        "I бүлэг. Нийтлэг үндэслэл\n"
        "1 дүгээр зүйл. Хуулийн зорилт\n"
        "1.1. Энэ хууль нь зөвшөөрлийн харилцааг зохицуулна.\n"
        "IV БҮЛЭГ\n"
        "ТУСГАЙ ЗӨВШӨӨРӨЛ БА ХЯНАЛТ\n"
        "12 дугаар зүйл. Зөвшөөрөл олгох\n"
        "12.1. Засгийн газар тусгай зөвшөөрөл олгох нийтлэг журмыг батална.\n"
        "XII БҮЛЭГ\n"
        "ХАРИУЦЛАГА\n"
        "40 дүгээр зүйл. Хууль зөрчигчид хүлээлгэх хариуцлага\n"
        "40.1. Зөрчил гаргасан этгээдэд хуульд заасан хариуцлага хүлээлгэнэ."
    )
    parser = ExtendedMongolianLegalParser()
    assert isinstance(parser, MongolianLegalParser)

    parsed = parser.parse(text, "Зөвшөөрөл, мэдэгдлийн тухай хууль")
    assert isinstance(parsed, ParsedActResult)
    assert [p.provision_code for p in parsed.provisions] == ["1.1", "12.1", "40.1"]

    assert parsed.provisions[0].chapter_title == "I бүлэг. Нийтлэг үндэслэл"
    assert parsed.provisions[1].chapter_title == "IV БҮЛЭГ — ТУСГАЙ ЗӨВШӨӨРӨЛ БА ХЯНАЛТ"
    assert parsed.provisions[2].chapter_title == "XII БҮЛЭГ — ХАРИУЦЛАГА"
    assert "[Бүлэг: IV БҮЛЭГ — ТУСГАЙ ЗӨВШӨӨРӨЛ БА ХЯНАЛТ]" in parsed.provisions[1].contextual_text


def test_extended_parser_cyrillic_lettered_subclauses():
    text = (
        "IV БҮЛЭГ\n"
        "ЗӨВШӨӨРӨЛ ОЛГОХ\n"
        "5 дугаар зүйл. Зөвшөөрлийн нөхцөл, шаардлага\n"
        "5.1. Зөвшөөрөл хүсэгч дараах шаардлагыг хангасан байна:\n"
        "а/ Монгол Улсад бүртгэлтэй хуулийн этгээд байх;\n"
        "б/ татварын хугацаа хэтэрсэн өр төлбөргүй байх;\n"
        "5.1.1. Өргөдөлд хавсаргах баримт бичиг:\n"
        "а) улсын бүртгэлийн гэрчилгээний хуулбар;\n"
        "б) санхүүгийн тайлан ба аудитын дүгнэлт;\n"
        "в) байгаль орчны үнэлгээний дүгнэлт.\n"
        "5.2. Дараах тохиолдолд татгалзана: ж/ хуурамч баримт бүрдүүлсэн; з/ хугацаа хэтрүүлсэн."
    )
    parser = ExtendedMongolianLegalParser()
    parsed = parser.parse(text, "Зөвшөөрлийн тухай хууль")

    codes = [p.provision_code for p in parsed.provisions]
    assert codes == [
        "5.1",
        "5.1.а",
        "5.1.б",
        "5.1.1",
        "5.1.1.а",
        "5.1.1.б",
        "5.1.1.в",
        "5.2",
        "5.2.ж",
        "5.2.з",
    ]

    sub_para = next(p for p in parsed.provisions if p.provision_code == "5.1.а")
    assert sub_para.hierarchy_level == "subclause"
    assert "[Хууль: Зөвшөөрлийн тухай хууль]" in sub_para.contextual_text
    assert "[5-р зүйл: Зөвшөөрлийн нөхцөл, шаардлага]" in sub_para.contextual_text
    assert "[Хэсэг 5.1:" in sub_para.contextual_text

    sub_clause = next(p for p in parsed.provisions if p.provision_code == "5.1.1.в")
    assert sub_clause.hierarchy_level == "subclause"
    assert "[Хэсэг 5.1:" in sub_clause.contextual_text
    assert "[Заалт 5.1.1:" in sub_clause.contextual_text


def test_extract_annex_tables_from_html_and_convert_to_provisions(tmp_path: Path):
    html = """
    <html>
      <head><title>Татвар ба зөвшөөрлийн тухай хууль</title></head>
      <body>
        <div class="maincontenter">
          <p>I БҮЛЭГ</p>
          <p>1 дүгээр зүйл. Зорилго</p>
          <p>1.1. Тусгай зөвшөөрөл ба татварын хувь хэмжээг хавсралтаар батална.</p>

          <p>1 дүгээр хавсралт. Тусгай зөвшөөрлийн жагсаалт</p>
          <table>
            <thead>
              <tr><th>№</th><th>Тусгай зөвшөөрлийн төрөл</th><th>Олгох байгууллага</th></tr>
            </thead>
            <tbody>
              <tr><td>1</td><td>Байгаль орчны нөлөөллийн үнэлгээ хийх</td><td>Байгаль орчны яам</td></tr>
              <tr><td>2</td><td>Цөмийн болон цацрагийн үүсгүүр ашиглах</td><td>Цөмийн энергийн комисс</td></tr>
              <tr><td>---</td><td></td><td></td></tr>
            </tbody>
          </table>

          <p>2 дугаар хавсралт. Татварын хувь хэмжээ</p>
          <table>
            <tr><th>Төрөл</th><th>Хувь хэмжээ</th><th>Хөнгөлөлт</th></tr>
            <tr><td>Аж ахуйн нэгжийн орлогын албан татвар</td><td>10%</td><td>Байхгүй</td></tr>
            <tr><td>Нэмэгдсэн өртгийн албан татвар</td><td>10%</td><td>Экспорт 0%</td></tr>
          </table>
        </div>
      </body>
    </html>
    """
    tables = extract_annex_tables_from_html(html, act_title="Татвар ба зөвшөөрлийн тухай хууль")
    assert len(tables) == 2
    assert isinstance(tables[0], ExtractedAnnexTable)
    assert tables[0].table_type == "special_license_list"
    assert "1 дүгээр хавсралт" in tables[0].title
    assert len(tables[0].rows) == 2
    assert tables[0].rows[0]["Тусгай зөвшөөрлийн төрөл"] == "Байгаль орчны нөлөөллийн үнэлгээ хийх"

    assert tables[1].table_type == "tax_rate_schedule"
    assert "2 дугаар хавсралт" in tables[1].title
    assert len(tables[1].rows) == 2

    parser = ExtendedMongolianLegalParser()
    parsed = parser.parse_html(html, source_url="https://legalinfo.mn/mn/detail?lawId=7777")
    assert len(parsed.annex_tables) == 2

    annex_provs = [p for p in parsed.provisions if p.hierarchy_level == "annex_row"]
    assert [p.provision_code for p in annex_provs] == [
        "annex.1.1",
        "annex.1.2",
        "annex.2.1",
        "annex.2.2",
    ]
    assert "[Хууль: Татвар ба зөвшөөрлийн тухай хууль][Хавсралт:" in annex_provs[0].contextual_text
    assert "Байгаль орчны нөлөөллийн үнэлгээ хийх" in annex_provs[0].contextual_text

    # Verify compatibility with SQLiteLegalStore & mock embedder
    store = SQLiteLegalStore(tmp_path / "annex_test.db")
    embedder = AdaptiveEmbeddingProvider(provider="mock")
    vecs = embedder.embed_texts([p.contextual_text for p in parsed.provisions])
    store.upsert_act(parsed=parsed, embeddings=vecs, law_id="7777")
    assert store.stats()["active_provisions"] == len(parsed.provisions)


def test_extract_annex_tables_from_text_and_inline_parse():
    text = (
        "1 дүгээр зүйл. Хуулийн зорилт\n"
        "1.1. Энэ хууль нь хураамж ба татварыг зохицуулна.\n"
        "1 дүгээр хавсралт. Татварын хувь хэмжээ\n"
        "Ангилал | Татварын хувь | Хүчинтэй хугацаа\n"
        "---|---|---\n"
        "ЖДҮ орлого | 1% | Жил бүр\n"
        "Ерөнхий орлого | 10% | Жил бүр\n"
    )
    tables = extract_annex_tables_from_text(text, act_title="Татварын хууль")
    assert len(tables) == 1
    assert tables[0].table_type == "tax_rate_schedule"
    assert len(tables[0].rows) == 2

    provs = annex_tables_to_provisions(tables, "Татварын хууль")
    assert len(provs) == 2
    assert provs[0].provision_code == "annex.1.1"
    assert provs[0].hierarchy_level == "annex_row"

    parser = ExtendedMongolianLegalParser()
    parsed = parser.parse(text, "Татварын хууль")
    codes = [p.provision_code for p in parsed.provisions]
    assert codes == ["1.1", "annex.1.1", "annex.1.2"]
    # Ensure annex table rows were NOT concatenated onto provision 1.1
    assert "ЖДҮ орлого" not in parsed.provisions[0].raw_text


# ---------------------------------------------------------------------------
# 3. LegalinfoCrawler Tests
# ---------------------------------------------------------------------------


def test_crawler_catalog_discovery_status_dates_and_hashing():
    catalog_html = """
    <html><body>
      <table>
        <tr>
          <td><a href="/mn/detail?lawId=8665">Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль</a></td>
          <td>2012 оны 5 дугаар сарын 17-ны өдөр</td>
          <td>2012 оны 7 дугаар сарын 1-ний өдрөөс эхлэн дагаж мөрдөнө</td>
        </tr>
        <tr>
          <td><a href="https://legalinfo.mn/mn/detail?lawId=12345">Хуучин зөвшөөрлийн тухай хууль</a></td>
          <td>2001 оны 2 дугаар сарын 1-ний өдөр</td>
          <td>Хүчингүй болсонд тооцсон</td>
        </tr>
        <tr>
          <td><a href="/mn/detail?lawId=54321">Гаалийн тарифын тухай</a></td>
          <td>үйлчлэл зогссон</td>
        </tr>
      </table>
    </body></html>
    """
    crawler = LegalinfoCrawler()
    entries = crawler.discover_catalog_from_html(catalog_html, act_type="Хууль")
    assert len(entries) == 3

    first = entries[0]
    assert isinstance(first, LegalinfoCatalogEntry)
    assert first.law_id == "8665"
    assert first.source_url == "https://legalinfo.mn/mn/detail?lawId=8665"
    assert first.status == "active"
    assert first.adopted_date == "2012 оны 5 дугаар сарын 17-ны өдөр"
    assert first.effective_date == "2012 оны 7 дугаар сарын 1-ний өдөр"
    assert first.sector == "Байгаль орчин"

    assert entries[1].status == "repealed"
    assert entries[2].status == "repealed"

    assert detect_act_status("Энэ хууль хүчингүй болсон.") == "repealed"
    assert detect_act_status("Хүчин төгөлдөр мөрдөгдөж буй хууль") == "active"
    assert extract_effective_date("2024 оны 01 дүгээр сарын 01-ний өдрөөс эхлэн дагаж мөрдөнө.") == (
        "2024 оны 01 дүгээр сарын 01-ний өдөр"
    )
    assert canonical_legalinfo_url("8665") == "https://legalinfo.mn/mn/detail?lawId=8665"

    h1 = compute_content_hash("1.1. Энэ хуулийн   зорилт")
    h2 = crawler.compute_content_hash("1.1. Энэ хуулийн зорилт")
    assert h1 == h2
    assert h1 == hashlib.sha256("1.1. Энэ хуулийн зорилт".encode("utf-8")).hexdigest()


def test_crawler_discover_catalog_pagination_across_act_types():
    pages = {
        "lawType=1&page=1": '<a href="/mn/detail?lawId=101">Татварын хууль</a>',
        "lawType=2&page=1": '<a href="/mn/detail?lawId=201">УИХ-ын тогтоол №1</a>',
        "lawType=3&page=1": '<a href="/mn/detail?lawId=301">Засгийн газрын тогтоол №1</a>',
        "lawType=4&page=1": '<a href="/mn/detail?lawId=401">Олон улсын гэрээ соёрхон батлах тухай</a>',
    }

    def fake_fetch(url: str) -> str:
        for key, html in pages.items():
            if key in url:
                return html
        return "<html><body></body></html>"

    crawler = LegalinfoCrawler(fetch_fn=fake_fetch)
    entries = crawler.discover_catalog(max_pages_per_type=3)
    assert len(entries) == 4
    assert {e.act_type for e in entries} == set(ACT_TYPES.keys())
    assert [e.law_id for e in entries] == ["101", "201", "301", "401"]


# ---------------------------------------------------------------------------
# 4. IncrementalSyncEngine & Cost Estimator Tests
# ---------------------------------------------------------------------------


def test_estimate_bulk_indexing_cost_calculation():
    est = estimate_bulk_indexing_cost(num_acts=800, avg_provisions_per_act=180, avg_tokens_per_provision=140)
    assert est["num_acts"] == 800
    assert est["total_provisions"] == 144_000
    assert est["total_tokens"] == 20_160_000
    assert est["embedding_model"] == "baai/bge-m3"
    assert est["estimated_embedding_cost_usd"] == pytest.approx(0.2016, rel=1e-4)
    assert est["requires_human_approval"] is True
    assert "--approve-paid-bulk" in est["approval_message"]


def test_incremental_sync_skips_unchanged_bumps_version_and_marks_repealed(tmp_path: Path):
    store = SQLiteLegalStore(tmp_path / "sync_test.db")
    real_embedder = AdaptiveEmbeddingProvider(provider="mock")
    spy_embedder = MagicMock(wraps=real_embedder)
    spy_embedder.active_mode = "mock"

    state_file = tmp_path / "sync_state.json"
    engine = IncrementalSyncEngine(store=store, embedder=spy_embedder, state_path=state_file)

    entry1 = LegalinfoCatalogEntry(
        law_id="1001",
        title="Байгаль орчныг хамгаалах тухай хууль",
        act_type="Хууль",
        source_url="https://legalinfo.mn/mn/detail?lawId=1001",
        status="active",
        sector="Байгаль орчин",
    )
    text1_v1 = "1 дүгээр зүйл. Зорилт\n1.1. Байгаль орчныг хамгаалах харилцааг зохицуулна."

    entry2 = LegalinfoCatalogEntry(
        law_id="1002",
        title="Татварын тухай хууль",
        act_type="Хууль",
        source_url="https://legalinfo.mn/mn/detail?lawId=1002",
        status="active",
        sector="Татвар ба санхүү",
    )
    text2_v1 = "1 дүгээр зүйл. Татвар\n1.1. Албан татвар төлөх үүргийг тогтооно."

    # Run 1: initial insert of both acts
    report1 = engine.sync(
        [
            SyncCandidateAct(entry=entry1, clean_text=text1_v1),
            SyncCandidateAct(entry=entry2, clean_text=text2_v1),
        ]
    )
    assert report1.inserted == 2
    assert report1.updated == 0
    assert report1.skipped_unchanged == 0
    assert spy_embedder.embed_texts.call_count == 2
    assert state_file.exists()

    # Run 2: entry1 unchanged (should be skipped!), entry2 modified (version -> 2), entry3 repealed (no embed!)
    spy_embedder.embed_texts.reset_mock()
    text2_v2 = (
        "1 дүгээр зүйл. Татвар\n"
        "1.1. Албан татвар төлөх үүргийг тогтооно.\n"
        "1.2. Татварын хувь хэмжээг нэмэгдүүлсэн."
    )
    entry3_repealed = LegalinfoCatalogEntry(
        law_id="1003",
        title="Хуучин хууль",
        act_type="Хууль",
        source_url="https://legalinfo.mn/mn/detail?lawId=1003",
        status="repealed",
        sector="Бусад",
    )

    engine2 = IncrementalSyncEngine(store=store, embedder=spy_embedder, state_path=state_file)
    report2 = engine2.sync(
        [
            SyncCandidateAct(entry=entry1, clean_text=text1_v1),
            SyncCandidateAct(entry=entry2, clean_text=text2_v2),
            SyncCandidateAct(entry=entry3_repealed, clean_text="Хүчингүй болсон"),
        ]
    )

    assert report2.skipped_unchanged == 1
    assert report2.updated == 1
    assert report2.repealed == 1
    assert report2.inserted == 0
    # Embedder called ONLY ONCE (for changed entry2, NOT for unchanged entry1 or repealed entry3)
    assert spy_embedder.embed_texts.call_count == 1

    by_id = {item.law_id: item for item in report2.items}
    assert by_id["1001"].status == "skipped_unchanged"
    assert by_id["1001"].version == 1
    assert by_id["1002"].status == "updated"
    assert by_id["1002"].version == 2
    assert by_id["1003"].status == "repealed"


def test_incremental_sync_refuses_unapproved_paid_bulk_openrouter():
    mock_openrouter = MagicMock()
    mock_openrouter.active_mode = "openrouter"
    engine = IncrementalSyncEngine(store=None, embedder=mock_openrouter)

    acts = [
        SyncCandidateAct(
            entry=LegalinfoCatalogEntry(
                law_id=str(i),
                title=f"Хууль {i}",
                act_type="Хууль",
                source_url=canonical_legalinfo_url(str(i)),
            ),
            clean_text=f"1 дүгээр зүйл. Зорилт\n1.1. Туршилтын заалт {i}.",
        )
        for i in range(15)
    ]

    with pytest.raises(PermissionError, match="--approve-paid-bulk"):
        engine.sync(acts, dry_run=False, approve_paid_bulk=False)
    mock_openrouter.embed_texts.assert_not_called()


# ---------------------------------------------------------------------------
# 5. CLI (scripts/corpus_sync.py) Tests
# ---------------------------------------------------------------------------


def test_corpus_sync_cli_estimate_cost_and_fixtures_and_cron_guard(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    rc = corpus_sync.main(["--estimate-cost", "--num-acts", "800", "--json"])
    assert rc == 0
    est_out = json.loads(capsys.readouterr().out)
    assert est_out["total_provisions"] == 144_000
    assert est_out["requires_human_approval"] is True

    rc_fix = corpus_sync.main(["--fixtures", "--dry-run", "--json"])
    assert rc_fix == 0
    fix_out = json.loads(capsys.readouterr().out)
    assert fix_out["dry_run"] is True
    assert fix_out["total_checked"] == 3
    assert fix_out["inserted"] == 2
    assert fix_out["repealed"] == 1

    # Cron mode must refuse paid bulk run unless --approve-paid-bulk is passed
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-fake-key-for-guard-test")
    rc_cron = corpus_sync.main(["--cron", "--json"])
    assert rc_cron == 2
    cron_out = json.loads(capsys.readouterr().out)
    assert cron_out["status"] == "refused_paid_bulk"


# ---------------------------------------------------------------------------
# 6. Workstream 3A: ajaxList Crawler, Amendments, Status & Budget Guard Tests
# ---------------------------------------------------------------------------


def test_legalinfo_cleaner_extracts_amendments_into_cleaned_act():
    html = """
    <html>
      <head><title>Зөвшөөрлийн тухай хууль</title></head>
      <body>
        <div class="maincontenter">
          <p>1 дүгээр зүйл. Хуулийн зорилт</p>
          <p>1.1. Зөвшөөрөл олгох харилцааг зохицуулна.</p>
          <p>/Энэ хэсгийг 2024 оны 5 дугаар сарын 17-ны өдрийн хуулиар өөрчлөн найруулсан./</p>
          <p>1.2. Бүртгэл хөтөлнө. (Энэ хэсэгт 2025-01-10-ны өдрийн хуулиар өөрчлөлт оруулсан.)</p>
          <p>/Энэ хэсгийг 2024 оны 5 дугаар сарын 17-ны өдрийн хуулиар өөрчлөн найруулсан./</p>
        </div>
      </body>
    </html>
    """
    cleaned = clean_legalinfo_html(html, source_url="https://legalinfo.mn/mn/detail?lawId=7001")
    assert cleaned.stripped_footnotes == 3
    assert cleaned.amendments == [
        {
            "date": "2024 оны 5 дугаар сарын 17-ны өдөр",
            "note": "/Энэ хэсгийг 2024 оны 5 дугаар сарын 17-ны өдрийн хуулиар өөрчлөн найруулсан./",
        },
        {
            "date": "2025-01-10",
            "note": "(Энэ хэсэгт 2025-01-10-ны өдрийн хуулиар өөрчлөлт оруулсан.)",
        },
    ]
    assert "2024 оны 5 дугаар" not in cleaned.clean_text
    assert "2025-01-10" not in cleaned.clean_text


def test_crawler_ajax_list_parsing_post_retry_and_lookalike_status(monkeypatch: pytest.MonkeyPatch):
    import httpx

    page1_html = """
    <div class="law-list-item row">
      <div class="col-md-6">
        <a href="https://legalinfo.mn/mn/detail?lawId=1" class="act-name fw-500">Монгол Улсын Үндсэн хууль</a>
        <a href="https://legalinfo.mn/mn/detail?lawId=1&type=3" class="tab-link">Нэмэлт, өөрчлөлт</a>
      </div>
      <div class="col-md-3" data-block="enacteddate"><span>1992-01-13</span></div>
      <div class="col-md-3" data-block="enforcementdate"><span>1992-02-12</span></div>
    </div>
    <div class="law-list-item row">
      <div class="col-md-6">
        <a href="https://legalinfo.mn/mn/detail?lawId=2" class="act-name fw-500">Хуучин татварын хууль</a>
        <span class="note">Энэ хуулийг 2019 онд хyчингyй болсонд тооцсон.</span>
      </div>
      <div class="col-md-3" data-block="enacteddate"><span>2006-06-29</span></div>
      <div class="col-md-3" data-block="enforcementdate"><span>-</span></div>
    </div>
    """

    calls: list[dict[str, str]] = []
    attempts = {"page1": 0}

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, str]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.request = httpx.Request("POST", "https://legalinfo.mn/mn/ajaxList/")

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=self.request, response=self)  # type: ignore[arg-type]

        def json(self) -> dict[str, str]:
            return self._payload

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, data: dict[str, str]) -> FakeResponse:
            assert url == "https://legalinfo.mn/mn/ajaxList/"
            calls.append(dict(data))
            if data["page"] == "1":
                attempts["page1"] += 1
                if attempts["page1"] == 1:
                    return FakeResponse(503, {})
                return FakeResponse(200, {"Html": page1_html, "word": ""})
            return FakeResponse(200, {"Html": "", "word": ""})

    monkeypatch.setattr(httpx, "Client", FakeClient)

    crawler = LegalinfoCrawler()
    entries = crawler.discover_catalog(
        category_id="27",
        max_pages=5,
        request_delay_s=0.0,
    )
    assert attempts["page1"] == 2  # Retried 503 once and succeeded
    assert calls[0]["filtercategorytypeid"] == "27"
    assert calls[0]["isactive"] == "1"
    assert calls[0]["isvalid"] == "1"
    assert len(entries) == 2

    assert entries[0].law_id == "1"
    assert entries[0].title == "Монгол Улсын Үндсэн хууль"
    assert entries[0].enacted_date == "1992-01-13"
    assert entries[0].effective_date == "1992-02-12"
    assert entries[0].status == "active"

    assert entries[1].law_id == "2"
    assert entries[1].enacted_date == "2006-06-29"
    assert entries[1].effective_date is None
    assert entries[1].status == "repealed"


def test_detail_page_ignores_sidebar_repealed_menu_and_preserves_dates_and_amendments():
    detail_html = """
    <html>
      <head><title>Татварын ерөнхий хууль</title></head>
      <body>
        <ul class="sub-menu">
          <li class="menu-active"><a href="#">Хүчингүй эрх зүйн акт</a></li>
          <li>Хүчингүй болсонд тооцсон жагсаалт</li>
        </ul>
        <div class="maincontenter">
          <p>1 дүгээр зүйл. Хуулийн зорилт</p>
          <p>1.1. Татвар ногдуулах харилцааг зохицуулна.</p>
          <p>/Энэ хэсгийг 2023 оны 07 дугаар сарын 07-ны өдрийн хуулиар нэмсэн./</p>
        </div>
      </body>
    </html>
    """
    entry = LegalinfoCatalogEntry(
        law_id="16000",
        title="Татварын ерөнхий хууль",
        act_type="Хууль",
        source_url="https://legalinfo.mn/mn/detail?lawId=16000",
        status="active",
        enacted_date="2019-03-22",
        effective_date="2020-01-01",
    )
    crawler = LegalinfoCrawler()
    doc = crawler.fetch_and_clean_act(entry, html=detail_html)

    assert doc.entry.status == "active"
    assert doc.entry.enacted_date == "2019-03-22"
    assert doc.entry.effective_date == "2020-01-01"
    assert len(doc.entry.amendments) == 1
    assert doc.entry.amendments[0]["date"] == "2023 оны 07 дугаар сарын 07-ны өдөр"

    repealed_html = """
    <html>
      <head><title>Хуучин хууль</title></head>
      <body>
        <div class="nom-header-top">/Энэ хуулийг 2020 оны 1 дүгээр сарын 10-ны өдрийн хуулиар хyчингyй болсонд тооцсон./</div>
        <div class="maincontenter"><p>1 дүгээр зүйл. Зорилт</p><p>1.1. Хуучин заалт.</p></div>
      </body>
    </html>
    """
    doc_rep = crawler.fetch_and_clean_act(
        LegalinfoCatalogEntry(
            law_id="16001",
            title="Хуучин хууль",
            act_type="Хууль",
            source_url="https://legalinfo.mn/mn/detail?lawId=16001",
            status="active",
        ),
        html=repealed_html,
    )
    assert doc_rep.entry.status == "repealed"


def test_incremental_sync_budget_cap_aborts_before_paid_embed_and_passes_new_fields():
    mock_openrouter = MagicMock()
    mock_openrouter.active_mode = "openrouter"
    mock_openrouter.embed_texts.return_value = [[0.0] * 1024]

    engine = IncrementalSyncEngine(store=None, embedder=mock_openrouter)
    acts = [
        SyncCandidateAct(
            entry=LegalinfoCatalogEntry(
                law_id="b1",
                title="Татварын хууль",
                act_type="Хууль",
                source_url=canonical_legalinfo_url("b1"),
            ),
            clean_text="1 дүгээр зүйл. Зорилт\n1.1. " + ("Татварын зохицуулалт " * 30),
        )
    ]

    with pytest.raises(BudgetExceededError, match="exceeds budget cap"):
        engine.sync(acts, dry_run=False, approve_paid_bulk=True, max_budget_usd=0.000001)
    mock_openrouter.embed_texts.assert_not_called()

    # Verify Top-100 pilot approval allows >10 acts up to 100 within budget, and passes enacted_date/amendments
    captured_kwargs: list[dict] = []

    class RichStore:
        def list_acts(self):
            return []

        def upsert_act(
            self,
            parsed,
            embeddings,
            act_type="Хууль",
            source_url="",
            law_id=None,
            adopted_date=None,
            is_draft=False,
            effective_date=None,
            status=None,
            version=1,
            sector=None,
            content_hash=None,
            enacted_date=None,
            amendments=None,
        ):
            captured_kwargs.append(
                {
                    "law_id": law_id,
                    "enacted_date": enacted_date,
                    "amendments": amendments,
                    "effective_date": effective_date,
                }
            )
            return "act-uuid"

    pilot_acts = [
        SyncCandidateAct(
            entry=LegalinfoCatalogEntry(
                law_id=str(i),
                title=f"Хууль {i}",
                act_type="Хууль",
                source_url=canonical_legalinfo_url(str(i)),
                enacted_date="2024-01-15",
                effective_date="2024-02-01",
                amendments=[{"date": "2025-01-01", "note": "/Энэ хэсгийг өөрчилсөн./"}],
            ),
            clean_text=f"1 дүгээр зүйл. Зорилт\n1.1. Заалт {i}.",
        )
        for i in range(12)
    ]
    pilot_engine = IncrementalSyncEngine(store=RichStore(), embedder=mock_openrouter)
    report = pilot_engine.sync(
        pilot_acts,
        dry_run=False,
        approve_pilot_budget=5.0,
        max_budget_usd=5.0,
    )
    assert report.inserted == 12
    assert mock_openrouter.embed_texts.call_count == 12
    assert captured_kwargs[0]["enacted_date"] == "2024-01-15"
    assert captured_kwargs[0]["amendments"] == [{"date": "2025-01-01", "note": "/Энэ хэсгийг өөрчилсөн./"}]


def test_corpus_sync_cli_live_pilot_ledger_and_store_close(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    sample_entries = [
        LegalinfoCatalogEntry(
            law_id="501",
            title="Зөвшөөрлийн тухай хууль",
            act_type="Хууль",
            source_url="https://legalinfo.mn/mn/detail?lawId=501",
            enacted_date="2022-06-17",
        )
    ]
    sample_html = (
        "<html><head><title>Зөвшөөрлийн тухай хууль</title></head>"
        "<body><div class='maincontenter'>"
        "<p>1 дүгээр зүйл. Зорилт</p>"
        "<p>1.1. Зөвшөөрөл олгох харилцааг зохицуулна.</p>"
        "</div></body></html>"
    )

    monkeypatch.setattr(LegalinfoCrawler, "discover_catalog", lambda self, **kw: sample_entries)
    orig_fetch = LegalinfoCrawler.fetch_and_clean_act
    monkeypatch.setattr(
        LegalinfoCrawler,
        "fetch_and_clean_act",
        lambda self, entry, html=None: orig_fetch(self, entry, html=sample_html),
    )

    closed = {"flag": False}

    class MockStore:
        def list_acts(self):
            return []

        def upsert_act(self, parsed, embeddings, **kwargs):
            return "uuid"

        def close(self):
            closed["flag"] = True

    monkeypatch.setattr(corpus_sync, "create_legal_store", lambda db_url: MockStore())
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")

    rc = corpus_sync.main(["--top-n", "100", "--approve-pilot-budget", "5.0", "--max-budget-usd", "5.0"])
    assert rc == 0
    assert closed["flag"] is True
    out = capsys.readouterr().out
    assert "synced=1" in out
    assert "total_provisions=1" in out
    assert "estimated_cost_usd=$" in out
