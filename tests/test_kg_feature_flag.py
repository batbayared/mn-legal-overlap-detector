"""KG_INSIGHTS_ENABLED feature flag: "Чиг үүргийн граф" is off by default and fully skipped."""

from __future__ import annotations

import asyncio
import io
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.kg_analyzer import KnowledgeGraphAnalyzer, kg_insights_enabled  # noqa: E402
from exports.mns5140_report import generate_mns5140_docx  # noqa: E402
from mn_legal_overlap_mvp import AdaptiveEmbeddingProvider, MongolianLegalParser  # noqa: E402
from workers.tasks import AuditJobManager, InMemoryJobStore  # noqa: E402

DRAFT_TEXT = (
    "1 дүгээр зүйл. Байгаль орчны үнэлгээ\n"
    "1.1. Шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь "
    "байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ заавал хийлгэнэ.\n"
    "2 дугаар зүйл. Хяналт\n"
    "2.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага хяналт тавина."
)


class _SpyKgAnalyzer(KnowledgeGraphAnalyzer):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def analyze(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().analyze(*args, **kwargs)


@pytest.fixture
def api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    os.environ["EMBEDDING_PROVIDER"] = "mock"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, False), ("", False), ("false", False), ("0", False), ("no", False),
     ("1", True), ("true", True), ("YES", True), (" on ", True)],
)
def test_kg_insights_enabled_parsing(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool) -> None:
    if raw is None:
        monkeypatch.delenv("KG_INSIGHTS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("KG_INSIGHTS_ENABLED", raw)
    assert kg_insights_enabled() is expected


@pytest.mark.parametrize("flag", ["false", "true"])
def test_features_endpoint_health_and_demo_report_flag(api_env: None, monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", flag)
    enabled = flag == "true"
    import main as app_main

    with TestClient(app_main.app) as client:
        f = client.get("/api/v1/features")
        assert f.status_code == 200
        assert f.json() == {"features": {"kg_insights": enabled}}

        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["features"] == {"kg_insights": enabled}

        demo = client.get("/api/v1/demo").json()
        assert demo["features"] == {"kg_insights": enabled}
        if enabled:
            assert len(demo["kg_insights"]) == 3
            assert demo["summary"]["kg_insights_count"] == 3
        else:
            assert demo["kg_insights"] == []
            assert demo["summary"]["kg_insights_count"] == 0


@pytest.mark.parametrize("flag", ["false", "true"])
def test_text_audit_skips_kg_analyzer_and_graph_load_when_disabled(
    api_env: None, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", flag)
    enabled = flag == "true"
    import main as app_main

    with TestClient(app_main.app) as client:
        spy = _SpyKgAnalyzer()
        monkeypatch.setattr(app_main.state, "kg_analyzer", spy)
        graph_loads = {"n": 0}

        def _counting_graph_loader(*a: Any, **kw: Any) -> list[dict[str, Any]]:
            graph_loads["n"] += 1
            return []  # empty -> falls back to list_acts(), same as an empty corpus

        monkeypatch.setattr(
            app_main.state.store, "list_kg_graph_for_active_acts", _counting_graph_loader, raising=False
        )
        resp = client.post(
            "/api/v1/drafts/audit/text",
            json={
                "title": "Туршилтын хуулийн төсөл",
                "raw_text": DRAFT_TEXT,
                "use_llm": False,
                "save_findings": False,
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["features"] == {"kg_insights": enabled}
    if enabled:
        assert spy.calls == 1
        assert graph_loads["n"] == 1
    else:
        assert spy.calls == 0
        assert graph_loads["n"] == 0, "active KG graph must not be loaded when disabled"
        assert body["kg_insights"] == []
        assert body["summary"]["kg_insights_count"] == 0


@pytest.mark.parametrize("flag", ["false", "true"])
def test_worker_job_skips_kg_when_disabled(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", flag)
    enabled = flag == "true"
    store = InMemoryJobStore()
    spy = _SpyKgAnalyzer()
    manager = AuditJobManager(
        job_store=store,
        legal_store=store,
        embedder=AdaptiveEmbeddingProvider(provider="mock"),
        parser=MongolianLegalParser(),
        kg_analyzer=spy,
    )
    graph_loads = {"n": 0}
    original_loader = manager._load_active_kg_graph

    def _counting_loader() -> list[dict[str, Any]]:
        graph_loads["n"] += 1
        return original_loader()

    monkeypatch.setattr(manager, "_load_active_kg_graph", _counting_loader)
    payload = {"draft_title": "Туршилт", "draft_text": DRAFT_TEXT, "use_llm": False}

    sync_result = manager.run_job_sync("job-sync", payload)
    async_result = asyncio.run(manager.run_job_async("job-async", payload))

    for result in (sync_result, async_result):
        assert result["features"] == {"kg_insights": enabled}
        if not enabled:
            assert result["kg_insights"] == []
            assert result["summary"]["kg_insights_count"] == 0
    if enabled:
        assert spy.calls == 2
        assert graph_loads["n"] == 2
    else:
        assert spy.calls == 0
        assert graph_loads["n"] == 0


def _report_with_kg(features: dict[str, bool] | None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "draft_title": "Туршилт",
        "summary": {"kg_insights_count": 1, "zzs_proposals_count": 0},
        "findings": [],
        "gaps": [],
        "kg_insights": [
            {"insight_type": "MANDATE_COLLISION", "severity": "HIGH", "agency_name": "Яам", "involved_laws": []}
        ],
        "zzs_proposals": [],
    }
    if features is not None:
        report["features"] = features
    return report


def _docx_text(report: dict[str, Any]) -> str:
    doc = Document(io.BytesIO(generate_mns5140_docx(report)))
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            parts.extend(c.text for c in row.cells)
    return "\n".join(parts)


def test_mns5140_export_omits_kg_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", "false")
    text = _docx_text(_report_with_kg(None))
    assert "Мэдлэгийн граф" not in text
    assert "МЭДЛЭГИЙН ГРАФЫН" not in text
    assert "III. ЗАРЧМЫН ЗӨРҮҮТЭЙ САНАЛ" in text

    monkeypatch.setenv("KG_INSIGHTS_ENABLED", "true")
    text_on = _docx_text(_report_with_kg(None))
    assert "Мэдлэгийн граф (KG) дүн шинжилгээ" in text_on
    assert "III. МЭДЛЭГИЙН ГРАФЫН (KG)" in text_on
    assert "IV. ЗАРЧМЫН ЗӨРҮҮТЭЙ САНАЛ" in text_on

    # A report produced while the feature was off stays KG-free even if the flag is now on.
    text_old = _docx_text(_report_with_kg({"kg_insights": False}))
    assert "МЭДЛЭГИЙН ГРАФЫН" not in text_old
