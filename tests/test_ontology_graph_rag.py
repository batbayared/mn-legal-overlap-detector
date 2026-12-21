"""Offline/cost-free tests for `ontology-anything` schema, plugin, and Multi-Hop Graph RAG."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.graph_rag import LegalGraphRAGEngine, _hub_idf_weight  # noqa: E402
from ai.ontology_engine import (  # noqa: E402
    DEFAULT_PLUGIN_PATH,
    DEFAULT_SCHEMA_PATH,
    OntologyAnythingEngine,
    resolve_ontology_anything_bin,
)
from ai.reranker import CandidateReranker  # noqa: E402
from llm_overlap_auditor import LegislativeOverlapAuditor  # noqa: E402
from mn_legal_overlap_mvp import (  # noqa: E402
    AdaptiveEmbeddingProvider,
    CandidateOverlap,
    MongolianLegalParser,
)
from workers.tasks import AuditJobManager, InMemoryJobStore  # noqa: E402

SAMPLE_LAW_A = (
    "1 дүгээр зүйл. Хуулийн зорилт\n"
    "1.1. Санхүүгийн зохицуулах хороо нь төлбөрийн үйлчилгээ эрхлэх тусгай зөвшөөрөл олгох, сунгах, хүчингүй болгох эрхийг хэрэгжүүлнэ.\n"
    "1.2. Энд хэрэглэх \"төлбөрийн систем\" гэж мөнгөн гүйлгээг дамжуулах дэд бүтцийг ойлгоно.\n"
    "1.3. Зөвшөөрөлгүйгээр төлбөрийн үйлчилгээ эрхлэхийг хориглоно.\n"
    "1.4. Энэ хуулийг зөрчсөн этгээдэд Зөрчлийн тухай хуульд заасан хариуцлага хүлээлгэнэ."
)

SAMPLE_LAW_B = (
    "5 дугаар зүйл. Хяналт ба зөвшөөрөл\n"
    "5.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага тусгай зөвшөөрөл олгох, сунгах, хүчингүй болгох шийдвэр гаргана.\n"
    "5.2. Улсын хяналт хэрэгжүүлэх журмыг Засгийн газар батална."
)

SAMPLE_DRAFT = (
    "1 дүгээр зүйл. Нийтлэг үндэслэл\n"
    "1.1. \"төлбөрийн систем\" гэж зөвхөн банк хоорондын цахим сүлжээг ойлгоно.\n"
    "1.2. Санхүүгийн зохицуулах хороо нь төлбөрийн үйлчилгээний тусгай зөвшөөрөл олгох, сунгах, хүчингүй болгох чиг үүргийг хэрэгжүүлнэ.\n"
    "1.3. Энэ хууль нь Зөвшөөрөл, мэдэгдлийн тухай хуультай уялдана."
)


@pytest.fixture
def api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("KG_INSIGHTS_ENABLED", "false")
    os.environ["EMBEDDING_PROVIDER"] = "mock"


def test_ontology_anything_cli_schema_and_plugin_verified(tmp_path: Path) -> None:
    bin_path = resolve_ontology_anything_bin()
    if not bin_path:
        pytest.skip("ontology-anything CLI суулгаагүй байна")

    txt_file = tmp_path / "draft.txt"
    txt_file.write_text(f"ХУУЛИЙН НЭР: Туршилтын хуулийн төсөл\n{SAMPLE_LAW_A}", encoding="utf-8")

    proc = subprocess.run(
        [
            bin_path,
            "extract",
            str(txt_file),
            "--schema",
            str(DEFAULT_SCHEMA_PATH),
            "--strategy",
            str(DEFAULT_PLUGIN_PATH),
            "-m",
            "strict",
            "--title",
            "Туршилтын хуулийн төсөл",
            "-f",
            "property_graph",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode in (0, 3), proc.stderr
    pg = json.loads(proc.stdout)
    assert len(pg.get("entities", [])) >= 4
    assert len(pg.get("relations", [])) >= 3
    assert pg.get("held", []) == []

    types = {e["type"] for e in pg["entities"]}
    assert "StateOrgan" in types
    assert "LegalTerm" in types
    assert "PermitLicense" in types
    assert "Prohibition" in types
    for e in pg["entities"]:
        assert all(p.get("verified") is True for p in (e.get("provenance") or []))


def test_hub_idf_weighting_penalizes_common_organs() -> None:
    rare_organ_w = _hub_idf_weight("StateOrgan", 2)
    mega_hub_w = _hub_idf_weight("StateOrgan", 500)
    term_w = _hub_idf_weight("LegalTerm", 1)
    assert term_w > rare_organ_w > mega_hub_w
    assert mega_hub_w < 0.20


def test_graph_rag_1hop_2hop_and_rrf_fusion() -> None:
    store = InMemoryJobStore()
    parser = MongolianLegalParser()
    embedder = AdaptiveEmbeddingProvider(provider="mock")

    parsed_a = parser.parse(SAMPLE_LAW_A, "Төлбөрийн үйлчилгээний тухай хууль")
    store.upsert_act(parsed_a, embedder.embed_texts([p.contextual_text for p in parsed_a.provisions]), source_url="https://legalinfo.mn/mn/detail?lawId=1001")

    parsed_b = parser.parse(SAMPLE_LAW_B, "Байгаль орчны хяналтын тухай хууль")
    store.upsert_act(parsed_b, embedder.embed_texts([p.contextual_text for p in parsed_b.provisions]), source_url="https://legalinfo.mn/mn/detail?lawId=1002")

    parsed_draft = parser.parse(SAMPLE_DRAFT, "Цахим төлбөрийн тухай хуулийн төсөл")
    draft_embs = embedder.embed_texts([p.contextual_text for p in parsed_draft.provisions])

    engine = OntologyAnythingEngine()
    draft_ont = engine.extract_draft_ontology(parsed_draft, SAMPLE_DRAFT, use_llm=False)
    assert len(draft_ont.entities) >= 3

    # Pre-seed one vector candidate on 1.1 -> Law A 1.2 so we verify hybrid+graph_rag fusion
    law_a_term_prov = parsed_a.provisions[1]
    vec_cand = CandidateOverlap(
        draft_provision_id=parsed_draft.provisions[0].id,
        draft_provision_code=parsed_draft.provisions[0].provision_code,
        draft_raw_text=parsed_draft.provisions[0].raw_text,
        draft_contextual_text=parsed_draft.provisions[0].contextual_text,
        draft_article_title=parsed_draft.provisions[0].article_title,
        matched_act_id="act-a",
        matched_act_title="Төлбөрийн үйлчилгээний тухай хууль",
        matched_provision_id=law_a_term_prov.id,
        matched_provision_code=law_a_term_prov.provision_code,
        matched_raw_text=law_a_term_prov.raw_text,
        matched_contextual_text=law_a_term_prov.contextual_text,
        matched_article_title=law_a_term_prov.article_title,
        cosine_similarity=0.72,
        lexical_similarity=0.40,
        combined_score=0.72,
        term_match="төлбөрийн систем",
    )

    graph_rag = LegalGraphRAGEngine(engine)
    fused, payload = graph_rag.retrieve_and_fuse(
        parsed=parsed_draft,
        draft_ontology=draft_ont,
        vector_candidates=[vec_cand],
        store=store,
        draft_embeddings=draft_embs,
    )

    assert vec_cand.retrieval_source == "hybrid+graph_rag"
    assert vec_cand.graph_score > 0.0
    assert vec_cand.combined_score > 0.72
    assert len(vec_cand.shared_entities) >= 1

    # Verify both 1-hop (Law A) and true 2-hop (via shared Competence/PermitLicense to Law B) paths are surfaced
    paths = payload["paths"]
    assert any(p["hop_count"] == 1 for p in paths)
    assert any(p["hop_count"] == 2 for p in paths)
    assert payload["stats"]["graph_candidates_added"] >= 1
    assert any(c.retrieval_source == "graph_rag" for c in fused)
    assert "graph LR" in payload["mermaid"]


def test_reranker_graph_bonus_and_llm_prompt_context() -> None:
    reranker = CandidateReranker(mode="hybrid_lexical")
    base_cand = CandidateOverlap(
        draft_provision_id="d1",
        draft_provision_code="1.1",
        draft_raw_text="Санхүүгийн зохицуулах хороо тусгай зөвшөөрөл олгоно.",
        draft_contextual_text="Санхүүгийн зохицуулах хороо тусгай зөвшөөрөл олгоно.",
        draft_article_title="Зөвшөөрөл",
        matched_act_id="a1",
        matched_act_title="Зөвшөөрлийн тухай хууль",
        matched_provision_id="m1",
        matched_provision_code="5.1",
        matched_raw_text="Эрх бүхий байгууллага тусгай зөвшөөрөл олгоно.",
        matched_contextual_text="Эрх бүхий байгууллага тусгай зөвшөөрөл олгоно.",
        matched_article_title="Зөвшөөрөл",
        cosine_similarity=0.55,
        lexical_similarity=0.30,
        combined_score=0.55,
    )
    score_plain = reranker.score_hybrid_lexical(base_cand)
    base_cand.graph_score = 0.80
    base_cand.shared_entities = ["тусгай зөвшөөрөл"]
    base_cand.graph_paths = ["[Төсөл §1.1] → (тусгай зөвшөөрөл) ← [Зөвшөөрлийн тухай хууль §5.1]"]
    score_with_graph = reranker.score_hybrid_lexical(base_cand)
    assert score_with_graph > score_plain

    # Boilerplate guard still zeroes score even when graph_score > 0
    boiler = CandidateOverlap(
        draft_provision_id="d2",
        draft_provision_code="1.2",
        draft_raw_text="1.2. Байгаль орчны тухай хууль тогтоомж нь Монгол Улсын Үндсэн хууль, бусад хуулиас бүрдэнэ.",
        draft_contextual_text="1.2. Байгаль орчны тухай хууль тогтоомж нь Монгол Улсын Үндсэн хууль, бусад хуулиас бүрдэнэ.",
        draft_article_title="Хууль тогтоомж",
        matched_act_id="a1",
        matched_act_title="Татварын ерөнхий хууль",
        matched_provision_code="2.1",
        matched_provision_id="m2",
        matched_raw_text="2.1. Татварын хууль тогтоомж нь Үндсэн хуулиас бүрдэнэ.",
        matched_contextual_text="2.1. Татварын хууль тогтоомж нь Үндсэн хуулиас бүрдэнэ.",
        matched_article_title="Хууль тогтоомж",
        cosine_similarity=0.80,
        lexical_similarity=0.50,
        combined_score=0.80,
        graph_score=0.90,
    )
    assert reranker.score_hybrid_lexical(boiler) == 0.0

    # Verify LegislativeOverlapAuditor injects Graph RAG paths into prompt & propagates metadata
    captured: list[list[dict[str, str]]] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs["messages"])
            payload = {
                "overlap_type": "MANDATE_OVERLAP",
                "severity": "MEDIUM",
                "confidence": 0.86,
                "violated_law_article": "Зөвшөөрлийн тухай хууль, 5.1",
                "legal_reasoning": "Тусгай зөвшөөрөл олгох бүрэн эрх давхцаж байна.",
                "suggested_draft_revision": "1.1. Зөвшөөрлийн тухай хуулийн 5.1-ийг баримтална.",
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
            )

    auditor = LegislativeOverlapAuditor(api_key="test-key", use_two_tier=False)
    auditor.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))  # type: ignore[assignment]
    res = asyncio.run(auditor.audit_pair(base_cand, use_llm=True))
    assert captured and "ОНТОЛОГИ & GRAPH RAG ХОЛБООСЫН ЗАМ" in captured[0][1]["content"]
    assert res["graph_score"] == 0.80
    assert res["shared_entities"] == ["тусгай зөвшөөрөл"]


def test_worker_and_fastapi_ontology_endpoints(api_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api_test.db'}")
    import main as app_main

    # 1. Worker run_job_sync & run_job_async include ontology_graph_rag while keeping features exact
    store = InMemoryJobStore()
    parser = MongolianLegalParser()
    embedder = AdaptiveEmbeddingProvider(provider="mock")
    parsed_a = parser.parse(SAMPLE_LAW_A, "Төлбөрийн үйлчилгээний тухай хууль")
    store.upsert_act(parsed_a, embedder.embed_texts([p.contextual_text for p in parsed_a.provisions]))

    manager = AuditJobManager(job_store=store, legal_store=store, embedder=embedder, parser=parser)
    sync_rep = manager.run_job_sync("job-s1", {"draft_title": "Төсөл", "draft_text": SAMPLE_DRAFT, "use_llm": False})
    async_rep = asyncio.run(manager.run_job_async("job-a1", {"draft_title": "Төсөл", "draft_text": SAMPLE_DRAFT, "use_llm": False}))
    for rep in (sync_rep, async_rep):
        assert rep["features"] == {"kg_insights": False}
        assert "ontology_graph_rag" in rep
        assert rep["summary"]["ontology_entities_count"] >= 2

    # 2. FastAPI endpoints
    with TestClient(app_main.app) as client:
        assert client.get("/api/v1/features").json() == {"features": {"kg_insights": False}}
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["features"] == {"kg_insights": False}
        assert "ontology" in hj and "available" in hj["ontology"]

        st = client.get("/api/v1/ontology/stats")
        assert st.status_code == 200
        assert "cli" in st.json() and "corpus" in st.json()

        ext = client.post(
            "/api/v1/ontology/extract",
            data={"raw_text": SAMPLE_DRAFT, "title": "Тест", "output_format": "mermaid", "use_llm": "false"},
        )
        assert ext.status_code == 200, ext.text
        assert "graph LR" in ext.json()["content"]

        # Seed active law in app_main.state.store for Graph RAG query
        app_main.state.store.upsert_act(
            parsed_a,
            app_main.state.embedder.embed_texts([p.contextual_text for p in parsed_a.provisions]),
        )
        qres = client.post(
            "/api/v1/ontology/graph-rag/query",
            json={"query": "тусгай зөвшөөрөл Санхүүгийн зохицуулах хороо", "hops": 2},
        )
        assert qres.status_code == 200, qres.text
        qbody = qres.json()
        assert len(qbody["matched_entities"]) >= 1
        assert len(qbody["paths"]) >= 1

        ent_404 = client.get("/api/v1/ontology/entity/non-existent-id")
        assert ent_404.status_code == 404

        audit_res = client.post(
            "/api/v1/drafts/audit/text",
            json={
                "title": "Цахим төлбөрийн төсөл",
                "raw_text": SAMPLE_DRAFT,
                "use_llm": False,
                "save_findings": False,
                "use_graph_rag": True,
            },
        )
        assert audit_res.status_code == 200, audit_res.text
        abody = audit_res.json()
        assert abody["features"] == {"kg_insights": False}
        assert "ontology_graph_rag" in abody
        assert abody["ontology_graph_rag"]["stats"]["draft_entities"] >= 2
