"""Sprint 2 unit & integration tests for async jobs, SSE streaming, reranker, and 60-case eval."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import redis

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.reranker import CandidateReranker, RerankStats
from eval.run_benchmark import DEFAULT_DATASET_PATH, run_benchmark
from mn_legal_overlap_mvp import (
    AdaptiveEmbeddingProvider,
    CandidateOverlap,
    MongolianLegalParser,
)
from workers.celery_app import CELERY_BROKER_URL, REDIS_URL, celery_app, is_redis_available
from workers.sse_stream import stream_audit_job_events
from workers.tasks import (
    AuditJobManager,
    InMemoryJobStore,
    format_progress_message,
    run_draft_audit_job,
)


def _make_candidate(
    draft_id: str,
    draft_code: str,
    draft_text: str,
    matched_id: str,
    matched_act: str,
    matched_code: str,
    matched_text: str,
    cosine: float,
    lexical: float,
    term_match: str | None = None,
) -> CandidateOverlap:
    return CandidateOverlap(
        draft_provision_id=draft_id,
        draft_provision_code=draft_code,
        draft_raw_text=draft_text,
        draft_contextual_text=draft_text,
        draft_article_title="Зүйлийн гарчиг",
        matched_act_id=f"act-{matched_id}",
        matched_act_title=matched_act,
        matched_provision_id=matched_id,
        matched_provision_code=matched_code,
        matched_raw_text=matched_text,
        matched_contextual_text=matched_text,
        matched_article_title="Хүчин төгөлдөр зүйл",
        cosine_similarity=cosine,
        lexical_similarity=lexical,
        combined_score=max(cosine, 0.85 if term_match else 0.82 * cosine + 0.18 * lexical),
        term_match=term_match,
    )


def test_reranker_auto_mode_never_loads_heavy_weights(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RERANKER_MODE", raising=False)
    reranker = CandidateReranker(mode="auto")
    assert reranker.active_mode == "hybrid_lexical"
    assert reranker._cross_encoder is None


def test_reranker_reduces_candidates_by_at_least_50_pct_and_keeps_true_overlaps():
    candidates = [
        # 1. EXACT_DUPLICATE + 2 weaker distractors for draft 4.1
        _make_candidate(
            "d-4.1",
            "4.1",
            "4.1. Шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            "m-1",
            "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "7.1",
            "7.1. Шинээр байгуулах болон ажиллаж байгаа үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            cosine=0.92,
            lexical=0.78,
        ),
        _make_candidate(
            "d-4.1",
            "4.1",
            "4.1. Шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            "m-1b",
            "Газрын тухай хууль",
            "12.1",
            "12.1. Газрын кадастрын зураглалыг орон нутгийн захиргаа хөтөлнө.",
            cosine=0.63,
            lexical=0.05,
        ),
        _make_candidate(
            "d-4.1",
            "4.1",
            "4.1. Шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            "m-1c",
            "Усны тухай хууль",
            "9.3",
            "9.3. Усны нөөцийн төлбөрийг улирал тутам төсөвт төвлөрүүлнэ.",
            cosine=0.62,
            lexical=0.04,
        ),
        # 2. NORM_CONTRADICTION + 2 distractors for draft 5.2
        _make_candidate(
            "d-5.2",
            "5.2",
            "5.2. Эрх бүхий байгууллага тусгай зөвшөөрлийг ажлын 5 өдрийн дотор шийдвэрлэх бөгөөд зөвшөөрөлгүйгээр үйл ажиллагаа эхлүүлэхийг зөвшөөрнө.",
            "m-2",
            "Зөвшөөрлийн тухай хууль",
            "5.3",
            "5.3. Эрх бүхий байгууллага зөвшөөрөл олгох эсэхийг ажлын 10 өдрийн дотор шийдвэрлэх бөгөөд зөвшөөрөлгүйгээр үйл ажиллагаа эрхлэхийг хориглоно.",
            cosine=0.76,
            lexical=0.52,
        ),
        _make_candidate(
            "d-5.2",
            "5.2",
            "5.2. Эрх бүхий байгууллага тусгай зөвшөөрлийг ажлын 5 өдрийн дотор шийдвэрлэх бөгөөд зөвшөөрөлгүйгээр үйл ажиллагаа эхлүүлэхийг зөвшөөрнө.",
            "m-2b",
            "Татварын ерөнхий хууль",
            "18.1",
            "18.1. Татварын алба тайлан хүлээн авна.",
            cosine=0.64,
            lexical=0.08,
        ),
        # 3. TERM_CONFLICT + distractor for draft 3.1.1
        _make_candidate(
            "d-3.1.1",
            "3.1.1",
            '3.1.1. "төсөл" гэж зөвхөн улсын төсвөөр барих барилгын ажлыг ойлгоно.',
            "m-3",
            "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "3.1.1",
            '3.1.1. "төсөл" гэж уул уурхай, үйлдвэр, барилга байгууламжийг шинэчлэх, өргөтгөх үйл ажиллагааг ойлгоно.',
            cosine=0.52,
            lexical=0.18,
            term_match="төсөл",
        ),
        _make_candidate(
            "d-3.1.1",
            "3.1.1",
            '3.1.1. "төсөл" гэж зөвхөн улсын төсвөөр барих барилгын ажлыг ойлгоно.',
            "m-3b",
            "Барилгын тухай хууль",
            "10.1",
            "10.1. Барилгын ажлын зураг төслийг магадлалаар баталгаажуулна.",
            cosine=0.62,
            lexical=0.10,
        ),
        # 4. NO_OVERLAP Art. 30 delegating cross-reference (should be filtered out!)
        _make_candidate(
            "d-4.5",
            "4.5",
            "4.5. Байгаль орчны үнэлгээтэй холбогдсон харилцааг Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулиар зохицуулна.",
            "m-4",
            "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "7.1",
            "7.1. Шинээр байгуулах үйлдвэр, уул уурхай нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
            cosine=0.71,
            lexical=0.28,
        ),
        # 5. NO_OVERLAP structural boilerplate (should be filtered out!)
        _make_candidate(
            "d-3.1",
            "3.1",
            "3.1. Энэ хуульд хэрэглэсэн дараах нэр томьёог дор дурдсан утгаар ойлгоно:",
            "m-5",
            "Ашигт малтмалын тухай хууль",
            "4.1",
            "4.1. Энэ хуульд хэрэглэсэн дараах нэр томьёог дор дурдсан утгаар ойлгоно:",
            cosine=0.99,
            lexical=1.0,
        ),
    ]

    reranker = CandidateReranker(mode="hybrid_lexical")
    filtered, stats = reranker.rerank_and_filter(
        candidates,
        max_per_draft=1,
        min_rerank_score=0.45,
        max_total=30,
    )

    assert isinstance(stats, RerankStats)
    assert stats.input_count == 9
    assert stats.output_count == 3
    assert stats.reduction_pct >= 50.0

    kept_pairs = {(c.draft_provision_code, c.matched_provision_id) for c in filtered}
    assert ("4.1", "m-1") in kept_pairs
    assert ("5.2", "m-2") in kept_pairs
    assert ("3.1.1", "m-3") in kept_pairs
    assert all(c.draft_provision_code not in {"4.5", "3.1"} for c in filtered)


def test_audit_job_manager_and_sse_stream_85_provisions():
    async def _run() -> None:
        store = InMemoryJobStore()
        embedder = AdaptiveEmbeddingProvider(provider="mock")
        parser = MongolianLegalParser()

        # Populate active corpus with an overlapping rule
        active_text = (
            "7 дугаар зүйл. Байгаль орчны үнэлгээ\n"
            "7.1. Шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь "
            "байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ заавал хийлгэнэ."
        )
        parsed_active = parser.parse(active_text, "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль")
        active_vecs = embedder.embed_texts([p.contextual_text for p in parsed_active.provisions])
        store.upsert_act(parsed_active, active_vecs, is_draft=False)

        # Build an 85-provision draft bill so progress hits "12/85 заалт шалгагдлаа..." -> "85/85"
        draft_lines = ["1 дүгээр зүйл. Нийтлэг үндэслэл"]
        draft_lines.append(
            "1.1. Шинээр байгуулах үйлдвэр, уул уурхай, барилга байгууламжийн төсөл хэрэгжүүлэгч нь "
            "байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ заавал хийлгэнэ."
        )
        for idx in range(2, 86):
            draft_lines.append(f"{idx} дугаар зүйл. Зохицуулалт {idx}")
            draft_lines.append(f"{idx}.1. Ногоон хөрөнгө оруулалтын {idx} дугаартай сайн дурын дотоод бүртгэл.")

        manager = AuditJobManager(
            job_store=store,
            legal_store=store,
            embedder=embedder,
            reranker=CandidateReranker(mode="hybrid_lexical"),
            parser=parser,
        )
        job_id = manager.submit_local_async(
            {
                "draft_title": "85 зүйлтэй туршилтын хуулийн төсөл",
                "draft_text": "\n".join(draft_lines),
                "threshold": 0.62,
                "top_k": 2,
                "use_llm": False,
                "step_delay_s": 0.002,
            }
        )

        events: list[dict[str, Any]] = []
        async for frame in stream_audit_job_events(
            store,
            job_id,
            poll_interval=0.005,
            timeout_seconds=15.0,
        ):
            assert frame.startswith("data: ")
            assert frame.endswith("\n\n")
            data = json.loads(frame.removeprefix("data: ").strip())
            events.append(data)

        await manager.wait_for_job(job_id, timeout=10.0)

        assert events, "Expected SSE stream events"
        running_messages = [e["message"] for e in events if e["status"] == "running"]
        assert any("/85 заалт шалгагдлаа..." in msg for msg in running_messages)
        assert format_progress_message(12, 85) == "12/85 заалт шалгагдлаа..."

        final_event = events[-1]
        assert final_event["status"] == "completed"
        assert final_event["progress"] == 85
        assert final_event["total"] == 85
        assert "result_json" in final_event
        assert final_event["result_json"]["summary"]["total_draft_provisions"] == 85
        assert final_event["result_json"]["summary"]["total_findings"] >= 1

    asyncio.run(_run())


def test_sse_stream_handles_failed_and_missing_jobs():
    async def _run() -> None:
        store = InMemoryJobStore()
        manager = AuditJobManager(
            job_store=store,
            legal_store=store,
            embedder=AdaptiveEmbeddingProvider(provider="mock"),
        )
        bad_job_id = manager.submit_local_async({"draft_title": "Хоосон төсөл", "draft_text": ""})
        failed_events = [
            json.loads(frame.removeprefix("data: ").strip())
            async for frame in stream_audit_job_events(store, bad_job_id, poll_interval=0.005, timeout_seconds=5.0)
        ]
        await manager.wait_for_job(bad_job_id, timeout=5.0)
        assert failed_events[-1]["status"] == "failed"
        assert failed_events[-1]["error_text"]

        missing_events = [
            json.loads(frame.removeprefix("data: ").strip())
            async for frame in stream_audit_job_events(store, "nonexistent-job-id", poll_interval=0.005, timeout_seconds=5.0)
        ]
        assert len(missing_events) == 1
        assert missing_events[0]["status"] == "failed"

    asyncio.run(_run())


def test_celery_task_submission_and_redis_connectivity():
    assert celery_app.conf.broker_url == CELERY_BROKER_URL
    assert "workers.tasks" in (celery_app.conf.include or [])

    store = InMemoryJobStore()
    manager = AuditJobManager(job_store=store, legal_store=store)
    with patch.object(run_draft_audit_job, "delay") as mock_delay:
        job_id = manager.submit_celery(
            {"draft_title": "Celery тест төсөл", "draft_text": "1.1. Туршилтын заалт."}
        )
        assert job_id
        mock_delay.assert_called_once()
        queued_job = store.get_job(job_id)
        assert queued_job is not None
        assert queued_job["status"] == "queued"

    # Live Redis connectivity verification when redis://127.0.0.1:6379 is reachable
    if is_redis_available(REDIS_URL, timeout=1.0):
        client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1.0, socket_timeout=1.0)
        try:
            assert client.ping() is True
            test_key = "mn_legal:sprint2:redis_smoke"
            client.set(test_key, "ok", ex=10)
            assert client.get(test_key) == b"ok"
            client.delete(test_key)
        finally:
            client.close()


def test_golden_dataset_60_cases_and_zero_cost_benchmark(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    dataset = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    assert len(cases) >= 66
    assert {c["expected_overlap_type"] for c in cases} == {
        "EXACT_DUPLICATE",
        "NORM_CONTRADICTION",
        "TERM_CONFLICT",
        "MANDATE_OVERLAP",
        "NO_OVERLAP",
    }

    report = run_benchmark(dataset_path=DEFAULT_DATASET_PATH, reranker_mode="hybrid_lexical")
    assert report["total_cases"] == len(cases)
    assert report["overall_f1"] >= 0.85
    assert report["hallucination_rate"] == 0.0
    assert report["llm_call_reduction_pct"] >= 50.0
    assert report["gap_check_pass_rate"] >= 0.90


def test_sse_stream_default_timeout_supports_large_bills():
    import inspect

    sig = inspect.signature(stream_audit_job_events)
    default_timeout = sig.parameters["timeout_seconds"].default
    assert isinstance(default_timeout, float) and default_timeout >= 1800.0
