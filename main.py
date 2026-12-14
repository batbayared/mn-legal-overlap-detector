"""FastAPI REST API for the Mongolian Legislative Overlap, Gap & Contradiction Detection System."""

from __future__ import annotations

import asyncio
import base64
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, LegalGapDetector, resolve_verified_legalinfo_url
from ai.kg_analyzer import KnowledgeGraphAnalyzer
from ai.reranker import CandidateReranker
from ai.zzs_generator import ZZSCompanionGenerator
from corpus.extended_parser import ExtendedMongolianLegalParser
from legalinfo_cleaner import (
    CleanedAct,
    clean_docx_bytes,
    clean_legalinfo_html,
    fetch_legalinfo_html,
)
from llm_overlap_auditor import LegislativeOverlapAuditor
from mn_legal_overlap_mvp import (
    AdaptiveEmbeddingProvider,
    create_legal_store,
)
from workers.sse_stream import stream_audit_job_events
from workers.tasks import AuditJobManager, InMemoryJobStore

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")


class IngestUrlRequest(BaseModel):
    url: str = Field(..., description="Legalinfo.mn detail URL")
    act_type: str = Field(default="Хууль")
    title_override: Optional[str] = None
    keep_tables: bool = False
    use_playwright_fallback: bool = True


class AppState:
    store: Any
    job_store: Any
    parser: ExtendedMongolianLegalParser
    embedder: AdaptiveEmbeddingProvider
    auditor: LegislativeOverlapAuditor
    reranker: CandidateReranker
    gap_detector: LegalGapDetector
    kg_analyzer: KnowledgeGraphAnalyzer
    zzs_generator: ZZSCompanionGenerator
    job_manager: AuditJobManager


state = AppState()


def init_runtime() -> None:
    load_dotenv(BASE_DIR / ".env", override=False)
    state.store = create_legal_store(os.getenv("DATABASE_URL"))
    state.job_store = state.store if hasattr(state.store, "create_job") else InMemoryJobStore()
    state.parser = ExtendedMongolianLegalParser()
    state.embedder = AdaptiveEmbeddingProvider()
    state.auditor = LegislativeOverlapAuditor()
    state.reranker = CandidateReranker()
    state.gap_detector = LegalGapDetector()
    state.kg_analyzer = KnowledgeGraphAnalyzer()
    state.zzs_generator = ZZSCompanionGenerator()
    state.job_manager = AuditJobManager(
        job_store=state.job_store,
        legal_store=state.store,
        parser=state.parser,
        embedder=state.embedder,
        auditor=state.auditor,
        reranker=state.reranker,
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_runtime()
    yield


app = FastAPI(
    title="Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем",
    version="1.0.0",
    description="Mongolian Legislative Overlap, Gap & Contradiction Detection System",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _ingest_cleaned_act_sync(cleaned: CleanedAct, is_draft: bool = False) -> dict[str, Any]:
    parsed = state.parser.parse(cleaned.clean_text, cleaned.title)
    if not parsed.provisions:
        raise ValueError(f"'{cleaned.title}' баримт бичгээс зүйл, заалт олдсонгүй.")
    embeddings = state.embedder.embed_texts([p.contextual_text for p in parsed.provisions])
    act_id = state.store.upsert_act(
        parsed=parsed,
        embeddings=embeddings,
        act_type=cleaned.act_type,
        source_url=cleaned.source_url,
        law_id=cleaned.law_id,
        adopted_date=cleaned.adopted_date,
        is_draft=is_draft,
    )
    return {
        "act_id": act_id,
        "title": parsed.title,
        "act_type": cleaned.act_type,
        "law_id": cleaned.law_id,
        "adopted_date": cleaned.adopted_date,
        "provisions_indexed": len(parsed.provisions),
        "definitions_indexed": len(parsed.definitions),
        "kg_entities_indexed": len(parsed.entities),
        "stripped_footnotes": cleaned.stripped_footnotes,
        "stripped_tables": cleaned.stripped_tables,
    }


def _ensure_ready() -> None:
    if not hasattr(state, "store"):
        init_runtime()


@app.get("/health")
async def health() -> dict[str, Any]:
    _ensure_ready()
    db_stats = await asyncio.to_thread(state.store.stats)
    return {
        "status": "ok",
        "backend": state.store.backend_name,
        "embedding_mode": state.embedder.active_mode,
        "embedding_model": state.embedder.active_model,
        "llm_model": state.auditor.model,
        "llm_configured": bool(state.auditor.api_key),
        "available_ram_gb": state.embedder.available_ram_gb(),
        **db_stats,
    }


@app.post("/api/v1/db/init")
async def db_init() -> dict[str, Any]:
    _ensure_ready()
    await asyncio.to_thread(state.store.init_schema)
    db_stats = await asyncio.to_thread(state.store.stats)
    return {"status": "initialized", "backend": state.store.backend_name, **db_stats}


@app.get("/api/v1/laws")
async def list_laws() -> dict[str, Any]:
    _ensure_ready()
    acts = await asyncio.to_thread(state.store.list_acts)
    return {"acts": acts, "count": len(acts)}


@app.post("/api/v1/laws/ingest/url")
async def ingest_law_url(req: IngestUrlRequest) -> dict[str, Any]:
    _ensure_ready()
    try:
        html = await asyncio.to_thread(
            fetch_legalinfo_html,
            req.url,
            req.use_playwright_fallback,
        )
        cleaned = await asyncio.to_thread(
            clean_legalinfo_html,
            html,
            req.url,
            req.keep_tables,
            req.title_override,
            req.act_type,
        )
        summary = await asyncio.to_thread(_ingest_cleaned_act_sync, cleaned, False)
        return {"status": "ingested", **summary}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/laws/ingest/docx")
async def ingest_law_docx(
    file: UploadFile = File(...),
    act_type: str = Form("Хууль"),
    title_override: Optional[str] = Form(None),
    keep_tables: bool = Form(False),
) -> dict[str, Any]:
    _ensure_ready()
    try:
        payload = await file.read()
        cleaned = await asyncio.to_thread(
            clean_docx_bytes,
            payload,
            file.filename or "uploaded_law.docx",
            keep_tables,
            title_override,
            act_type,
        )
        summary = await asyncio.to_thread(_ingest_cleaned_act_sync, cleaned, False)
        return {"status": "ingested", **summary}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/drafts/audit/docx")
async def audit_draft_docx(
    file: UploadFile = File(...),
    threshold: float = Form(0.62),
    top_k: int = Form(2),
    use_llm: bool = Form(True),
    use_reranker: bool = Form(True),
    keep_tables: bool = Form(False),
    save_findings: bool = Form(True),
) -> dict[str, Any]:
    _ensure_ready()
    try:
        payload = await file.read()
        cleaned = await asyncio.to_thread(
            clean_docx_bytes,
            payload,
            file.filename or "draft_law.docx",
            keep_tables,
            None,
            "Хуулийн төсөл",
        )
        parsed = await asyncio.to_thread(state.parser.parse, cleaned.clean_text, cleaned.title)
        if not parsed.provisions:
            raise HTTPException(
                status_code=422,
                detail="Хуулийн төслөөс бүтэцлэгдсэн зүйл, заалт олдсонгүй. Дугаарлалтыг шалгана уу.",
            )

        draft_embeddings = await asyncio.to_thread(
            state.embedder.embed_texts,
            [p.contextual_text for p in parsed.provisions],
        )

        draft_act_id: Optional[str] = None
        if save_findings:
            draft_act_id = await asyncio.to_thread(
                state.store.upsert_act,
                parsed,
                draft_embeddings,
                "Хуулийн төсөл",
                cleaned.source_url,
                None,
                cleaned.adopted_date,
                True,
            )

        raw_candidates = await asyncio.to_thread(
            state.store.find_candidate_overlaps,
            parsed.provisions,
            draft_embeddings,
            parsed.definitions,
            threshold,
            top_k,
        )

        rerank_stats_dict: dict[str, Any] = {
            "input_count": len(raw_candidates),
            "output_count": len(raw_candidates),
            "reduction_pct": 0.0,
            "mode": "disabled",
        }
        candidates = raw_candidates
        if use_reranker and raw_candidates:
            candidates, rerank_stats = await asyncio.to_thread(
                state.reranker.rerank_and_filter,
                raw_candidates,
            )
            rerank_stats_dict = asdict(rerank_stats)

        raw_findings = await state.auditor.audit_candidates(
            candidates,
            use_llm=use_llm,
            max_concurrency=5,
        )

        # Keep meaningful findings first; keep NO_OVERLAP only when explicitly low-noise or for transparency
        findings = [f for f in raw_findings if f["overlap_type"] != "NO_OVERLAP"]
        # Deduplicate per (draft_provision_code, matched_act_title, matched_provision_code)
        deduped: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for f in findings:
            key = (f["draft_provision_code"], f["matched_act_title"], f["matched_provision_code"])
            if key not in seen_keys:
                seen_keys.add(key)
                if not f.get("matched_source_url"):
                    f["matched_source_url"] = resolve_verified_legalinfo_url(f.get("matched_act_title", ""))
                f.setdefault("disclaimer", PRELIMINARY_DISCLAIMER_MN)
                deduped.append(f)

        severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "NONE": 3}
        deduped.sort(key=lambda x: (severity_order.get(x["severity"], 9), -x["combined_score"]))

        if save_findings and draft_act_id and deduped:
            await asyncio.to_thread(state.store.save_findings, draft_act_id, deduped)

        gaps = await asyncio.to_thread(state.gap_detector.analyze, parsed, cleaned.clean_text)
        active_acts = await asyncio.to_thread(state.store.list_acts)
        active_graph = [a for a in active_acts if not a.get("is_draft")]
        kg_insights = await asyncio.to_thread(state.kg_analyzer.analyze, parsed, active_graph, deduped)
        zzs_proposals = await asyncio.to_thread(state.zzs_generator.generate, parsed.title, deduped, gaps)

        summary_counts = {
            "total_draft_provisions": len(parsed.provisions),
            "candidate_pairs_evaluated": len(candidates),
            "raw_candidates_before_rerank": len(raw_candidates),
            "total_findings": len(deduped),
            "high_severity": sum(1 for f in deduped if f["severity"] == "HIGH"),
            "medium_severity": sum(1 for f in deduped if f["severity"] == "MEDIUM"),
            "low_severity": sum(1 for f in deduped if f["severity"] == "LOW"),
            "exact_duplicate": sum(1 for f in deduped if f["overlap_type"] == "EXACT_DUPLICATE"),
            "mandate_overlap": sum(1 for f in deduped if f["overlap_type"] == "MANDATE_OVERLAP"),
            "norm_contradiction": sum(1 for f in deduped if f["overlap_type"] == "NORM_CONTRADICTION"),
            "term_conflict": sum(1 for f in deduped if f["overlap_type"] == "TERM_CONFLICT"),
            "gaps_detected": len(gaps),
            "kg_insights_count": len(kg_insights),
            "zzs_proposals_count": len(zzs_proposals),
        }

        return {
            "draft_title": parsed.title,
            "filename": file.filename,
            "threshold": threshold,
            "use_llm": use_llm,
            "embedding_mode": state.embedder.active_mode,
            "embedding_model": state.embedder.active_model,
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "rerank_stats": rerank_stats_dict,
            "summary": summary_counts,
            "findings": deduped,
            "gaps": [asdict(g) for g in gaps],
            "kg_insights": [asdict(k) for k in kg_insights],
            "zzs_proposals": [asdict(z) for z in zzs_proposals],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/jobs/audit")
async def create_audit_job(
    file: Optional[UploadFile] = File(None),
    raw_text: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    threshold: float = Form(0.62),
    top_k: int = Form(2),
    use_llm: bool = Form(True),
    use_celery: bool = Form(False),
    sector: Optional[str] = Form(None),
) -> dict[str, Any]:
    _ensure_ready()
    if file is None and not (raw_text and raw_text.strip()):
        raise HTTPException(status_code=422, detail="Either .docx file or raw_text must be provided.")

    payload: dict[str, Any] = {
        "threshold": threshold,
        "top_k": top_k,
        "use_llm": use_llm,
        "sector": sector,
        "draft_title": title or (file.filename if file else "Хуулийн төсөл"),
    }
    if file is not None:
        file_bytes = await file.read()
        payload["docx_b64"] = base64.b64encode(file_bytes).decode("ascii")
        payload["filename"] = file.filename or "draft_law.docx"
    else:
        payload["draft_text"] = raw_text

    if use_celery:
        job_id = await asyncio.to_thread(state.job_manager.submit_celery, payload)
    else:
        job_id = state.job_manager.submit_local_async(payload)

    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/api/v1/jobs/{job_id}",
        "stream_url": f"/api/v1/jobs/{job_id}/stream",
    }


@app.get("/api/v1/jobs/{job_id}")
async def get_audit_job(job_id: str) -> dict[str, Any]:
    _ensure_ready()
    job = await asyncio.to_thread(state.job_store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@app.get("/api/v1/jobs/{job_id}/stream")
async def stream_audit_job(job_id: str):
    _ensure_ready()
    return StreamingResponse(
        stream_audit_job_events(state.job_store, job_id, poll_interval=0.1),
        media_type="text/event-stream",
    )


@app.get("/api/v1/demo")
async def demo_audit() -> dict[str, Any]:
    """Built-in demo payload showcasing all 4 legislative overlap categories."""
    findings = [
        {
            "draft_provision_code": "4.1",
            "draft_article_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээ",
            "draft_raw_text": (
                "4.1. Төсөл хэрэгжүүлэгч нь шинээр байгуулах болон ажиллаж байгаа үйлдвэр, уул уурхай, "
                "барилга байгууламжийг өргөтгөхдөө байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
            ),
            "matched_act_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "matched_provision_code": "7.1",
            "matched_article_title": "Байгаль орчны нөлөөллийн үнэлгээ",
            "matched_raw_text": (
                "7.1. Шинээр байгуулах болон ажиллаж байгаа үйлдвэр, үйлчилгээ, уул уурхай, барилга байгууламжийг "
                "шинэчлэх, өргөтгөх төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ."
            ),
            "cosine_similarity": 0.94,
            "lexical_similarity": 0.72,
            "combined_score": 0.94,
            "overlap_type": "EXACT_DUPLICATE",
            "severity": "HIGH",
            "confidence": 0.97,
            "violated_law_article": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулийн 7 дугаар зүйлийн 7.1 дэх хэсэг",
            "legal_reasoning": (
                "Төслийн 4.1 дэх хэсэг нь хүчин төгөлдөр хуулиар нэгэнт тогтоосон үүргийг үгчлэн давхардуулж байна. "
                "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлийн дагуу шууд ишлэл хийх шаардлагатай."
            ),
            "suggested_draft_revision": (
                "4.1. Төслийн байгаль орчинд нөлөөлөх байдлын үнэлгээтэй холбогдсон харилцааг "
                "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулийн 7 дугаар зүйлийн 7.1 дэх хэсгээр зохицуулна."
            ),
            "auditor_model": "demo-showcase",
        },
        {
            "draft_provision_code": "5.2",
            "draft_article_title": "Тусгай зөвшөөрөл олгох хугацаа",
            "draft_raw_text": (
                "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг хүлээн авснаас хойш "
                "ажлын 5 өдрийн дотор шийдвэрлэж хариу өгөх бөгөөд зөвшөөрөлгүйгээр үйл ажиллагаа эхлүүлэхийг зөвшөөрнө."
            ),
            "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "matched_provision_code": "5.3",
            "matched_article_title": "Зөвшөөрөл олгох хугацаа",
            "matched_raw_text": (
                "5.3. Эрх бүхий байгууллага зөвшөөрөл олгох эсэхийг ажлын 10 өдрийн дотор шийдвэрлэнэ. "
                "Зөвшөөрөл авалгүйгээр зөвшөөрөлтэй үйл ажиллагаа эрхлэхийг хориглоно."
            ),
            "cosine_similarity": 0.87,
            "lexical_similarity": 0.54,
            "combined_score": 0.87,
            "overlap_type": "NORM_CONTRADICTION",
            "severity": "HIGH",
            "confidence": 0.95,
            "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5 дугаар зүйлийн 5.3 дахь хэсэг",
            "legal_reasoning": (
                "Төсөлд шийдвэрлэх хугацааг ажлын 5 өдөр болгож зөрүүтэй тогтоосноос гадна хүчин төгөлдөр хуулиар "
                "шууд хориглосон зөвшөөрөлгүй үйл ажиллагааг зөвшөөрсөн нь Хууль тогтоомжийн тухай хуулийн 29-р зүйлтэй зөрчилдөж байна."
            ),
            "suggested_draft_revision": (
                "5.2. Тусгай зөвшөөрөл олгох хугацаа болон нөхцөлийг Зөвшөөрөл, мэдэгдлийн тухай хуулийн "
                "5 дугаар зүйлийн 5.3 дахь хэсэгт нийцүүлэн мөрдөнө."
            ),
            "auditor_model": "demo-showcase",
        },
        {
            "draft_provision_code": "3.1.1",
            "draft_article_title": "Хуулийн нэр томьёоны тодорхойлолт",
            "draft_raw_text": (
                '3.1.1."төсөл" гэж зөвхөн улсын төсвийн хөрөнгө оруулалтаар хэрэгжүүлэх 5 тэрбум төгрөгөөс дээш '
                "өртөгтэй барилгын ажлыг ойлгоно."
            ),
            "matched_act_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "matched_provision_code": "3.1.1",
            "matched_article_title": "Хуулийн нэр томьёоны тодорхойлолт",
            "matched_raw_text": (
                '3.1.1."төсөл" гэж шинээр байгуулах болон ажиллаж байгаа үйлдвэр, үйлчилгээ, уул уурхай, '
                "барилга байгууламж, тэдгээрийг шинэчлэх, өргөтгөх зэрэг үйл ажиллагааг;"
            ),
            "cosine_similarity": 0.78,
            "lexical_similarity": 0.35,
            "combined_score": 0.85,
            "overlap_type": "TERM_CONFLICT",
            "severity": "HIGH",
            "confidence": 0.94,
            "violated_law_article": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулийн 3 дугаар зүйлийн 3.1.1 дэх заалт",
            "legal_reasoning": (
                '"Төсөл" хэмээх суурь нэр томьёог хүчин төгөлдөр хуулиас явцуу утгаар дахин тодорхойлсон нь '
                "хуулийн нэр томьёоны нэгдмэл байдлыг алдагдуулж байна."
            ),
            "suggested_draft_revision": (
                '3.1.1."төсөл" гэж Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулийн '
                "3 дугаар зүйлийн 3.1.1-д заасан утгаар ойлгоно."
            ),
            "auditor_model": "demo-showcase",
        },
        {
            "draft_provision_code": "6.3",
            "draft_article_title": "Төрийн байгууллагын бүрэн эрх",
            "draft_raw_text": (
                "6.3. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь байгаль орчны "
                "мэдээллийн нэгдсэн сан бүрдүүлэх, улсын хяналт хэрэгжүүлэх чиг үүргийг дангаар эрхэлнэ."
            ),
            "matched_act_title": "Байгаль орчныг хамгаалах тухай хууль",
            "matched_provision_code": "15.1",
            "matched_article_title": "Төрийн захиргааны төв байгууллагын бүрэн эрх",
            "matched_raw_text": (
                "15.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага байгаль орчны "
                "мэдээллийн сан бүрдүүлэх, хяналт тавих бүрэн эрхийг хэрэгжүүлнэ."
            ),
            "cosine_similarity": 0.83,
            "lexical_similarity": 0.56,
            "combined_score": 0.83,
            "overlap_type": "MANDATE_OVERLAP",
            "severity": "MEDIUM",
            "confidence": 0.89,
            "violated_law_article": "Байгаль орчныг хамгаалах тухай хуулийн 15 дугаар зүйлийн 15.1 дэх хэсэг",
            "legal_reasoning": (
                "Яамны чиг үүргийг хүчин төгөлдөр хуульд заасан бүрэн эрхтэй давхардуулан тогтоосон байна."
            ),
            "suggested_draft_revision": (
                "6.3. Төрийн захиргааны төв байгууллагын бүрэн эрхийг Байгаль орчныг хамгаалах тухай хуулийн "
                "15 дугаар зүйлийн 15.1 дэх хэсгээр тодорхойлно."
            ),
            "auditor_model": "demo-showcase",
        },
    ]
    return {
        "draft_title": "Демо хуулийн төсөл: Ногоон хөрөнгө оруулалт ба байгаль орчны зөвшөөрлийн тухай",
        "filename": "demo_draft.docx",
        "threshold": 0.62,
        "use_llm": False,
        "summary": {
            "total_draft_provisions": 6,
            "candidate_pairs_evaluated": 4,
            "total_findings": 4,
            "high_severity": 3,
            "medium_severity": 1,
            "low_severity": 0,
            "exact_duplicate": 1,
            "mandate_overlap": 1,
            "norm_contradiction": 1,
            "term_conflict": 1,
        },
        "findings": findings,
    }


@app.get("/")
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Web UI not built yet. Check /health or /docs."})
    return FileResponse(str(index_path))
