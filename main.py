"""FastAPI REST API for the Mongolian Legislative Overlap, Gap & Contradiction Detection System (v2.0)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, LegalGapDetector, resolve_verified_legalinfo_url
from ai.kg_analyzer import KnowledgeGraphAnalyzer
from ai.reranker import CandidateReranker
from ai.runtime_provider import AIRuntimeConfig, resolve_ai_runtime
from ai.zzs_generator import ZZSCompanionGenerator
from corpus.extended_parser import ExtendedMongolianLegalParser
from corpus.sector_classifier import classify_legal_sector
from exports.mns5140_report import generate_mns5140_docx, generate_mns5140_pdf
from exports.redline_docx import generate_redline_docx
from legalinfo_cleaner import (
    CleanedAct,
    clean_docx_bytes,
    clean_legalinfo_html,
    clean_raw_legal_text,
    fetch_legalinfo_html,
)
from llm_overlap_auditor import LegislativeOverlapAuditor
from mn_legal_overlap_mvp import AdaptiveEmbeddingProvider, create_legal_store
from monitoring.telemetry import TelemetryManager
from security.audit_log import AuditLogger
from security.auth import (
    AuthManager,
    AuthUser,
    DANSSOAdapter,
    Role,
    _is_auth_required,
    get_auth_manager,
    get_optional_user,
)
from security.validators import DocumentValidationError, extract_pdf_text, validate_uploaded_document
from workers.sse_stream import stream_audit_job_events
from workers.tasks import AuditJobManager, InMemoryJobStore

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")

DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8080",
    "http://localhost:8080",
    "https://mn-legal-overlap-detector.vercel.app",
]


def _get_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_ALLOWED_ORIGINS
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or DEFAULT_ALLOWED_ORIGINS


limiter = Limiter(key_func=get_remote_address, default_limits=["120/minute"])


class IngestUrlRequest(BaseModel):
    url: str = Field(..., description="Legalinfo.mn detail URL")
    act_type: str = Field(default="Хууль")
    title_override: Optional[str] = None
    keep_tables: bool = False
    use_playwright_fallback: bool = True


class TextAuditRequest(BaseModel):
    raw_text: str = Field(..., min_length=10)
    title: Optional[str] = Field(default="Хуулийн төсөл")
    threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    top_k: int = Field(default=2, ge=1, le=10)
    use_llm: bool = True
    use_reranker: bool = True
    sector: Optional[str] = None
    save_findings: bool = True


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class DANCallbackRequest(BaseModel):
    code: str = Field(..., min_length=1)
    mock_profile: Optional[dict[str, Any]] = None


class ReviewFindingRequest(BaseModel):
    review_status: str = Field(..., pattern="^(pending|confirmed|false_positive)$")
    review_note: str = Field(default="")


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
    auth_manager: AuthManager
    dan_adapter: DANSSOAdapter
    audit_logger: AuditLogger
    runtime_config: AIRuntimeConfig
    telemetry: TelemetryManager
    audit_history: list[dict[str, Any]]
    findings_by_id: dict[str, dict[str, Any]]


state = AppState()


def init_runtime() -> None:
    load_dotenv(BASE_DIR / ".env", override=False)
    state.runtime_config = resolve_ai_runtime()
    state.store = create_legal_store(os.getenv("DATABASE_URL"))
    state.job_store = state.store if hasattr(state.store, "create_job") else InMemoryJobStore()
    state.parser = ExtendedMongolianLegalParser()
    emb_provider = os.getenv("EMBEDDING_PROVIDER") or state.runtime_config.embedding_provider
    state.embedder = AdaptiveEmbeddingProvider(
        provider=emb_provider,
        model=state.runtime_config.embedding_model,
    )
    state.auditor = LegislativeOverlapAuditor(ai_mode=state.runtime_config.ai_mode)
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
    state.auth_manager = get_auth_manager()
    state.auth_manager.seed_dev_users()
    state.dan_adapter = DANSSOAdapter()
    state.audit_logger = AuditLogger(store=state.store)
    state.telemetry = TelemetryManager()
    state.telemetry.init_sentry(os.getenv("SENTRY_DSN"))
    state.audit_history = []
    state.findings_by_id = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_runtime()
    yield


app = FastAPI(
    title="Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем",
    version="2.0.0",
    description="Mongolian Legislative Overlap, Gap & Contradiction Detection System",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def telemetry_middleware(request: Request, call_next: Any) -> Response:
    start = time.perf_counter()
    status_code = 500
    try:
        response: Response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        if hasattr(state, "telemetry"):
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            state.telemetry.record_request(request.url.path, status_code, elapsed_ms)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _ensure_ready() -> None:
    if not hasattr(state, "store"):
        init_runtime()


def rbac_guard(*roles: Role) -> Callable[..., Coroutine[Any, Any, AuthUser]]:
    """Enforce strict JWT + RBAC when AUTH_REQUIRED=true or when a Bearer token is supplied."""
    allowed = {str(r) for r in roles}

    async def _guard(
        optional_user: Optional[AuthUser] = Depends(get_optional_user),
    ) -> AuthUser:
        if _is_auth_required():
            if optional_user is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Нэвтрэх шаардлагатай (Authorization: Bearer <token>).",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            if optional_user.role not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Энэ үйлдэлд эрх хүрэлцэхгүй байна ({', '.join(sorted(allowed))}).",
                )
            return optional_user

        if optional_user is not None:
            if optional_user.role not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Энэ үйлдэлд эрх хүрэлцэхгүй байна ({', '.join(sorted(allowed))}).",
                )
            return optional_user

        return AuthUser(id="dev-local", username="dev-local", role=roles[0])

    return _guard


def _upsert_act_compat(
    parsed: Any,
    embeddings: Any,
    act_type: str,
    source_url: str,
    law_id: Optional[str],
    adopted_date: Optional[str],
    is_draft: bool,
    sector: Optional[str] = None,
) -> str:
    try:
        return str(
            state.store.upsert_act(
                parsed=parsed,
                embeddings=embeddings,
                act_type=act_type,
                source_url=source_url,
                law_id=law_id,
                adopted_date=adopted_date,
                is_draft=is_draft,
                sector=sector,
            )
        )
    except TypeError:
        return str(
            state.store.upsert_act(
                parsed=parsed,
                embeddings=embeddings,
                act_type=act_type,
                source_url=source_url,
                law_id=law_id,
                adopted_date=adopted_date,
                is_draft=is_draft,
            )
        )


def _ingest_cleaned_act_sync(cleaned: CleanedAct, is_draft: bool = False) -> dict[str, Any]:
    parsed = state.parser.parse(cleaned.clean_text, cleaned.title)
    if not parsed.provisions:
        raise ValueError(f"'{cleaned.title}' баримт бичгээс зүйл, заалт олдсонгүй.")
    embeddings = state.embedder.embed_texts([p.contextual_text for p in parsed.provisions])
    sector = classify_legal_sector(parsed.title, cleaned.clean_text[:1500])
    act_id = _upsert_act_compat(
        parsed=parsed,
        embeddings=embeddings,
        act_type=cleaned.act_type,
        source_url=cleaned.source_url,
        law_id=cleaned.law_id,
        adopted_date=cleaned.adopted_date,
        is_draft=is_draft,
        sector=sector,
    )
    return {
        "act_id": act_id,
        "title": parsed.title,
        "act_type": cleaned.act_type,
        "law_id": cleaned.law_id,
        "sector": sector,
        "adopted_date": cleaned.adopted_date,
        "provisions_indexed": len(parsed.provisions),
        "definitions_indexed": len(parsed.definitions),
        "kg_entities_indexed": len(parsed.entities),
        "stripped_footnotes": cleaned.stripped_footnotes,
        "stripped_tables": cleaned.stripped_tables,
    }


async def _run_audit_pipeline(
    cleaned: CleanedAct,
    filename: str,
    threshold: float,
    top_k: int,
    use_llm: bool,
    use_reranker: bool,
    save_findings: bool,
    sector: Optional[str] = None,
) -> dict[str, Any]:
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
            _upsert_act_compat,
            parsed,
            draft_embeddings,
            "Хуулийн төсөл",
            cleaned.source_url,
            None,
            cleaned.adopted_date,
            True,
            sector or classify_legal_sector(parsed.title, cleaned.clean_text[:1000]),
        )

    def _find_candidates() -> list[Any]:
        try:
            return list(
                state.store.find_candidate_overlaps(
                    parsed.provisions,
                    draft_embeddings,
                    parsed.definitions,
                    threshold=threshold,
                    top_k=top_k,
                    sector=sector,
                )
            )
        except TypeError:
            return list(
                state.store.find_candidate_overlaps(
                    parsed.provisions,
                    draft_embeddings,
                    parsed.definitions,
                    threshold,
                    top_k,
                )
            )

    raw_candidates = await asyncio.to_thread(_find_candidates)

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

    findings = [f for f in raw_findings if f["overlap_type"] != "NO_OVERLAP"]
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for f in findings:
        key = (f["draft_provision_code"], f["matched_act_title"], f["matched_provision_code"])
        if key not in seen_keys:
            seen_keys.add(key)
            f.setdefault("id", str(uuid.uuid4()))
            f.setdefault("review_status", "pending")
            f.setdefault("review_note", "")
            if not f.get("matched_source_url"):
                f["matched_source_url"] = resolve_verified_legalinfo_url(f.get("matched_act_title", ""))
            f.setdefault("disclaimer", PRELIMINARY_DISCLAIMER_MN)
            state.findings_by_id[str(f["id"])] = f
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

    audit_id = draft_act_id or str(uuid.uuid4())
    report = {
        "audit_id": audit_id,
        "draft_title": parsed.title,
        "filename": filename,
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
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    state.audit_history.insert(0, report)
    if len(state.audit_history) > 100:
        state.audit_history.pop()
    return report


@app.get("/health")
async def health() -> dict[str, Any]:
    _ensure_ready()
    db_stats = await asyncio.to_thread(state.store.stats)
    return {
        "status": "ok",
        "version": "2.0.0",
        "backend": state.store.backend_name,
        "ai_mode": state.runtime_config.ai_mode,
        "zero_egress_enforced": state.runtime_config.zero_egress_enforced,
        "embedding_mode": state.embedder.active_mode,
        "embedding_model": state.embedder.active_model,
        "llm_model": state.auditor.model,
        "llm_configured": bool(state.auditor.api_key),
        "available_ram_gb": state.embedder.available_ram_gb(),
        **db_stats,
    }


@app.post("/api/v1/db/init")
async def db_init(_user: AuthUser = Depends(rbac_guard("admin"))) -> dict[str, Any]:
    _ensure_ready()
    await asyncio.to_thread(state.store.init_schema)
    db_stats = await asyncio.to_thread(state.store.stats)
    return {"status": "initialized", "backend": state.store.backend_name, **db_stats}


@app.post("/api/v1/auth/login")
async def auth_login(req: LoginRequest, request: Request) -> dict[str, Any]:
    _ensure_ready()
    user = state.auth_manager.authenticate(req.username, req.password, store=state.store)
    if user is None:
        raise HTTPException(status_code=401, detail="Хэрэглэгчийн нэр эсвэл нууц үг буруу байна.")
    token = state.auth_manager.create_access_token(user)
    state.audit_logger.log(
        action="AUTH_LOGIN",
        resource="auth/login",
        user=user,
        ip_address=request.client.host if request.client else None,
    )
    return {"access_token": token, "token_type": "bearer", "user": asdict(user)}


@app.get("/api/v1/auth/me")
async def auth_me(user: Optional[AuthUser] = Depends(get_optional_user)) -> dict[str, Any]:
    if user is None:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": asdict(user)}


@app.post("/api/v1/auth/dan/callback")
async def auth_dan_callback(req: DANCallbackRequest, request: Request) -> dict[str, Any]:
    _ensure_ready()
    user = state.dan_adapter.exchange_code_for_user(req.code, mock_profile=req.mock_profile)
    token = state.auth_manager.create_access_token(user)
    state.audit_logger.log(
        action="AUTH_DAN_LOGIN",
        resource="auth/dan/callback",
        user=user,
        ip_address=request.client.host if request.client else None,
    )
    return {"access_token": token, "token_type": "bearer", "user": asdict(user)}


@app.get("/api/v1/laws")
async def list_laws(
    sector: Optional[str] = None,
    status_filter: Optional[str] = None,
    search: Optional[str] = None,
) -> dict[str, Any]:
    _ensure_ready()

    def _fetch() -> list[dict[str, Any]]:
        try:
            return list(state.store.list_acts(sector=sector, status=status_filter, search=search))
        except TypeError:
            acts = list(state.store.list_acts())
            if sector:
                acts = [a for a in acts if a.get("sector") == sector]
            if status_filter:
                acts = [a for a in acts if a.get("status") == status_filter]
            if search:
                q = search.lower()
                acts = [a for a in acts if q in str(a.get("title", "")).lower()]
            return acts

    acts = await asyncio.to_thread(_fetch)
    return {"acts": acts, "count": len(acts)}


@app.post("/api/v1/laws/ingest/url")
async def ingest_law_url(
    req: IngestUrlRequest,
    request: Request,
    user: AuthUser = Depends(rbac_guard("admin", "analyst")),
) -> dict[str, Any]:
    _ensure_ready()
    try:
        html = await asyncio.to_thread(fetch_legalinfo_html, req.url, req.use_playwright_fallback)
        cleaned = await asyncio.to_thread(
            clean_legalinfo_html,
            html,
            req.url,
            req.keep_tables,
            req.title_override,
            req.act_type,
        )
        summary = await asyncio.to_thread(_ingest_cleaned_act_sync, cleaned, False)
        state.audit_logger.log(
            action="INGEST_LAW_URL",
            resource=req.url,
            user=user,
            ip_address=request.client.host if request.client else None,
            details={"law_id": summary.get("law_id"), "provisions": summary.get("provisions_indexed")},
        )
        return {"status": "ingested", **summary}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/laws/ingest/docx")
async def ingest_law_docx(
    request: Request,
    file: UploadFile = File(...),
    act_type: str = Form("Хууль"),
    title_override: Optional[str] = Form(None),
    keep_tables: bool = Form(False),
    user: AuthUser = Depends(rbac_guard("admin", "analyst")),
) -> dict[str, Any]:
    _ensure_ready()
    try:
        payload = await file.read()
        fname = file.filename or "uploaded_law.docx"
        validate_uploaded_document(payload, fname)
        cleaned = await asyncio.to_thread(
            clean_docx_bytes,
            payload,
            fname,
            keep_tables,
            title_override,
            act_type,
        )
        summary = await asyncio.to_thread(_ingest_cleaned_act_sync, cleaned, False)
        state.audit_logger.log(
            action="INGEST_LAW_DOCX",
            resource=fname,
            user=user,
            ip_address=request.client.host if request.client else None,
            details={"provisions": summary.get("provisions_indexed")},
        )
        return {"status": "ingested", **summary}
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/drafts/audit/docx")
@limiter.limit("30/minute")
async def audit_draft_docx(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(0.62),
    top_k: int = Form(2),
    use_llm: bool = Form(True),
    use_reranker: bool = Form(True),
    keep_tables: bool = Form(False),
    save_findings: bool = Form(True),
    sector: Optional[str] = Form(None),
    user: AuthUser = Depends(rbac_guard("admin", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    try:
        payload = await file.read()
        fname = file.filename or "draft_law.docx"
        validate_uploaded_document(payload, fname)
        cleaned = await asyncio.to_thread(
            clean_docx_bytes,
            payload,
            fname,
            keep_tables,
            None,
            "Хуулийн төсөл",
        )
        report = await _run_audit_pipeline(
            cleaned=cleaned,
            filename=fname,
            threshold=threshold,
            top_k=top_k,
            use_llm=use_llm,
            use_reranker=use_reranker,
            save_findings=save_findings,
            sector=sector,
        )
        state.audit_logger.log(
            action="AUDIT_DRAFT_DOCX",
            resource=fname,
            user=user,
            ip_address=request.client.host if request.client else None,
            details={"findings": report["summary"]["total_findings"]},
        )
        return report
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/drafts/audit/pdf")
@limiter.limit("30/minute")
async def audit_draft_pdf(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(0.62),
    top_k: int = Form(2),
    use_llm: bool = Form(True),
    use_reranker: bool = Form(True),
    save_findings: bool = Form(True),
    sector: Optional[str] = Form(None),
    user: AuthUser = Depends(rbac_guard("admin", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    try:
        payload = await file.read()
        fname = file.filename or "draft_law.pdf"
        validate_uploaded_document(payload, fname)
        raw_pdf_text = await asyncio.to_thread(extract_pdf_text, payload)
        clean_text, footnotes = clean_raw_legal_text(raw_pdf_text)
        cleaned = CleanedAct(
            title=Path(fname).stem.replace("_", " "),
            act_type="Хуулийн төсөл",
            source_url=fname,
            law_id=None,
            adopted_date=None,
            clean_text=clean_text,
            raw_length=len(raw_pdf_text),
            clean_length=len(clean_text),
            stripped_footnotes=footnotes,
            stripped_tables=0,
        )
        report = await _run_audit_pipeline(
            cleaned=cleaned,
            filename=fname,
            threshold=threshold,
            top_k=top_k,
            use_llm=use_llm,
            use_reranker=use_reranker,
            save_findings=save_findings,
            sector=sector,
        )
        state.audit_logger.log(
            action="AUDIT_DRAFT_PDF",
            resource=fname,
            user=user,
            ip_address=request.client.host if request.client else None,
            details={"findings": report["summary"]["total_findings"]},
        )
        return report
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/drafts/audit/text")
@limiter.limit("30/minute")
async def audit_draft_text(
    request: Request,
    req: TextAuditRequest,
    user: AuthUser = Depends(rbac_guard("admin", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    clean_text, footnotes = clean_raw_legal_text(req.raw_text)
    cleaned = CleanedAct(
        title=req.title or "Хуулийн төсөл",
        act_type="Хуулийн төсөл",
        source_url="pasted_text",
        law_id=None,
        adopted_date=None,
        clean_text=clean_text or req.raw_text,
        raw_length=len(req.raw_text),
        clean_length=len(clean_text or req.raw_text),
        stripped_footnotes=footnotes,
        stripped_tables=0,
    )
    report = await _run_audit_pipeline(
        cleaned=cleaned,
        filename="pasted_text.txt",
        threshold=req.threshold,
        top_k=req.top_k,
        use_llm=req.use_llm,
        use_reranker=req.use_reranker,
        save_findings=req.save_findings,
        sector=req.sector,
    )
    state.audit_logger.log(
        action="AUDIT_DRAFT_TEXT",
        resource=cleaned.title,
        user=user,
        ip_address=request.client.host if request.client else None,
        details={"findings": report["summary"]["total_findings"]},
    )
    return report


@app.post("/api/v1/jobs/audit")
async def create_audit_job(
    request: Request,
    file: Optional[UploadFile] = File(None),
    raw_text: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    threshold: float = Form(0.62),
    top_k: int = Form(2),
    use_llm: bool = Form(True),
    use_celery: bool = Form(False),
    sector: Optional[str] = Form(None),
    user: AuthUser = Depends(rbac_guard("admin", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    if file is None and not (raw_text and raw_text.strip()):
        raise HTTPException(status_code=422, detail="Either .docx/.pdf file or raw_text must be provided.")

    payload: dict[str, Any] = {
        "threshold": threshold,
        "top_k": top_k,
        "use_llm": use_llm,
        "sector": sector,
        "draft_title": title or (file.filename if file else "Хуулийн төсөл"),
    }
    if file is not None:
        file_bytes = await file.read()
        fname = file.filename or "draft_law.docx"
        try:
            doc_type = validate_uploaded_document(file_bytes, fname)
        except DocumentValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        if doc_type == "pdf":
            payload["draft_text"] = await asyncio.to_thread(extract_pdf_text, file_bytes)
        else:
            payload["docx_b64"] = base64.b64encode(file_bytes).decode("ascii")
        payload["filename"] = fname
    else:
        payload["draft_text"] = raw_text

    if use_celery:
        job_id = await asyncio.to_thread(state.job_manager.submit_celery, payload, user.id)
    else:
        job_id = state.job_manager.submit_local_async(payload, user_id=user.id)

    state.audit_logger.log(
        action="CREATE_AUDIT_JOB",
        resource=job_id,
        user=user,
        ip_address=request.client.host if request.client else None,
    )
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


@app.patch("/api/v1/findings/{finding_id}/review")
async def review_finding(
    finding_id: str,
    req: ReviewFindingRequest,
    request: Request,
    user: AuthUser = Depends(rbac_guard("admin", "analyst")),
) -> dict[str, Any]:
    _ensure_ready()
    updated: Optional[dict[str, Any]] = None
    if hasattr(state.store, "update_finding_review"):
        try:
            updated = await asyncio.to_thread(
                state.store.update_finding_review,
                finding_id,
                req.review_status,
                req.review_note,
            )
        except Exception:
            updated = None

    if updated is None and finding_id in state.findings_by_id:
        rec = state.findings_by_id[finding_id]
        rec["review_status"] = req.review_status
        rec["review_note"] = req.review_note
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        updated = rec

    if updated is None:
        raise HTTPException(status_code=404, detail=f"Finding not found: {finding_id}")

    state.audit_logger.log(
        action="REVIEW_FINDING",
        resource=finding_id,
        user=user,
        ip_address=request.client.host if request.client else None,
        details={"review_status": req.review_status},
    )
    return {"status": "updated", "finding": updated}


@app.post("/api/v1/exports/mns5140/docx")
async def export_mns5140_docx(audit_report: dict[str, Any]) -> Response:
    _ensure_ready()
    data = await asyncio.to_thread(generate_mns5140_docx, audit_report)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="legal_opinion_mns5140.docx"'},
    )


@app.post("/api/v1/exports/mns5140/pdf")
async def export_mns5140_pdf(audit_report: dict[str, Any]) -> Response:
    _ensure_ready()
    data = await asyncio.to_thread(generate_mns5140_pdf, audit_report)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="legal_opinion_mns5140.pdf"'},
    )


@app.post("/api/v1/exports/redline/docx")
async def export_redline_docx(
    file: UploadFile = File(...),
    findings_json: str = Form(...),
) -> Response:
    _ensure_ready()
    try:
        payload = await file.read()
        validate_uploaded_document(payload, file.filename or "draft.docx")
        findings = json.loads(findings_json)
        if not isinstance(findings, list):
            raise ValueError("findings_json must be a JSON array.")
        redlined = await asyncio.to_thread(generate_redline_docx, payload, findings)
        return Response(
            content=redlined,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": 'attachment; filename="draft_redline_reviewed.docx"'},
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/audits/history")
async def get_audit_history(limit: int = 25) -> dict[str, Any]:
    _ensure_ready()
    items: list[dict[str, Any]] = []
    if state.audit_history:
        items.extend(
            {
                "audit_id": r["audit_id"],
                "draft_title": r["draft_title"],
                "filename": r["filename"],
                "summary": r["summary"],
                "created_at": r["created_at"],
            }
            for r in state.audit_history[:limit]
        )
    if not items and hasattr(state.store, "list_audit_history"):
        rows = await asyncio.to_thread(state.store.list_audit_history, limit)
        items = rows
    return {"history": items, "count": len(items)}


@app.get("/api/v1/audits/compare")
async def compare_audit_versions(v1_id: str, v2_id: str) -> dict[str, Any]:
    _ensure_ready()
    r1 = next((r for r in state.audit_history if r["audit_id"] == v1_id), None)
    r2 = next((r for r in state.audit_history if r["audit_id"] == v2_id), None)
    if r1 is None or r2 is None:
        raise HTTPException(status_code=404, detail="Comparison audit versions not found.")

    def _sig(f: dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(f.get("draft_provision_code", "")),
            str(f.get("matched_act_title", "")),
            str(f.get("matched_provision_code", "")),
        )

    map1 = {_sig(f): f for f in r1.get("findings", [])}
    map2 = {_sig(f): f for f in r2.get("findings", [])}
    resolved = [f for k, f in map1.items() if k not in map2]
    remaining = [f for k, f in map2.items() if k in map1]
    newly_added = [f for k, f in map2.items() if k not in map1]

    return {
        "v1": {"audit_id": v1_id, "draft_title": r1["draft_title"]},
        "v2": {"audit_id": v2_id, "draft_title": r2["draft_title"]},
        "resolved_count": len(resolved),
        "remaining_count": len(remaining),
        "new_count": len(newly_added),
        "resolved": resolved,
        "remaining": remaining,
        "new": newly_added,
    }


@app.get("/api/v1/admin/audit-logs")
async def get_admin_audit_logs(
    limit: int = 100,
    _user: AuthUser = Depends(rbac_guard("admin")),
) -> dict[str, Any]:
    _ensure_ready()
    logs = await asyncio.to_thread(state.audit_logger.list_logs, limit)
    return {"logs": logs, "count": len(logs)}


@app.get("/api/v1/admin/metrics")
async def get_admin_metrics(
    _user: AuthUser = Depends(rbac_guard("admin")),
) -> dict[str, Any]:
    _ensure_ready()
    snap = state.telemetry.snapshot()
    db_usage = None
    if hasattr(state.store, "get_usage_summary"):
        try:
            db_usage = await asyncio.to_thread(state.store.get_usage_summary)
        except Exception:
            db_usage = None
    return {"telemetry": snap, "store_usage": db_usage}


@app.get("/api/v1/demo")
async def demo_audit() -> dict[str, Any]:
    """Built-in demo payload showcasing all 4 legislative overlap categories."""
    findings = [
        {
            "id": "demo-finding-1",
            "draft_provision_code": "4.1",
            "draft_article_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээ",
            "draft_raw_text": (
                "4.1. Төсөл хэрэгжүүлэгч нь шинээр байгуулах болон ажиллаж байгаа үйлдвэр, уул уурхай, "
                "барилга байгууламжийг өргөтгөхдөө байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ."
            ),
            "matched_act_title": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=8665",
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
            "violated_law_article": "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль — 7.1",
            "legal_reasoning": (
                "Төслийн 4.1 дэх хэсэг нь хүчин төгөлдөр хуулиар нэгэнт тогтоосон үүргийг үгчлэн давхардуулж байна."
            ),
            "suggested_draft_revision": (
                "4.1. Энэ харилцааг Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хуулийн 7.1 дэх хэсгээр зохицуулна."
            ),
            "auditor_model": "demo-showcase",
            "review_status": "pending",
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        },
        {
            "id": "demo-finding-2",
            "draft_provision_code": "5.2",
            "draft_article_title": "Тусгай зөвшөөрөл олгох хугацаа",
            "draft_raw_text": (
                "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг хүлээн авснаас хойш "
                "ажлын 5 өдрийн дотор шийдвэрлэж хариу өгөх бөгөөд зөвшөөрөлгүйгээр үйл ажиллагаа эхлүүлэхийг зөвшөөрнө."
            ),
            "matched_act_title": "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            "matched_source_url": "https://legalinfo.mn/mn/detail?lawId=16530780109311",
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
            "violated_law_article": "Зөвшөөрөл, мэдэгдлийн тухай хууль — 5.3",
            "legal_reasoning": "Төслийн хугацаа болон зөвшөөрөлгүй үйл ажиллагааны нөхцөл хүчин төгөлдөр хуультай зөрчилдөж байна.",
            "suggested_draft_revision": (
                "5.2. Тусгай зөвшөөрөл олгох хугацаа болон нөхцөлийг Зөвшөөрөл, мэдэгдлийн тухай хуулийн "
                "5.3 дахь хэсэгт нийцүүлэн мөрдөнө."
            ),
            "auditor_model": "demo-showcase",
            "review_status": "pending",
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        },
    ]
    return {
        "draft_title": "Демо хуулийн төсөл: Ногоон хөрөнгө оруулалт ба байгаль орчны зөвшөөрлийн тухай",
        "filename": "demo_draft.docx",
        "threshold": 0.62,
        "use_llm": False,
        "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        "summary": {
            "total_draft_provisions": 6,
            "candidate_pairs_evaluated": 2,
            "total_findings": 2,
            "high_severity": 2,
            "medium_severity": 0,
            "low_severity": 0,
            "exact_duplicate": 1,
            "mandate_overlap": 0,
            "norm_contradiction": 1,
            "term_conflict": 0,
            "gaps_detected": 0,
            "kg_insights_count": 0,
            "zzs_proposals_count": 0,
        },
        "findings": findings,
        "gaps": [],
        "kg_insights": [],
        "zzs_proposals": [],
    }


@app.get("/")
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Web UI not built yet. Check /health or /docs."})
    return FileResponse(str(index_path))
