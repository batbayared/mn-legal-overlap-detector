"""FastAPI REST API for the Mongolian Legislative Overlap, Gap & Contradiction Detection System (v2.0)."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import os
import secrets
import socket
import time
import urllib.parse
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

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    LegalGapDetector,
    resolve_verified_legalinfo_url,
)
from ai.graph_rag import LegalGraphRAGEngine
from ai.kg_analyzer import KnowledgeGraphAnalyzer, kg_insights_enabled
from ai.methodology_analyzer import detect_document_type
from ai.ontology_engine import OntologyAnythingEngine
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
from mn_legal_overlap_mvp import (
    AdaptiveEmbeddingProvider,
    CandidateOverlap,
    ParsedActResult,
    ParsedProvision,
    create_legal_store,
)
from monitoring.telemetry import TelemetryManager
from security.audit_log import AuditLogger
from security.auth import (
    AuthManager,
    AuthUser,
    DANSSOAdapter,
    Role,
    _is_auth_required,
    _normalize_role,
    get_auth_manager,
    get_optional_user,
)
from security.validators import (
    DocumentValidationError,
    extract_pdf_text,
    inspect_pdf_text_layer,
    validate_uploaded_document,
)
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


def _get_client_ip(request: Request) -> str:
    """Resolve client IP honoring X-Forwarded-For behind Nginx/Cloud Run proxies."""
    xff = request.headers.get("X-Forwarded-For", "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    return get_remote_address(request)


def _resolve_limiter_storage_uri() -> str:
    """Use REDIS_URL for shared rate limiting when reachable, else fall back to memory://."""
    redis_url = (os.getenv("REDIS_URL") or "").strip()
    if not redis_url:
        return "memory://"
    try:
        parsed = urllib.parse.urlparse(redis_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 6379
        with socket.create_connection((host, port), timeout=0.25):
            return redis_url
    except OSError:
        return "memory://"


limiter = Limiter(
    key_func=_get_client_ip,
    default_limits=["120/minute"],
    storage_uri=_resolve_limiter_storage_uri(),
)


class IngestUrlRequest(BaseModel):
    url: str = Field(..., description="Legalinfo.mn detail URL")
    act_type: str = Field(default="Хууль")
    title_override: Optional[str] = None
    keep_tables: bool = False
    use_playwright_fallback: bool = False


CURATED_MODELS_CATALOG: list[dict[str, Any]] = [
    {
        "id": "auto",
        "label": "Серверийн үндсэн загвар (Auto)",
        "tier": "default",
    },
    {
        "id": "anthropic/claude-opus-5.5",
        "label": "Claude Opus 5.5 (Хамгийн өндөр хууль зүйн чанар)",
        "tier": "frontier",
    },
    {
        "id": "google/gemini-4-carbon",
        "label": "Gemini 4 Carbon (Дээд түвшний системчилэл / 1M контекст)",
        "tier": "frontier",
    },
    {
        "id": "openai/gpt-6.2-sol",
        "label": "OpenAI GPT-6.2 Sol (Шинэ үеийн өндөр чадвар, хурд)",
        "tier": "frontier",
    },
    {
        "id": "qwen/qwen3.8-2.4t-a95b",
        "label": "Qwen 3.8 2.4T A95B (Шилдэг том MoE)",
        "tier": "frontier",
    },
    {
        "id": "deepseek/deepseek-v4-pro",
        "label": "DeepSeek V4 Pro (Өндөр чадвар + хэмнэлттэй)",
        "tier": "frontier",
    },
    {
        "id": "openai/gpt-5.4",
        "label": "OpenAI GPT-5.4 (Өмнөх жишиг)",
        "tier": "frontier",
    },
    {
        "id": "qwen/qwen3-235b-a22b-2507",
        "label": "Qwen3 235B A22B (Дотоод GPU / Open-Weights)",
        "tier": "open_weights",
    },
    {
        "id": "two-tier-default",
        "label": "2-шатлалт хэмнэлттэй (Gemini Flash-Lite → Qwen 2.5 72B)",
        "tier": "two_tier",
    },
]


class TextAuditRequest(BaseModel):
    raw_text: str = Field(..., min_length=10)
    title: Optional[str] = Field(default="Хуулийн төсөл")
    threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    top_k: int = Field(default=2, ge=1, le=10)
    use_llm: bool = True
    use_reranker: bool = True
    sector: Optional[str] = None
    save_findings: bool = True
    llm_model: Optional[str] = None
    use_two_tier: Optional[bool] = None
    use_graph_rag: bool = True
    document_type: str = Field(default="auto", description="Баримтын төрөл: auto | law_draft | subordinate_act")


class GraphRagQueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    sector: Optional[str] = None
    hops: int = Field(default=2, ge=1, le=3)
    limit: int = Field(default=25, ge=1, le=100)


class ModelCompareRequest(BaseModel):
    models: list[str] = Field(
        default_factory=lambda: [
            "anthropic/claude-opus-5.5",
            "google/gemini-4-carbon",
            "openai/gpt-6.2-sol",
            "qwen/qwen3.8-2.4t-a95b",
            "deepseek/deepseek-v4-pro",
            "openai/gpt-5.4",
        ]
    )
    max_candidates: int = Field(default=30, ge=1, le=50)
    threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    top_k: int = Field(default=2, ge=1, le=10)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class DANCallbackRequest(BaseModel):
    code: str = Field(..., min_length=1)
    state: str = Field(default="")


class AdminCreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=8)
    email: Optional[str] = None
    role: Role = "reader"
    daily_quota: int = Field(default=50, ge=1, le=10000)
    is_active: bool = True


class AdminUpdateUserRequest(BaseModel):
    role: Optional[Role] = None
    is_active: Optional[bool] = None
    daily_quota: Optional[int] = Field(default=None, ge=1, le=10000)
    password: Optional[str] = Field(default=None, min_length=8)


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
    ontology_engine: OntologyAnythingEngine
    graph_rag: LegalGraphRAGEngine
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
    state.ontology_engine = OntologyAnythingEngine()
    state.graph_rag = LegalGraphRAGEngine(state.ontology_engine)
    state.job_manager = AuditJobManager(
        job_store=state.job_store,
        legal_store=state.store,
        parser=state.parser,
        embedder=state.embedder,
        auditor=state.auditor,
        reranker=state.reranker,
        gap_detector=state.gap_detector,
        kg_analyzer=state.kg_analyzer,
        zzs_generator=state.zzs_generator,
        ontology_engine=state.ontology_engine,
        graph_rag=state.graph_rag,
    )
    state.auth_manager = get_auth_manager()
    for attempt in range(3):
        try:
            state.auth_manager.seed_dev_users()
            break
        except Exception as exc:
            if attempt < 2:
                logging.getLogger(__name__).warning(
                    "seed_dev_users transient failure (attempt %d/3): %s", attempt + 1, exc
                )
                time.sleep(0.5)
            else:
                logging.getLogger(__name__).warning("seed_dev_users skipped after retries: %s", exc)
    state.dan_adapter = DANSSOAdapter()
    state.audit_logger = AuditLogger(store=state.store)
    state.telemetry = TelemetryManager()
    state.telemetry.init_sentry(os.getenv("SENTRY_DSN"))
    state.audit_history = []
    state.findings_by_id = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_runtime()
    try:
        yield
    finally:
        if hasattr(state, "store") and hasattr(state.store, "close"):
            try:
                state.store.close()
            except Exception:
                pass


app = FastAPI(
    title="Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем",
    version="2.1.0",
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


def _validate_legalinfo_url(raw_url: str) -> str:
    """Enforce strict SSRF allowlist restricting URL ingestion to https://legalinfo.mn."""
    cleaned = (raw_url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme not in {"https", "http"}
        or parsed.username is not None
        or parsed.password is not None
        or host not in {"legalinfo.mn", "www.legalinfo.mn"}
    ):
        raise HTTPException(
            status_code=400,
            detail="SSRF хамгаалалт: Зөвхөн https://legalinfo.mn/... хаяг руу хандахыг зөвшөөрнө.",
        )
    return cleaned


def _enforce_daily_quota(user: AuthUser) -> None:
    """Enforce per-user daily audit quota against Postgres/store counter."""
    if not _is_auth_required() or user.id == "dev-local" or user.role == "admin":
        return
    if hasattr(state.store, "count_user_audits_today"):
        used = int(state.store.count_user_audits_today(user.id))
        if used >= int(user.daily_quota):
            raise HTTPException(
                status_code=429,
                detail=f"Өдрийн аудитын лимит ({user.daily_quota}) хэтэрсэн байна. Маргааш дахин оролдоно уу.",
            )


def rbac_guard(*roles: Role) -> Callable[..., Coroutine[Any, Any, AuthUser]]:
    """Enforce strict JWT + DB revocation/active status + RBAC."""
    allowed = {str(r) for r in roles}
    if "lawyer" in allowed:
        allowed.add("analyst")
    if "analyst" in allowed:
        allowed.add("lawyer")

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
            validated = AuthManager.validate_user_in_store(optional_user, optional_user.jti, state.store)
            if validated.role not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Энэ үйлдэлд эрх хүрэлцэхгүй байна ({', '.join(sorted(allowed))}).",
                )
            return validated

        if optional_user is not None:
            validated = AuthManager.validate_user_in_store(optional_user, optional_user.jti, state.store)
            if validated.role not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Энэ үйлдэлд эрх хүрэлцэхгүй байна ({', '.join(sorted(allowed))}).",
                )
            return validated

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
    enacted_date: Optional[str] = None,
    amendments: Optional[list[dict[str, str]]] = None,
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
                enacted_date=enacted_date,
                amendments=amendments,
            )
        )
    except TypeError:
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
    if getattr(cleaned, "amendments", None):
        parsed.amendments = list(cleaned.amendments)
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
        enacted_date=cleaned.adopted_date,
        amendments=getattr(cleaned, "amendments", None),
    )
    return {
        "act_id": act_id,
        "title": parsed.title,
        "act_type": cleaned.act_type,
        "law_id": cleaned.law_id,
        "sector": sector,
        "adopted_date": cleaned.adopted_date,
        "amendments_count": len(getattr(cleaned, "amendments", [])),
        "provisions_indexed": len(parsed.provisions),
        "definitions_indexed": len(parsed.definitions),
        "kg_entities_indexed": len(parsed.entities),
        "stripped_footnotes": cleaned.stripped_footnotes,
        "stripped_tables": cleaned.stripped_tables,
    }


def _resolve_request_auditor(
    llm_model: Optional[str] = None,
    use_two_tier: Optional[bool] = None,
) -> LegislativeOverlapAuditor:
    req_model = str(llm_model or "").strip()
    if not req_model or req_model == "auto":
        if use_two_tier is None:
            return state.auditor
        scoped = LegislativeOverlapAuditor(
            api_key=state.auditor.api_key,
            base_url=state.auditor.base_url,
            model=state.auditor.model,
            fallback_model=state.auditor.fallback_model,
            ai_mode=state.auditor.ai_mode,
            fast_model=state.auditor.fast_model,
            use_two_tier=bool(use_two_tier),
        )
    elif req_model == "two-tier-default":
        scoped = LegislativeOverlapAuditor(
            api_key=state.auditor.api_key,
            base_url=state.auditor.base_url,
            ai_mode=state.auditor.ai_mode,
            use_two_tier=True,
        )
    else:
        scoped = LegislativeOverlapAuditor(
            api_key=state.auditor.api_key,
            base_url=state.auditor.base_url,
            model=req_model,
            ai_mode=state.auditor.ai_mode,
            use_two_tier=bool(use_two_tier) if use_two_tier is not None else False,
        )
    if scoped.client is None and state.auditor.client is not None:
        scoped.client = state.auditor.client
    return scoped


async def _run_audit_pipeline(
    cleaned: CleanedAct,
    filename: str,
    threshold: float,
    top_k: int,
    use_llm: bool,
    use_reranker: bool,
    save_findings: bool,
    sector: Optional[str] = None,
    user: Optional[AuthUser] = None,
    exclude_law_id: Optional[str] = None,
    llm_model: Optional[str] = None,
    use_two_tier: Optional[bool] = None,
    document_type: str = "auto",
    use_graph_rag: bool = True,
) -> dict[str, Any]:
    parsed = await asyncio.to_thread(state.parser.parse, cleaned.clean_text, cleaned.title)
    if getattr(cleaned, "amendments", None):
        parsed.amendments = list(cleaned.amendments)
    if not parsed.provisions:
        raise HTTPException(
            status_code=422,
            detail="Хуулийн төслөөс бүтэцлэгдсэн зүйл, заалт олдсонгүй. Дугаарлалтыг шалгана уу.",
        )

    resolved_doc_type = detect_document_type(parsed.title, cleaned.clean_text, requested=document_type)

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
                    exclude_law_id=exclude_law_id,
                )
            )
        except TypeError:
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
    llm_warnings: list[str] = []

    ontology_graph_rag: dict[str, Any] = {}
    if use_graph_rag:
        draft_ont = await asyncio.to_thread(
            state.ontology_engine.extract_draft_ontology,
            parsed,
            cleaned.clean_text,
            use_llm=use_llm,
            llm_model=llm_model,
        )
        raw_candidates, ontology_graph_rag = await asyncio.to_thread(
            state.graph_rag.retrieve_and_fuse,
            parsed,
            draft_ont,
            raw_candidates,
            state.store,
            draft_embeddings,
            sector=sector,
            exclude_law_id=exclude_law_id,
        )
        llm_warnings.extend(list(ontology_graph_rag.get("warnings") or []))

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

    active_auditor = _resolve_request_auditor(llm_model=llm_model, use_two_tier=use_two_tier)
    audit_sig = inspect.signature(active_auditor.audit_candidates)
    if "document_type" in audit_sig.parameters:
        raw_findings = await active_auditor.audit_candidates(
            candidates,
            use_llm=use_llm,
            max_concurrency=5,
            document_type=resolved_doc_type,
        )
    else:
        raw_findings = await active_auditor.audit_candidates(
            candidates,
            use_llm=use_llm,
            max_concurrency=5,
        )

    for item in raw_findings:
        w = item.get("audit_warning")
        if w and w not in llm_warnings:
            llm_warnings.append(str(w))

    any_fallback = any(item.get("audit_engine") == "heuristic_fallback" for item in raw_findings) or (
        use_llm and active_auditor.client is None
    )
    audit_engine = "heuristic_fallback" if (not use_llm or any_fallback) else "llm"
    auditor_model_profile = (
        "heuristic"
        if not use_llm
        else (
            f"{active_auditor.fast_model} -> {active_auditor.model}"
            if active_auditor.use_two_tier and active_auditor.fast_model != active_auditor.model
            else active_auditor.model
        )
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

    if use_llm:
        gaps_dicts, gap_warnings = await state.gap_detector.analyze_with_llm(
            parsed,
            auditor=active_auditor,
            full_text=cleaned.clean_text,
            document_type=resolved_doc_type,
            store=state.store,
            include_methodology=True,
        )
        for w in gap_warnings:
            if w not in llm_warnings:
                llm_warnings.append(w)
    else:
        gaps_objs = await asyncio.to_thread(
            state.gap_detector.analyze,
            parsed,
            cleaned.clean_text,
            include_methodology=True,
            document_type=resolved_doc_type,
            store=state.store,
        )
        gaps_dicts = [asdict(g) for g in gaps_objs]

    methodology_analysis = await asyncio.to_thread(
        state.gap_detector.analyze_methodology,
        parsed,
        cleaned.clean_text,
        resolved_doc_type,
        state.store,
        deduped,
    )

    def _load_kg_acts() -> list[dict[str, Any]]:
        if hasattr(state.store, "list_kg_graph_for_active_acts"):
            try:
                graph = state.store.list_kg_graph_for_active_acts()
                if graph:
                    return list(graph)
            except Exception:
                pass
        return [a for a in state.store.list_acts() if not a.get("is_draft")]

    kg_enabled = kg_insights_enabled()
    kg_dicts: list[dict[str, Any]] = []
    if kg_enabled:
        active_graph = await asyncio.to_thread(_load_kg_acts)
        kg_insights = await asyncio.to_thread(state.kg_analyzer.analyze, parsed, active_graph, deduped)
        kg_dicts = [asdict(k) for k in kg_insights]

    if use_llm:
        zzs_bundle, zzs_warnings = await state.zzs_generator.generate_with_llm(
            parsed.title,
            deduped,
            gaps_dicts,
            kg_dicts,
            auditor=active_auditor,
            use_llm=True,
        )
        zzs_dicts = list(zzs_bundle.get("proposals") or [])
        for w in zzs_warnings:
            if w not in llm_warnings:
                llm_warnings.append(w)
    else:
        zzs_objs = await asyncio.to_thread(state.zzs_generator.generate, parsed.title, deduped)
        zzs_dicts = [asdict(z) for z in zzs_objs]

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
        "hierarchy_conflict": sum(1 for f in deduped if f["overlap_type"] == "HIERARCHY_CONFLICT"),
        "broken_citation": sum(1 for f in deduped if f["overlap_type"] == "BROKEN_CITATION"),
        "internal_conflict": sum(1 for f in deduped if f["overlap_type"] == "INTERNAL_CONFLICT"),
        "gaps_detected": len(gaps_dicts),
        "kg_insights_count": len(kg_dicts),
        "zzs_proposals_count": len(zzs_dicts),
        "methodology_matrix_score": methodology_analysis.get("matrix_score_pct", 0.0),
        "unsanctioned_prohibitions": sum(
            1
            for r in (methodology_analysis.get("prohibition_sanction_matrix") or [])
            if r.get("mapping_status") == "unsanctioned"
        ),
        "delegated_acts_count": len(methodology_analysis.get("delegated_acts") or []),
        "ontology_entities_count": int(ontology_graph_rag.get("stats", {}).get("draft_entities", 0)),
        "ontology_relations_count": int(ontology_graph_rag.get("stats", {}).get("draft_relations", 0)),
        "ontology_held_count": int(ontology_graph_rag.get("stats", {}).get("held_facts", 0)),
        "graph_rag_paths_count": int(ontology_graph_rag.get("stats", {}).get("graph_paths", 0)),
        "graph_rag_candidates_added": int(ontology_graph_rag.get("stats", {}).get("graph_candidates_added", 0)),
    }

    audit_id = draft_act_id or str(uuid.uuid4())
    report = {
        "audit_id": audit_id,
        "draft_title": parsed.title,
        "document_type": resolved_doc_type,
        "filename": filename,
        "threshold": threshold,
        "use_llm": use_llm,
        "audit_engine": audit_engine,
        "auditor_model_profile": auditor_model_profile,
        "llm_usage": dict(active_auditor.usage_stats),
        "llm_warnings": llm_warnings,
        "embedding_mode": state.embedder.active_mode,
        "embedding_model": state.embedder.active_model,
        "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        "rerank_stats": rerank_stats_dict,
        "summary": summary_counts,
        "findings": deduped,
        "gaps": gaps_dicts,
        "kg_insights": kg_dicts,
        "features": {"kg_insights": kg_enabled},
        "ontology_graph_rag": ontology_graph_rag,
        "zzs_proposals": zzs_dicts,
        "methodology_analysis": methodology_analysis,
        "user_id": user.id if user else None,
        "username": user.username if user else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    state.audit_history.insert(0, report)
    if len(state.audit_history) > 100:
        state.audit_history.pop()

    if save_findings and hasattr(state.store, "save_audit_run"):
        retention_days = int(os.getenv("AUDIT_RETENTION_DAYS", "90") or "90")
        src_fmt = "pdf" if filename.lower().endswith(".pdf") else ("text" if filename.endswith(".txt") else "docx")
        await asyncio.to_thread(
            state.store.save_audit_run,
            audit_id=audit_id,
            draft_title=parsed.title,
            report_json=report,
            summary_json=summary_counts,
            total_provisions=len(parsed.provisions),
            source_format=src_fmt,
            user_id=user.id if (user and user.id != "dev-local") else None,
            username=user.username if user else None,
            retention_days=retention_days,
        )
    return report


def _ontology_health_summary() -> dict[str, Any]:
    cli_st = state.ontology_engine.status() if hasattr(state, "ontology_engine") else {"available": False}
    db_ont: dict[str, Any] = {
        "total_entities": 0,
        "total_relations": 0,
        "total_mentions": 0,
        "indexed_acts": 0,
    }
    if hasattr(state, "store") and hasattr(state.store, "ontology_stats"):
        try:
            db_ont = state.store.ontology_stats()
        except Exception:
            pass
    return {
        "available": bool(cli_st.get("available")),
        "version": str(cli_st.get("version") or ""),
        "entities": int(db_ont.get("total_entities", 0)),
        "relations": int(db_ont.get("total_relations", 0)),
        "mentions": int(db_ont.get("total_mentions", 0)),
        "indexed_acts": int(db_ont.get("indexed_acts", 0)),
    }


@app.get("/health", response_model=None)
async def health() -> dict[str, Any] | JSONResponse:
    _ensure_ready()
    try:
        db_stats = await asyncio.to_thread(state.store.stats)
    except Exception as exc:
        logging.getLogger(__name__).warning("Health check database stats failed: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "version": "2.1.0",
                "features": _public_features(),
                "backend": state.store.backend_name,
                "ai_mode": state.runtime_config.ai_mode,
                "zero_egress_enforced": state.runtime_config.zero_egress_enforced,
                "llm_model": state.auditor.model,
                "error": str(exc),
            },
        )
    ont_summary = await asyncio.to_thread(_ontology_health_summary)
    return {
        "status": "ok",
        "version": "2.1.0",
        "features": _public_features(),
        "ontology": ont_summary,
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


def _public_features() -> dict[str, bool]:
    return {"kg_insights": kg_insights_enabled()}


@app.get("/api/v1/features")
async def public_features() -> dict[str, Any]:
    """Public feature flags the UI reads at startup (no auth, no secrets)."""
    return {"features": _public_features()}


@app.get("/api/v1/models")
async def list_available_models(
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    return {
        "default_model": state.auditor.model,
        "fast_model": state.auditor.fast_model,
        "use_two_tier": state.auditor.use_two_tier,
        "ai_mode": state.runtime_config.ai_mode,
        "models": CURATED_MODELS_CATALOG,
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
        ip_address=_get_client_ip(request),
    )
    return {"access_token": token, "token_type": "bearer", "user": asdict(user)}


@app.post("/api/v1/auth/logout")
async def auth_logout(
    request: Request,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    if user.jti:
        state.auth_manager.revoke_jti(user.jti)
        if hasattr(state.store, "revoke_token"):
            exp_dt = user.exp or datetime.now(timezone.utc)
            try:
                await asyncio.to_thread(state.store.revoke_token, user.jti, user.id, exp_dt)
            except Exception:
                pass
    state.audit_logger.log(
        action="AUTH_LOGOUT",
        resource="auth/logout",
        user=user,
        ip_address=_get_client_ip(request),
    )
    return {"status": "logged_out", "jti": user.jti}


@app.get("/api/v1/auth/me")
async def auth_me(user: Optional[AuthUser] = Depends(get_optional_user)) -> dict[str, Any]:
    if user is None:
        return {"authenticated": False, "user": None}
    try:
        validated = AuthManager.validate_user_in_store(user, user.jti, state.store)
    except HTTPException:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": asdict(validated)}


@app.get("/api/v1/auth/dan/login")
async def auth_dan_login() -> dict[str, Any]:
    _ensure_ready()
    if not state.dan_adapter.is_enabled():
        raise HTTPException(
            status_code=503,
            detail="DAN SSO (sso.gov.mn) идэвхгүй байна (DAN_SSO_ENABLED=false).",
        )
    signed_state = state.dan_adapter.create_signed_state(state.auth_manager.secret_key)
    auth_url = state.dan_adapter.get_authorization_url(state=signed_state)
    return {"authorization_url": auth_url, "state": signed_state}


@app.post("/api/v1/auth/dan/callback")
async def auth_dan_callback(req: DANCallbackRequest, request: Request) -> dict[str, Any]:
    _ensure_ready()
    if not state.dan_adapter.is_enabled():
        raise HTTPException(
            status_code=503,
            detail="DAN SSO (sso.gov.mn) идэвхгүй байна (DAN_SSO_ENABLED=false).",
        )
    if not state.dan_adapter.verify_signed_state(req.state, state.auth_manager.secret_key):
        raise HTTPException(status_code=400, detail="DAN OAuth2 state буруу эсвэл хугацаа дууссан байна.")
    try:
        user = await state.dan_adapter.aexchange_code_for_user(req.code)
    except Exception as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    if hasattr(state.store, "upsert_user"):
        existing = await asyncio.to_thread(state.store.get_user_by_username, user.username)
        if existing is not None:
            if not existing.get("is_active", True):
                raise HTTPException(status_code=401, detail="Хэрэглэгчийн эрх идэвхгүй байна.")
            user.id = str(existing["id"])
            user.role = _normalize_role(existing.get("role"), default=user.role)
            user.daily_quota = int(existing.get("daily_quota", user.daily_quota))
            if existing.get("email") and not user.email:
                user.email = existing.get("email")
            user.is_active = True
        else:
            if not user.is_active:
                raise HTTPException(status_code=401, detail="Хэрэглэгчийн эрх идэвхгүй байна.")
            random_hash = AuthManager.hash_password(secrets.token_urlsafe(32))
            created = await asyncio.to_thread(
                state.store.upsert_user,
                username=user.username,
                hashed_password=random_hash,
                role=user.role,
                email=user.email,
                daily_quota=user.daily_quota,
                is_active=True,
            )
            user.id = str(created["id"])

    token = state.auth_manager.create_access_token(user)
    state.audit_logger.log(
        action="AUTH_DAN_LOGIN",
        resource="auth/dan/callback",
        user=user,
        ip_address=_get_client_ip(request),
    )
    return {"access_token": token, "token_type": "bearer", "user": asdict(user)}


@app.get("/api/v1/admin/users")
async def admin_list_users(
    _admin: AuthUser = Depends(rbac_guard("admin")),
) -> dict[str, Any]:
    _ensure_ready()
    users = await asyncio.to_thread(state.store.list_users) if hasattr(state.store, "list_users") else []
    return {"users": users, "count": len(users)}


@app.post("/api/v1/admin/users")
async def admin_create_user(
    req: AdminCreateUserRequest,
    request: Request,
    admin_user: AuthUser = Depends(rbac_guard("admin")),
) -> dict[str, Any]:
    _ensure_ready()
    if not hasattr(state.store, "upsert_user"):
        raise HTTPException(status_code=501, detail="Store does not support user persistence.")
    hashed = AuthManager.hash_password(req.password)
    created = await asyncio.to_thread(
        state.store.upsert_user,
        username=req.username,
        hashed_password=hashed,
        role=req.role,
        email=req.email,
        daily_quota=req.daily_quota,
        is_active=req.is_active,
    )
    state.audit_logger.log(
        action="ADMIN_CREATE_USER",
        resource=req.username,
        user=admin_user,
        ip_address=_get_client_ip(request),
        details={"role": req.role, "daily_quota": req.daily_quota},
    )
    return {"status": "created", "user": created}


@app.patch("/api/v1/admin/users/{user_id}")
async def admin_update_user(
    user_id: str,
    req: AdminUpdateUserRequest,
    request: Request,
    admin_user: AuthUser = Depends(rbac_guard("admin")),
) -> dict[str, Any]:
    _ensure_ready()
    if not hasattr(state.store, "update_user"):
        raise HTTPException(status_code=501, detail="Store does not support user updates.")
    hashed_pw = AuthManager.hash_password(req.password) if req.password else None
    updated = await asyncio.to_thread(
        state.store.update_user,
        user_id=user_id,
        role=req.role,
        is_active=req.is_active,
        daily_quota=req.daily_quota,
        hashed_password=hashed_pw,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"User not found: {user_id}")
    state.audit_logger.log(
        action="ADMIN_UPDATE_USER",
        resource=user_id,
        user=admin_user,
        ip_address=_get_client_ip(request),
        details={"role": updated.get("role"), "is_active": updated.get("is_active")},
    )
    return {"status": "updated", "user": updated}


@app.delete("/api/v1/admin/users/{user_id}")
async def admin_deactivate_user(
    user_id: str,
    request: Request,
    admin_user: AuthUser = Depends(rbac_guard("admin")),
) -> dict[str, Any]:
    _ensure_ready()
    if not hasattr(state.store, "update_user"):
        raise HTTPException(status_code=501, detail="Store does not support user updates.")
    updated = await asyncio.to_thread(state.store.update_user, user_id=user_id, is_active=False)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"User not found: {user_id}")
    state.audit_logger.log(
        action="ADMIN_DEACTIVATE_USER",
        resource=user_id,
        user=admin_user,
        ip_address=_get_client_ip(request),
    )
    return {"status": "deactivated", "user": updated}


@app.get("/api/v1/laws")
async def list_laws(
    sector: Optional[str] = None,
    status_filter: Optional[str] = None,
    search: Optional[str] = None,
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()

    def _fetch() -> list[dict[str, Any]]:
        try:
            acts = list(
                state.store.list_acts(
                    sector=sector,
                    status=status_filter,
                    search=search,
                    include_drafts=False,
                )
            )
            return [a for a in acts if not a.get("is_draft")]
        except TypeError:
            try:
                acts = list(state.store.list_acts(include_drafts=False))
            except TypeError:
                acts = list(state.store.list_acts())
            acts = [a for a in acts if not a.get("is_draft")]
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
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst")),
) -> dict[str, Any]:
    _ensure_ready()
    if state.runtime_config.zero_egress_enforced:
        raise HTTPException(
            status_code=403,
            detail="Zero-egress On-Prem горимд гадаад URL-аас татах хориотой (DOCX ашиглана уу).",
        )
    safe_url = _validate_legalinfo_url(req.url)
    try:
        html = await asyncio.to_thread(fetch_legalinfo_html, safe_url, req.use_playwright_fallback)
        cleaned = await asyncio.to_thread(
            clean_legalinfo_html,
            html,
            safe_url,
            req.keep_tables,
            req.title_override,
            req.act_type,
        )
        summary = await asyncio.to_thread(_ingest_cleaned_act_sync, cleaned, False)
        state.audit_logger.log(
            action="INGEST_LAW_URL",
            resource=safe_url,
            user=user,
            ip_address=_get_client_ip(request),
            details={"law_id": summary.get("law_id"), "provisions": summary.get("provisions_indexed")},
        )
        return {"status": "ingested", **summary}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/laws/ingest/docx")
async def ingest_law_docx(
    request: Request,
    file: UploadFile = File(...),
    act_type: str = Form("Хууль"),
    title_override: Optional[str] = Form(None),
    keep_tables: bool = Form(False),
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst")),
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
            ip_address=_get_client_ip(request),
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
    llm_model: Optional[str] = Form(None),
    use_two_tier: Optional[bool] = Form(None),
    document_type: str = Form("auto"),
    use_graph_rag: bool = Form(True),
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    _enforce_daily_quota(user)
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
            user=user,
            llm_model=llm_model,
            use_two_tier=use_two_tier,
            document_type=document_type,
            use_graph_rag=use_graph_rag,
        )
        state.audit_logger.log(
            action="AUDIT_DRAFT_DOCX",
            resource=fname,
            user=user,
            ip_address=_get_client_ip(request),
            details={"findings": report["summary"]["total_findings"]},
        )
        return report
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/drafts/pdf/inspect")
@limiter.limit("30/minute")
async def inspect_draft_pdf(
    request: Request,
    file: UploadFile = File(...),
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    """Fast pre-check: page count and how many pages will need OCR (no OCR, no daily quota)."""
    try:
        payload = await file.read()
        fname = file.filename or "draft_law.pdf"
        return await asyncio.to_thread(inspect_pdf_text_layer, payload, fname)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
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
    llm_model: Optional[str] = Form(None),
    use_two_tier: Optional[bool] = Form(None),
    document_type: str = Form("auto"),
    use_graph_rag: bool = Form(True),
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    _enforce_daily_quota(user)
    try:
        payload = await file.read()
        fname = file.filename or "draft_law.pdf"
        validate_uploaded_document(payload, fname)
        raw_pdf_text = await asyncio.to_thread(extract_pdf_text, payload)
        if not raw_pdf_text.strip():
            raise HTTPException(
                status_code=422,
                detail=(
                    "Энэ PDF файлаас бичвэр уншигдсангүй. Сканнердсан хуудсыг OCR (зураг таних) аргаар уншихыг оролдсон ч "
                    "бичвэр гарсангүй: сканнердсан зургийн чанар хэт муу байж болзошгүй. Илүү тод сканнердсан PDF, "
                    "бичвэр хуулагддаг PDF, .docx файл оруулах эсвэл «Текст хуулах» табыг ашиглана уу."
                ),
            )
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
            user=user,
            llm_model=llm_model,
            use_two_tier=use_two_tier,
            document_type=document_type,
            use_graph_rag=use_graph_rag,
        )
        state.audit_logger.log(
            action="AUDIT_DRAFT_PDF",
            resource=fname,
            user=user,
            ip_address=_get_client_ip(request),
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
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    _enforce_daily_quota(user)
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
        user=user,
        llm_model=req.llm_model,
        use_two_tier=req.use_two_tier,
        document_type=req.document_type,
        use_graph_rag=req.use_graph_rag,
    )
    state.audit_logger.log(
        action="AUDIT_DRAFT_TEXT",
        resource=cleaned.title,
        user=user,
        ip_address=_get_client_ip(request),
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
    llm_model: Optional[str] = Form(None),
    use_two_tier: Optional[bool] = Form(None),
    document_type: str = Form("auto"),
    use_graph_rag: bool = Form(True),
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    _enforce_daily_quota(user)
    if file is None and not (raw_text and raw_text.strip()):
        raise HTTPException(status_code=422, detail="Either .docx/.pdf file or raw_text must be provided.")

    owner_id = None if user.id == "dev-local" else user.id
    payload: dict[str, Any] = {
        "threshold": threshold,
        "top_k": top_k,
        "use_llm": use_llm,
        "sector": sector,
        "llm_model": llm_model,
        "use_two_tier": use_two_tier,
        "document_type": document_type,
        "use_graph_rag": use_graph_rag,
        "draft_title": title or (file.filename if file else "Хуулийн төсөл"),
        "user_id": owner_id,
        "username": user.username,
    }
    if file is not None:
        file_bytes = await file.read()
        fname = file.filename or "draft_law.docx"
        try:
            doc_type = validate_uploaded_document(file_bytes, fname)
        except DocumentValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        if doc_type == "pdf":
            extracted_pdf_text = await asyncio.to_thread(extract_pdf_text, file_bytes)
            if not extracted_pdf_text.strip():
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Энэ PDF файлаас бичвэр уншигдсангүй. Сканнердсан хуудсыг OCR (зураг таних) аргаар уншихыг оролдсон ч "
                        "бичвэр гарсангүй: сканнердсан зургийн чанар хэт муу байж болзошгүй. Илүү тод сканнердсан PDF, "
                        "бичвэр хуулагддаг PDF, .docx файл оруулах эсвэл «Текст хуулах» табыг ашиглана уу."
                    ),
                )
            payload["draft_text"] = extracted_pdf_text
        else:
            payload["docx_b64"] = base64.b64encode(file_bytes).decode("ascii")
        payload["filename"] = fname
    else:
        payload["draft_text"] = raw_text

    celery_enabled = os.getenv("CELERY_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    if use_celery and celery_enabled:
        job_id = await asyncio.to_thread(state.job_manager.submit_celery, payload, owner_id)
    else:
        job_id = state.job_manager.submit_local_async(payload, user_id=owner_id)

    state.audit_logger.log(
        action="CREATE_AUDIT_JOB",
        resource=job_id,
        user=user,
        ip_address=_get_client_ip(request),
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/api/v1/jobs/{job_id}",
        "stream_url": f"/api/v1/jobs/{job_id}/stream",
    }


def _check_job_access(job: dict[str, Any], user: AuthUser) -> None:
    if user.role == "admin":
        return
    job_uid = job.get("user_id")
    if job_uid is not None and str(job_uid) != str(user.id):
        raise HTTPException(status_code=403, detail="Өөр хэрэглэгчийн аудитын ажилд хандах эрхгүй.")


@app.get("/api/v1/jobs/{job_id}")
async def get_audit_job(
    job_id: str,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    job = await asyncio.to_thread(state.job_store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    _check_job_access(job, user)
    return job


@app.get("/api/v1/jobs/{job_id}/stream")
async def stream_audit_job(
    job_id: str,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
):
    _ensure_ready()
    job = await asyncio.to_thread(state.job_store.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    _check_job_access(job, user)
    return StreamingResponse(
        stream_audit_job_events(
            state.job_store,
            job_id,
            poll_interval=0.5,
            timeout_seconds=1800.0,
            emit_heartbeats=True,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.patch("/api/v1/findings/{finding_id}/review")
async def review_finding(
    finding_id: str,
    req: ReviewFindingRequest,
    request: Request,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst")),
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

    if finding_id in state.findings_by_id:
        rec = state.findings_by_id[finding_id]
        rec["review_status"] = req.review_status
        rec["review_note"] = req.review_note
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        if updated is None:
            updated = rec

    if updated is None:
        raise HTTPException(status_code=404, detail=f"Finding not found: {finding_id}")

    state.audit_logger.log(
        action="REVIEW_FINDING",
        resource=finding_id,
        user=user,
        ip_address=_get_client_ip(request),
        details={"review_status": req.review_status},
    )
    return {"status": "updated", "finding": updated}


@app.post("/api/v1/exports/mns5140/docx")
@limiter.limit("20/minute")
async def export_mns5140_docx(
    request: Request,
    audit_report: dict[str, Any],
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> Response:
    _ensure_ready()
    data = await asyncio.to_thread(generate_mns5140_docx, audit_report)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="legal_opinion_mns5140.docx"'},
    )


@app.post("/api/v1/exports/mns5140/pdf")
@limiter.limit("20/minute")
async def export_mns5140_pdf(
    request: Request,
    audit_report: dict[str, Any],
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> Response:
    _ensure_ready()
    data = await asyncio.to_thread(generate_mns5140_pdf, audit_report)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="legal_opinion_mns5140.pdf"'},
    )


@app.post("/api/v1/exports/redline/docx")
@limiter.limit("20/minute")
async def export_redline_docx(
    request: Request,
    file: UploadFile = File(...),
    findings_json: str = Form(...),
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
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
async def get_audit_history(
    limit: int = 25,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    items: list[dict[str, Any]] = []
    if hasattr(state.store, "list_audit_runs"):
        items = await asyncio.to_thread(
            state.store.list_audit_runs,
            user_id=None if user.id == "dev-local" else user.id,
            is_admin=(user.role == "admin"),
            limit=limit,
        )
    if not items and state.audit_history:
        filtered = (
            state.audit_history
            if user.role == "admin"
            else [r for r in state.audit_history if r.get("user_id") in {None, user.id}]
        )
        items = [
            {
                "audit_id": r["audit_id"],
                "draft_title": r["draft_title"],
                "filename": r["filename"],
                "summary": r["summary"],
                "created_at": r["created_at"],
            }
            for r in filtered[:limit]
        ]
    return {"history": items, "count": len(items)}


def _load_audit_report_for_user(audit_id: str, user: AuthUser) -> Optional[dict[str, Any]]:
    if hasattr(state.store, "get_audit_run"):
        rec = state.store.get_audit_run(audit_id)
        if rec is not None:
            owner_id = rec.get("user_id")
            if user.role != "admin" and owner_id is not None and str(owner_id) != str(user.id):
                raise HTTPException(status_code=403, detail="Өөр хэрэглэгчийн аудитын тайланд хандах эрхгүй.")
            rep = rec.get("report_json")
            if isinstance(rep, dict):
                return rep
    mem = next((r for r in state.audit_history if r["audit_id"] == audit_id), None)
    if mem is not None:
        owner_id = mem.get("user_id")
        if user.role != "admin" and owner_id is not None and str(owner_id) != str(user.id):
            raise HTTPException(status_code=403, detail="Өөр хэрэглэгчийн аудитын тайланд хандах эрхгүй.")
        return mem
    return None


@app.get("/api/v1/audits/compare")
async def compare_audit_versions(
    v1_id: str,
    v2_id: str,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    r1 = await asyncio.to_thread(_load_audit_report_for_user, v1_id, user)
    r2 = await asyncio.to_thread(_load_audit_report_for_user, v2_id, user)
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


@app.get("/api/v1/audits/{audit_id}")
async def get_audit_run_endpoint(
    audit_id: str,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    report = await asyncio.to_thread(_load_audit_report_for_user, audit_id, user)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Audit report not found: {audit_id}")
    return report


@app.post("/api/v1/audits/{audit_id}/compare-models")
@limiter.limit("10/minute")
async def compare_audit_models(
    audit_id: str,
    req: ModelCompareRequest,
    request: Request,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst")),
) -> dict[str, Any]:
    _ensure_ready()
    _enforce_daily_quota(user)
    report = await asyncio.to_thread(_load_audit_report_for_user, audit_id, user)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Audit report not found: {audit_id}")

    models_to_run = [m.strip() for m in req.models if m and m.strip()]
    if not models_to_run:
        raise HTTPException(status_code=422, detail="At least one model ID is required.")

    draft_title = str(report.get("draft_title") or "Хуулийн төсөл")
    candidates: list[CandidateOverlap] = []
    provisions: list[ParsedProvision] = []
    defs_list: list[Any] = []

    if hasattr(state.store, "get_act_provisions_with_embeddings"):
        loaded_provs, loaded_embs, loaded_defs = await asyncio.to_thread(
            state.store.get_act_provisions_with_embeddings,
            audit_id,
        )
        if loaded_provs and loaded_embs is not None:
            provisions = loaded_provs
            defs_list = loaded_defs
            raw_cands = await asyncio.to_thread(
                state.store.find_candidate_overlaps,
                provisions,
                loaded_embs,
                defs_list,
                threshold=req.threshold,
                top_k=req.top_k,
            )
            candidates, _ = await asyncio.to_thread(
                state.reranker.rerank_and_filter,
                raw_cands,
                max_total=req.max_candidates,
            )

    if not candidates:
        seen_provs: dict[str, ParsedProvision] = {}
        for idx, f in enumerate(report.get("findings") or [], start=1):
            code = str(f.get("draft_provision_code") or f"{idx}.1")
            raw_txt = str(f.get("draft_raw_text") or "")
            art_title = str(f.get("draft_article_title") or "")
            if code not in seen_provs:
                seen_provs[code] = ParsedProvision(
                    id=f"cmp-{idx}",
                    provision_code=code,
                    hierarchy_level="clause",
                    chapter_title="",
                    article_number=code.split(".")[0] if "." in code else str(idx),
                    article_title=art_title,
                    paragraph_number="",
                    raw_text=raw_txt,
                    contextual_text=f"{art_title}: {raw_txt}".strip(": "),
                )
            p = seen_provs[code]
            candidates.append(
                CandidateOverlap(
                    draft_provision_id=p.id,
                    draft_provision_code=code,
                    draft_raw_text=raw_txt,
                    draft_contextual_text=p.contextual_text,
                    draft_article_title=art_title,
                    matched_act_id=str(f.get("matched_act_id") or ""),
                    matched_act_title=str(f.get("matched_act_title") or ""),
                    matched_provision_id=str(f.get("matched_provision_id") or f"m-{idx}"),
                    matched_provision_code=str(f.get("matched_provision_code") or ""),
                    matched_article_title=str(f.get("matched_article_title") or ""),
                    matched_raw_text=str(f.get("matched_raw_text") or ""),
                    matched_contextual_text=str(f.get("matched_raw_text") or ""),
                    cosine_similarity=float(f.get("cosine_similarity") or 0.7),
                    lexical_similarity=float(f.get("lexical_similarity") or 0.2),
                    combined_score=float(f.get("combined_score") or 0.7),
                    term_match=f.get("term_match"),
                )
            )
        provisions = list(seen_provs.values())
        candidates = candidates[: req.max_candidates]

    parsed = ParsedActResult(title=draft_title, provisions=provisions, definitions=defs_list)
    full_text = "\n".join(p.raw_text for p in provisions)

    def _load_kg_acts() -> list[dict[str, Any]]:
        if hasattr(state.store, "list_kg_graph_for_active_acts"):
            try:
                graph = state.store.list_kg_graph_for_active_acts()
                if graph:
                    return list(graph)
            except Exception:
                pass
        return [a for a in state.store.list_acts() if not a.get("is_draft")]

    kg_enabled = kg_insights_enabled()
    active_graph: list[dict[str, Any]] = await asyncio.to_thread(_load_kg_acts) if kg_enabled else []

    async def _eval_single_model(model_id: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        use_two = model_id == "two-tier-default"
        aud = _resolve_request_auditor(llm_model=model_id, use_two_tier=use_two)
        raw_findings = await aud.audit_candidates(candidates, use_llm=True, max_concurrency=5)
        warns: list[str] = []
        for item in raw_findings:
            w = item.get("audit_warning")
            if w and w not in warns:
                warns.append(str(w))

        active_findings = [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"]
        gaps_dicts, gap_w = await state.gap_detector.analyze_with_llm(parsed, auditor=aud, full_text=full_text)
        for w in gap_w:
            if w not in warns:
                warns.append(w)

        kg_dicts: list[dict[str, Any]] = []
        if kg_enabled:
            kg_insights = await asyncio.to_thread(state.kg_analyzer.analyze, parsed, active_graph, active_findings)
            kg_dicts = [asdict(k) for k in kg_insights]
        zzs_bundle, zzs_w = await state.zzs_generator.generate_with_llm(
            parsed.title,
            active_findings,
            gaps_dicts,
            kg_dicts,
            auditor=aud,
            use_llm=True,
        )
        for w in zzs_w:
            if w not in warns:
                warns.append(w)

        elapsed_s = round(time.perf_counter() - t0, 2)
        zzs_list = list(zzs_bundle.get("proposals") or [])
        profile = (
            f"{aud.fast_model} -> {aud.model}"
            if aud.use_two_tier and aud.fast_model != aud.model
            else aud.model
        )
        return {
            "model": model_id,
            "profile": profile,
            "total_findings": len(active_findings),
            "high_severity": sum(1 for f in active_findings if f.get("severity") == "HIGH"),
            "medium_severity": sum(1 for f in active_findings if f.get("severity") == "MEDIUM"),
            "low_severity": sum(1 for f in active_findings if f.get("severity") == "LOW"),
            "by_type": {
                "EXACT_DUPLICATE": sum(1 for f in active_findings if f.get("overlap_type") == "EXACT_DUPLICATE"),
                "NORM_CONTRADICTION": sum(1 for f in active_findings if f.get("overlap_type") == "NORM_CONTRADICTION"),
                "MANDATE_OVERLAP": sum(1 for f in active_findings if f.get("overlap_type") == "MANDATE_OVERLAP"),
                "TERM_CONFLICT": sum(1 for f in active_findings if f.get("overlap_type") == "TERM_CONFLICT"),
                "HIERARCHY_CONFLICT": sum(1 for f in active_findings if f.get("overlap_type") == "HIERARCHY_CONFLICT"),
                "BROKEN_CITATION": sum(1 for f in active_findings if f.get("overlap_type") == "BROKEN_CITATION"),
                "INTERNAL_CONFLICT": sum(1 for f in active_findings if f.get("overlap_type") == "INTERNAL_CONFLICT"),
            },
            "gaps_detected": len(gaps_dicts),
            "zzs_proposals_count": len(zzs_list),
            "warnings_count": len(warns),
            "warnings": warns,
            "elapsed_s": elapsed_s,
            "usage": dict(aud.usage_stats),
            "raw_verdicts": [
                {
                    "draft_provision_code": f.get("draft_provision_code"),
                    "matched_act_title": f.get("matched_act_title"),
                    "matched_provision_code": f.get("matched_provision_code"),
                    "overlap_type": f.get("overlap_type"),
                    "severity": f.get("severity"),
                    "confidence": f.get("confidence"),
                    "legal_reasoning": f.get("legal_reasoning"),
                    "suggested_draft_revision": f.get("suggested_draft_revision"),
                }
                for f in raw_findings
            ],
            "zzs_proposals": zzs_list,
        }

    model_results = [await _eval_single_model(m_id) for m_id in models_to_run]

    # Consensus calculation across evaluated candidate pairs
    pair_votes: dict[tuple[str, str, str], list[str]] = {}
    for res in model_results:
        for v in res["raw_verdicts"]:
            key = (
                str(v.get("draft_provision_code") or ""),
                str(v.get("matched_act_title") or ""),
                str(v.get("matched_provision_code") or ""),
            )
            pair_votes.setdefault(key, []).append(str(v.get("overlap_type") or "NO_OVERLAP"))

    unanimous_overlaps = 0
    majority_overlaps = 0
    majority_thresh = max(1, (len(model_results) // 2) + 1)
    for votes in pair_votes.values():
        non_clean = sum(1 for vt in votes if vt != "NO_OVERLAP")
        if non_clean == len(model_results):
            unanimous_overlaps += 1
        if non_clean >= majority_thresh:
            majority_overlaps += 1

    state.audit_logger.log(
        action="COMPARE_MODELS",
        resource=audit_id,
        user=user,
        ip_address=_get_client_ip(request),
        details={"models": models_to_run, "candidates": len(candidates)},
    )
    return {
        "audit_id": audit_id,
        "draft_title": draft_title,
        "candidate_pairs_count": len(candidates),
        "models": model_results,
        "consensus": {
            "total_evaluated_pairs": len(pair_votes),
            "unanimous_overlaps": unanimous_overlaps,
            "majority_overlaps": majority_overlaps,
        },
    }


@app.delete("/api/v1/audits/{audit_id}")
async def delete_audit_run_endpoint(
    audit_id: str,
    request: Request,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    _ensure_ready()
    existing = await asyncio.to_thread(_load_audit_report_for_user, audit_id, user)
    deleted = False
    if hasattr(state.store, "delete_audit_run"):
        deleted = await asyncio.to_thread(
            state.store.delete_audit_run,
            audit_id,
            user_id=None if user.id == "dev-local" else user.id,
            is_admin=(user.role == "admin"),
        )
    before_len = len(state.audit_history)
    state.audit_history = [r for r in state.audit_history if r.get("audit_id") != audit_id]
    if existing is None and not deleted and len(state.audit_history) == before_len:
        raise HTTPException(status_code=404, detail=f"Audit run not found: {audit_id}")
    state.audit_logger.log(
        action="DELETE_AUDIT_RUN",
        resource=audit_id,
        user=user,
        ip_address=_get_client_ip(request),
    )
    return {"status": "deleted", "audit_id": audit_id}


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


@app.get("/api/v1/ontology/stats")
async def get_ontology_stats(
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    """Return `ontology-anything` status and 720-law corpus ontology metrics."""
    _ensure_ready()
    cli_status = await asyncio.to_thread(state.ontology_engine.status)
    db_stats: dict[str, Any] = {
        "total_entities": 0,
        "total_relations": 0,
        "total_mentions": 0,
        "indexed_acts": 0,
        "by_entity_type": {},
        "by_relation_type": {},
    }
    if hasattr(state.store, "ontology_stats"):
        try:
            db_stats = await asyncio.to_thread(state.store.ontology_stats)
        except Exception:
            pass
    return {"cli": cli_status, "corpus": db_stats}


@app.post("/api/v1/ontology/extract")
@limiter.limit("30/minute")
async def extract_ontology_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(None),
    raw_text: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    output_format: str = Form("property_graph"),
    use_llm: bool = Form(False),
    llm_model: Optional[str] = Form(None),
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    """Extract schema-grounded ontology via `ontology-anything` in any supported output format."""
    _ensure_ready()
    if file is None and not (raw_text and raw_text.strip()):
        raise HTTPException(status_code=422, detail="Файл (.docx/.pdf) эсвэл raw_text оруулна уу.")
    doc_title = (title or "").strip() or "Хуулийн төсөл"
    text_for_ont = (raw_text or "").strip()
    if file is not None:
        raw_bytes = await file.read()
        fname = file.filename or "draft.docx"
        try:
            doc_kind = validate_uploaded_document(raw_bytes, fname)
        except DocumentValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        if doc_kind == "pdf":
            pdf_txt = await asyncio.to_thread(extract_pdf_text, raw_bytes)
            if not pdf_txt.strip():
                raise HTTPException(status_code=422, detail="PDF файлаас бичвэр уншигдсангүй.")
            clean_txt, _ = clean_raw_legal_text(pdf_txt)
            text_for_ont = clean_txt or pdf_txt
            if not title:
                doc_title = Path(fname).stem.replace("_", " ")
        else:
            cleaned = await asyncio.to_thread(clean_docx_bytes, raw_bytes, fname, False, title, "Хуулийн төсөл")
            text_for_ont = cleaned.clean_text
            doc_title = cleaned.title

    try:
        result = await asyncio.to_thread(
            state.ontology_engine.export_formatted,
            text_for_ont,
            title=doc_title,
            output_format=output_format,
            use_llm=use_llm,
            llm_model=llm_model,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Онтологи боловсруулалтын алдаа: {exc}") from exc

    state.audit_logger.log(
        action="ONTOLOGY_EXTRACT",
        resource=doc_title,
        user=user,
        ip_address=_get_client_ip(request),
        details={"output_format": output_format, "use_llm": use_llm},
    )
    return result


@app.post("/api/v1/ontology/graph-rag/query")
@limiter.limit("60/minute")
async def query_ontology_graph_rag(
    request: Request,
    req: GraphRagQueryRequest,
    user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    """Run an interactive multi-hop Ontology + Graph RAG query across the 720-law corpus."""
    _ensure_ready()
    res = await asyncio.to_thread(
        state.graph_rag.query,
        req.query,
        state.store,
        sector=req.sector,
        hops=req.hops,
        limit=req.limit,
    )
    state.audit_logger.log(
        action="GRAPH_RAG_QUERY",
        resource=req.query[:80],
        user=user,
        ip_address=_get_client_ip(request),
        details={"hops": req.hops, "matched": len(res.get("matched_entities") or [])},
    )
    return res


@app.get("/api/v1/ontology/entity/{entity_id}")
async def get_ontology_entity(
    entity_id: str,
    limit: int = 60,
    _user: AuthUser = Depends(rbac_guard("admin", "lawyer", "analyst", "reader")),
) -> dict[str, Any]:
    """Inspect a canonical ontology entity, its relations, mentions, and connected laws."""
    _ensure_ready()
    if not hasattr(state.store, "get_ontology_entity_detail"):
        raise HTTPException(status_code=404, detail="Онтологийн сан одоогоор боломжгүй байна.")
    detail = await asyncio.to_thread(state.store.get_ontology_entity_detail, entity_id, limit)
    if detail is None:
        raise HTTPException(status_code=404, detail="Онтологийн зангилаа олдсонгүй.")
    return detail


@app.get("/api/v1/demo")
async def demo_audit() -> dict[str, Any]:
    """Built-in demo payload showcasing v2.1 legislative overlap, gaps, and 5D matrix."""
    kg_enabled = kg_insights_enabled()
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
            "criterion_code": "ХТтХ-30 / ХЗДХС-84-Давхардал",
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
                "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг хүллээн авснаас хойш "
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
            "criterion_code": "ХТтХ-29 / ХЗДХС-84-Зөрчил",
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
    # Note: fix minor typo check in demo finding 2 ("хүлээн")
    findings[1]["draft_raw_text"] = (
        "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг хүлээн авснаас хойш "
        "ажлын 5 өдрийн дотор шийдвэрлэж хариу өгөх бөгөөд зөвшөөрөлгүйгээр үйл ажиллагаа эхлүүлэхийг зөвшөөрнө."
    )
    demo_gaps = [
        {
            "gap_type": "UNSANCTIONED_PROHIBITION",
            "criterion_code": "ХЗДХС-84 / 7.3.6",
            "severity": "HIGH",
            "title": "Хориглолт ба хугацаатай үүрэг хариуцлагын заалтаар баталгаажаагүй (7.3.6)",
            "description": (
                "Төслийн 5.2, 6.1 заалтад хугацаа болон хориглолт тогтоосон боловч зөрчсөн этгээд болон "
                "төрийн албан тушаалтанд хүлээлгэх хариуцлагатай 1:1 уялдаа хийгдээгүй байна."
            ),
            "missing_element": "Хариуцлагын зүйлд тусгах 5.2, 6.1 заалтын 1:1 уялдаа",
            "recommendation": "Хариуцлагын зүйл болон Зөрчлийн тухай хуульд 1:1 хариуцлагын заалт нэмэх.",
            "legal_basis": "Хууль тогтоомжийн тухай хуулийн 28.3, 29 дүгээр зүйл (Шалгуур ХЗДХС-84 / 7.3.6)",
            "legal_basis_url": KHTTKH_SOURCE_URL,
            "matched_act_url": "",
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "verbatim_source_text": "6.1. Байгаль орчны үнэлгээгүйгээр ногоон хөрөнгө оруулалтын гэрчилгээ олгохыг хориглоно.",
            "source_url": KHTTKH_SOURCE_URL,
        },
        {
            "gap_type": "MISSING_ME_MECHANISM",
            "criterion_code": "ХЗДХС-84 / 3.1.3.б-5",
            "severity": "MEDIUM",
            "title": "Хяналт-шинжилгээ, үнэлгээ (ХШҮ) болон тайлагналын механизм дутуу",
            "description": "Хуулийн хэрэгжилтэд хяналт-шинжилгээ, үнэлгээ хийх, тайлагнах давтамж болон механизм орхигдсон байна.",
            "missing_element": "Хэрэгжилтийн хяналт-шинжилгээ, үнэлгээ, тайлагналын зохицуулалт",
            "recommendation": "Хуулийн хэрэгжилтийн жил бүрийн ХШҮ болон тайлагналын журмыг тусгай зүйлээр тусгах.",
            "legal_basis": "Хууль тогтоомжийн тухай хуулийн 28, 51 дүгээр зүйл; ЗГ-ын 2016 оны 59-р тогтоол",
            "legal_basis_url": KHTTKH_SOURCE_URL,
            "matched_act_url": "",
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "verbatim_source_text": "1.1. Энэ хуулийн зорилт нь ногоон хөрөнгө оруулалтыг дэмжих харилцааг зохицуулахад оршино.",
            "source_url": KHTTKH_SOURCE_URL,
        },
    ]
    demo_methodology = {
        "methodology_version": "v2.1 (ХТтХ 2015 + ЗГ-59 + ЗЕХ-40 + ХЗДХС-84)",
        "document_type": "law_draft",
        "matrix_5d": [
            {
                "dimension_id": "D1_ACTIVITY",
                "name_mn": "1. Үйл ажиллагаа ба зохицуулах харилцаа",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-1",
                "status": "covered",
                "coverage_level_mn": "Нарийвчлан хуульчилсан",
                "matched_provisions": ["1.1", "4.1"],
                "notes": "Зорилт, зарчим, үндсэн үйл ажиллагааны төрөл ба хамрах хүрээ.",
            },
            {
                "dimension_id": "D2_ACTOR_STATUS",
                "name_mn": "2. Оролцогчдын эрх зүйн байдал ба бүтэц",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-2",
                "status": "partial",
                "coverage_level_mn": "Дутагдалтай хуульчилсан",
                "matched_provisions": ["2.1"],
                "notes": "Оролцогчдын эрх зүйн зааг болон бүтцийг нарийвчлах шаардлагатай.",
            },
            {
                "dimension_id": "D3_POWER_ALLOCATION",
                "name_mn": "3. Эрх мэдлийн хуваарилалт (бүрэн эрх / эрх, үүрэг)",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-3",
                "status": "covered",
                "coverage_level_mn": "Нарийвчлан хуульчилсан",
                "matched_provisions": ["3.1", "5.2"],
                "notes": "Засгийн газар, яам, эрх бүхий байгууллагын бүрэн эрхийн зааг.",
            },
            {
                "dimension_id": "D4_FUNDING",
                "name_mn": "4. Санхүүжилтийн эх үүсвэр ба механизм",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-4",
                "status": "partial",
                "coverage_level_mn": "Хангалтгүй хуульчилсан",
                "matched_provisions": ["3.2"],
                "notes": "Санхүүгийн дэмжлэг дурдсан боловч төсвийн эх үүсвэрийг нарийвчлаагүй.",
            },
            {
                "dimension_id": "D5_ME_LIABILITY",
                "name_mn": "5. Хяналт-шинжилгээ, үнэлгээ ба хариуцлага",
                "criterion_code": "ХЗДХС-84 / 3.1.3.б-5 · 7.3.6",
                "status": "missing",
                "coverage_level_mn": "Хуульчлаагүй",
                "matched_provisions": [],
                "notes": "ХШҮ болон 7.3.6 хариуцлагын 1:1 уялдаа дутуу байна.",
            },
        ],
        "matrix_score_pct": 61.0,
        "prohibition_sanction_matrix": [
            {
                "provision_code": "4.1",
                "obligation_type": "OBLIGATION",
                "clause_excerpt": "4.1. Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
                "linked_sanction_code": "7.1",
                "mapping_status": "explicit_1to1",
                "criterion_code": "ХЗДХС-84 / 7.3.6",
            },
            {
                "provision_code": "6.1",
                "obligation_type": "PROHIBITION",
                "clause_excerpt": "6.1. Байгаль орчны үнэлгээгүйгээр ногоон хөрөнгө оруулалтын гэрчилгээ олгохыг хориглоно.",
                "linked_sanction_code": None,
                "mapping_status": "unsanctioned",
                "criterion_code": "ХЗДХС-84 / 7.3.6",
            },
        ],
        "delegated_acts": [
            {
                "provision_code": "3.2",
                "delegated_authority": "Засгийн газар",
                "act_kind": "журам",
                "clause_excerpt": "3.2. Ногоон хөрөнгө оруулалтын гэрчилгээ олгох журмыг Засгийн газар батална.",
                "has_clear_authority": True,
                "criterion_code": "ХЗДХС-84 / Дэд актын бүртгэл",
            }
        ],
        "citation_audit": {
            "total_internal_refs": 2,
            "broken_internal_refs": [],
            "external_law_refs": [
                "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль",
                "Зөвшөөрөл, мэдэгдлийн тухай хууль",
            ],
            "repealed_external_refs": [],
        },
        "subordinate_act_check": {
            "is_subordinate_act": False,
            "has_statutory_basis": True,
            "cited_enabling_clauses": [],
            "zekh_40_compliant": None,
            "notes": "УИХ-аар хэлэлцэх хуулийн төсөл горим.",
        },
    }
    demo_draft_title = "Демо хуулийн төсөл: Ногоон хөрөнгө оруулалт ба байгаль орчны зөвшөөрлийн тухай"
    env_law = "Байгаль орчныг хамгаалах тухай хууль"
    eia_law = "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль"
    permit_law = "Зөвшөөрөл, мэдэгдлийн тухай хууль"
    env_url = "https://legalinfo.mn/mn/detail?lawId=8935"
    eia_url = "https://legalinfo.mn/mn/detail?lawId=8665"
    permit_url = "https://legalinfo.mn/mn/detail?lawId=16530780109311"
    ministry = "Байгаль орчин, уур амьсгалын өөрчлөлтийн яам"
    demo_kg_insights: list[dict[str, Any]] = [
        {
            "insight_type": "MANDATE_COLLISION",
            "severity": "HIGH",
            "agency_name": ministry,
            "domain_label": "Байгаль орчин, экологи",
            "involved_laws": [demo_draft_title, env_law, eia_law],
            "path_description": (
                f"«{demo_draft_title}» (4.1) --[ASSIGNS_MANDATE_TO (Байгаль орчин, экологи)]--> ({ministry}) | "
                f"({ministry}) <--[ASSIGNS_MANDATE_TO (Байгаль орчин, экологи)]-- «{env_law}» (15.1) | "
                f"({ministry}) <--[ASSIGNS_MANDATE_TO (Байгаль орчин, экологи)]-- «{eia_law}» (5.1)"
            ),
            "recommendation": (
                f"«{ministry}»-ын «Байгаль орчин, экологи» чиглэлийн бүрэн эрхийг хүчин төгөлдөр "
                f"{env_law}, {eia_law}-тай давхардуулахгүйн тулд Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар "
                "зүйлд нийцүүлэн чиг үүргийг зааглах, эсхүл дагалдах хуулийн төслөөр бүрэн эрхийг уялдуулах."
            ),
            "source_urls": [env_url, eia_url],
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "verbatim_source_text": (
                f"[Төсөл 4.1]: 4.1. {ministry} нь ногоон хөрөнгө оруулалттай төслийн байгаль орчинд нөлөөлөх "
                "байдлын үнэлгээг хянах, дүгнэлт гаргах чиг үүргийг хэрэгжүүлнэ. | "
                f"[{env_law} 15.1]: 15.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь "
                "байгаль орчныг хамгаалах, байгалийн баялгийг зохистой ашиглах, улсын хяналт хэрэгжүүлэх бүрэн эрхтэй. | "
                f"[{eia_law} 5.1]: 5.1. Байгаль орчны асуудал эрхэлсэн төрийн захиргааны төв байгууллага нь "
                "байгаль орчинд нөлөөлөх байдлын нарийвчилсан үнэлгээг хянаж, дүгнэлт гаргана."
            ),
            "source_url": env_url,
            "graph": {
                "nodes": [
                    {"id": "n0", "label": demo_draft_title, "kind": "draft"},
                    {"id": "n1", "label": ministry, "kind": "agency"},
                    {"id": "n2", "label": env_law, "kind": "active"},
                    {"id": "n3", "label": eia_law, "kind": "active"},
                ],
                "edges": [
                    {"source": "n0", "target": "n1", "relation": "ASSIGNS_MANDATE_TO", "provision_code": "4.1"},
                    {"source": "n2", "target": "n1", "relation": "ASSIGNS_MANDATE_TO", "provision_code": "15.1"},
                    {"source": "n3", "target": "n1", "relation": "ASSIGNS_MANDATE_TO", "provision_code": "5.1"},
                ],
            },
        },
        {
            "insight_type": "MANDATE_COLLISION",
            "severity": "MEDIUM",
            "agency_name": ministry,
            "domain_label": "Тусгай зөвшөөрөл, мэдэгдэл",
            "involved_laws": [demo_draft_title, permit_law],
            "path_description": (
                f"«{demo_draft_title}» (5.1) --[ASSIGNS_MANDATE_TO (Тусгай зөвшөөрөл, мэдэгдэл)]--> ({ministry}) | "
                f"({ministry}) <--[ASSIGNS_MANDATE_TO (Тусгай зөвшөөрөл, мэдэгдэл)]-- «{permit_law}» (6.2)"
            ),
            "recommendation": (
                f"«{ministry}»-ын «Тусгай зөвшөөрөл, мэдэгдэл» чиглэлийн бүрэн эрхийг хүчин төгөлдөр "
                f"{permit_law}-тай давхардуулахгүйн тулд Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлд "
                "нийцүүлэн чиг үүргийг зааглах, эсхүл дагалдах хуулийн төслөөр бүрэн эрхийг уялдуулах."
            ),
            "source_urls": [permit_url],
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "verbatim_source_text": (
                f"[Төсөл 5.1]: 5.1. {ministry} ногоон хөрөнгө оруулалттай уул уурхайн төсөлд байгаль орчны "
                "тусгай зөвшөөрөл олгох, сунгах, түдгэлзүүлэх шийдвэр гаргана. | "
                f"[{permit_law} 6.2]: 6.2. Зөвшөөрлийг энэ хуулийн хавсралтад заасан эрх бүхий байгууллага "
                "олгох бөгөөд зөвшөөрөл олгох, сунгах, түдгэлзүүлэх журмыг Засгийн газар батална."
            ),
            "source_url": permit_url,
            "graph": {
                "nodes": [
                    {"id": "n0", "label": demo_draft_title, "kind": "draft"},
                    {"id": "n1", "label": ministry, "kind": "agency"},
                    {"id": "n2", "label": permit_law, "kind": "active"},
                ],
                "edges": [
                    {"source": "n0", "target": "n1", "relation": "ASSIGNS_MANDATE_TO", "provision_code": "5.1"},
                    {"source": "n2", "target": "n1", "relation": "ASSIGNS_MANDATE_TO", "provision_code": "6.2"},
                ],
            },
        },
        {
            "insight_type": "CASCADE_IMPACT",
            "severity": "HIGH",
            "agency_name": "Холбогдох төрийн байгууллага / Хууль хоорондын уялдаа",
            "domain_label": "Тусгай зөвшөөрөл, мэдэгдэл",
            "involved_laws": [demo_draft_title, permit_law, eia_law, env_law],
            "path_description": (
                f"«{demo_draft_title}» --[ALTERS_OR_CONTRADICTS]--> «{permit_law}» <--[REFERENCES_LAW]-- «{eia_law}» ; "
                f"«{demo_draft_title}» --[ALTERS_OR_CONTRADICTS]--> «{permit_law}» <--[REFERENCES_LAW]-- «{env_law}»"
            ),
            "recommendation": (
                f"Төсөл нь суурь/зангилаа хууль болох «{permit_law}»-д нөлөөлж байгаа тул түүнээс иш татан "
                f"хамаардаг {eia_law}, {env_law} зэрэг хуульд олон шатлалт дам нөлөөлөл үүсэх эрсдэлтэй. "
                "Хууль тогтоомжийн тухай хуулийн 16.3, 29 дүгээр зүйлийн дагуу дагалдах хуулийн уялдааг хамт "
                "шалгаж шийдвэрлэх."
            ),
            "source_urls": [permit_url, eia_url, env_url],
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "verbatim_source_text": (
                "[Төсөл 5.2]: 5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг хүлээн авснаас хойш "
                "ажлын 5 өдрийн дотор шийдвэрлэж хариу өгнө. | "
                f"[{eia_law} 10.3]: 10.3. Байгаль орчинд нөлөөлөх байдлын үнэлгээний дүгнэлтийг үндэслэн "
                f"тусгай зөвшөөрлийг {permit_law}-д заасан журмын дагуу олгоно. | "
                f"[{env_law} 31.2]: 31.2. Байгалийн баялаг ашиглах зөвшөөрлийг {permit_law}-д заасан хугацаа, "
                "журмаар олгоно."
            ),
            "source_url": permit_url,
            "graph": {
                "nodes": [
                    {"id": "n0", "label": demo_draft_title, "kind": "draft"},
                    {"id": "n1", "label": permit_law, "kind": "hub"},
                    {"id": "n2", "label": eia_law, "kind": "downstream"},
                    {"id": "n3", "label": env_law, "kind": "downstream"},
                ],
                "edges": [
                    {"source": "n0", "target": "n1", "relation": "ALTERS_OR_CONTRADICTS", "provision_code": "5.2"},
                    {"source": "n2", "target": "n1", "relation": "REFERENCES_LAW", "provision_code": "10.3"},
                    {"source": "n3", "target": "n1", "relation": "REFERENCES_LAW", "provision_code": "31.2"},
                ],
            },
        },
    ]
    return {
        "draft_title": demo_draft_title,
        "document_type": "law_draft",
        "filename": "demo_draft.docx",
        "threshold": 0.62,
        "use_llm": False,
        "auditor_model_profile": "demo-v2.1",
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
            "hierarchy_conflict": 0,
            "broken_citation": 0,
            "internal_conflict": 0,
            "gaps_detected": len(demo_gaps),
            "kg_insights_count": len(demo_kg_insights) if kg_enabled else 0,
            "zzs_proposals_count": 0,
            "methodology_matrix_score": demo_methodology["matrix_score_pct"],
            "unsanctioned_prohibitions": 1,
            "delegated_acts_count": 1,
            "ontology_entities_count": 5,
            "ontology_relations_count": 4,
            "ontology_held_count": 0,
            "graph_rag_paths_count": 2,
            "graph_rag_candidates_added": 1,
        },
        "findings": findings,
        "gaps": demo_gaps,
        "kg_insights": demo_kg_insights if kg_enabled else [],
        "features": {"kg_insights": kg_enabled},
        "ontology_graph_rag": {
            "engine": "ontology-anything",
            "engine_version": "0.1.0",
            "strategy": "mn_legal_statutory",
            "schema_mode": "strict",
            "used_llm": False,
            "stats": {
                "draft_entities": 5,
                "draft_relations": 4,
                "verified_facts": 9,
                "held_facts": 0,
                "matched_corpus_entities": 3,
                "graph_paths": 2,
                "graph_candidates_added": 1,
                "hybrid_graph_fused": 2,
            },
            "draft_entities": [
                {"canonical_key": "LegalAct:ногоон үйлдвэрлэл", "entity_type": "LegalAct", "name": demo_draft_title, "verified": True, "by": "source", "evidence": demo_draft_title, "provision_codes": ["4.1"]},
                {"canonical_key": "StateOrgan:байгаль орчин, уур амьсгалын өөрчлөлтийн яам", "entity_type": "StateOrgan", "name": ministry, "verified": True, "by": "source", "evidence": ministry, "provision_codes": ["5.1"]},
                {"canonical_key": "PermitLicense:тусгай зөвшөөрөл", "entity_type": "PermitLicense", "name": "тусгай зөвшөөрөл", "verified": True, "by": "source", "evidence": "тусгай зөвшөөрөл", "provision_codes": ["5.1", "5.2"]},
                {"canonical_key": "Competence:тусгай зөвшөөрөл олгох, сунгах, хүчингүй болгох", "entity_type": "Competence", "name": "Тусгай зөвшөөрөл олгох, сунгах, хүчингүй болгох", "verified": True, "by": "source", "evidence": "тусгай зөвшөөрөл олгох", "provision_codes": ["5.1"]},
                {"canonical_key": "LegalAct:байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль", "entity_type": "LegalAct", "name": eia_law, "verified": True, "by": "source", "evidence": eia_law, "provision_codes": ["4.1"]},
            ],
            "draft_relations": [
                {"relation_type": "ASSIGNS_COMPETENCE", "source_key": "LegalAct:ногоон үйлдвэрлэл", "target_key": "StateOrgan:байгаль орчин, уур амьсгалын өөрчлөлтийн яам", "provision_code": "5.1", "evidence_quote": ministry, "verified": True},
                {"relation_type": "REQUIRES_PERMIT", "source_key": "LegalAct:ногоон үйлдвэрлэл", "target_key": "PermitLicense:тусгай зөвшөөрөл", "provision_code": "5.2", "evidence_quote": "тусгай зөвшөөрөл хүссэн өргөдөл", "verified": True},
            ],
            "held": [],
            "matched_entities": [
                {"id": "demo-ent-1", "entity_type": "PermitLicense", "name": "тусгай зөвшөөрөл", "source_act_count": 48, "match_kind": "exact", "match_score": 1.0},
                {"id": "demo-ent-2", "entity_type": "StateOrgan", "name": ministry, "source_act_count": 32, "match_kind": "exact", "match_score": 1.0},
            ],
            "paths": [
                {
                    "hop_count": 1,
                    "path_kind": "PERMIT_OVERLAP",
                    "score": 0.89,
                    "draft_provision_code": "5.2",
                    "shared_entity": "тусгай зөвшөөрөл",
                    "shared_entity_type": "PermitLicense",
                    "relation_type": "REQUIRES_PERMIT",
                    "target_entity": permit_law,
                    "matched_act_id": "demo-permit-law",
                    "matched_act_title": permit_law,
                    "matched_provision_code": "5.3",
                    "matched_source_url": permit_url,
                    "draft_quote": "5.2. Эрх бүхий байгууллага тусгай зөвшөөрөл хүссэн өргөдлийг ажлын 5 өдрийн дотор шийдвэрлэнэ.",
                    "corpus_quote": "5.3. Эрх бүхий байгууллага зөвшөөрөл олгох эсэхийг ажлын 10 өдрийн дотор шийдвэрлэнэ.",
                    "path_text": f"[Төсөл §5.2] → (тусгай зөвшөөрөл: Зөвшөөрөл) ←(REQUIRES_PERMIT)— [{permit_law} §5.3]",
                },
                {
                    "hop_count": 2,
                    "path_kind": "MANDATE_COLLISION",
                    "score": 0.82,
                    "draft_provision_code": "4.1",
                    "shared_entity": ministry,
                    "shared_entity_type": "StateOrgan",
                    "relation_type": "EXERCISES_COMPETENCE",
                    "target_entity": "Байгаль орчны үнэлгээ",
                    "matched_act_id": "demo-eia-law",
                    "matched_act_title": eia_law,
                    "matched_provision_code": "7.1",
                    "matched_source_url": eia_url,
                    "draft_quote": "4.1. Байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
                    "corpus_quote": "7.1. Байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээ хийлгэнэ.",
                    "path_text": f"[Төсөл §4.1] → ({ministry}) —(EXERCISES_COMPETENCE)→ [{eia_law} §7.1]",
                },
            ],
            "connected_laws": [
                {"act_id": "demo-permit-law", "title": permit_law, "source_url": permit_url, "sector": "Зөвшөөрөл ба бизнес", "hit_count": 2, "max_score": 0.89, "shared_entities": ["тусгай зөвшөөрөл", ministry]},
                {"act_id": "demo-eia-law", "title": eia_law, "source_url": eia_url, "sector": "Байгаль орчин", "hit_count": 1, "max_score": 0.82, "shared_entities": [ministry]},
            ],
            "subgraph": {
                "nodes": [
                    {"id": "draft:root", "label": demo_draft_title, "type": "DraftBill", "column": "draft"},
                    {"id": "ent:permit", "label": "тусгай зөвшөөрөл", "type": "PermitLicense", "column": "entity", "matched": True},
                    {"id": "ent:ministry", "label": ministry, "type": "StateOrgan", "column": "entity", "matched": True},
                    {"id": "law:permit", "label": permit_law, "type": "LegalAct", "column": "law", "source_url": permit_url},
                    {"id": "law:eia", "label": eia_law, "type": "LegalAct", "column": "law", "source_url": eia_url},
                ],
                "edges": [
                    {"source": "draft:root", "target": "ent:permit", "relation_type": "REQUIRES_PERMIT", "hop": 1},
                    {"source": "draft:root", "target": "ent:ministry", "relation_type": "ASSIGNS_COMPETENCE", "hop": 1},
                    {"source": "ent:permit", "target": "law:permit", "relation_type": "REQUIRES_PERMIT", "hop": 1, "source_url": permit_url},
                    {"source": "ent:ministry", "target": "law:eia", "relation_type": "EXERCISES_COMPETENCE", "hop": 2, "source_url": eia_url},
                ],
            },
            "mermaid": f'graph LR\n  n0["{demo_draft_title}"] -->|"REQUIRES_PERMIT"| n1["тусгай зөвшөөрөл"]\n  n1 -->|"REQUIRES_PERMIT"| n2["{permit_law}"]',
            "warnings": [],
        },
        "zzs_proposals": [],
        "methodology_analysis": demo_methodology,
    }


@app.get("/")
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Web UI not built yet. Check /health or /docs."})
    return FileResponse(str(index_path))
