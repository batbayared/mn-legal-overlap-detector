"""Celery tasks, local async background execution, and job state management."""

from __future__ import annotations

import asyncio
import base64
import inspect
import os
import sys
import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, LegalGapDetector, resolve_verified_legalinfo_url  # noqa: E402
from ai.graph_rag import LegalGraphRAGEngine  # noqa: E402
from ai.kg_analyzer import KnowledgeGraphAnalyzer, kg_insights_enabled  # noqa: E402
from ai.methodology_analyzer import detect_document_type  # noqa: E402
from ai.ontology_engine import OntologyAnythingEngine  # noqa: E402
from ai.reranker import CandidateReranker  # noqa: E402
from ai.zzs_generator import ZZSCompanionGenerator  # noqa: E402
from legalinfo_cleaner import clean_docx_bytes, clean_raw_legal_text  # noqa: E402
from llm_overlap_auditor import LegislativeOverlapAuditor, heuristic_audit, sanitize_llm_result  # noqa: E402
from mn_legal_overlap_mvp import (  # noqa: E402
    AdaptiveEmbeddingProvider,
    CandidateOverlap,
    MongolianLegalParser,
    ParsedActResult,
    ParsedDefinition,
    ParsedProvision,
    create_legal_store,
    lexical_jaccard,
)
from workers.celery_app import celery_app  # noqa: E402


def format_progress_message(progress: int, total: int, completed: bool = False) -> str:
    """Format Mongolian progress status line for audit_jobs."""
    if completed:
        return f"{total}/{total} заалт шалгагдлаа. Аудит дууслаа."
    return f"{progress}/{total} заалт шалгагдлаа..."


class InMemoryJobStore:
    """Thread-safe in-memory store supporting both audit_jobs and lightweight legal retrieval."""

    backend_name = "in_memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._acts: dict[str, dict[str, Any]] = {}
        self._provisions: list[dict[str, Any]] = []
        self._definitions: dict[str, list[dict[str, Any]]] = {}
        self._findings: list[dict[str, Any]] = []

    def init_schema(self) -> None:
        return None

    # --- audit_jobs interface (mirrors PostgresLegalStore) ---

    def create_job(
        self,
        draft_title: str = "",
        total: int = 0,
        user_id: Optional[str] = None,
        message: str = "Queued",
        job_id: Optional[str] = None,
    ) -> str:
        jid = job_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._jobs[jid] = {
                "id": jid,
                "status": "queued",
                "progress": 0,
                "total": int(total),
                "message": message,
                "draft_title": draft_title,
                "result_json": None,
                "error_text": None,
                "user_id": user_id,
                "created_at": now,
                "updated_at": now,
            }
        return jid

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        total: Optional[int] = None,
        message: Optional[str] = None,
        result_json: Optional[dict[str, Any]] = None,
        error_text: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if status is not None:
                job["status"] = status
            if progress is not None:
                job["progress"] = int(progress)
            if total is not None:
                job["total"] = int(total)
            if message is not None:
                job["message"] = message
            if result_json is not None:
                job["result_json"] = result_json
            if error_text is not None:
                job["error_text"] = error_text
            job["updated_at"] = datetime.now(timezone.utc).isoformat()
            return dict(job)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    # --- lightweight legal store interface for standalone tests ---

    def upsert_act(
        self,
        parsed: ParsedActResult,
        embeddings: np.ndarray,
        act_type: str = "Хууль",
        source_url: str = "",
        law_id: Optional[str] = None,
        adopted_date: Optional[str] = None,
        is_draft: bool = False,
        sector: Optional[str] = None,
    ) -> str:
        act_id = str(uuid.uuid4())
        with self._lock:
            if not is_draft:
                remove_ids = {
                    aid
                    for aid, a in self._acts.items()
                    if not a["is_draft"] and ((law_id and a["law_id"] == law_id) or a["title"] == parsed.title)
                }
                if remove_ids:
                    for aid in remove_ids:
                        self._acts.pop(aid, None)
                    self._provisions = [p for p in self._provisions if p["act_id"] not in remove_ids]
                    for norm, items in list(self._definitions.items()):
                        kept = [d for d in items if d["act_id"] not in remove_ids]
                        if kept:
                            self._definitions[norm] = kept
                        else:
                            self._definitions.pop(norm, None)

            self._acts[act_id] = {
                "id": act_id,
                "title": parsed.title,
                "act_type": act_type,
                "source_url": source_url,
                "law_id": law_id,
                "adopted_date": adopted_date,
                "is_draft": is_draft,
                "sector": sector,
            }

            if not is_draft:
                prov_by_id: dict[str, dict[str, Any]] = {}
                for i, prov in enumerate(parsed.provisions):
                    vec = (
                        np.asarray(embeddings[i], dtype=np.float32)
                        if i < len(embeddings)
                        else np.zeros(1024, dtype=np.float32)
                    )
                    vec_norm = float(np.linalg.norm(vec))
                    if vec_norm > 0.0:
                        vec = (vec / vec_norm).astype(np.float32)
                    rec = {
                        "id": prov.id,
                        "act_id": act_id,
                        "act_title": parsed.title,
                        "source_url": source_url,
                        "sector": sector,
                        "provision_code": prov.provision_code,
                        "article_title": prov.article_title,
                        "raw_text": prov.raw_text,
                        "contextual_text": prov.contextual_text,
                        "embedding": vec,
                    }
                    self._provisions.append(rec)
                    prov_by_id[prov.id] = rec

                for d in parsed.definitions:
                    if d.provision_id in prov_by_id:
                        self._definitions.setdefault(d.normalized_term, []).append(
                            {
                                "act_id": act_id,
                                "provision_id": d.provision_id,
                                "term": d.term,
                                "normalized_term": d.normalized_term,
                                "prov": prov_by_id[d.provision_id],
                            }
                        )
        return act_id

    def find_candidate_overlaps(
        self,
        draft_provisions: list[ParsedProvision],
        draft_embeddings: np.ndarray,
        draft_definitions: list[ParsedDefinition],
        threshold: float = 0.62,
        top_k: int = 3,
        sector: Optional[str] = None,
    ) -> list[CandidateOverlap]:
        with self._lock:
            active_provs = [
                p for p in self._provisions if sector is None or p.get("sector") == sector
            ]
            defs_snapshot = {k: list(v) for k, v in self._definitions.items()}

        if not active_provs or not draft_provisions:
            return []

        active_mat = np.vstack([p["embedding"] for p in active_provs])
        cos_matrix = draft_embeddings @ active_mat.T
        draft_def_by_prov = {d.provision_id: d for d in draft_definitions}

        candidates: list[CandidateOverlap] = []
        seen: set[tuple[str, str]] = set()

        for d_idx, d_prov in enumerate(draft_provisions):
            sims = cos_matrix[d_idx]
            d_def = draft_def_by_prov.get(d_prov.id)
            if d_def and d_def.normalized_term in defs_snapshot:
                for active_def in defs_snapshot[d_def.normalized_term]:
                    a_prov = active_def["prov"]
                    if sector is not None and a_prov.get("sector") != sector:
                        continue
                    pair = (d_prov.id, a_prov["id"])
                    if pair in seen:
                        continue
                    seen.add(pair)
                    cos_val = float(max(0.0, min(1.0, float(np.dot(draft_embeddings[d_idx], a_prov["embedding"])))))
                    lex_val = lexical_jaccard(d_prov.raw_text, a_prov["raw_text"])
                    candidates.append(
                        CandidateOverlap(
                            draft_provision_id=d_prov.id,
                            draft_provision_code=d_prov.provision_code,
                            draft_raw_text=d_prov.raw_text,
                            draft_contextual_text=d_prov.contextual_text,
                            draft_article_title=d_prov.article_title,
                            matched_act_id=a_prov["act_id"],
                            matched_act_title=a_prov["act_title"],
                            matched_provision_id=a_prov["id"],
                            matched_provision_code=a_prov["provision_code"],
                            matched_raw_text=a_prov["raw_text"],
                            matched_contextual_text=a_prov["contextual_text"],
                            matched_article_title=a_prov["article_title"],
                            cosine_similarity=round(cos_val, 4),
                            lexical_similarity=lex_val,
                            combined_score=round(max(cos_val, 0.85), 4),
                            term_match=d_def.term,
                        )
                    )

            ranked = np.argsort(sims)[::-1]
            added = 0
            for a_idx in ranked[: max(top_k * 4, 12)]:
                cos_val = float(max(0.0, min(1.0, sims[a_idx])))
                a_prov = active_provs[int(a_idx)]
                lex_val = lexical_jaccard(d_prov.raw_text, a_prov["raw_text"])
                combined = round(0.82 * cos_val + 0.18 * lex_val, 4)
                if max(cos_val, combined) < threshold and not (cos_val >= threshold - 0.06 and lex_val >= 0.30):
                    continue
                pair = (d_prov.id, a_prov["id"])
                if pair in seen:
                    continue
                seen.add(pair)
                candidates.append(
                    CandidateOverlap(
                        draft_provision_id=d_prov.id,
                        draft_provision_code=d_prov.provision_code,
                        draft_raw_text=d_prov.raw_text,
                        draft_contextual_text=d_prov.contextual_text,
                        draft_article_title=d_prov.article_title,
                        matched_act_id=a_prov["act_id"],
                        matched_act_title=a_prov["act_title"],
                        matched_provision_id=a_prov["id"],
                        matched_provision_code=a_prov["provision_code"],
                        matched_raw_text=a_prov["raw_text"],
                        matched_contextual_text=a_prov["contextual_text"],
                        matched_article_title=a_prov["article_title"],
                        cosine_similarity=round(cos_val, 4),
                        lexical_similarity=lex_val,
                        combined_score=round(max(cos_val, combined), 4),
                        term_match=None,
                    )
                )
                added += 1
                if added >= top_k:
                    break

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        return candidates

    def save_findings(
        self,
        draft_act_id: str,
        findings: list[dict[str, Any]],
        job_id: Optional[str] = None,
    ) -> list[str]:
        ids: list[str] = []
        with self._lock:
            for item in findings:
                fid = str(item.get("id") or uuid.uuid4())
                ids.append(fid)
                self._findings.append({"id": fid, "draft_act_id": draft_act_id, "job_id": job_id, **item})
        return ids


def _save_findings_compat(
    store: Any,
    draft_act_id: str,
    findings: list[dict[str, Any]],
    job_id: str,
) -> None:
    if not hasattr(store, "save_findings"):
        return
    sig = inspect.signature(store.save_findings)
    if "job_id" in sig.parameters:
        store.save_findings(draft_act_id, findings, job_id=job_id)
    else:
        store.save_findings(draft_act_id, findings)


def _find_candidates_compat(
    store: Any,
    draft_provisions: list[ParsedProvision],
    draft_embeddings: np.ndarray,
    draft_definitions: list[ParsedDefinition],
    threshold: float,
    top_k: int,
    sector: Optional[str],
) -> list[CandidateOverlap]:
    sig = inspect.signature(store.find_candidate_overlaps)
    if "sector" in sig.parameters:
        return store.find_candidate_overlaps(
            draft_provisions=draft_provisions,
            draft_embeddings=draft_embeddings,
            draft_definitions=draft_definitions,
            threshold=threshold,
            top_k=top_k,
            sector=sector,
        )
    return store.find_candidate_overlaps(
        draft_provisions=draft_provisions,
        draft_embeddings=draft_embeddings,
        draft_definitions=draft_definitions,
        threshold=threshold,
        top_k=top_k,
    )


class AuditJobManager:
    """Coordinates async draft audit jobs across Celery workers and in-process background tasks."""

    def __init__(
        self,
        job_store: Optional[Any] = None,
        legal_store: Optional[Any] = None,
        embedder: Optional[AdaptiveEmbeddingProvider] = None,
        auditor: Optional[LegislativeOverlapAuditor] = None,
        reranker: Optional[CandidateReranker] = None,
        parser: Optional[MongolianLegalParser] = None,
        gap_detector: Optional[LegalGapDetector] = None,
        kg_analyzer: Optional[KnowledgeGraphAnalyzer] = None,
        zzs_generator: Optional[ZZSCompanionGenerator] = None,
        ontology_engine: Optional[OntologyAnythingEngine] = None,
        graph_rag: Optional[LegalGraphRAGEngine] = None,
    ) -> None:
        self.job_store = job_store or InMemoryJobStore()
        self.legal_store = legal_store or self.job_store
        self.embedder = embedder or AdaptiveEmbeddingProvider()
        self.auditor = auditor or LegislativeOverlapAuditor()
        self.reranker = reranker or CandidateReranker()
        self.parser = parser or MongolianLegalParser()
        self.gap_detector = gap_detector or LegalGapDetector()
        self.kg_analyzer = kg_analyzer or KnowledgeGraphAnalyzer()
        self.zzs_generator = zzs_generator or ZZSCompanionGenerator()
        self.ontology_engine = ontology_engine or OntologyAnythingEngine()
        self.graph_rag = graph_rag or LegalGraphRAGEngine(self.ontology_engine)
        self._async_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._threads: dict[str, threading.Thread] = {}

    def create_and_queue(
        self,
        payload: dict[str, Any],
        user_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> str:
        """Create a persistent or in-memory audit job in 'queued' state."""
        draft_title = str(payload.get("draft_title") or "Хуулийн төсөл")
        estimated_total = int(payload.get("total") or 0)
        jid = self.job_store.create_job(
            draft_title=draft_title,
            total=estimated_total,
            user_id=user_id,
            message="Хүлээгдэж байна...",
            job_id=job_id,
        )
        # Ensure PostgresLegalStore (which defaults to 'pending') reflects 'queued'
        self.job_store.update_job(jid, status="queued", message="Хүлээгдэж байна...")
        return jid

    def submit_celery(self, payload: dict[str, Any], user_id: Optional[str] = None) -> str:
        """Enqueue a draft audit job onto Celery/Redis."""
        job_id = self.create_and_queue(payload, user_id=user_id)
        enriched_payload = dict(payload)
        if user_id and not enriched_payload.get("user_id"):
            enriched_payload["user_id"] = user_id
        run_draft_audit_job.delay(job_id, enriched_payload)
        return job_id

    def submit_local_async(
        self,
        payload: dict[str, Any],
        user_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> str:
        """Execute a draft audit job asynchronously in-process (event loop task or daemon thread)."""
        jid = self.create_and_queue(payload, user_id=user_id, job_id=job_id)
        enriched_payload = dict(payload)
        if user_id and not enriched_payload.get("user_id"):
            enriched_payload["user_id"] = user_id
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self.run_job_async(jid, enriched_payload))
            self._async_tasks[jid] = task
        except RuntimeError:
            thread = threading.Thread(
                target=self._run_job_thread_safe,
                args=(jid, enriched_payload),
                daemon=True,
                name=f"audit-job-{jid[:8]}",
            )
            self._threads[jid] = thread
            thread.start()
        return jid

    def _run_job_thread_safe(self, job_id: str, payload: dict[str, Any]) -> None:
        try:
            self.run_job_sync(job_id, payload)
        except Exception:
            # Error status is persisted inside run_job_sync; swallow in background thread
            pass

    async def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Optional[dict[str, Any]]:
        """Wait for an in-process background job to finish and return its final record."""
        task = self._async_tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(task, timeout=timeout)
        thread = self._threads.get(job_id)
        if thread is not None:
            await asyncio.to_thread(thread.join, timeout)
        return self.job_store.get_job(job_id)

    def _parse_draft_with_text(self, payload: dict[str, Any]) -> tuple[ParsedActResult, str]:
        draft_title = str(payload.get("draft_title") or "Хуулийн төсөл")
        docx_b64 = payload.get("docx_b64")
        if docx_b64:
            raw_bytes = base64.b64decode(docx_b64)
            cleaned = clean_docx_bytes(
                raw_bytes,
                filename=str(payload.get("filename") or "draft_law.docx"),
                keep_tables=bool(payload.get("keep_tables", False)),
                title_override=payload.get("draft_title"),
                act_type="Хуулийн төсөл",
            )
            return self.parser.parse(cleaned.clean_text, cleaned.title), cleaned.clean_text

        draft_text = str(payload.get("draft_text") or "").strip()
        if not draft_text:
            raise ValueError("Хуулийн төслийн текст эсвэл DOCX өгөгдөл хоосон байна.")
        cleaned_text, _ = clean_raw_legal_text(draft_text)
        final_text = cleaned_text or draft_text
        return self.parser.parse(final_text, draft_title), final_text

    def _parse_draft(self, payload: dict[str, Any]) -> ParsedActResult:
        parsed, _ = self._parse_draft_with_text(payload)
        return parsed

    def _resolve_auditor(self, payload: dict[str, Any]) -> LegislativeOverlapAuditor:
        req_model = str(payload.get("llm_model") or "").strip()
        req_two_tier = payload.get("use_two_tier")
        if not req_model or req_model == "auto":
            if req_two_tier is None:
                return self.auditor
            return LegislativeOverlapAuditor(
                api_key=getattr(self.auditor, "api_key", None),
                base_url=getattr(self.auditor, "base_url", None),
                model=getattr(self.auditor, "model", None),
                fallback_model=getattr(self.auditor, "fallback_model", None),
                ai_mode=getattr(self.auditor, "ai_mode", None),
                fast_model=getattr(self.auditor, "fast_model", None),
                use_two_tier=bool(req_two_tier),
            )
        if req_model == "two-tier-default":
            return LegislativeOverlapAuditor(
                api_key=getattr(self.auditor, "api_key", None),
                base_url=getattr(self.auditor, "base_url", None),
                ai_mode=getattr(self.auditor, "ai_mode", None),
                use_two_tier=True,
            )
        return LegislativeOverlapAuditor(
            api_key=getattr(self.auditor, "api_key", None),
            base_url=getattr(self.auditor, "base_url", None),
            model=req_model,
            ai_mode=getattr(self.auditor, "ai_mode", None),
            use_two_tier=bool(req_two_tier) if req_two_tier is not None else False,
        )

    def _audit_candidate_sync(
        self,
        candidate: CandidateOverlap,
        use_llm: bool,
        auditor: Optional[LegislativeOverlapAuditor] = None,
    ) -> dict[str, Any]:
        active_auditor = auditor or self.auditor
        if not use_llm:
            res = sanitize_llm_result(heuristic_audit(candidate), candidate)
            return {
                "draft_provision_code": candidate.draft_provision_code,
                "draft_article_title": candidate.draft_article_title,
                "draft_raw_text": candidate.draft_raw_text,
                "matched_act_id": candidate.matched_act_id,
                "matched_act_title": candidate.matched_act_title,
                "matched_source_url": getattr(candidate, "matched_source_url", None) or "",
                "matched_provision_code": candidate.matched_provision_code,
                "matched_article_title": candidate.matched_article_title,
                "matched_raw_text": candidate.matched_raw_text,
                "cosine_similarity": candidate.cosine_similarity,
                "lexical_similarity": candidate.lexical_similarity,
                "combined_score": candidate.combined_score,
                "term_match": candidate.term_match,
                "retrieval_source": getattr(candidate, "retrieval_source", "hybrid_vector"),
                "graph_score": float(getattr(candidate, "graph_score", 0.0) or 0.0),
                "graph_paths": list(getattr(candidate, "graph_paths", []) or []),
                "shared_entities": list(getattr(candidate, "shared_entities", []) or []),
                "auditor_model": "heuristic",
                "audit_engine": "heuristic_fallback",
                "audit_warning": None,
                **res.model_dump(),
            }
        async def _audit_single() -> dict[str, Any]:
            try:
                return await active_auditor.audit_pair(candidate, use_llm=True)
            finally:
                if hasattr(active_auditor, "aclose"):
                    await active_auditor.aclose()

        return asyncio.run(_audit_single())

    def _load_active_kg_graph(self) -> list[dict[str, Any]]:
        if hasattr(self.legal_store, "list_kg_graph_for_active_acts"):
            try:
                graph = self.legal_store.list_kg_graph_for_active_acts()
                if graph:
                    return list(graph)
            except Exception:
                pass
        if hasattr(self.legal_store, "list_acts"):
            try:
                acts = list(self.legal_store.list_acts())
                return [a for a in acts if not a.get("is_draft")]
            except Exception:
                return []
        return []

    def _finalize_findings(
        self,
        parsed: ParsedActResult,
        raw_candidates: list[CandidateOverlap],
        filtered_candidates: list[CandidateOverlap],
        reduction_pct: float,
        raw_findings: list[dict[str, Any]],
        draft_act_id: Optional[str],
        job_id: str,
        save_findings: bool,
        payload: Optional[dict[str, Any]] = None,
        gap_dicts: Optional[list[dict[str, Any]]] = None,
        kg_dicts: Optional[list[dict[str, Any]]] = None,
        zzs_dicts: Optional[list[dict[str, Any]]] = None,
        llm_warnings: Optional[list[str]] = None,
        auditor: Optional[LegislativeOverlapAuditor] = None,
        full_text: str = "",
        resolved_doc_type: Optional[str] = None,
        methodology_analysis: Optional[dict[str, Any]] = None,
        ontology_graph_rag: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        payload = payload or {}
        findings = [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"]
        deduped: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        warnings_list: list[str] = list(llm_warnings or [])

        for f in raw_findings:
            w = f.get("audit_warning")
            if w and w not in warnings_list:
                warnings_list.append(str(w))

        for f in findings:
            key = (
                str(f.get("draft_provision_code", "")),
                str(f.get("matched_act_title", "")),
                str(f.get("matched_provision_code", "")),
            )
            if key not in seen_keys:
                seen_keys.add(key)
                f.setdefault("id", str(uuid.uuid4()))
                f.setdefault("review_status", "pending")
                f.setdefault("review_note", "")
                if not f.get("matched_source_url"):
                    f["matched_source_url"] = resolve_verified_legalinfo_url(str(f.get("matched_act_title", "")))
                f.setdefault("disclaimer", PRELIMINARY_DISCLAIMER_MN)
                deduped.append(f)

        severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "NONE": 3}
        deduped.sort(key=lambda x: (severity_order.get(str(x.get("severity")), 9), -float(x.get("combined_score", 0.0))))

        if save_findings and draft_act_id and deduped:
            _save_findings_compat(self.legal_store, draft_act_id, deduped, job_id=job_id)

        active_auditor = auditor or self.auditor
        use_llm = bool(payload.get("use_llm", False))
        any_fallback = any(f.get("audit_engine") == "heuristic_fallback" for f in raw_findings) or (
            use_llm and active_auditor.client is None
        )
        audit_engine = "heuristic_fallback" if (not use_llm or any_fallback) else "llm"
        auditor_model_profile = (
            "heuristic"
            if not use_llm
            else (
                f"{getattr(active_auditor, 'fast_model', '')} -> {getattr(active_auditor, 'model', '')}"
                if getattr(active_auditor, "use_two_tier", False)
                and getattr(active_auditor, "fast_model", "") != getattr(active_auditor, "model", "")
                else str(getattr(active_auditor, "model", ""))
            )
        )

        doc_type_req = str(payload.get("document_type") or "auto")
        doc_type = resolved_doc_type or detect_document_type(parsed.title, full_text, requested=doc_type_req)
        gaps_out = (
            gap_dicts
            if gap_dicts is not None
            else [
                asdict(g)
                for g in self.gap_detector.analyze(
                    parsed,
                    full_text=full_text,
                    include_methodology=True,
                    document_type=doc_type,
                    store=self.legal_store,
                )
            ]
        )
        method_out = (
            methodology_analysis
            if methodology_analysis is not None
            else self.gap_detector.analyze_methodology(
                parsed,
                full_text=full_text,
                document_type=doc_type,
                store=self.legal_store,
                findings=deduped,
            )
        )
        kg_enabled = kg_insights_enabled()
        if not kg_enabled:
            kg_out = []
        elif kg_dicts is not None:
            kg_out = kg_dicts
        else:
            active_graph = self._load_active_kg_graph()
            kg_out = [asdict(k) for k in self.kg_analyzer.analyze(parsed, active_graph, deduped)]
        if zzs_dicts is not None:
            zzs_out = zzs_dicts
        else:
            zzs_out = [asdict(z) for z in self.zzs_generator.generate(parsed.title, deduped)]

        summary = {
            "total_draft_provisions": len(parsed.provisions),
            "candidate_pairs_evaluated": len(filtered_candidates),
            "raw_candidates_before_rerank": len(raw_candidates),
            "raw_candidates": len(raw_candidates),
            "reranked_candidates": len(filtered_candidates),
            "llm_reduction_pct": reduction_pct,
            "total_findings": len(deduped),
            "high_severity": sum(1 for f in deduped if f.get("severity") == "HIGH"),
            "medium_severity": sum(1 for f in deduped if f.get("severity") == "MEDIUM"),
            "low_severity": sum(1 for f in deduped if f.get("severity") == "LOW"),
            "exact_duplicate": sum(1 for f in deduped if f.get("overlap_type") == "EXACT_DUPLICATE"),
            "mandate_overlap": sum(1 for f in deduped if f.get("overlap_type") == "MANDATE_OVERLAP"),
            "norm_contradiction": sum(1 for f in deduped if f.get("overlap_type") == "NORM_CONTRADICTION"),
            "term_conflict": sum(1 for f in deduped if f.get("overlap_type") == "TERM_CONFLICT"),
            "hierarchy_conflict": sum(1 for f in deduped if f.get("overlap_type") == "HIERARCHY_CONFLICT"),
            "broken_citation": sum(1 for f in deduped if f.get("overlap_type") == "BROKEN_CITATION"),
            "internal_conflict": sum(1 for f in deduped if f.get("overlap_type") == "INTERNAL_CONFLICT"),
            "gaps_detected": len(gaps_out),
            "kg_insights_count": len(kg_out),
            "zzs_proposals_count": len(zzs_out),
            "methodology_matrix_score": method_out.get("matrix_score_pct", 0.0),
            "unsanctioned_prohibitions": sum(
                1
                for r in (method_out.get("prohibition_sanction_matrix") or [])
                if r.get("mapping_status") == "unsanctioned"
            ),
            "delegated_acts_count": len(method_out.get("delegated_acts") or []),
            "ontology_entities_count": int((ontology_graph_rag or {}).get("stats", {}).get("draft_entities", 0)),
            "ontology_relations_count": int((ontology_graph_rag or {}).get("stats", {}).get("draft_relations", 0)),
            "ontology_held_count": int((ontology_graph_rag or {}).get("stats", {}).get("held_facts", 0)),
            "graph_rag_paths_count": int((ontology_graph_rag or {}).get("stats", {}).get("graph_paths", 0)),
            "graph_rag_candidates_added": int((ontology_graph_rag or {}).get("stats", {}).get("graph_candidates_added", 0)),
        }
        audit_id = draft_act_id or job_id
        report = {
            "audit_id": audit_id,
            "job_id": job_id,
            "draft_title": parsed.title,
            "document_type": doc_type,
            "filename": str(payload.get("filename") or ""),
            "use_llm": use_llm,
            "audit_engine": audit_engine,
            "auditor_model_profile": auditor_model_profile,
            "llm_usage": dict(getattr(active_auditor, "usage_stats", {}) or {}),
            "llm_warnings": warnings_list,
            "embedding_mode": self.embedder.active_mode,
            "embedding_model": self.embedder.active_model,
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            "summary": summary,
            "findings": deduped,
            "gaps": gaps_out,
            "kg_insights": kg_out,
            "features": {"kg_insights": kg_enabled},
            "ontology_graph_rag": ontology_graph_rag or {},
            "zzs_proposals": zzs_out,
            "methodology_analysis": method_out,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if save_findings and hasattr(self.legal_store, "save_audit_run"):
            try:
                retention_days = int(os.getenv("AUDIT_RETENTION_DAYS", "90") or "90")
                src_fmt = "pdf" if str(payload.get("filename", "")).lower().endswith(".pdf") else (
                    "docx" if payload.get("docx_b64") else "text"
                )
                self.legal_store.save_audit_run(
                    audit_id=audit_id,
                    draft_title=parsed.title,
                    report_json=report,
                    summary_json=summary,
                    total_provisions=len(parsed.provisions),
                    source_format=src_fmt,
                    user_id=payload.get("user_id"),
                    username=payload.get("username"),
                    retention_days=retention_days,
                )
            except Exception:
                pass
        return report

    def run_job_sync(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a full draft audit job synchronously, updating progress step-by-step."""
        try:
            parsed, full_text = self._parse_draft_with_text(payload)
            resolved_doc_type = detect_document_type(
                parsed.title,
                full_text,
                requested=str(payload.get("document_type") or "auto"),
            )
            total = len(parsed.provisions)
            if total == 0:
                raise ValueError("Хуулийн төслөөс бүтэцлэгдсэн зүйл, заалт олдсонгүй.")

            self.job_store.update_job(
                job_id,
                status="running",
                progress=0,
                total=total,
                message=format_progress_message(0, total),
            )

            draft_embeddings = self.embedder.embed_texts([p.contextual_text for p in parsed.provisions])
            save_findings = bool(payload.get("save_findings", True))
            draft_act_id: Optional[str] = None
            if save_findings and hasattr(self.legal_store, "upsert_act"):
                draft_act_id = self.legal_store.upsert_act(
                    parsed=parsed,
                    embeddings=draft_embeddings,
                    act_type="Хуулийн төсөл",
                    is_draft=True,
                )

            threshold = float(payload.get("threshold", 0.62))
            top_k = int(payload.get("top_k", 3))
            sector = payload.get("sector")
            draft_def_by_prov = {d.provision_id: d for d in parsed.definitions}

            raw_candidates: list[CandidateOverlap] = []
            for idx, prov in enumerate(parsed.provisions, start=1):
                prov_defs = [draft_def_by_prov[prov.id]] if prov.id in draft_def_by_prov else []
                prov_cands = _find_candidates_compat(
                    self.legal_store,
                    draft_provisions=[prov],
                    draft_embeddings=draft_embeddings[idx - 1 : idx],
                    draft_definitions=prov_defs,
                    threshold=threshold,
                    top_k=top_k,
                    sector=sector,
                )
                raw_candidates.extend(prov_cands)
                self.job_store.update_job(
                    job_id,
                    status="running",
                    progress=idx,
                    total=total,
                    message=format_progress_message(idx, total),
                )

            warnings: list[str] = []
            use_graph_rag = bool(payload.get("use_graph_rag", True))
            ontology_graph_rag: dict[str, Any] = {}
            if use_graph_rag:
                self.job_store.update_job(
                    job_id,
                    status="running",
                    progress=total,
                    total=total,
                    message=f"{total}/{total} заалт уншигдлаа. Онтологи (ontology-anything) ба Graph RAG шинжилгээ хийж байна...",
                )
                draft_ont = self.ontology_engine.extract_draft_ontology(
                    parsed,
                    full_text,
                    use_llm=bool(payload.get("use_llm", False)),
                    llm_model=payload.get("llm_model"),
                )
                raw_candidates, ontology_graph_rag = self.graph_rag.retrieve_and_fuse(
                    parsed=parsed,
                    draft_ontology=draft_ont,
                    vector_candidates=raw_candidates,
                    store=self.legal_store,
                    draft_embeddings=draft_embeddings,
                    sector=sector,
                )
                warnings.extend(list(ontology_graph_rag.get("warnings") or []))

            reranker = (
                CandidateReranker(mode=payload["reranker_mode"])
                if payload.get("reranker_mode")
                else self.reranker
            )
            filtered_candidates, rerank_stats = reranker.rerank_and_filter(
                raw_candidates,
                max_per_draft=int(payload.get("max_per_draft", 1)),
                min_rerank_score=float(payload.get("min_rerank_score", 0.45)),
                max_total=int(payload.get("max_total", 30)),
            )

            active_auditor = self._resolve_auditor(payload)
            use_llm = bool(payload.get("use_llm", False))
            self.job_store.update_job(
                job_id,
                status="running",
                progress=total,
                total=total,
                message=(
                    f"{total}/{total} заалт шалгагдлаа. AI хууль зүйн шинжилгээ ({active_auditor.model}) хийж байна..."
                    if use_llm
                    else f"{total}/{total} заалт шалгагдлаа. Тайлан бэлтгэж байна..."
                ),
            )
            if use_llm:

                async def _run_all_llm_sync() -> tuple[
                    list[dict[str, Any]],
                    list[dict[str, Any]],
                    list[dict[str, Any]],
                    list[str],
                    list[dict[str, Any]],
                ]:
                    llm_warns: list[str] = []
                    try:
                        audit_sig = inspect.signature(active_auditor.audit_candidates)
                        if "document_type" in audit_sig.parameters:
                            findings_res = await active_auditor.audit_candidates(
                                filtered_candidates,
                                use_llm=True,
                                max_concurrency=int(payload.get("max_concurrency", 5)),
                                document_type=resolved_doc_type,
                            )
                        else:
                            findings_res = await active_auditor.audit_candidates(
                                filtered_candidates,
                                use_llm=True,
                                max_concurrency=int(payload.get("max_concurrency", 5)),
                            )
                        gaps_res, g_warns = await self.gap_detector.analyze_with_llm(
                            parsed,
                            auditor=active_auditor,
                            full_text=full_text,
                            document_type=resolved_doc_type,
                            store=self.legal_store,
                            include_methodology=True,
                        )
                        llm_warns.extend(g_warns)
                        kg_res: list[dict[str, Any]] = []
                        if kg_insights_enabled():
                            graph = await asyncio.to_thread(self._load_active_kg_graph)
                            kg_res = [
                                asdict(k)
                                for k in await asyncio.to_thread(self.kg_analyzer.analyze, parsed, graph, findings_res)
                            ]
                        zzs_bundle, z_warns = await self.zzs_generator.generate_with_llm(
                            parsed.title,
                            [f for f in findings_res if f.get("overlap_type") != "NO_OVERLAP"],
                            gaps_res,
                            kg_res,
                            auditor=active_auditor,
                            use_llm=True,
                        )
                        llm_warns.extend(z_warns)
                        return findings_res, gaps_res, kg_res, llm_warns, list(zzs_bundle.get("proposals") or [])
                    finally:
                        if hasattr(active_auditor, "aclose"):
                            await active_auditor.aclose()

                raw_findings, gaps_out, kg_out, llm_w, zzs_out = asyncio.run(_run_all_llm_sync())
                warnings.extend(llm_w)
            else:
                raw_findings = [
                    self._audit_candidate_sync(cand, use_llm=False, auditor=active_auditor)
                    for cand in filtered_candidates
                ]
                gaps_out = [
                    asdict(g)
                    for g in self.gap_detector.analyze(
                        parsed,
                        full_text=full_text,
                        include_methodology=True,
                        document_type=resolved_doc_type,
                        store=self.legal_store,
                    )
                ]
                kg_out = []
                if kg_insights_enabled():
                    active_graph = self._load_active_kg_graph()
                    kg_out = [asdict(k) for k in self.kg_analyzer.analyze(parsed, active_graph, raw_findings)]
                zzs_out = [
                    asdict(z)
                    for z in self.zzs_generator.generate(
                        parsed.title,
                        [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"],
                    )
                ]

            result_json = self._finalize_findings(
                parsed=parsed,
                raw_candidates=raw_candidates,
                filtered_candidates=filtered_candidates,
                reduction_pct=rerank_stats.reduction_pct,
                raw_findings=raw_findings,
                draft_act_id=draft_act_id,
                job_id=job_id,
                save_findings=save_findings,
                payload=payload,
                gap_dicts=gaps_out,
                kg_dicts=kg_out,
                zzs_dicts=zzs_out,
                llm_warnings=warnings,
                auditor=active_auditor,
                full_text=full_text,
                resolved_doc_type=resolved_doc_type,
                ontology_graph_rag=ontology_graph_rag,
            )
            self.job_store.update_job(
                job_id,
                status="completed",
                progress=total,
                total=total,
                message=format_progress_message(total, total, completed=True),
                result_json=result_json,
            )
            return result_json
        except Exception as exc:
            self.job_store.update_job(
                job_id,
                status="failed",
                error_text=str(exc),
                message=f"Аудит амжилтгүй боллоо: {exc}",
            )
            raise

    async def run_job_async(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a full draft audit job asynchronously, yielding between provisions for SSE."""
        try:
            parsed, full_text = await asyncio.to_thread(self._parse_draft_with_text, payload)
            resolved_doc_type = detect_document_type(
                parsed.title,
                full_text,
                requested=str(payload.get("document_type") or "auto"),
            )
            total = len(parsed.provisions)
            if total == 0:
                raise ValueError("Хуулийн төслөөс бүтэцлэгдсэн зүйл, заалт олдсонгүй.")

            await asyncio.to_thread(
                self.job_store.update_job,
                job_id,
                status="running",
                progress=0,
                total=total,
                message=format_progress_message(0, total),
            )

            draft_embeddings = await asyncio.to_thread(
                self.embedder.embed_texts,
                [p.contextual_text for p in parsed.provisions],
            )
            save_findings = bool(payload.get("save_findings", True))
            draft_act_id: Optional[str] = None
            if save_findings and hasattr(self.legal_store, "upsert_act"):
                draft_act_id = await asyncio.to_thread(
                    self.legal_store.upsert_act,
                    parsed=parsed,
                    embeddings=draft_embeddings,
                    act_type="Хуулийн төсөл",
                    is_draft=True,
                )

            threshold = float(payload.get("threshold", 0.62))
            top_k = int(payload.get("top_k", 3))
            sector = payload.get("sector")
            step_delay_s = float(payload.get("step_delay_s", 0.0))
            draft_def_by_prov = {d.provision_id: d for d in parsed.definitions}

            raw_candidates: list[CandidateOverlap] = []
            for idx, prov in enumerate(parsed.provisions, start=1):
                prov_defs = [draft_def_by_prov[prov.id]] if prov.id in draft_def_by_prov else []
                prov_cands = await asyncio.to_thread(
                    _find_candidates_compat,
                    self.legal_store,
                    [prov],
                    draft_embeddings[idx - 1 : idx],
                    prov_defs,
                    threshold,
                    top_k,
                    sector,
                )
                raw_candidates.extend(prov_cands)
                await asyncio.to_thread(
                    self.job_store.update_job,
                    job_id,
                    status="running",
                    progress=idx,
                    total=total,
                    message=format_progress_message(idx, total),
                )
                await asyncio.sleep(step_delay_s)

            warnings: list[str] = []
            use_graph_rag = bool(payload.get("use_graph_rag", True))
            ontology_graph_rag: dict[str, Any] = {}
            if use_graph_rag:
                await asyncio.to_thread(
                    self.job_store.update_job,
                    job_id,
                    status="running",
                    progress=total,
                    total=total,
                    message=f"{total}/{total} заалт уншигдлаа. Онтологи (ontology-anything) ба Graph RAG шинжилгээ хийж байна...",
                )
                draft_ont = await asyncio.to_thread(
                    self.ontology_engine.extract_draft_ontology,
                    parsed,
                    full_text,
                    use_llm=bool(payload.get("use_llm", False)),
                    llm_model=payload.get("llm_model"),
                )
                raw_candidates, ontology_graph_rag = await asyncio.to_thread(
                    self.graph_rag.retrieve_and_fuse,
                    parsed,
                    draft_ont,
                    raw_candidates,
                    self.legal_store,
                    draft_embeddings,
                    sector=sector,
                )
                warnings.extend(list(ontology_graph_rag.get("warnings") or []))

            reranker = (
                CandidateReranker(mode=payload["reranker_mode"])
                if payload.get("reranker_mode")
                else self.reranker
            )
            filtered_candidates, rerank_stats = reranker.rerank_and_filter(
                raw_candidates,
                max_per_draft=int(payload.get("max_per_draft", 1)),
                min_rerank_score=float(payload.get("min_rerank_score", 0.45)),
                max_total=int(payload.get("max_total", 30)),
            )

            active_auditor = self._resolve_auditor(payload)
            use_llm = bool(payload.get("use_llm", False))
            await asyncio.to_thread(
                self.job_store.update_job,
                job_id,
                status="running",
                progress=total,
                total=total,
                message=(
                    f"{total}/{total} заалт шалгагдлаа. AI хууль зүйн шинжилгээ ({active_auditor.model}) хийж байна..."
                    if use_llm
                    else f"{total}/{total} заалт шалгагдлаа. Тайлан бэлтгэж байна..."
                ),
            )
            if use_llm:
                audit_sig = inspect.signature(active_auditor.audit_candidates)
                if "document_type" in audit_sig.parameters:
                    raw_findings = await active_auditor.audit_candidates(
                        filtered_candidates,
                        use_llm=True,
                        max_concurrency=int(payload.get("max_concurrency", 5)),
                        document_type=resolved_doc_type,
                    )
                else:
                    raw_findings = await active_auditor.audit_candidates(
                        filtered_candidates,
                        use_llm=True,
                        max_concurrency=int(payload.get("max_concurrency", 5)),
                    )
            else:
                raw_findings = [
                    self._audit_candidate_sync(cand, use_llm=False, auditor=active_auditor)
                    for cand in filtered_candidates
                ]

            if use_llm:
                gaps_out, gap_warns = await self.gap_detector.analyze_with_llm(
                    parsed,
                    auditor=active_auditor,
                    full_text=full_text,
                    document_type=resolved_doc_type,
                    store=self.legal_store,
                    include_methodology=True,
                )
                warnings.extend(gap_warns)
            else:
                gaps_out = [
                    asdict(g)
                    for g in await asyncio.to_thread(
                        lambda: self.gap_detector.analyze(
                            parsed,
                            full_text=full_text,
                            include_methodology=True,
                            document_type=resolved_doc_type,
                            store=self.legal_store,
                        )
                    )
                ]

            kg_out: list[dict[str, Any]] = []
            if kg_insights_enabled():
                active_graph = await asyncio.to_thread(self._load_active_kg_graph)
                kg_out = [
                    asdict(k)
                    for k in await asyncio.to_thread(self.kg_analyzer.analyze, parsed, active_graph, raw_findings)
                ]
            if use_llm:
                zzs_bundle, zzs_warns = await self.zzs_generator.generate_with_llm(
                    parsed.title,
                    [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"],
                    gaps_out,
                    kg_out,
                    auditor=active_auditor,
                    use_llm=True,
                )
                zzs_out = list(zzs_bundle.get("proposals") or [])
                warnings.extend(zzs_warns)
            else:
                zzs_out = [
                    asdict(z)
                    for z in await asyncio.to_thread(
                        self.zzs_generator.generate,
                        parsed.title,
                        [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"],
                    )
                ]

            result_json = await asyncio.to_thread(
                self._finalize_findings,
                parsed,
                raw_candidates,
                filtered_candidates,
                rerank_stats.reduction_pct,
                raw_findings,
                draft_act_id,
                job_id,
                save_findings,
                payload,
                gaps_out,
                kg_out,
                zzs_out,
                warnings,
                active_auditor,
                full_text,
                resolved_doc_type,
                None,
                ontology_graph_rag,
            )
            await asyncio.to_thread(
                self.job_store.update_job,
                job_id,
                status="completed",
                progress=total,
                total=total,
                message=format_progress_message(total, total, completed=True),
                result_json=result_json,
            )
            return result_json
        except Exception as exc:
            await asyncio.to_thread(
                self.job_store.update_job,
                job_id,
                status="failed",
                error_text=str(exc),
                message=f"Аудит амжилтгүй боллоо: {exc}",
            )
            return {
                "job_id": job_id,
                "status": "failed",
                "error_text": str(exc),
            }


@celery_app.task(name="workers.tasks.run_draft_audit_job", bind=True)
def run_draft_audit_job(self: Any, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Celery task entrypoint for background draft legislative overlap auditing."""
    db_url = payload.get("database_url") or os.getenv("DATABASE_URL")
    store = create_legal_store(db_url)
    try:
        manager = AuditJobManager(job_store=store, legal_store=store)
        return manager.run_job_sync(job_id=job_id, payload=payload)
    except Exception as exc:
        try:
            store.update_job(
                job_id,
                status="failed",
                error_text=str(exc),
                message=f"Аудит амжилтгүй боллоо: {exc}",
            )
        except Exception:
            pass
        raise
    finally:
        if hasattr(store, "close"):
            store.close()
