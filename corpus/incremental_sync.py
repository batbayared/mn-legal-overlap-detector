"""Incremental Legalinfo corpus synchronization engine and bulk cost estimator."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from corpus.crawler import CrawledActDocument, LegalinfoCatalogEntry, compute_content_hash
from corpus.extended_parser import ExtendedMongolianLegalParser
from mn_legal_overlap_mvp import AdaptiveEmbeddingProvider

DEFAULT_BGE_M3_COST_PER_1M_TOKENS_USD = 0.01
DEFAULT_LLM_INPUT_COST_PER_1M_TOKENS_USD = 0.15
DEFAULT_LLM_OUTPUT_COST_PER_1M_TOKENS_USD = 0.60
DEFAULT_MAX_BUDGET_USD = 5.0
PILOT_MAX_ACTS = 100


class BudgetExceededError(PermissionError):
    """Raised when estimated OpenRouter embedding cost exceeds the configured budget cap."""


def estimate_texts_embedding_cost(
    texts: Sequence[str],
    embedding_cost_per_1m_tokens: float = DEFAULT_BGE_M3_COST_PER_1M_TOKENS_USD,
) -> tuple[int, float]:
    """Estimate token count and USD cost for embedding a batch of texts."""
    total_tokens = sum(max(1, math.ceil(len(t) / 2)) for t in texts if t)
    cost_usd = (total_tokens / 1_000_000) * embedding_cost_per_1m_tokens
    return total_tokens, cost_usd


def estimate_bulk_indexing_cost(
    num_acts: int = 800,
    avg_provisions_per_act: int = 180,
    avg_tokens_per_provision: int = 140,
    embedding_cost_per_1m_tokens: float = DEFAULT_BGE_M3_COST_PER_1M_TOKENS_USD,
    include_llm_audit: bool = False,
    avg_llm_audit_pairs_per_act: int = 5,
) -> dict[str, Any]:
    """Estimate token volume and OpenRouter USD cost before running paid bulk indexing."""
    safe_acts = max(0, int(num_acts))
    safe_provs = max(0, int(avg_provisions_per_act))
    safe_tokens = max(0, int(avg_tokens_per_provision))

    total_provisions = safe_acts * safe_provs
    total_tokens = total_provisions * safe_tokens
    embedding_cost_usd = round((total_tokens / 1_000_000) * embedding_cost_per_1m_tokens, 4)

    # Optional LLM cross-law audit cost estimate (for top candidate pairs only)
    llm_pairs = safe_acts * max(0, int(avg_llm_audit_pairs_per_act))
    llm_input_tokens = llm_pairs * 900
    llm_output_tokens = llm_pairs * 250
    optional_llm_cost_usd = round(
        (llm_input_tokens / 1_000_000) * DEFAULT_LLM_INPUT_COST_PER_1M_TOKENS_USD
        + (llm_output_tokens / 1_000_000) * DEFAULT_LLM_OUTPUT_COST_PER_1M_TOKENS_USD,
        4,
    )

    total_estimated_cost_usd = round(
        embedding_cost_usd + (optional_llm_cost_usd if include_llm_audit else 0.0),
        4,
    )

    return {
        "num_acts": safe_acts,
        "avg_provisions_per_act": safe_provs,
        "avg_tokens_per_provision": safe_tokens,
        "total_provisions": total_provisions,
        "total_tokens": total_tokens,
        "embedding_model": "baai/bge-m3",
        "embedding_cost_per_1m_tokens_usd": embedding_cost_per_1m_tokens,
        "estimated_embedding_cost_usd": embedding_cost_usd,
        "include_llm_audit": include_llm_audit,
        "optional_llm_model": "google/gemini-2.5-flash-lite",
        "optional_llm_audit_tokens": llm_input_tokens + llm_output_tokens,
        "optional_llm_cost_usd": optional_llm_cost_usd,
        "total_estimated_cost_usd": total_estimated_cost_usd,
        "default_max_budget_usd": DEFAULT_MAX_BUDGET_USD,
        "exceeds_default_budget": total_estimated_cost_usd > DEFAULT_MAX_BUDGET_USD,
        "requires_human_approval": safe_acts > 0,
        "approval_message": (
            f"Estimated {total_provisions:,} provisions (~{total_tokens:,} tokens) across {safe_acts} acts: "
            f"baai/bge-m3 embeddings ~${embedding_cost_usd:.4f} USD "
            f"(optional LLM audit ~${optional_llm_cost_usd:.4f} USD). "
            "Explicit human approval (--approve-paid-bulk) is required before running paid OpenRouter bulk calls."
        ),
    }


@dataclass
class SyncCandidateAct:
    """Lightweight act payload for incremental sync when not using CrawledActDocument."""

    entry: LegalinfoCatalogEntry
    clean_text: str
    raw_html: str = ""
    content_hash: Optional[str] = None


@dataclass
class SyncItemResult:
    """Outcome for a single act processed by IncrementalSyncEngine."""

    law_id: str
    title: str
    act_type: str
    sector: str
    status: str  # "skipped_unchanged" | "inserted" | "updated" | "repealed" | "error"
    version: int
    content_hash: str
    provisions_count: int = 0
    annex_tables_count: int = 0
    error: Optional[str] = None


@dataclass
class SyncReport:
    """Summary report returned by IncrementalSyncEngine.sync()."""

    total_checked: int = 0
    inserted: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    repealed: int = 0
    errors: int = 0
    dry_run: bool = False
    total_provisions: int = 0
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    items: list[SyncItemResult] = field(default_factory=list)
    cost_estimate: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_checked": self.total_checked,
            "inserted": self.inserted,
            "updated": self.updated,
            "skipped_unchanged": self.skipped_unchanged,
            "repealed": self.repealed,
            "errors": self.errors,
            "dry_run": self.dry_run,
            "total_provisions": self.total_provisions,
            "estimated_tokens": self.estimated_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "cost_estimate": self.cost_estimate,
            "items": [asdict(item) for item in self.items],
        }


SyncInputAct = Union[CrawledActDocument, SyncCandidateAct]


class IncrementalSyncEngine:
    """Hash-based incremental sync engine that skips unchanged acts and versions updates."""

    def __init__(
        self,
        store: Any = None,
        embedder: Optional[Any] = None,
        parser: Optional[ExtendedMongolianLegalParser] = None,
        existing_acts_by_law_id: Optional[dict[str, dict[str, Any]]] = None,
        state_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder or AdaptiveEmbeddingProvider(provider="mock")
        self.parser = parser or ExtendedMongolianLegalParser()
        self.state_path = Path(state_path) if state_path else None
        self.existing_acts_by_law_id: dict[str, dict[str, Any]] = self._load_existing_state(
            existing_acts_by_law_id
        )

    def _load_existing_state(
        self,
        explicit: Optional[dict[str, dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}

        if self.store is not None and hasattr(self.store, "list_acts"):
            try:
                for row in self.store.list_acts():
                    law_id = str(row.get("law_id") or "").strip()
                    if not law_id or row.get("is_draft"):
                        continue
                    records[law_id] = {
                        "law_id": law_id,
                        "title": row.get("title", ""),
                        "act_type": row.get("act_type", "Хууль"),
                        "content_hash": row.get("content_hash", ""),
                        "version": int(row.get("version") or 1),
                        "status": row.get("status", "active"),
                        "sector": row.get("sector", "Бусад"),
                        "effective_date": row.get("effective_date"),
                    }
            except Exception:
                pass

        if self.state_path is not None and self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for law_id, meta in raw.items():
                        if isinstance(meta, dict):
                            merged = dict(records.get(str(law_id), {}))
                            merged.update(meta)
                            records[str(law_id)] = merged
            except Exception:
                pass

        if explicit is not None:
            for law_id, meta in explicit.items():
                records[str(law_id)] = dict(meta)

        return records

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(self.existing_acts_by_law_id, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _upsert_to_store(
        self,
        entry: LegalinfoCatalogEntry,
        parsed: Any,
        embeddings: Any,
        content_hash: str,
        version: int,
    ) -> None:
        if self.store is None or not hasattr(self.store, "upsert_act"):
            return

        kwargs: dict[str, Any] = {
            "parsed": parsed,
            "embeddings": embeddings,
            "act_type": entry.act_type,
            "source_url": entry.source_url,
            "law_id": entry.law_id,
            "adopted_date": entry.adopted_date,
            "is_draft": False,
        }
        optional_extras = {
            "content_hash": content_hash,
            "version": version,
            "status": entry.status,
            "sector": entry.sector,
            "effective_date": entry.effective_date,
            "enacted_date": entry.enacted_date,
            "amendments": entry.amendments,
        }
        try:
            sig = inspect.signature(self.store.upsert_act)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for key, val in optional_extras.items():
                if accepts_var_kw or key in sig.parameters:
                    kwargs[key] = val
        except (TypeError, ValueError):
            pass

        self.store.upsert_act(**kwargs)

    def _mark_store_repealed(self, law_id: str) -> None:
        if self.store is None:
            return
        if hasattr(self.store, "mark_act_repealed"):
            self.store.mark_act_repealed(law_id)
        elif hasattr(self.store, "set_act_status"):
            self.store.set_act_status(law_id, "repealed")

    def sync(
        self,
        acts: Sequence[SyncInputAct],
        dry_run: bool = False,
        approve_paid_bulk: bool = False,
        paid_bulk_guard_threshold: int = 10,
        max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
        approve_pilot_budget: Optional[float] = None,
        override_budget_guard: bool = False,
    ) -> SyncReport:
        """Incrementally sync fetched acts against existing_acts_by_law_id and the store."""
        report = SyncReport(dry_run=dry_run)
        is_paid_openrouter = (
            not dry_run and getattr(self.embedder, "active_mode", "mock") == "openrouter"
        )

        if approve_pilot_budget is not None:
            if approve_pilot_budget <= 0:
                raise ValueError("approve_pilot_budget must be greater than 0.")
            if not override_budget_guard and approve_pilot_budget > max_budget_usd:
                raise BudgetExceededError(
                    f"Approved pilot budget ${approve_pilot_budget:.4f} exceeds max_budget_usd ${max_budget_usd:.4f}."
                )
            effective_budget_usd = (
                float(approve_pilot_budget)
                if override_budget_guard
                else min(float(max_budget_usd), float(approve_pilot_budget))
            )
        else:
            effective_budget_usd = float(max_budget_usd)

        # Pre-check paid bulk guard before incurring OpenRouter costs
        if is_paid_openrouter:
            changed_or_new = 0
            for doc in acts:
                entry = doc.entry
                if entry.status == "repealed":
                    continue
                text = doc.cleaned.clean_text if isinstance(doc, CrawledActDocument) else doc.clean_text
                c_hash = (
                    doc.content_hash
                    if getattr(doc, "content_hash", None)
                    else compute_content_hash(text)
                )
                prev = self.existing_acts_by_law_id.get(entry.law_id)
                if prev is None or prev.get("content_hash") != c_hash or prev.get("status") != "active":
                    changed_or_new += 1

            pilot_approved = approve_pilot_budget is not None and changed_or_new <= PILOT_MAX_ACTS
            if not approve_paid_bulk and not pilot_approved:
                if changed_or_new > paid_bulk_guard_threshold:
                    estimate = estimate_bulk_indexing_cost(num_acts=changed_or_new)
                    raise PermissionError(estimate["approval_message"])

        cumulative_cost_usd = 0.0

        for doc in acts:
            report.total_checked += 1
            entry = doc.entry
            if isinstance(doc, CrawledActDocument):
                clean_text = doc.cleaned.clean_text
                raw_html = doc.raw_html
                content_hash = doc.content_hash or compute_content_hash(clean_text)
            else:
                clean_text = doc.clean_text
                raw_html = doc.raw_html
                content_hash = doc.content_hash or compute_content_hash(clean_text)

            existing = self.existing_acts_by_law_id.get(entry.law_id)

            # 1. Handle repealed acts without wasting embedding calls
            if entry.status == "repealed":
                version = int(existing.get("version", 1)) if existing else 1
                if not dry_run:
                    self._mark_store_repealed(entry.law_id)
                    self.existing_acts_by_law_id[entry.law_id] = {
                        **(existing or {}),
                        "law_id": entry.law_id,
                        "title": entry.title,
                        "act_type": entry.act_type,
                        "sector": entry.sector,
                        "status": "repealed",
                        "version": version,
                        "content_hash": content_hash,
                        "enacted_date": entry.enacted_date,
                        "effective_date": entry.effective_date,
                        "amendments_count": len(entry.amendments),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                report.repealed += 1
                report.items.append(
                    SyncItemResult(
                        law_id=entry.law_id,
                        title=entry.title,
                        act_type=entry.act_type,
                        sector=entry.sector,
                        status="repealed",
                        version=version,
                        content_hash=content_hash,
                    )
                )
                continue

            # 2. Skip unchanged active acts
            if (
                existing is not None
                and existing.get("content_hash") == content_hash
                and existing.get("status", "active") == "active"
            ):
                version = int(existing.get("version", 1))
                report.skipped_unchanged += 1
                report.items.append(
                    SyncItemResult(
                        law_id=entry.law_id,
                        title=entry.title,
                        act_type=entry.act_type,
                        sector=entry.sector,
                        status="skipped_unchanged",
                        version=version,
                        content_hash=content_hash,
                    )
                )
                continue

            # 3. Parse and index new or modified act
            is_update = existing is not None
            new_version = (int(existing.get("version", 1)) + 1) if existing else 1
            status_label = "updated" if is_update else "inserted"

            try:
                if raw_html:
                    parsed = self.parser.parse_html(
                        raw_html,
                        source_url=entry.source_url,
                        title_override=entry.title,
                        act_type=entry.act_type,
                    )
                else:
                    parsed = self.parser.parse(clean_text, entry.title)

                texts = [p.contextual_text for p in parsed.provisions]
                batch_tokens, batch_cost = estimate_texts_embedding_cost(texts)

                if is_paid_openrouter and not override_budget_guard:
                    if cumulative_cost_usd + batch_cost > effective_budget_usd:
                        self._save_state()
                        raise BudgetExceededError(
                            f"Aborting before paid OpenRouter embedding for law_id={entry.law_id}: "
                            f"cumulative ${cumulative_cost_usd:.6f} + batch ${batch_cost:.6f} "
                            f"exceeds budget cap ${effective_budget_usd:.4f} USD."
                        )

                if not dry_run:
                    embeddings = self.embedder.embed_texts(texts)
                    self._upsert_to_store(
                        entry=entry,
                        parsed=parsed,
                        embeddings=embeddings,
                        content_hash=content_hash,
                        version=new_version,
                    )
                    self.existing_acts_by_law_id[entry.law_id] = {
                        "law_id": entry.law_id,
                        "title": entry.title,
                        "act_type": entry.act_type,
                        "sector": entry.sector,
                        "status": "active",
                        "version": new_version,
                        "content_hash": content_hash,
                        "adopted_date": entry.adopted_date,
                        "enacted_date": entry.enacted_date,
                        "effective_date": entry.effective_date,
                        "amendments_count": len(entry.amendments),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }

                cumulative_cost_usd += batch_cost
                report.estimated_tokens += batch_tokens
                report.estimated_cost_usd = round(cumulative_cost_usd, 6)
                report.total_provisions += len(parsed.provisions)

                if is_update:
                    report.updated += 1
                else:
                    report.inserted += 1

                report.items.append(
                    SyncItemResult(
                        law_id=entry.law_id,
                        title=entry.title,
                        act_type=entry.act_type,
                        sector=entry.sector,
                        status=status_label,
                        version=new_version,
                        content_hash=content_hash,
                        provisions_count=len(parsed.provisions),
                        annex_tables_count=len(getattr(parsed, "annex_tables", [])),
                    )
                )
            except BudgetExceededError:
                raise
            except Exception as exc:
                report.errors += 1
                report.items.append(
                    SyncItemResult(
                        law_id=entry.law_id,
                        title=entry.title,
                        act_type=entry.act_type,
                        sector=entry.sector,
                        status="error",
                        version=new_version,
                        content_hash=content_hash,
                        error=str(exc),
                    )
                )

        if not dry_run:
            self._save_state()

        if dry_run:
            to_embed = report.inserted + report.updated
            report.cost_estimate = estimate_bulk_indexing_cost(num_acts=to_embed)

        return report
