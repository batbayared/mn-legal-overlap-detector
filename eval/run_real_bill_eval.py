"""Real-world 6-bill evaluation harness against Top-100 Postgres + baai/bge-m3 + 2-tier OpenRouter LLM."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gap_detector import LegalGapDetector, is_amendment_bill  # noqa: E402
from ai.kg_analyzer import KnowledgeGraphAnalyzer  # noqa: E402
from ai.reranker import CandidateReranker  # noqa: E402
from ai.zzs_generator import ZZSCompanionGenerator  # noqa: E402
from corpus.crawler import LegalinfoCrawler  # noqa: E402
from corpus.extended_parser import ExtendedMongolianLegalParser  # noqa: E402
from corpus.incremental_sync import estimate_texts_embedding_cost  # noqa: E402
from db.postgres_store import PostgresLegalStore  # noqa: E402
from legalinfo_cleaner import clean_legalinfo_html, fetch_legalinfo_html  # noqa: E402
from llm_overlap_auditor import LegislativeOverlapAuditor  # noqa: E402
from mn_legal_overlap_mvp import AdaptiveEmbeddingProvider, CandidateOverlap  # noqa: E402

STANDALONE_BILL_SPECS: list[tuple[str, str]] = [
    ("16530780109311", "Зөвшөөрөл, мэдэгдлийн тухай хууль"),
    ("8665", "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль"),
    ("8935", "Байгаль орчныг хамгаалах тухай хууль"),
    ("11119", "Хууль тогтоомжийн тухай хууль"),
]

AMENDMENT_SEARCH_KEYWORDS = (
    "нэмэлт, өөрчлөлт оруулах тухай",
    "өөрчлөлт оруулах тухай",
)

DEFAULT_TOP100_COST_USD = 0.05
DEFAULT_HARD_ABORT_USD = 4.50


def _estimate_llm_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Conservative OpenRouter blended token cost ceiling ($0.50/1M in, $1.50/1M out)."""
    return round((prompt_tokens * 0.50 + completion_tokens * 1.50) / 1_000_000.0, 6)


def _discover_amendment_law_specs(max_count: int = 2) -> list[tuple[str, str]]:
    """Discover real active amendment laws from Legalinfo.mn catalog POST /mn/ajaxList/."""
    crawler = LegalinfoCrawler()
    entries = crawler.discover_catalog(max_pages=10, category_id="27", max_entries=250)
    picked: list[tuple[str, str]] = []
    seen_ids: set[str] = {lid for lid, _ in STANDALONE_BILL_SPECS}
    for entry in entries:
        low_title = entry.title.lower()
        if entry.law_id in seen_ids:
            continue
        if any(kw in low_title for kw in AMENDMENT_SEARCH_KEYWORDS):
            picked.append((entry.law_id, entry.title))
            seen_ids.add(entry.law_id)
            if len(picked) >= max_count:
                break
    return picked


async def run_real_evaluation(
    max_provisions_per_bill: int = 20,
    max_candidates_per_bill: int = 12,
    prior_spent_usd: float = DEFAULT_TOP100_COST_USD,
    hard_abort_usd: float = DEFAULT_HARD_ABORT_USD,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate 6 real Mongolian bills against live Postgres Top-100 corpus and 2-tier LLM."""
    load_dotenv(ROOT / ".env", override=False)

    dsn = (os.getenv("DATABASE_URL") or "").strip()
    if not dsn.startswith("postgresql"):
        raise RuntimeError("Real evaluation requires PostgreSQL DATABASE_URL.")

    store = PostgresLegalStore(dsn)
    store.init_schema()
    stats_before = store.stats()
    if stats_before.get("active_acts", 0) < 20:
        raise RuntimeError(
            f"Expected Top-100 corpus in Postgres before real eval, found {stats_before.get('active_acts')} active acts."
        )

    amendment_specs = await asyncio.to_thread(_discover_amendment_law_specs, 2)
    bill_specs: list[dict[str, str]] = [
        {"law_id": lid, "label": title, "expected_kind": "standalone"}
        for lid, title in STANDALONE_BILL_SPECS
    ] + [
        {"law_id": lid, "label": title, "expected_kind": "amendment"}
        for lid, title in amendment_specs
    ]

    embedder = AdaptiveEmbeddingProvider(provider="openrouter")
    if embedder.active_mode != "openrouter":
        raise RuntimeError(
            f"Real evaluation requires OpenRouter embeddings (got {embedder.active_mode}); check OPENROUTER_API_KEY."
        )

    parser = ExtendedMongolianLegalParser()
    reranker = CandidateReranker(mode="hybrid_lexical")
    auditor = LegislativeOverlapAuditor(ai_mode="cloud", use_two_tier=True)
    if auditor.client is None:
        raise RuntimeError("Real evaluation requires OPENROUTER_API_KEY for LegislativeOverlapAuditor.")

    gap_detector = LegalGapDetector()
    kg_analyzer = KnowledgeGraphAnalyzer()
    zzs_generator = ZZSCompanionGenerator()

    active_kg_graph = await asyncio.to_thread(store.list_kg_graph_for_active_acts)

    cumulative_usd = float(prior_spent_usd)
    bill_results: list[dict[str, Any]] = []
    aborted_reason: str | None = None

    try:
        for spec in bill_specs:
            if cumulative_usd >= hard_abort_usd:
                aborted_reason = f"Hard budget cap reached (${cumulative_usd:.4f} >= ${hard_abort_usd:.4f})"
                break

            t0 = time.perf_counter()
            law_id = spec["law_id"]
            url = f"https://legalinfo.mn/mn/detail?lawId={law_id}"
            html = await asyncio.to_thread(fetch_legalinfo_html, url, False)
            cleaned = await asyncio.to_thread(clean_legalinfo_html, html, url, False, None, "Хууль")
            parsed = await asyncio.to_thread(parser.parse, cleaned.clean_text, cleaned.title)

            eval_provisions = [p for p in parsed.provisions if len(p.raw_text.strip()) >= 25][:max_provisions_per_bill]
            if not eval_provisions:
                eval_provisions = parsed.provisions[:max_provisions_per_bill]
            eval_prov_ids = {p.id for p in eval_provisions}
            eval_defs = [d for d in parsed.definitions if d.provision_id in eval_prov_ids]

            emb_tokens, emb_cost = estimate_texts_embedding_cost([p.contextual_text for p in eval_provisions])
            if cumulative_usd + emb_cost >= hard_abort_usd:
                aborted_reason = f"Budget cap reached before embedding {parsed.title}"
                break

            draft_vecs = await asyncio.to_thread(
                embedder.embed_texts,
                [p.contextual_text for p in eval_provisions],
            )
            cumulative_usd = round(cumulative_usd + emb_cost, 6)

            raw_candidates = await asyncio.to_thread(
                store.find_candidate_overlaps,
                eval_provisions,
                draft_vecs,
                eval_defs,
                0.60,
                3,
                None,
                law_id,
            )
            filtered_candidates, rerank_stats = await asyncio.to_thread(
                reranker.rerank_and_filter,
                raw_candidates,
                max_per_draft=1,
                min_rerank_score=0.42,
                max_total=max_candidates_per_bill,
            )

            p_before = int(auditor.usage_stats.get("prompt_tokens", 0))
            c_before = int(auditor.usage_stats.get("completion_tokens", 0))
            w_before = len(auditor.last_warnings)

            raw_findings = await auditor.audit_candidates(
                cast(list[CandidateOverlap], filtered_candidates),
                use_llm=True,
                max_concurrency=4,
            )
            actionable = [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"]

            gaps_dicts, gap_warns = await gap_detector.analyze_with_llm(
                parsed,
                auditor=auditor,
                max_items=4,
                full_text=cleaned.clean_text,
            )
            kg_insights = await asyncio.to_thread(kg_analyzer.analyze, parsed, active_kg_graph, actionable)
            kg_dicts = [asdict(k) for k in kg_insights]

            zzs_bundle, zzs_warns = await zzs_generator.generate_with_llm(
                parsed.title,
                actionable,
                gaps_dicts,
                kg_dicts,
                auditor=auditor,
                max_proposals=4,
                use_llm=True,
            )
            zzs_proposals = list(zzs_bundle.get("proposals") or [])

            p_delta = int(auditor.usage_stats.get("prompt_tokens", 0)) - p_before
            c_delta = int(auditor.usage_stats.get("completion_tokens", 0)) - c_before
            llm_cost = _estimate_llm_cost_usd(p_delta, c_delta)
            cumulative_usd = round(cumulative_usd + llm_cost, 6)

            elapsed_s = round(time.perf_counter() - t0, 2)
            fallback_hits = sum(1 for f in raw_findings if f.get("audit_engine") == "heuristic_fallback")
            verified_urls = sum(
                1 for f in actionable if str(f.get("matched_source_url") or "").startswith("https://legalinfo.mn/")
            )

            standalone_false_gaps = sum(
                1
                for g in gaps_dicts
                if g.get("gap_type") in {"MISSING_LIABILITY", "MISSING_IMPLEMENTING_AGENCY", "MISSING_RULEMAKING_AUTHORITY"}
            )
            is_amend = is_amendment_bill(parsed, cleaned.clean_text)

            bill_results.append(
                {
                    "law_id": law_id,
                    "title": parsed.title,
                    "source_url": url,
                    "expected_kind": spec["expected_kind"],
                    "detected_amendment_bill": is_amend,
                    "total_parsed_provisions": len(parsed.provisions),
                    "evaluated_provisions": len(eval_provisions),
                    "raw_candidates": len(raw_candidates),
                    "reranked_candidates": len(filtered_candidates),
                    "rerank_reduction_pct": rerank_stats.reduction_pct,
                    "actionable_findings": len(actionable),
                    "by_type": {
                        t: sum(1 for f in actionable if f.get("overlap_type") == t)
                        for t in ("EXACT_DUPLICATE", "MANDATE_OVERLAP", "NORM_CONTRADICTION", "TERM_CONFLICT")
                    },
                    "by_severity": {
                        s: sum(1 for f in actionable if f.get("severity") == s)
                        for s in ("HIGH", "MEDIUM", "LOW")
                    },
                    "verified_source_urls": verified_urls,
                    "gaps_count": len(gaps_dicts),
                    "gap_types": [g.get("gap_type") for g in gaps_dicts],
                    "standalone_chapter_gaps_on_amendment": standalone_false_gaps if is_amend else 0,
                    "kg_insights_count": len(kg_dicts),
                    "kg_types": [k.get("insight_type") for k in kg_dicts],
                    "zzs_proposals_count": len(zzs_proposals),
                    "zzs_engine": zzs_bundle.get("engine"),
                    "fallback_hits": fallback_hits,
                    "warnings": list(auditor.last_warnings[w_before:]) + gap_warns + zzs_warns,
                    "embedding_tokens": emb_tokens,
                    "embedding_cost_usd": emb_cost,
                    "llm_prompt_tokens": p_delta,
                    "llm_completion_tokens": c_delta,
                    "llm_cost_usd": llm_cost,
                    "bill_total_cost_usd": round(emb_cost + llm_cost, 6),
                    "latency_s": elapsed_s,
                }
            )
    finally:
        store.close()

    total_eval_cost = round(sum(b["bill_total_cost_usd"] for b in bill_results), 6)
    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_stats": stats_before,
        "models": {
            "embedding": embedder.active_model,
            "tier1_fast": auditor.fast_model,
            "tier2_strong": auditor.model,
            "fallback": auditor.fallback_model,
        },
        "bills_evaluated": len(bill_results),
        "standalone_bills": sum(1 for b in bill_results if not b["detected_amendment_bill"]),
        "amendment_bills": sum(1 for b in bill_results if b["detected_amendment_bill"]),
        "total_actionable_findings": sum(b["actionable_findings"] for b in bill_results),
        "total_kg_insights": sum(b["kg_insights_count"] for b in bill_results),
        "total_gaps": sum(b["gaps_count"] for b in bill_results),
        "false_standalone_gaps_on_amendments": sum(b["standalone_chapter_gaps_on_amendment"] for b in bill_results),
        "total_zzs_proposals": sum(b["zzs_proposals_count"] for b in bill_results),
        "total_fallback_hits": sum(b["fallback_hits"] for b in bill_results),
        "auditor_usage_stats": auditor.usage_stats,
        "prior_top100_cost_usd": prior_spent_usd,
        "eval_cost_usd": total_eval_cost,
        "cumulative_sprint_cost_usd": round(prior_spent_usd + total_eval_cost, 6),
        "budget_cap_usd": 5.0,
        "aborted_reason": aborted_reason,
        "bills": bill_results,
    }

    target_out = output_path or (ROOT / "eval" / "real_bill_eval_report.json")
    target_out.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_payload


def main() -> int:
    top100_path = Path("/tmp/top100_sync_report.json")
    prior_cost = 0.015294
    if top100_path.exists():
        try:
            data = json.loads(top100_path.read_text(encoding="utf-8"))
            prior_cost = max(prior_cost, float(data.get("estimated_cost_usd", DEFAULT_TOP100_COST_USD)))
        except Exception:
            pass

    report = asyncio.run(run_real_evaluation(prior_spent_usd=prior_cost))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k != "bills"
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
