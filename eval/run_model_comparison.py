"""Controlled multi-model comparative benchmark on a real persisted legislative bill (e.g. НАХТХ 342 provisions)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gap_detector import LegalGapDetector  # noqa: E402
from ai.kg_analyzer import KnowledgeGraphAnalyzer  # noqa: E402
from ai.reranker import CandidateReranker  # noqa: E402
from ai.zzs_generator import ZZSCompanionGenerator  # noqa: E402
from db.postgres_store import PostgresLegalStore  # noqa: E402
from llm_overlap_auditor import LegislativeOverlapAuditor  # noqa: E402
from mn_legal_overlap_mvp import CandidateOverlap, ParsedActResult  # noqa: E402

DEFAULT_NAHTKH_ACT_ID = "23629708-8c2e-4d67-bfc7-1ef76a174280"
DEFAULT_MODELS_V1: list[dict[str, Any]] = [
    {
        "label": "two-tier-baseline (Gemini 2.5 Flash-Lite -> Qwen 2.5 72B)",
        "model": "qwen/qwen-2.5-72b-instruct",
        "fast_model": "google/gemini-2.5-flash-lite",
        "use_two_tier": True,
    },
    {
        "label": "qwen/qwen3-235b-a22b-2507",
        "model": "qwen/qwen3-235b-a22b-2507",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "google/gemini-3.1-pro-preview",
        "model": "google/gemini-3.1-pro-preview",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "openai/gpt-5.4",
        "model": "openai/gpt-5.4",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "anthropic/claude-sonnet-4.6",
        "model": "anthropic/claude-sonnet-4.6",
        "fast_model": None,
        "use_two_tier": False,
    },
]

DEFAULT_MODELS_V2: list[dict[str, Any]] = [
    {
        "label": "openai/gpt-5.4",
        "model": "openai/gpt-5.4",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "anthropic/claude-opus-5.5",
        "model": "anthropic/claude-opus-5.5",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "google/gemini-4-carbon",
        "model": "google/gemini-4-carbon",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "openai/gpt-6.2-sol",
        "model": "openai/gpt-6.2-sol",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "qwen/qwen3.8-2.4t-a95b",
        "model": "qwen/qwen3.8-2.4t-a95b",
        "fast_model": None,
        "use_two_tier": False,
    },
    {
        "label": "deepseek/deepseek-v4-pro",
        "model": "deepseek/deepseek-v4-pro",
        "fast_model": None,
        "use_two_tier": False,
    },
]

PROFILE_MODELS: dict[str, list[dict[str, Any]]] = {
    "v1": DEFAULT_MODELS_V1,
    "v2": DEFAULT_MODELS_V2,
}


def _fetch_openrouter_pricing_and_balance(api_key: str) -> tuple[dict[str, dict[str, float]], float]:
    hdr = {"Authorization": f"Bearer {api_key}"}
    pricing: dict[str, dict[str, float]] = {}
    remaining = 0.0
    with httpx.Client(timeout=20.0) as c:
        r_key = c.get("https://openrouter.ai/api/v1/auth/key", headers=hdr)
        if r_key.status_code == 200:
            remaining = float(r_key.json().get("data", {}).get("limit_remaining") or 0.0)
        r_mod = c.get("https://openrouter.ai/api/v1/models", headers=hdr)
        if r_mod.status_code == 200:
            for item in r_mod.json().get("data", []):
                p = item.get("pricing", {}) or {}
                pricing[str(item["id"])] = {
                    "prompt_per_1m": float(p.get("prompt") or 0.0) * 1_000_000.0,
                    "completion_per_1m": float(p.get("completion") or 0.0) * 1_000_000.0,
                }
    return pricing, remaining


def _fetch_openrouter_remaining(api_key: str) -> float:
    hdr = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=15.0) as c:
        r_key = c.get("https://openrouter.ai/api/v1/auth/key", headers=hdr)
        if r_key.status_code == 200:
            return float(r_key.json().get("data", {}).get("limit_remaining") or 0.0)
    return 0.0


async def _run_comparison(
    act_id: str,
    max_candidates: int,
    threshold: float,
    top_k: int,
    max_budget_usd: float,
    output_path: Path,
    profile: str = "v2",
) -> dict[str, Any]:
    load_dotenv(ROOT / ".env", override=False)
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required for live multi-model comparison.")

    store = PostgresLegalStore()
    try:
        provisions, embeddings, definitions = store.get_act_provisions_with_embeddings(act_id)
        if not provisions or embeddings is None:
            raise RuntimeError(f"Act '{act_id}' not found or missing embeddings in Postgres.")

        run_rec = store.get_audit_run(act_id)
        draft_title = str((run_rec or {}).get("draft_title") or "НАХТХ_Төсөл_DP (4).docx")

        raw_candidates = store.find_candidate_overlaps(
            provisions,
            embeddings,
            definitions,
            threshold=threshold,
            top_k=top_k,
        )
        reranker = CandidateReranker(mode="hybrid_lexical")
        frozen_candidates, rerank_stats = reranker.rerank_and_filter(
            raw_candidates,
            max_per_draft=1,
            min_rerank_score=0.45,
            max_total=max_candidates,
        )
        active_graph = store.list_kg_graph_for_active_acts()
    finally:
        store.close()

    parsed = ParsedActResult(title=draft_title, provisions=provisions, definitions=definitions)
    full_text = "\n".join(p.raw_text for p in provisions)
    gap_detector = LegalGapDetector()
    kg_analyzer = KnowledgeGraphAnalyzer()
    zzs_generator = ZZSCompanionGenerator()

    pricing, start_balance = _fetch_openrouter_pricing_and_balance(api_key)
    cumulative_spend = 0.0
    model_runs: list[dict[str, Any]] = []

    models_to_run = PROFILE_MODELS.get(profile, DEFAULT_MODELS_V2)

    for spec in models_to_run:
        if cumulative_spend >= max_budget_usd:
            print(f"Stopping before {spec['label']}: budget cap ${max_budget_usd:.2f} reached.", flush=True)
            break

        label = str(spec["label"])
        model_id = str(spec["model"])
        use_two = bool(spec["use_two_tier"])
        fast_m = spec.get("fast_model")
        print(f"\n>>> Evaluating: {label} ({len(frozen_candidates)} candidate pairs)...", flush=True)

        bal_before = _fetch_openrouter_remaining(api_key)
        t0 = time.perf_counter()

        try:
            auditor = LegislativeOverlapAuditor(
                api_key=api_key,
                model=model_id,
                fast_model=fast_m,
                use_two_tier=use_two,
                ai_mode="cloud",
            )
            raw_findings = await auditor.audit_candidates(
                cast(list[CandidateOverlap], frozen_candidates),
                use_llm=True,
                max_concurrency=5,
            )
            warnings: list[str] = []
            for f in raw_findings:
                w = f.get("audit_warning")
                if w and w not in warnings:
                    warnings.append(str(w))

            active_findings = [f for f in raw_findings if f.get("overlap_type") != "NO_OVERLAP"]
            gaps_dicts, gap_w = await gap_detector.analyze_with_llm(parsed, auditor=auditor, full_text=full_text)
            for w in gap_w:
                if w not in warnings:
                    warnings.append(w)

            kg_insights = await asyncio.to_thread(kg_analyzer.analyze, parsed, active_graph, active_findings)
            kg_dicts = [asdict(k) for k in kg_insights]
            zzs_bundle, zzs_w = await zzs_generator.generate_with_llm(
                parsed.title,
                active_findings,
                gaps_dicts,
                kg_dicts,
                auditor=auditor,
                use_llm=True,
            )
            for w in zzs_w:
                if w not in warnings:
                    warnings.append(w)
        except Exception as exc:
            elapsed_s = round(time.perf_counter() - t0, 2)
            await asyncio.sleep(1.0)
            bal_after = _fetch_openrouter_remaining(api_key)
            real_delta = round(max(0.0, bal_before - bal_after), 5)
            cumulative_spend = round(cumulative_spend + real_delta, 5)
            print(f"    FAILED in {elapsed_s}s: {exc} (cost=${real_delta:.5f})", flush=True)
            model_runs.append(
                {
                    "label": label,
                    "model": model_id,
                    "use_two_tier": use_two,
                    "elapsed_s": elapsed_s,
                    "real_openrouter_cost_usd": real_delta,
                    "error": str(exc),
                    "total_findings": 0,
                    "gaps_detected": 0,
                    "zzs_proposals_count": 0,
                    "warnings_count": 1,
                    "warnings": [str(exc)],
                    "verdicts": [],
                }
            )
            continue

        elapsed_s = round(time.perf_counter() - t0, 2)
        await asyncio.sleep(1.0)
        bal_after = _fetch_openrouter_remaining(api_key)
        real_delta = round(max(0.0, bal_before - bal_after), 5)
        cumulative_spend = round(cumulative_spend + real_delta, 5)

        p_info = pricing.get(model_id, {"prompt_per_1m": 0.0, "completion_per_1m": 0.0})
        u = dict(auditor.usage_stats)
        est_usd = round(
            (int(u.get("prompt_tokens", 0)) * p_info["prompt_per_1m"] + int(u.get("completion_tokens", 0)) * p_info["completion_per_1m"])
            / 1_000_000.0,
            5,
        )
        zzs_list = list(zzs_bundle.get("proposals") or [])
        summary_row = {
            "label": label,
            "model": model_id,
            "use_two_tier": use_two,
            "pricing_per_1m": p_info,
            "elapsed_s": elapsed_s,
            "usage": u,
            "real_openrouter_cost_usd": real_delta,
            "estimated_single_tier_cost_usd": est_usd,
            "total_findings": len(active_findings),
            "high_severity": sum(1 for f in active_findings if f.get("severity") == "HIGH"),
            "medium_severity": sum(1 for f in active_findings if f.get("severity") == "MEDIUM"),
            "low_severity": sum(1 for f in active_findings if f.get("severity") == "LOW"),
            "by_type": {
                "EXACT_DUPLICATE": sum(1 for f in raw_findings if f.get("overlap_type") == "EXACT_DUPLICATE"),
                "NORM_CONTRADICTION": sum(1 for f in raw_findings if f.get("overlap_type") == "NORM_CONTRADICTION"),
                "MANDATE_OVERLAP": sum(1 for f in raw_findings if f.get("overlap_type") == "MANDATE_OVERLAP"),
                "TERM_CONFLICT": sum(1 for f in raw_findings if f.get("overlap_type") == "TERM_CONFLICT"),
                "NO_OVERLAP": sum(1 for f in raw_findings if f.get("overlap_type") == "NO_OVERLAP"),
            },
            "gaps_detected": len(gaps_dicts),
            "gaps": gaps_dicts,
            "kg_insights_count": len(kg_dicts),
            "zzs_engine": zzs_bundle.get("engine"),
            "zzs_proposals_count": len(zzs_list),
            "zzs_proposals": zzs_list,
            "warnings_count": len(warnings),
            "warnings": warnings,
            "verdicts": [
                {
                    "draft_provision_code": f.get("draft_provision_code"),
                    "draft_raw_text": f.get("draft_raw_text"),
                    "matched_act_title": f.get("matched_act_title"),
                    "matched_provision_code": f.get("matched_provision_code"),
                    "matched_raw_text": f.get("matched_raw_text"),
                    "cosine_similarity": f.get("cosine_similarity"),
                    "overlap_type": f.get("overlap_type"),
                    "severity": f.get("severity"),
                    "confidence": f.get("confidence"),
                    "auditor_model": f.get("auditor_model"),
                    "violated_law_article": f.get("violated_law_article"),
                    "legal_reasoning": f.get("legal_reasoning"),
                    "suggested_draft_revision": f.get("suggested_draft_revision"),
                }
                for f in raw_findings
            ],
        }
        model_runs.append(summary_row)
        print(
            f"    done in {elapsed_s}s | findings={len(active_findings)} (H={summary_row['high_severity']}, M={summary_row['medium_severity']}) "
            f"| gaps={len(gaps_dicts)} | zzs={len(zzs_list)} | warns={len(warnings)} | tokens={u.get('prompt_tokens')}/{u.get('completion_tokens')} | cost=${real_delta:.5f}",
            flush=True,
        )

    # Cross-model agreement & pair consensus
    verdicts_by_model_and_pair: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    all_pair_keys: list[tuple[str, str, str]] = []
    for c in frozen_candidates:
        all_pair_keys.append((c.draft_provision_code, c.matched_act_title, c.matched_provision_code))

    valid_runs = [r for r in model_runs if not r.get("error") and r.get("verdicts")]
    for run in valid_runs:
        m_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        for v in run["verdicts"]:
            key = (str(v["draft_provision_code"]), str(v["matched_act_title"]), str(v["matched_provision_code"]))
            m_map[key] = v
        verdicts_by_model_and_pair[run["label"]] = m_map

    pairwise_agreement: dict[str, dict[str, dict[str, float]]] = {}
    labels = [r["label"] for r in valid_runs]
    for a in labels:
        pairwise_agreement[a] = {}
        for b in labels:
            exact_matches = 0
            binary_matches = 0
            n_pairs = len(all_pair_keys) or 1
            for k in all_pair_keys:
                va = verdicts_by_model_and_pair[a].get(k, {})
                vb = verdicts_by_model_and_pair[b].get(k, {})
                ta = str(va.get("overlap_type") or "NO_OVERLAP")
                tb = str(vb.get("overlap_type") or "NO_OVERLAP")
                if ta == tb:
                    exact_matches += 1
                if (ta != "NO_OVERLAP") == (tb != "NO_OVERLAP"):
                    binary_matches += 1
            pairwise_agreement[a][b] = {
                "exact_type_pct": round(100.0 * exact_matches / n_pairs, 1),
                "binary_overlap_pct": round(100.0 * binary_matches / n_pairs, 1),
            }

    pair_matrix: list[dict[str, Any]] = []
    for k in all_pair_keys:
        votes: dict[str, dict[str, Any]] = {}
        overlap_votes = 0
        for lbl in labels:
            v = verdicts_by_model_and_pair[lbl].get(k, {})
            otype = str(v.get("overlap_type") or "NO_OVERLAP")
            if otype != "NO_OVERLAP":
                overlap_votes += 1
            votes[lbl] = {
                "overlap_type": otype,
                "severity": v.get("severity"),
                "confidence": v.get("confidence"),
                "legal_reasoning": v.get("legal_reasoning"),
                "suggested_draft_revision": v.get("suggested_draft_revision"),
            }
        sample_v = next((verdicts_by_model_and_pair[lbl].get(k, {}) for lbl in labels if k in verdicts_by_model_and_pair[lbl]), {})
        pair_matrix.append(
            {
                "draft_provision_code": k[0],
                "matched_act_title": k[1],
                "matched_provision_code": k[2],
                "cosine_similarity": sample_v.get("cosine_similarity"),
                "draft_raw_text": sample_v.get("draft_raw_text"),
                "matched_raw_text": sample_v.get("matched_raw_text"),
                "overlap_votes": overlap_votes,
                "total_models": len(labels),
                "votes": votes,
            }
        )

    pair_matrix.sort(key=lambda x: (-int(x["overlap_votes"]), -(float(x.get("cosine_similarity") or 0.0))))

    report = {
        "act_id": act_id,
        "draft_title": draft_title,
        "total_draft_provisions": len(provisions),
        "raw_candidates_before_rerank": len(raw_candidates),
        "frozen_candidates_count": len(frozen_candidates),
        "rerank_reduction_pct": rerank_stats.reduction_pct,
        "active_corpus_acts": len(active_graph),
        "start_balance_usd": start_balance,
        "total_real_spend_usd": cumulative_spend,
        "models": model_runs,
        "pairwise_agreement": pairwise_agreement,
        "pair_matrix": pair_matrix,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-model comparative benchmark on persisted НАХТХ bill.")
    parser.add_argument("--act-id", default=DEFAULT_NAHTKH_ACT_ID)
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.62)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-budget-usd", type=float, default=5.0)
    parser.add_argument("--profile", choices=("v1", "v2"), default="v2")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    out_path = Path(
        args.output
        or (ROOT / "eval" / ("nahtkh_model_comparison_v2.json" if args.profile == "v2" else "nahtkh_model_comparison.json"))
    )

    rep = asyncio.run(
        _run_comparison(
            act_id=args.act_id,
            max_candidates=args.max_candidates,
            threshold=args.threshold,
            top_k=args.top_k,
            max_budget_usd=args.max_budget_usd,
            output_path=out_path,
            profile=args.profile,
        )
    )
    print(f"\nSaved full comparison report to {out_path} (total real spend=${rep['total_real_spend_usd']:.5f} USD)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
