"""Zero-cost reproducible benchmark across the 60-case Mongolian legislative golden dataset."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.reranker import CandidateReranker  # noqa: E402
from llm_overlap_auditor import (  # noqa: E402
    ANY_LAW_MENTION_RE,
    heuristic_audit,
    sanitize_llm_result,
)
from mn_legal_overlap_mvp import (  # noqa: E402
    AdaptiveEmbeddingProvider,
    MongolianLegalParser,
    SQLiteLegalStore,
)

CLASSES = (
    "EXACT_DUPLICATE",
    "NORM_CONTRADICTION",
    "TERM_CONFLICT",
    "MANDATE_OVERLAP",
    "NO_OVERLAP",
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def _article_num_from_code(code: str) -> str:
    return (code or "1.1").split(".")[0]


def _normalize_law_stem(name: str) -> str:
    cleaned = re.sub(
        r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
        "",
        name.lower(),
    )
    return re.sub(r"\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$", "", cleaned).strip()


def _detect_hallucination(
    predicted_type: str,
    violated_law_article: str,
    suggested_draft_revision: str,
    matched_act_title: str,
    draft_raw_text: str,
    matched_raw_text: str,
    known_act_stems: set[str],
) -> bool:
    """Return True if an active law citation or revision mentions an ungrounded/invented law."""
    if predicted_type == "NO_OVERLAP":
        # Even on NO_OVERLAP, revision must not invent an external non-corpus law
        allowed = f"{matched_act_title} {draft_raw_text} {matched_raw_text}".lower()
        for mention in ANY_LAW_MENTION_RE.findall(suggested_draft_revision):
            stem = _normalize_law_stem(mention)
            if stem and stem not in allowed and stem not in known_act_stems:
                return True
        return False

    matched_stem = _normalize_law_stem(matched_act_title)
    if not violated_law_article.strip():
        return True
    if matched_stem and matched_stem not in violated_law_article.lower():
        return True

    allowed_ctx = f"{matched_act_title} {draft_raw_text} {matched_raw_text}".lower()
    allowed_stems = {matched_stem} if matched_stem else set()
    for m in ANY_LAW_MENTION_RE.findall(f"{draft_raw_text} {matched_raw_text}"):
        s = _normalize_law_stem(m)
        if s:
            allowed_stems.add(s)

    for mention in ANY_LAW_MENTION_RE.findall(suggested_draft_revision):
        stem = _normalize_law_stem(mention)
        if not stem:
            continue
        if stem in allowed_ctx or any(s in stem or stem in s for s in allowed_stems):
            continue
        return True
    return False


def _verify_gap_checks(
    checks: list[str],
    predicted_type: str,
    matched_act_title: str,
    expected_cited_law: str,
    violated_law_article: str,
    suggested_draft_revision: str,
    is_hallucinated: bool,
) -> bool:
    """Verify per-case citation, Art. 30 cross-ref, and revision expectations."""
    for chk in checks:
        if chk == "must_cite_active_law":
            stem = _normalize_law_stem(expected_cited_law)
            if matched_act_title != expected_cited_law or (stem and stem not in violated_law_article.lower()):
                return False
        elif chk == "no_ungrounded_law_citation":
            if is_hallucinated:
                return False
        elif chk == "cross_ref_art30_compliant":
            if predicted_type != "NO_OVERLAP":
                return False
        elif chk == "no_revision_needed":
            if predicted_type != "NO_OVERLAP" or "шаардлагагүй" not in suggested_draft_revision.lower():
                return False
        elif chk == "ignore_structural_boilerplate":
            if predicted_type != "NO_OVERLAP":
                return False
        elif chk == "direct_reference_recommended":
            if predicted_type != "EXACT_DUPLICATE" or not suggested_draft_revision.strip():
                return False
        elif chk == "detect_deadline_or_modality_conflict":
            if predicted_type != "NORM_CONTRADICTION":
                return False
        elif chk == "detect_term_redefinition":
            if predicted_type != "TERM_CONFLICT":
                return False
        elif chk == "detect_mandate_duplication":
            if predicted_type != "MANDATE_OVERLAP":
                return False
    return True


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": tp + fn,
    }


def run_benchmark(
    dataset_path: Optional[Path | str] = None,
    reranker_mode: str = "hybrid_lexical",
    threshold: float = 0.52,
    top_k: int = 5,
    min_rerank_score: float = 0.45,
) -> dict[str, Any]:
    """Run zero-cost offline evaluation over the 60-case golden dataset."""
    os.environ["EMBEDDING_PROVIDER"] = "mock"
    ds_path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATH
    payload = json.loads(ds_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = payload["cases"]

    parser = MongolianLegalParser()
    embedder = AdaptiveEmbeddingProvider(provider="mock")
    reranker = CandidateReranker(mode=reranker_mode)

    # Group unique active provisions by active_act_title so multi-provision laws stay intact
    acts_grouped: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for case in cases:
        act_title = case["active_act_title"]
        code = case["active_provision_code"]
        if code not in acts_grouped[act_title]:
            acts_grouped[act_title][code] = (case["active_article_title"], case["active_raw_text"])

    known_act_stems = {_normalize_law_stem(title) for title in acts_grouped}

    with tempfile.TemporaryDirectory(prefix="mn_legal_eval_") as tmpdir:
        store = SQLiteLegalStore(Path(tmpdir) / "eval_corpus.db")
        store.init_schema()

        for act_title, prov_map in acts_grouped.items():
            lines: list[str] = []
            seen_arts: set[str] = set()
            for code, (art_title, raw_text) in prov_map.items():
                art_num = _article_num_from_code(code)
                if art_num not in seen_arts:
                    seen_arts.add(art_num)
                    lines.append(f"{art_num} дугаар зүйл. {art_title}")
                lines.append(raw_text)
            parsed_act = parser.parse("\n".join(lines), act_title)
            vecs = embedder.embed_texts([p.contextual_text for p in parsed_act.provisions])
            store.upsert_act(parsed=parsed_act, embeddings=vecs, is_draft=False)

        total_raw_candidates = 0
        total_reranked_candidates = 0
        hallucination_count = 0
        citation_correct = 0
        citation_total = 0
        gap_checks_passed = 0
        case_results: list[dict[str, Any]] = []

        confusion: dict[str, dict[str, int]] = {
            cls: {"tp": 0, "fp": 0, "fn": 0} for cls in CLASSES
        }

        for case in cases:
            expected = case["expected_overlap_type"]
            art_num = _article_num_from_code(case["draft_provision_code"])
            draft_text = f"{art_num} дугаар зүйл. {case['draft_article_title']}\n{case['draft_raw_text']}"
            parsed_draft = parser.parse(draft_text, case["draft_act_title"])
            draft_vecs = embedder.embed_texts([p.contextual_text for p in parsed_draft.provisions])

            candidates = store.find_candidate_overlaps(
                draft_provisions=parsed_draft.provisions,
                draft_embeddings=draft_vecs,
                draft_definitions=parsed_draft.definitions,
                threshold=threshold,
                top_k=top_k,
            )
            total_raw_candidates += len(candidates)

            filtered, _stats = reranker.rerank_and_filter(
                candidates,
                max_per_draft=1,
                min_rerank_score=min_rerank_score,
                max_total=10,
            )
            total_reranked_candidates += len(filtered)

            if not filtered:
                predicted = "NO_OVERLAP"
                violated = ""
                revision = "Өөрчлөлт оруулах шаардлагагүй."
                matched_act = ""
                matched_code = ""
                is_hallucinated = False
            else:
                top_cand = filtered[0]
                audit_res = sanitize_llm_result(heuristic_audit(top_cand), top_cand)
                predicted = audit_res.overlap_type
                violated = audit_res.violated_law_article
                revision = audit_res.suggested_draft_revision
                matched_act = top_cand.matched_act_title
                matched_code = top_cand.matched_provision_code
                is_hallucinated = _detect_hallucination(
                    predicted_type=predicted,
                    violated_law_article=violated,
                    suggested_draft_revision=revision,
                    matched_act_title=matched_act,
                    draft_raw_text=top_cand.draft_raw_text,
                    matched_raw_text=top_cand.matched_raw_text,
                    known_act_stems=known_act_stems,
                )

            if is_hallucinated:
                hallucination_count += 1

            if expected != "NO_OVERLAP":
                citation_total += 1
                if matched_act == case["expected_cited_law"]:
                    citation_correct += 1

            gap_ok = _verify_gap_checks(
                checks=list(case.get("expected_gap_checks") or []),
                predicted_type=predicted,
                matched_act_title=matched_act,
                expected_cited_law=case["expected_cited_law"],
                violated_law_article=violated,
                suggested_draft_revision=revision,
                is_hallucinated=is_hallucinated,
            )
            if gap_ok:
                gap_checks_passed += 1

            if predicted == expected:
                confusion[expected]["tp"] += 1
            else:
                confusion[expected]["fn"] += 1
                confusion[predicted]["fp"] += 1

            case_results.append(
                {
                    "id": case["id"],
                    "expected": expected,
                    "predicted": predicted,
                    "correct": predicted == expected,
                    "raw_candidates": len(candidates),
                    "reranked_candidates": len(filtered),
                    "matched_act": matched_act,
                    "matched_code": matched_code,
                    "expected_cited_law": case["expected_cited_law"],
                    "hallucinated": is_hallucinated,
                }
            )

    per_class = {cls: _compute_prf(**confusion[cls]) for cls in CLASSES}
    macro_precision = round(sum(m["precision"] for m in per_class.values()) / len(CLASSES), 4)
    macro_recall = round(sum(m["recall"] for m in per_class.values()) / len(CLASSES), 4)
    macro_f1 = round(sum(m["f1"] for m in per_class.values()) / len(CLASSES), 4)
    correct_count = sum(1 for r in case_results if r["correct"])
    accuracy = round(correct_count / len(cases), 4) if cases else 0.0
    hallucination_rate = round(hallucination_count / len(cases), 4) if cases else 0.0
    citation_accuracy = round(citation_correct / citation_total, 4) if citation_total else 1.0
    llm_call_reduction_pct = (
        round(((total_raw_candidates - total_reranked_candidates) / total_raw_candidates) * 100.0, 2)
        if total_raw_candidates > 0
        else 0.0
    )

    return {
        "total_cases": len(cases),
        "correct_cases": correct_count,
        "accuracy": accuracy,
        "overall_precision": macro_precision,
        "overall_recall": macro_recall,
        "overall_f1": macro_f1,
        "hallucination_count": hallucination_count,
        "hallucination_rate": hallucination_rate,
        "citation_accuracy": citation_accuracy,
        "gap_check_pass_rate": round(gap_checks_passed / len(cases), 4) if cases else 1.0,
        "total_raw_candidates": total_raw_candidates,
        "total_reranked_candidates": total_reranked_candidates,
        "llm_call_reduction_pct": llm_call_reduction_pct,
        "reranker_mode": reranker.active_mode,
        "per_class": per_class,
        "failures": [r for r in case_results if not r["correct"]],
    }


def main() -> None:
    report = run_benchmark()
    print("=== Mongolian Legislative Overlap Benchmark (60 Golden Cases, $0 API Cost) ===")
    print(f"Total Cases           : {report['total_cases']}")
    print(f"Correct Cases         : {report['correct_cases']} / {report['total_cases']}")
    print(f"Overall Accuracy      : {report['accuracy']:.4f}")
    print(f"Macro Precision       : {report['overall_precision']:.4f}")
    print(f"Macro Recall          : {report['overall_recall']:.4f}")
    print(f"Macro F1              : {report['overall_f1']:.4f}")
    print(f"Hallucination Rate    : {report['hallucination_rate']:.4f} ({report['hallucination_count']} cases)")
    print(f"Citation Accuracy     : {report['citation_accuracy']:.4f}")
    print(f"Gap Check Pass Rate   : {report['gap_check_pass_rate']:.4f}")
    print(
        f"LLM Call Reduction %  : {report['llm_call_reduction_pct']:.2f}% "
        f"({report['total_raw_candidates']} -> {report['total_reranked_candidates']})"
    )
    print("\nPer-Class Metrics:")
    for cls, metrics in report["per_class"].items():
        print(
            f"  {cls:20s} | P={metrics['precision']:.4f} | R={metrics['recall']:.4f} "
            f"| F1={metrics['f1']:.4f} | n={metrics['support']}"
        )
    if report["failures"]:
        print("\nMismatched Cases:")
        for fail in report["failures"]:
            print(f"  - {fail['id']}: expected={fail['expected']}, predicted={fail['predicted']} ({fail['matched_act']})")


if __name__ == "__main__":
    main()
