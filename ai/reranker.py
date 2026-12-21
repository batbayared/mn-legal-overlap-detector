"""Two-stage candidate reranker and noise filter for Mongolian legislative overlap detection."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence, TypeVar

from llm_overlap_auditor import (
    AFFIRMATIVE_WORDS,
    NEGATION_WORDS,
    STATE_ORGAN_HINTS,
    is_standard_legislative_boilerplate,
    is_valid_cross_reference,
)
from mn_legal_overlap_mvp import (
    MN_STOPWORDS,
    CandidateOverlap,
    lexical_jaccard,
    normalize_term,
    stem_mn_token,
)

T = TypeVar("T", bound=CandidateOverlap)

CROSS_ENCODER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

_CLAUSE_PREFIX_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*")
_DEF_TERM_RE = re.compile(r'["“«]([^"”»]{2,120})["”»]\s+(?:гэж|гэдэгт)\s+', re.IGNORECASE)
_DEF_BOILERPLATE_RE = re.compile(
    r"(?:дараах\s+нэр\s+томьёог\s+дор\s+дурдсан\s+утгаар\s+ойлгоно|хуулийн\s+зорилт\s+нь)",
    re.IGNORECASE,
)


@dataclass
class RerankStats:
    """Telemetry describing candidate reduction across the reranking filter."""

    input_count: int
    output_count: int
    reduction_pct: float
    mode: str = "hybrid_lexical"


def _strip_prefix(text: str) -> str:
    return _CLAUSE_PREFIX_RE.sub("", text or "").strip()


def _ordered_stems(text: str) -> list[str]:
    cleaned = _strip_prefix(text).lower()
    raw_tokens = re.findall(r"[А-ЯӨҮЁа-яөүёA-Za-z0-9]{2,}", cleaned)
    stems: list[str] = []
    for tok in raw_tokens:
        if tok in MN_STOPWORDS:
            continue
        stemmed = stem_mn_token(tok)
        if len(stemmed) >= 2 and stemmed not in MN_STOPWORDS:
            stems.append(stemmed)
    return stems


def _ngram_jaccard(stems_a: list[str], stems_b: list[str], n: int) -> float:
    if len(stems_a) < n or len(stems_b) < n:
        return 0.0
    grams_a = {tuple(stems_a[i : i + n]) for i in range(len(stems_a) - n + 1)}
    grams_b = {tuple(stems_b[i : i + n]) for i in range(len(stems_b) - n + 1)}
    if not grams_a or not grams_b:
        return 0.0
    return len(grams_a & grams_b) / len(grams_a | grams_b)


def _extract_body_numbers(text: str) -> set[str]:
    body = _strip_prefix(text).lower()
    return set(re.findall(r"\b\d+\b", body))


def _extract_defined_term(text: str) -> Optional[str]:
    match = _DEF_TERM_RE.search(text or "")
    if not match:
        return None
    norm = normalize_term(match.group(1))
    return norm if len(norm) >= 2 else None


class CandidateReranker:
    """Calibrated reranker supporting lightweight hybrid-lexical scoring and optional CrossEncoder."""

    def __init__(
        self,
        mode: Optional[str] = None,
        model_name: str = CROSS_ENCODER_MODEL_NAME,
    ) -> None:
        requested = (mode or os.getenv("RERANKER_MODE") or "auto").strip().lower()
        if requested not in ("auto", "cross_encoder", "hybrid_lexical"):
            requested = "auto"
        self.requested_mode = requested
        self.model_name = model_name
        self._cross_encoder: Any = None
        self._cross_encoder_type: Optional[str] = None
        self.active_mode = self._resolve_mode()

    def _resolve_mode(self) -> str:
        # Never eagerly load heavy transformer weights in default/auto low-RAM mode.
        if self.requested_mode == "cross_encoder":
            return "cross_encoder"
        return "hybrid_lexical"

    def _load_cross_encoder(self) -> bool:
        """Lazily load BAAI/bge-reranker-v2-m3 only when cross_encoder mode is explicitly active."""
        if self._cross_encoder is not None:
            return True
        try:
            from FlagEmbedding import FlagReranker

            self._cross_encoder = FlagReranker(self.model_name, use_fp16=False)
            self._cross_encoder_type = "flagembedding"
            return True
        except Exception:
            pass

        try:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.model_name)
            self._cross_encoder_type = "sentence_transformers"
            return True
        except Exception:
            self.active_mode = "hybrid_lexical"
            return False

    def score_hybrid_lexical(self, candidate: CandidateOverlap) -> float:
        """Compute calibrated cross-feature overlap score in [0.0, 1.0]."""
        d_raw = candidate.draft_raw_text or ""
        m_raw = candidate.matched_raw_text or ""
        d_clean = _strip_prefix(d_raw)
        m_clean = _strip_prefix(m_raw)
        d_lower = d_clean.lower()
        m_lower = m_clean.lower()

        cos_sim = float(max(0.0, min(1.0, candidate.cosine_similarity)))
        lex_sim = float(
            max(
                0.0,
                min(1.0, max(candidate.lexical_similarity, lexical_jaccard(d_clean, m_clean))),
            )
        )

        d_stems = _ordered_stems(d_raw)
        m_stems = _ordered_stems(m_raw)
        bigram_sim = _ngram_jaccard(d_stems, m_stems, 2)
        trigram_sim = _ngram_jaccard(d_stems, m_stems, 3)
        phrase_ngram = 0.65 * bigram_sim + 0.35 * trigram_sim

        # Exact statutory term match (TERM_CONFLICT signal)
        d_term = _extract_defined_term(d_raw)
        m_term = _extract_defined_term(m_raw)
        same_extracted_term = bool(d_term and m_term and d_term == m_term)
        has_term_match = bool(candidate.term_match) or same_extracted_term
        term_bonus = 0.38 if has_term_match else 0.0

        # Numeric & modality contradiction signal (NORM_CONTRADICTION)
        opposing_polarity = (
            any(w in d_lower for w in NEGATION_WORDS) and any(w in m_lower for w in AFFIRMATIVE_WORDS)
        ) or (
            any(w in m_lower for w in NEGATION_WORDS) and any(w in d_lower for w in AFFIRMATIVE_WORDS)
        )
        d_nums = _extract_body_numbers(d_raw)
        m_nums = _extract_body_numbers(m_raw)
        num_mismatch = bool(
            d_nums
            and m_nums
            and d_nums != m_nums
            and (cos_sim >= 0.48 or lex_sim >= 0.22 or phrase_ngram >= 0.08)
        )
        contradiction_bonus = 0.0
        if opposing_polarity and (cos_sim >= 0.42 or lex_sim >= 0.18):
            contradiction_bonus += 0.26
        if num_mismatch:
            contradiction_bonus += 0.22
        contradiction_bonus = min(0.32, contradiction_bonus)

        # Shared state-organ mandate signal (MANDATE_OVERLAP)
        shared_organ = any(h in d_lower and h in m_lower for h in STATE_ORGAN_HINTS)
        mandate_bonus = 0.16 if (shared_organ and (cos_sim >= 0.50 or lex_sim >= 0.20)) else 0.0

        # Penalty for proper delegating cross-references (Art. 30 compliant) & structural boilerplate
        if not has_term_match and (
            _DEF_BOILERPLATE_RE.search(d_lower)
            or is_standard_legislative_boilerplate(d_raw)
            or is_standard_legislative_boilerplate(m_raw)
        ):
            return 0.0

        penalty = 0.0
        if is_valid_cross_reference(d_raw):
            penalty += 0.38
        if not has_term_match and _DEF_BOILERPLATE_RE.search(m_lower):
            penalty += 0.50

        base = 0.48 * cos_sim + 0.27 * lex_sim + 0.25 * phrase_ngram
        graph_score = float(getattr(candidate, "graph_score", 0.0) or 0.0)
        graph_bonus = min(0.18, 0.20 * max(0.0, min(1.0, graph_score)))
        raw_score = base + term_bonus + contradiction_bonus + mandate_bonus + graph_bonus - penalty
        return round(float(max(0.0, min(1.0, raw_score))), 4)

    def score_candidates(self, candidates: Sequence[T]) -> list[tuple[T, float]]:
        """Score every candidate in [0.0, 1.0] using the configured reranker mode."""
        if not candidates:
            return []

        hybrid_scores = [self.score_hybrid_lexical(c) for c in candidates]
        if self.active_mode == "cross_encoder" and self._load_cross_encoder():
            pairs = [
                (_strip_prefix(c.draft_raw_text), _strip_prefix(c.matched_raw_text))
                for c in candidates
            ]
            try:
                if self._cross_encoder_type == "flagembedding":
                    raw_preds = self._cross_encoder.compute_score(pairs, normalize=True)
                else:
                    raw_preds = self._cross_encoder.predict(pairs)
                ce_scores = [float(max(0.0, min(1.0, s))) for s in raw_preds]
                # Blend CrossEncoder score with statutory term & contradiction signals
                blended = [
                    round(float(max(0.0, min(1.0, 0.70 * ce + 0.30 * hyb))), 4)
                    for ce, hyb in zip(ce_scores, hybrid_scores)
                ]
                return list(zip(candidates, blended))
            except Exception:
                self.active_mode = "hybrid_lexical"

        return list(zip(candidates, hybrid_scores))

    def rerank_and_filter(
        self,
        candidates: Sequence[T],
        max_per_draft: int = 1,
        min_rerank_score: float = 0.45,
        max_total: int = 30,
    ) -> tuple[list[T], RerankStats]:
        """Rerank candidates, enforce per-draft cap & score threshold, and return (filtered, stats)."""
        input_count = len(candidates)
        if input_count == 0:
            return [], RerankStats(
                input_count=0,
                output_count=0,
                reduction_pct=0.0,
                mode=self.active_mode,
            )

        scored = self.score_candidates(candidates)
        kept = [(cand, score) for cand, score in scored if score >= min_rerank_score]

        # Rank highest rerank score first (tie-break on combined_score)
        kept.sort(key=lambda item: (item[1], item[0].combined_score), reverse=True)

        per_draft_counts: dict[str, int] = {}
        filtered: list[T] = []
        cap_per_draft = max(1, int(max_per_draft))
        cap_total = max(1, int(max_total))

        for cand, _score in kept:
            draft_key = cand.draft_provision_id or cand.draft_provision_code
            count = per_draft_counts.get(draft_key, 0)
            if count >= cap_per_draft:
                continue
            per_draft_counts[draft_key] = count + 1
            filtered.append(cand)
            if len(filtered) >= cap_total:
                break

        output_count = len(filtered)
        reduction_pct = round(((input_count - output_count) / input_count) * 100.0, 2)
        return filtered, RerankStats(
            input_count=input_count,
            output_count=output_count,
            reduction_pct=reduction_pct,
            mode=self.active_mode,
        )
