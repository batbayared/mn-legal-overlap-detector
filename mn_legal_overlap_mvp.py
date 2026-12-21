"""Mongolian Legal Parser, Adaptive Embedding Engine & Vector/Lexical Storage."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import numpy as np
import psutil

EMBEDDING_DIM = 1024

POSTGRES_SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS legal_acts (
    id UUID PRIMARY KEY,
    title TEXT NOT NULL,
    act_type TEXT NOT NULL DEFAULT 'Хууль',
    source_url TEXT,
    law_id TEXT,
    adopted_date TEXT,
    is_draft BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS legal_provisions (
    id UUID PRIMARY KEY,
    act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    provision_code TEXT NOT NULL,
    hierarchy_level TEXT NOT NULL,
    chapter_title TEXT NOT NULL DEFAULT '',
    article_number TEXT NOT NULL DEFAULT '',
    article_title TEXT NOT NULL DEFAULT '',
    paragraph_number TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL,
    contextual_text TEXT NOT NULL,
    embedding vector({EMBEDDING_DIM}),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', coalesce(contextual_text, ''))) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_legal_provisions_embedding_hnsw
    ON legal_provisions USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_legal_provisions_tsv_gin
    ON legal_provisions USING gin (tsv);

CREATE TABLE IF NOT EXISTS legal_definitions (
    id UUID PRIMARY KEY,
    act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    provision_id UUID REFERENCES legal_provisions(id) ON DELETE CASCADE,
    term TEXT NOT NULL,
    normalized_term TEXT NOT NULL,
    definition_text TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_legal_definitions_norm_term
    ON legal_definitions (normalized_term);

CREATE TABLE IF NOT EXISTS kg_entities (
    id UUID PRIMARY KEY,
    act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    entity_type TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_edges (
    id UUID PRIMARY KEY,
    act_id UUID NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    source_entity_id UUID NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    target_entity_id UUID NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    provision_id UUID REFERENCES legal_provisions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS overlap_findings (
    id UUID PRIMARY KEY,
    draft_act_id UUID REFERENCES legal_acts(id) ON DELETE CASCADE,
    draft_provision_code TEXT NOT NULL,
    matched_act_id UUID REFERENCES legal_acts(id) ON DELETE SET NULL,
    matched_provision_code TEXT NOT NULL,
    cosine_similarity DOUBLE PRECISION NOT NULL,
    lexical_similarity DOUBLE PRECISION NOT NULL,
    overlap_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    violated_law_article TEXT NOT NULL DEFAULT '',
    legal_reasoning TEXT NOT NULL DEFAULT '',
    suggested_draft_revision TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

SQLITE_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS legal_acts (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    act_type TEXT NOT NULL DEFAULT 'Хууль',
    source_url TEXT,
    law_id TEXT,
    adopted_date TEXT,
    is_draft INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS legal_provisions (
    id TEXT PRIMARY KEY,
    act_id TEXT NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    provision_code TEXT NOT NULL,
    hierarchy_level TEXT NOT NULL,
    chapter_title TEXT NOT NULL DEFAULT '',
    article_number TEXT NOT NULL DEFAULT '',
    article_title TEXT NOT NULL DEFAULT '',
    paragraph_number TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL,
    contextual_text TEXT NOT NULL,
    embedding BLOB,
    tsv TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sqlite_provisions_act ON legal_provisions(act_id);
CREATE INDEX IF NOT EXISTS idx_sqlite_provisions_code ON legal_provisions(provision_code);

CREATE TABLE IF NOT EXISTS legal_definitions (
    id TEXT PRIMARY KEY,
    act_id TEXT NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    provision_id TEXT REFERENCES legal_provisions(id) ON DELETE CASCADE,
    term TEXT NOT NULL,
    normalized_term TEXT NOT NULL,
    definition_text TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sqlite_defs_norm ON legal_definitions(normalized_term);

CREATE TABLE IF NOT EXISTS kg_entities (
    id TEXT PRIMARY KEY,
    act_id TEXT NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    entity_type TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_edges (
    id TEXT PRIMARY KEY,
    act_id TEXT NOT NULL REFERENCES legal_acts(id) ON DELETE CASCADE,
    source_entity_id TEXT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    target_entity_id TEXT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    provision_id TEXT REFERENCES legal_provisions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS overlap_findings (
    id TEXT PRIMARY KEY,
    draft_act_id TEXT REFERENCES legal_acts(id) ON DELETE CASCADE,
    draft_provision_code TEXT NOT NULL,
    matched_act_id TEXT REFERENCES legal_acts(id) ON DELETE SET NULL,
    matched_provision_code TEXT NOT NULL,
    cosine_similarity REAL NOT NULL,
    lexical_similarity REAL NOT NULL,
    overlap_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    violated_law_article TEXT NOT NULL DEFAULT '',
    legal_reasoning TEXT NOT NULL DEFAULT '',
    suggested_draft_revision TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Mongolian NLP helpers (suffix-tolerant stemming & regexes)
# ---------------------------------------------------------------------------

MN_STOPWORDS = {
    "ба", "болон", "нь", "энэ", "тухайн", "дагуу", "хуулийн", "хуульд",
    "хууль", "зүйл", "хэсэг", "заалт", "мөн", "буюу", "эсхүл", "гэж",
    "тухай", "талаар", "холбогдох", "дараах", "бусад", "түүний", "уг",
    "дээр", "дор", "дурдсан", "заасан", "үед", "нь", "бол", "болно",
}

MN_SUFFIXES = (
    "уудыг", "үүдийг", "уудын", "үүдийн", "уудад", "үүдэд",
    "уудаас", "үүдээс", "чууд", "чүүд", "гийн", "ийн", "ын",
    "ны", "ний", "ийг", "ыг", "тай", "тэй", "той", "аар", "ээр",
    "оор", "өөр", "аас", "ээс", "оос", "өөс", "дугаар", "дүгээр",
    "нд", "т", "д", "г", "н", "с",
)


def stem_mn_token(token: str) -> str:
    """Lightweight suffix-tolerant stemmer for Mongolian Cyrillic words."""
    t = re.sub(r"[^а-яөүёa-z0-9]", "", token.lower())
    if len(t) <= 4:
        return t
    for suf in MN_SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def tokenize_mn(text: str) -> set[str]:
    """Return stemmed content tokens for Mongolian lexical overlap scoring."""
    raw_tokens = re.findall(r"[А-ЯӨҮЁа-яөүёA-Za-z0-9]{2,}", text.lower())
    tokens: set[str] = set()
    for tok in raw_tokens:
        if tok in MN_STOPWORDS:
            continue
        stemmed = stem_mn_token(tok)
        if len(stemmed) >= 2 and stemmed not in MN_STOPWORDS:
            tokens.add(stemmed)
    return tokens


def lexical_jaccard(text_a: str, text_b: str) -> float:
    """Compute stemmed Jaccard similarity between two Mongolian legal clauses."""
    ta = tokenize_mn(text_a)
    tb = tokenize_mn(text_b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return round(inter / union, 4) if union else 0.0


def normalize_term(term: str) -> str:
    """Normalize a statutory defined term for exact cross-law matching."""
    cleaned = re.sub(r"[\"'“”«».,;:()]", "", term.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ParsedProvision:
    id: str
    provision_code: str
    hierarchy_level: str  # "paragraph" | "clause" | "article"
    chapter_title: str
    article_number: str
    article_title: str
    paragraph_number: str
    raw_text: str
    contextual_text: str


@dataclass
class ParsedDefinition:
    id: str
    provision_id: str
    term: str
    normalized_term: str
    definition_text: str


@dataclass
class KGEntity:
    id: str
    name: str
    normalized_name: str
    entity_type: str  # "STATE_ORGAN" | "REFERENCED_LAW"


@dataclass
class KGEdge:
    id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    provision_id: Optional[str]


@dataclass
class ParsedActResult:
    title: str
    provisions: list[ParsedProvision] = field(default_factory=list)
    definitions: list[ParsedDefinition] = field(default_factory=list)
    entities: list[KGEntity] = field(default_factory=list)
    edges: list[KGEdge] = field(default_factory=list)
    amendments: list[dict[str, str]] = field(default_factory=list)


@dataclass
class CandidateOverlap:
    draft_provision_id: str
    draft_provision_code: str
    draft_raw_text: str
    draft_contextual_text: str
    draft_article_title: str
    matched_act_id: str
    matched_act_title: str
    matched_provision_id: str
    matched_provision_code: str
    matched_raw_text: str
    matched_contextual_text: str
    matched_article_title: str
    cosine_similarity: float
    lexical_similarity: float
    combined_score: float
    term_match: Optional[str] = None
    retrieval_source: str = "hybrid_vector"
    graph_score: float = 0.0
    graph_paths: list[str] = field(default_factory=list)
    shared_entities: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Mongolian Structural Legal Parser
# ---------------------------------------------------------------------------

CHAPTER_RE = re.compile(
    r"^(?:[А-ЯӨҮЁ]+(?:ДУГААР|ДҮГЭЭР)|\d+\s*(?:дүгээр|дугаар|-р)|[IVXLCDM]+)\s+БҮЛЭГ\b.*$",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(
    r"^(\d+(?:[\.^]\d+)?)\s*(?:дүгээр|дугаар|-р)\s+зүйл\.?\s*(.*)$",
    re.IGNORECASE,
)
CLAUSE_RE = re.compile(r"^(\d+\.\d+\.\d+(?:\.\d+)?)\.\s*(.+)$")
PARAGRAPH_RE = re.compile(r"^(\d+\.\d+)\.\s*(.+)$")
SINGLE_NUM_RE = re.compile(r"^(\d+)\.\s*([А-ЯӨҮЁA-Z\"“«(].+)$")
SLASH_CLAUSE_RE = re.compile(r"^(\d{1,2})/\s*(.+)$")
DEFINITION_RE = re.compile(r"[\"“«]([^\"”»]{2,120})[\"”»]\s+(?:гэж|гэдэгт)\s+(.+)", re.IGNORECASE)
DEFINITION_NOISE_RE = re.compile(
    r"(?:хуулиар\s+(?:өөрчлөлт|өөрчлөн|нэмсэн)|хүчингүй\s+болсонд)",
    re.IGNORECASE,
)
LAW_REF_RE = re.compile(
    r"([А-ЯӨҮЁ][А-ЯӨҮЁа-яөүё\s\-]{3,75}\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?)"
)

STATE_ORGAN_PATTERNS = [
    ("Улсын Их Хурал", re.compile(r"Улсын Их Хурал", re.IGNORECASE)),
    ("Засгийн газар", re.compile(r"Засгийн газар", re.IGNORECASE)),
    ("Ерөнхийлөгч", re.compile(r"Монгол Улсын Ерөнхийлөгч", re.IGNORECASE)),
    (
        "Төрийн захиргааны төв байгууллага",
        re.compile(r"төрийн захиргааны төв байгууллага", re.IGNORECASE),
    ),
    (
        "Төрийн захиргааны байгууллага",
        re.compile(r"төрийн захиргааны байгууллага", re.IGNORECASE),
    ),
    ("Засаг дарга", re.compile(r"Засаг дарга", re.IGNORECASE)),
    ("Иргэдийн Төлөөлөгчдийн Хурал", re.compile(r"Иргэдийн Төлөөлөгчдийн Хурал", re.IGNORECASE)),
]


class MongolianLegalParser:
    """Parses Бүлэг -> Зүйл -> Хэсэг -> Заалт hierarchy and extracts definitions & KG."""

    def parse(self, clean_text: str, act_title: str) -> ParsedActResult:
        lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]

        provisions: list[ParsedProvision] = []
        definitions: list[ParsedDefinition] = []
        entities_by_norm: dict[str, KGEntity] = {}
        edges: list[KGEdge] = []

        current_chapter = ""
        expect_chapter_subtitle = False
        current_article_num = ""
        current_article_title = ""
        current_paragraph_num = ""
        current_paragraph_text = ""

        # Buffer to keep appending continuation lines to the last created provision
        last_prov: Optional[ParsedProvision] = None

        def get_or_create_entity(name: str, entity_type: str) -> KGEntity:
            norm = normalize_term(name)
            if norm not in entities_by_norm:
                entities_by_norm[norm] = KGEntity(
                    id=str(uuid.uuid4()),
                    name=name.strip(),
                    normalized_name=norm,
                    entity_type=entity_type,
                )
            return entities_by_norm[norm]

        act_entity = get_or_create_entity(act_title, "LEGISLATIVE_ACT")

        def build_context(
            chap: str,
            art_num: str,
            art_title: str,
            para_num: str,
            para_text: str,
            raw: str,
            level: str,
        ) -> str:
            prefixes = [f"[Хууль: {act_title}]"]
            if chap:
                prefixes.append(f"[Бүлэг: {chap}]")
            if art_num:
                art_label = f"{art_num}-р зүйл"
                if art_title:
                    art_label += f": {art_title}"
                prefixes.append(f"[{art_label}]")
            if level == "clause" and para_num and para_text:
                prefixes.append(f"[Хэсэг {para_num}: {para_text[:180]}]")
            return " ".join(prefixes) + " " + raw

        for line in lines:
            if CHAPTER_RE.match(line):
                current_chapter = line
                expect_chapter_subtitle = True
                last_prov = None
                continue

            if expect_chapter_subtitle:
                expect_chapter_subtitle = False
                if not ARTICLE_RE.match(line) and not PARAGRAPH_RE.match(line) and not CLAUSE_RE.match(line):
                    current_chapter = f"{current_chapter} — {line}"
                    continue

            art_match = ARTICLE_RE.match(line)
            if art_match:
                current_article_num = art_match.group(1).strip()
                rest = art_match.group(2).strip()
                # If the article line itself carries the full norm (single-paragraph article)
                if len(rest) > 120 and "." in rest:
                    current_article_title = rest.split(".")[0][:80]
                    prov = ParsedProvision(
                        id=str(uuid.uuid4()),
                        provision_code=f"{current_article_num}.0",
                        hierarchy_level="article",
                        chapter_title=current_chapter,
                        article_number=current_article_num,
                        article_title=current_article_title,
                        paragraph_number="",
                        raw_text=line,
                        contextual_text=build_context(
                            current_chapter, current_article_num, current_article_title, "", "", line, "article"
                        ),
                    )
                    provisions.append(prov)
                    last_prov = prov
                else:
                    current_article_title = rest.rstrip(".")
                    last_prov = None
                current_paragraph_num = ""
                current_paragraph_text = ""
                continue

            clause_match = CLAUSE_RE.match(line)
            if clause_match:
                code = clause_match.group(1).strip()
                body = clause_match.group(2).strip()
                if len(re.findall(r"[А-ЯӨҮЁа-яөүё]", body)) < 2:
                    continue
                art_from_code = code.split(".")[0]
                if not current_article_num:
                    current_article_num = art_from_code
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="clause",
                    chapter_title=current_chapter,
                    article_number=current_article_num or art_from_code,
                    article_title=current_article_title,
                    paragraph_number=current_paragraph_num,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num or art_from_code,
                        current_article_title,
                        current_paragraph_num,
                        current_paragraph_text,
                        line,
                        "clause",
                    ),
                )
                provisions.append(prov)
                last_prov = prov
                continue

            slash_match = SLASH_CLAUSE_RE.match(line)
            if slash_match and (current_paragraph_num or current_article_num):
                sub_num = slash_match.group(1).strip()
                body = slash_match.group(2).strip()
                if len(re.findall(r"[А-ЯӨҮЁа-яөүё]", body)) >= 2:
                    parent_code = current_paragraph_num or current_article_num
                    code = f"{parent_code}.{sub_num}"
                    prov = ParsedProvision(
                        id=str(uuid.uuid4()),
                        provision_code=code,
                        hierarchy_level="clause",
                        chapter_title=current_chapter,
                        article_number=current_article_num or parent_code.split(".")[0],
                        article_title=current_article_title,
                        paragraph_number=current_paragraph_num,
                        raw_text=line,
                        contextual_text=build_context(
                            current_chapter,
                            current_article_num or parent_code.split(".")[0],
                            current_article_title,
                            current_paragraph_num,
                            current_paragraph_text,
                            line,
                            "clause",
                        ),
                    )
                    provisions.append(prov)
                    last_prov = prov
                continue

            para_match = PARAGRAPH_RE.match(line)
            if para_match:
                raw_code = para_match.group(1).strip()
                body = para_match.group(2).strip()
                # Modern dotted-article laws (e.g. 1.3 дугаар зүйл -> 4.1. subclause)
                if "." in current_article_num:
                    code = f"{current_article_num}.{raw_code}"
                    level = "clause"
                    para_num = current_paragraph_num
                    para_txt = current_paragraph_text
                else:
                    art_from_code = raw_code.split(".")[0]
                    if not current_article_num:
                        current_article_num = art_from_code
                    code = raw_code
                    level = "paragraph"
                    current_paragraph_num = code
                    current_paragraph_text = body
                    para_num = code
                    para_txt = body
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level=level,
                    chapter_title=current_chapter,
                    article_number=current_article_num,
                    article_title=current_article_title,
                    paragraph_number=para_num,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num,
                        current_article_title,
                        para_num,
                        para_txt,
                        line,
                        level,
                    ),
                )
                provisions.append(prov)
                last_prov = prov
                continue

            single_match = SINGLE_NUM_RE.match(line)
            if single_match and current_article_num:
                sub_num = single_match.group(1).strip()
                body = single_match.group(2).strip()
                code = f"{current_article_num}.{sub_num}"
                current_paragraph_num = code
                current_paragraph_text = body
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="paragraph",
                    chapter_title=current_chapter,
                    article_number=current_article_num,
                    article_title=current_article_title,
                    paragraph_number=code,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num,
                        current_article_title,
                        code,
                        body,
                        line,
                        "paragraph",
                    ),
                )
                provisions.append(prov)
                last_prov = prov
                continue

            # Continuation line or unnumbered first paragraph right after an article title
            if last_prov is not None:
                last_prov.raw_text = f"{last_prov.raw_text} {line}".strip()
                last_prov.contextual_text = f"{last_prov.contextual_text} {line}".strip()
                if last_prov.hierarchy_level == "paragraph":
                    current_paragraph_text = f"{current_paragraph_text} {line}".strip()
            elif current_article_num and len(line) >= 20:
                code = f"{current_article_num}.1"
                current_paragraph_num = code
                current_paragraph_text = line
                prov = ParsedProvision(
                    id=str(uuid.uuid4()),
                    provision_code=code,
                    hierarchy_level="paragraph",
                    chapter_title=current_chapter,
                    article_number=current_article_num,
                    article_title=current_article_title,
                    paragraph_number=code,
                    raw_text=line,
                    contextual_text=build_context(
                        current_chapter,
                        current_article_num,
                        current_article_title,
                        code,
                        line,
                        line,
                        "paragraph",
                    ),
                )
                provisions.append(prov)
                last_prov = prov

        extract_organs_fn: Optional[Callable[[str], list[str]]] = None
        try:
            from ai.kg_analyzer import extract_organs_from_text

            extract_organs_fn = extract_organs_from_text
        except Exception:
            extract_organs_fn = None

        # Post-pass: extract statutory definitions & KG entities/edges
        for prov in provisions:
            def_match = DEFINITION_RE.search(prov.raw_text)
            if def_match:
                term = def_match.group(1).strip()
                def_text = def_match.group(2).strip()
                norm_term = normalize_term(term)
                if len(norm_term) >= 2 and not DEFINITION_NOISE_RE.search(def_text[:120]):
                    definitions.append(
                        ParsedDefinition(
                            id=str(uuid.uuid4()),
                            provision_id=prov.id,
                            term=term,
                            normalized_term=norm_term,
                            definition_text=def_text,
                        )
                    )

            matched_organs = (
                extract_organs_fn(prov.raw_text)
                if extract_organs_fn is not None
                else [name for name, pat in STATE_ORGAN_PATTERNS if pat.search(prov.raw_text)]
            )
            for organ_name in matched_organs:
                ent = get_or_create_entity(organ_name, "STATE_ORGAN")
                edges.append(
                    KGEdge(
                        id=str(uuid.uuid4()),
                        source_entity_id=act_entity.id,
                        target_entity_id=ent.id,
                        relation_type="ASSIGNS_MANDATE_TO",
                        provision_id=prov.id,
                    )
                )

            for ref_match in LAW_REF_RE.findall(prov.raw_text):
                ref_name = re.sub(r"\s+", " ", ref_match).strip()
                ref_name = re.sub(r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$", " тухай хууль", ref_name)
                if normalize_term(ref_name) != normalize_term(act_title):
                    ref_ent = get_or_create_entity(ref_name, "REFERENCED_LAW")
                    edges.append(
                        KGEdge(
                            id=str(uuid.uuid4()),
                            source_entity_id=act_entity.id,
                            target_entity_id=ref_ent.id,
                            relation_type="REFERENCES_LAW",
                            provision_id=prov.id,
                        )
                    )

        return ParsedActResult(
            title=act_title,
            provisions=provisions,
            definitions=definitions,
            entities=list(entities_by_norm.values()),
            edges=edges,
        )


# ---------------------------------------------------------------------------
# Adaptive Dual-Mode Embedding Provider (OpenRouter API + Local BAAI/bge-m3)
# ---------------------------------------------------------------------------


class AdaptiveEmbeddingProvider:
    """Adaptive 1024D embedding engine supporting OpenRouter API (low RAM) and local BAAI/bge-m3."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.requested_provider = (provider or os.getenv("EMBEDDING_PROVIDER") or "auto").lower()
        self.api_key = api_key if api_key is not None else (os.getenv("OPENROUTER_API_KEY") or "").strip()
        self.base_url = (base_url or os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        self.model: str = model or os.getenv("EMBEDDING_MODEL") or "baai/bge-m3"
        self.fallback_model: str = (
            fallback_model or os.getenv("EMBEDDING_FALLBACK_MODEL") or "openai/text-embedding-3-small"
        )
        self._local_model: Any = None
        self.active_mode, self.active_model = self._resolve_mode()

    @staticmethod
    def available_ram_gb() -> float:
        return round(psutil.virtual_memory().available / (1024 ** 3), 2)

    def _resolve_mode(self) -> tuple[str, str]:
        if self.requested_provider == "mock":
            return "mock", "deterministic-ngram-1024"
        if self.requested_provider in ("openrouter", "api"):
            if not self.api_key:
                return "mock", "deterministic-ngram-1024"
            return "openrouter", self.model
        if self.requested_provider == "local":
            return "local", os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-m3")

        # auto mode: prefer OpenRouter API if key is set and RAM < 6 GB (or default low-RAM macOS)
        free_gb = self.available_ram_gb()
        if self.api_key and (free_gb < 6.0 or os.getenv("PREFER_API_EMBEDDINGS", "true").lower() == "true"):
            return "openrouter", self.model
        if self.api_key:
            return "openrouter", self.model
        return "mock", "deterministic-ngram-1024"

    def _embed_mock(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for idx, text in enumerate(texts):
            norm_text = re.sub(r"\s+", " ", text.lower()).strip()
            # Character 3-grams + word stems give semantic-like cosine behavior for unit tests
            grams = [norm_text[i : i + 3] for i in range(max(1, len(norm_text) - 2))]
            grams.extend(tokenize_mn(norm_text))
            for g in grams:
                digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vecs[idx, bucket] += sign
        return self._l2_normalize(vecs)

    def _embed_openrouter(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        all_vecs: list[list[float]] = []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=60.0) as client:
            for start in range(0, len(texts), batch_size):
                chunk = [t[:8000] if t else " " for t in texts[start : start + batch_size]]
                used_model = self.active_model
                payload: dict[str, Any] = {"model": used_model, "input": chunk}
                if "text-embedding-3" in used_model:
                    payload["dimensions"] = EMBEDDING_DIM

                resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
                if resp.status_code >= 400 and self.fallback_model and self.fallback_model != used_model:
                    fallback_payload: dict[str, Any] = {"model": self.fallback_model, "input": chunk}
                    if "text-embedding-3" in self.fallback_model:
                        fallback_payload["dimensions"] = EMBEDDING_DIM
                    resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=fallback_payload)
                    self.active_model = self.fallback_model
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda item: item["index"])
                for item in data:
                    vec = item["embedding"]
                    if len(vec) != EMBEDDING_DIM:
                        arr = np.zeros(EMBEDDING_DIM, dtype=np.float32)
                        n = min(len(vec), EMBEDDING_DIM)
                        arr[:n] = vec[:n]
                        all_vecs.append(arr.tolist())
                    else:
                        all_vecs.append(vec)
        return self._l2_normalize(np.asarray(all_vecs, dtype=np.float32))

    def _embed_local(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer

            model_name = self.active_model
            try:
                self._local_model = SentenceTransformer(model_name)
            except Exception:
                fallback = "intfloat/multilingual-e5-small"
                self._local_model = SentenceTransformer(fallback)
                self.active_model = fallback

        arr = self._local_model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        if arr.shape[1] != EMBEDDING_DIM:
            padded = np.zeros((arr.shape[0], EMBEDDING_DIM), dtype=np.float32)
            n = min(arr.shape[1], EMBEDDING_DIM)
            padded[:, :n] = arr[:, :n]
            return self._l2_normalize(padded)
        return arr

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (mat / norms).astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized (N, 1024) float32 embeddings."""
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        if self.active_mode == "openrouter":
            return self._embed_openrouter(texts)
        if self.active_mode == "local":
            return self._embed_local(texts)
        return self._embed_mock(texts)


# ---------------------------------------------------------------------------
# Dual Storage Layer (PostgreSQL/pgvector + SQLite/NumPy fallback)
# ---------------------------------------------------------------------------


class SQLiteLegalStore:
    """SQLite + NumPy cosine similarity store mirroring the full 6-table pgvector schema."""

    backend_name = "sqlite_numpy_cosine"

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._audit_runs: dict[str, dict[str, Any]] = {}
        self._revoked_tokens: dict[str, str] = {}
        self._users: dict[str, dict[str, Any]] = {}
        self._finding_reviews: dict[str, dict[str, Any]] = {}

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SQLITE_SCHEMA_SQL)
            conn.commit()

    def stats(self) -> dict[str, int]:
        self.init_schema()
        with self._connect() as conn:
            acts = conn.execute("SELECT COUNT(*) FROM legal_acts WHERE is_draft = 0").fetchone()[0]
            provs = conn.execute(
                "SELECT COUNT(*) FROM legal_provisions p JOIN legal_acts a ON p.act_id = a.id WHERE a.is_draft = 0"
            ).fetchone()[0]
            defs = conn.execute(
                "SELECT COUNT(*) FROM legal_definitions d JOIN legal_acts a ON d.act_id = a.id WHERE a.is_draft = 0"
            ).fetchone()[0]
            entities = conn.execute("SELECT COUNT(*) FROM kg_entities").fetchone()[0]
            findings = conn.execute("SELECT COUNT(*) FROM overlap_findings").fetchone()[0]
        return {
            "active_acts": acts,
            "active_provisions": provs,
            "active_definitions": defs,
            "kg_entities": entities,
            "saved_findings": findings,
        }

    def list_acts(self, include_drafts: bool = False) -> list[dict[str, Any]]:
        self.init_schema()
        where_clause = "" if include_drafts else "WHERE a.is_draft = 0"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.id, a.title, a.act_type, a.source_url, a.law_id, a.adopted_date,
                       a.is_draft, a.created_at,
                       (SELECT COUNT(*) FROM legal_provisions p WHERE p.act_id = a.id) AS provision_count,
                       (SELECT COUNT(*) FROM legal_definitions d WHERE d.act_id = a.id) AS definition_count
                FROM legal_acts a
                {where_clause}
                ORDER BY a.is_draft ASC, a.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def list_kg_graph_for_active_acts(self) -> list[dict[str, Any]]:
        """Return active non-draft acts with persisted KG entities and edges."""
        self.init_schema()
        with self._connect() as conn:
            act_rows = conn.execute(
                """
                SELECT id, title, source_url, law_id
                FROM legal_acts
                WHERE is_draft = 0
                ORDER BY created_at DESC
                """
            ).fetchall()
            if not act_rows:
                return []
            ent_rows = conn.execute("SELECT id, act_id, name, normalized_name, entity_type FROM kg_entities").fetchall()
            edge_rows = conn.execute(
                """
                SELECT e.act_id, e.source_entity_id, e.target_entity_id, e.relation_type, e.provision_id,
                       se.name AS source_name, te.name AS target_name,
                       p.provision_code, p.raw_text AS provision_text
                FROM kg_edges e
                LEFT JOIN kg_entities se ON e.source_entity_id = se.id
                LEFT JOIN kg_entities te ON e.target_entity_id = te.id
                LEFT JOIN legal_provisions p ON e.provision_id = p.id
                """
            ).fetchall()
        ents_by_act: dict[str, list[dict[str, Any]]] = {}
        for er in ent_rows:
            ents_by_act.setdefault(er["act_id"], []).append(dict(er))
        edges_by_act: dict[str, list[dict[str, Any]]] = {}
        for ed in edge_rows:
            edges_by_act.setdefault(ed["act_id"], []).append(dict(ed))
        results: list[dict[str, Any]] = []
        for act in act_rows:
            aid = act["id"]
            results.append(
                {
                    "id": aid,
                    "title": act["title"],
                    "source_url": act["source_url"],
                    "law_id": act["law_id"],
                    "is_draft": False,
                    "entities": ents_by_act.get(aid, []),
                    "edges": edges_by_act.get(aid, []),
                }
            )
        return results

    def save_audit_run(
        self,
        audit_id: str,
        draft_title: str,
        report_json: dict[str, Any],
        summary_json: dict[str, Any],
        total_provisions: int,
        source_format: str = "docx",
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        retention_days: int = 90,
    ) -> str:
        now = datetime.now(timezone.utc)
        rec = {
            "audit_id": audit_id,
            "user_id": user_id,
            "username": username,
            "draft_title": draft_title,
            "filename": report_json.get("filename", ""),
            "source_format": source_format,
            "total_provisions": int(total_provisions),
            "summary": summary_json,
            "report_json": report_json,
            "created_at": now.isoformat(),
        }
        self._audit_runs[audit_id] = rec
        return audit_id

    def list_audit_runs(
        self,
        user_id: Optional[str] = None,
        is_admin: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        rows = list(self._audit_runs.values())
        if not is_admin and user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        rows.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        return [
            {
                "audit_id": r["audit_id"],
                "user_id": r["user_id"],
                "username": r["username"],
                "draft_title": r["draft_title"],
                "filename": r["filename"],
                "summary": r["summary"],
                "created_at": r["created_at"],
            }
            for r in rows[:limit]
        ]

    def get_audit_run(self, audit_id: str) -> Optional[dict[str, Any]]:
        return self._audit_runs.get(audit_id)

    def delete_audit_run(self, audit_id: str, user_id: Optional[str] = None, is_admin: bool = False) -> bool:
        rec = self._audit_runs.get(audit_id)
        if rec is None:
            return False
        if not is_admin and user_id is not None and rec.get("user_id") != user_id:
            return False
        del self._audit_runs[audit_id]
        return True

    def count_user_audits_today(self, user_id: str) -> int:
        today = datetime.now(timezone.utc).date().isoformat()
        return sum(
            1
            for r in self._audit_runs.values()
            if r.get("user_id") == user_id and str(r.get("created_at", "")).startswith(today)
        )

    def update_finding_review(
        self,
        finding_id: str,
        review_status: str,
        review_note: str = "",
    ) -> Optional[dict[str, Any]]:
        rec = {
            "id": finding_id,
            "review_status": review_status,
            "review_note": review_note,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._finding_reviews[finding_id] = rec
        return rec

    def revoke_token(self, jti: str, user_id: Optional[str], expires_at: datetime) -> None:
        self._revoked_tokens[jti] = expires_at.isoformat()

    def is_token_revoked(self, jti: str) -> bool:
        return jti in self._revoked_tokens

    def upsert_user(
        self,
        username: str,
        hashed_password: str,
        role: str = "reader",
        email: Optional[str] = None,
        daily_quota: int = 50,
        is_active: bool = True,
    ) -> dict[str, Any]:
        norm_role = "reader" if role == "viewer" else role
        existing = self._users.get(username)
        uid = existing["id"] if existing else str(uuid.uuid4())
        user_rec = {
            "id": uid,
            "username": username,
            "email": email,
            "hashed_password": hashed_password,
            "role": norm_role,
            "daily_quota": int(daily_quota),
            "is_active": bool(is_active),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._users[username] = user_rec
        return {k: v for k, v in user_rec.items() if k != "hashed_password"}

    def get_user_by_username(self, username: str) -> Optional[dict[str, Any]]:
        return self._users.get(username)

    def list_users(self) -> list[dict[str, Any]]:
        return [{k: v for k, v in u.items() if k != "hashed_password"} for u in self._users.values()]

    def get_user_by_id(self, user_id: str) -> Optional[dict[str, Any]]:
        for u in self._users.values():
            if u["id"] == user_id:
                return {k: v for k, v in u.items() if k != "hashed_password"}
        return None

    def update_user(
        self,
        user_id: str,
        role: Optional[str] = None,
        is_active: Optional[bool] = None,
        daily_quota: Optional[int] = None,
        hashed_password: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        for u in self._users.values():
            if u["id"] == user_id:
                if role is not None:
                    u["role"] = "reader" if role == "viewer" else role
                if is_active is not None:
                    u["is_active"] = bool(is_active)
                if daily_quota is not None:
                    u["daily_quota"] = int(daily_quota)
                if hashed_password is not None:
                    u["hashed_password"] = hashed_password
                return {k: v for k, v in u.items() if k != "hashed_password"}
        return None

    def upsert_act(
        self,
        parsed: ParsedActResult,
        embeddings: np.ndarray,
        act_type: str = "Хууль",
        source_url: str = "",
        law_id: Optional[str] = None,
        adopted_date: Optional[str] = None,
        is_draft: bool = False,
    ) -> str:
        self.init_schema()
        now_iso = datetime.now(timezone.utc).isoformat()
        act_id = str(uuid.uuid4())

        with self._connect() as conn:
            # Replace prior active act with the same law_id or title to keep ingestion idempotent
            if not is_draft:
                if law_id:
                    conn.execute("DELETE FROM legal_acts WHERE law_id = ? AND is_draft = 0", (law_id,))
                conn.execute("DELETE FROM legal_acts WHERE title = ? AND is_draft = 0", (parsed.title,))

            conn.execute(
                """
                INSERT INTO legal_acts (id, title, act_type, source_url, law_id, adopted_date, is_draft, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (act_id, parsed.title, act_type, source_url, law_id, adopted_date, 1 if is_draft else 0, now_iso),
            )

            for i, prov in enumerate(parsed.provisions):
                vec_blob = embeddings[i].astype(np.float32).tobytes() if i < len(embeddings) else None
                conn.execute(
                    """
                    INSERT INTO legal_provisions (
                        id, act_id, provision_code, hierarchy_level, chapter_title,
                        article_number, article_title, paragraph_number, raw_text,
                        contextual_text, embedding, tsv, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prov.id,
                        act_id,
                        prov.provision_code,
                        prov.hierarchy_level,
                        prov.chapter_title,
                        prov.article_number,
                        prov.article_title,
                        prov.paragraph_number,
                        prov.raw_text,
                        prov.contextual_text,
                        vec_blob,
                        " ".join(sorted(tokenize_mn(prov.contextual_text))),
                        now_iso,
                    ),
                )

            for d in parsed.definitions:
                conn.execute(
                    """
                    INSERT INTO legal_definitions (id, act_id, provision_id, term, normalized_term, definition_text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (d.id, act_id, d.provision_id, d.term, d.normalized_term, d.definition_text),
                )

            for ent in parsed.entities:
                conn.execute(
                    "INSERT INTO kg_entities (id, act_id, name, normalized_name, entity_type) VALUES (?, ?, ?, ?, ?)",
                    (ent.id, act_id, ent.name, ent.normalized_name, ent.entity_type),
                )

            for edge in parsed.edges:
                conn.execute(
                    """
                    INSERT INTO kg_edges (id, act_id, source_entity_id, target_entity_id, relation_type, provision_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (edge.id, act_id, edge.source_entity_id, edge.target_entity_id, edge.relation_type, edge.provision_id),
                )
            conn.commit()
        return act_id

    def save_findings(self, draft_act_id: str, findings: list[dict[str, Any]]) -> None:
        self.init_schema()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for f in findings:
                conn.execute(
                    """
                    INSERT INTO overlap_findings (
                        id, draft_act_id, draft_provision_code, matched_act_id,
                        matched_provision_code, cosine_similarity, lexical_similarity,
                        overlap_type, severity, confidence, violated_law_article,
                        legal_reasoning, suggested_draft_revision, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        draft_act_id,
                        f.get("draft_provision_code", ""),
                        f.get("matched_act_id"),
                        f.get("matched_provision_code", ""),
                        float(f.get("cosine_similarity", 0.0)),
                        float(f.get("lexical_similarity", 0.0)),
                        f.get("overlap_type", "NO_OVERLAP"),
                        f.get("severity", "NONE"),
                        float(f.get("confidence", 0.0)),
                        f.get("violated_law_article", ""),
                        f.get("legal_reasoning", ""),
                        f.get("suggested_draft_revision", ""),
                        now_iso,
                    ),
                )
            conn.commit()

    def find_candidate_overlaps(
        self,
        draft_provisions: list[ParsedProvision],
        draft_embeddings: np.ndarray,
        draft_definitions: list[ParsedDefinition],
        threshold: float = 0.62,
        top_k: int = 3,
        exclude_law_id: Optional[str] = None,
    ) -> list[CandidateOverlap]:
        """Retrieve candidate overlapping active provisions using cosine + lexical + term matching."""
        self.init_schema()
        with self._connect() as conn:
            if exclude_law_id:
                rows = conn.execute(
                    """
                    SELECT p.id, p.act_id, a.title AS act_title, p.provision_code,
                           p.article_title, p.raw_text, p.contextual_text, p.embedding
                    FROM legal_provisions p
                    JOIN legal_acts a ON p.act_id = a.id
                    WHERE a.is_draft = 0 AND p.embedding IS NOT NULL AND (a.law_id IS NULL OR a.law_id != ?)
                    """,
                    (exclude_law_id,),
                ).fetchall()
                def_rows = conn.execute(
                    """
                    SELECT d.provision_id, d.term, d.normalized_term
                    FROM legal_definitions d
                    JOIN legal_acts a ON d.act_id = a.id
                    WHERE a.is_draft = 0 AND (a.law_id IS NULL OR a.law_id != ?)
                    """,
                    (exclude_law_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT p.id, p.act_id, a.title AS act_title, p.provision_code,
                           p.article_title, p.raw_text, p.contextual_text, p.embedding
                    FROM legal_provisions p
                    JOIN legal_acts a ON p.act_id = a.id
                    WHERE a.is_draft = 0 AND p.embedding IS NOT NULL
                    """
                ).fetchall()

                def_rows = conn.execute(
                    """
                    SELECT d.provision_id, d.term, d.normalized_term
                    FROM legal_definitions d
                    JOIN legal_acts a ON d.act_id = a.id
                    WHERE a.is_draft = 0
                    """
                ).fetchall()

        if not rows:
            return []

        active_vecs = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(active_vecs, axis=1, keepdims=True)
        active_vecs = (active_vecs / np.where(norms == 0.0, 1.0, norms)).astype(np.float32)

        active_by_prov_id = {r["id"]: r for r in rows}
        active_defs_by_norm: dict[str, list[sqlite3.Row]] = {}
        for dr in def_rows:
            active_defs_by_norm.setdefault(dr["normalized_term"], []).append(dr)

        draft_def_by_prov: dict[str, ParsedDefinition] = {d.provision_id: d for d in draft_definitions}

        # Precompute cosine matrix: (N_draft, N_active)
        cos_matrix = draft_embeddings @ active_vecs.T

        candidates: list[CandidateOverlap] = []
        seen_pairs: set[tuple[str, str]] = set()

        for d_idx, d_prov in enumerate(draft_provisions):
            sims = cos_matrix[d_idx]
            ranked_indices = np.argsort(sims)[::-1]

            # 1. Exact statutory term match recall guarantee (TERM_CONFLICT)
            d_def = draft_def_by_prov.get(d_prov.id)
            if d_def and d_def.normalized_term in active_defs_by_norm:
                for active_def in active_defs_by_norm[d_def.normalized_term]:
                    a_row = active_by_prov_id.get(active_def["provision_id"])
                    if not a_row:
                        continue
                    pair_key = (d_prov.id, a_row["id"])
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    a_idx = next(i for i, r in enumerate(rows) if r["id"] == a_row["id"])
                    cos_val = float(max(0.0, min(1.0, sims[a_idx])))
                    lex_val = lexical_jaccard(d_prov.raw_text, a_row["raw_text"])
                    candidates.append(
                        CandidateOverlap(
                            draft_provision_id=d_prov.id,
                            draft_provision_code=d_prov.provision_code,
                            draft_raw_text=d_prov.raw_text,
                            draft_contextual_text=d_prov.contextual_text,
                            draft_article_title=d_prov.article_title,
                            matched_act_id=a_row["act_id"],
                            matched_act_title=a_row["act_title"],
                            matched_provision_id=a_row["id"],
                            matched_provision_code=a_row["provision_code"],
                            matched_raw_text=a_row["raw_text"],
                            matched_contextual_text=a_row["contextual_text"],
                            matched_article_title=a_row["article_title"],
                            cosine_similarity=round(cos_val, 4),
                            lexical_similarity=lex_val,
                            combined_score=round(max(cos_val, 0.85), 4),
                            term_match=d_def.term,
                        )
                    )

            # 2. Vector + lexical top-k candidates
            added_for_prov = 0
            for a_idx in ranked_indices[: max(top_k * 4, 12)]:
                cos_val = float(sims[a_idx])
                a_row = rows[a_idx]
                lex_val = lexical_jaccard(d_prov.raw_text, a_row["raw_text"])
                combined = round(0.82 * cos_val + 0.18 * lex_val, 4)

                # Allow slightly lower cosine if strong lexical stem match exists
                effective_score = max(cos_val, combined)
                if effective_score < threshold and not (cos_val >= threshold - 0.06 and lex_val >= 0.30):
                    continue

                pair_key = (d_prov.id, a_row["id"])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                candidates.append(
                    CandidateOverlap(
                        draft_provision_id=d_prov.id,
                        draft_provision_code=d_prov.provision_code,
                        draft_raw_text=d_prov.raw_text,
                        draft_contextual_text=d_prov.contextual_text,
                        draft_article_title=d_prov.article_title,
                        matched_act_id=a_row["act_id"],
                        matched_act_title=a_row["act_title"],
                        matched_provision_id=a_row["id"],
                        matched_provision_code=a_row["provision_code"],
                        matched_raw_text=a_row["raw_text"],
                        matched_contextual_text=a_row["contextual_text"],
                        matched_article_title=a_row["article_title"],
                        cosine_similarity=round(cos_val, 4),
                        lexical_similarity=lex_val,
                        combined_score=round(max(cos_val, combined), 4),
                        term_match=None,
                    )
                )
                added_for_prov += 1
                if added_for_prov >= top_k:
                    break

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        return candidates


class PostgresLegalStore:
    """PostgreSQL 16 + pgvector HNSW + tsvector GIN legislative store."""

    backend_name = "postgresql_pgvector"

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        import psycopg  # noqa: F401
        from pgvector.psycopg import register_vector  # noqa: F401

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_SCHEMA_SQL)
            conn.commit()

    def stats(self) -> dict[str, int]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM legal_acts WHERE is_draft = FALSE")
            acts = cur.fetchone()[0]
            cur.execute(
                "SELECT COUNT(*) FROM legal_provisions p JOIN legal_acts a ON p.act_id = a.id WHERE a.is_draft = FALSE"
            )
            provs = cur.fetchone()[0]
            cur.execute(
                "SELECT COUNT(*) FROM legal_definitions d JOIN legal_acts a ON d.act_id = a.id WHERE a.is_draft = FALSE"
            )
            defs = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM kg_entities")
            entities = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM overlap_findings")
            findings = cur.fetchone()[0]
        return {
            "active_acts": acts,
            "active_provisions": provs,
            "active_definitions": defs,
            "kg_entities": entities,
            "saved_findings": findings,
        }

    def list_acts(self) -> list[dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT a.id::text, a.title, a.act_type, a.source_url, a.law_id, a.adopted_date,
                       a.is_draft, a.created_at::text,
                       (SELECT COUNT(*) FROM legal_provisions p WHERE p.act_id = a.id) AS provision_count,
                       (SELECT COUNT(*) FROM legal_definitions d WHERE d.act_id = a.id) AS definition_count
                FROM legal_acts a
                ORDER BY a.is_draft ASC, a.created_at DESC
                """
            )
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def upsert_act(
        self,
        parsed: ParsedActResult,
        embeddings: np.ndarray,
        act_type: str = "Хууль",
        source_url: str = "",
        law_id: Optional[str] = None,
        adopted_date: Optional[str] = None,
        is_draft: bool = False,
    ) -> str:
        act_id = str(uuid.uuid4())
        with self._connect() as conn, conn.cursor() as cur:
            if not is_draft:
                if law_id:
                    cur.execute("DELETE FROM legal_acts WHERE law_id = %s AND is_draft = FALSE", (law_id,))
                cur.execute("DELETE FROM legal_acts WHERE title = %s AND is_draft = FALSE", (parsed.title,))

            cur.execute(
                """
                INSERT INTO legal_acts (id, title, act_type, source_url, law_id, adopted_date, is_draft)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (act_id, parsed.title, act_type, source_url, law_id, adopted_date, is_draft),
            )
            for i, prov in enumerate(parsed.provisions):
                vec = embeddings[i].tolist() if i < len(embeddings) else None
                cur.execute(
                    """
                    INSERT INTO legal_provisions (
                        id, act_id, provision_code, hierarchy_level, chapter_title,
                        article_number, article_title, paragraph_number, raw_text,
                        contextual_text, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        prov.id,
                        act_id,
                        prov.provision_code,
                        prov.hierarchy_level,
                        prov.chapter_title,
                        prov.article_number,
                        prov.article_title,
                        prov.paragraph_number,
                        prov.raw_text,
                        prov.contextual_text,
                        vec,
                    ),
                )
            for d in parsed.definitions:
                cur.execute(
                    """
                    INSERT INTO legal_definitions (id, act_id, provision_id, term, normalized_term, definition_text)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (d.id, act_id, d.provision_id, d.term, d.normalized_term, d.definition_text),
                )
            for ent in parsed.entities:
                cur.execute(
                    "INSERT INTO kg_entities (id, act_id, name, normalized_name, entity_type) VALUES (%s, %s, %s, %s, %s)",
                    (ent.id, act_id, ent.name, ent.normalized_name, ent.entity_type),
                )
            for edge in parsed.edges:
                cur.execute(
                    """
                    INSERT INTO kg_edges (id, act_id, source_entity_id, target_entity_id, relation_type, provision_id)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (edge.id, act_id, edge.source_entity_id, edge.target_entity_id, edge.relation_type, edge.provision_id),
                )
            conn.commit()
        return act_id

    def save_findings(self, draft_act_id: str, findings: list[dict[str, Any]]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            for f in findings:
                cur.execute(
                    """
                    INSERT INTO overlap_findings (
                        id, draft_act_id, draft_provision_code, matched_act_id,
                        matched_provision_code, cosine_similarity, lexical_similarity,
                        overlap_type, severity, confidence, violated_law_article,
                        legal_reasoning, suggested_draft_revision
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(uuid.uuid4()),
                        draft_act_id,
                        f.get("draft_provision_code", ""),
                        f.get("matched_act_id"),
                        f.get("matched_provision_code", ""),
                        float(f.get("cosine_similarity", 0.0)),
                        float(f.get("lexical_similarity", 0.0)),
                        f.get("overlap_type", "NO_OVERLAP"),
                        f.get("severity", "NONE"),
                        float(f.get("confidence", 0.0)),
                        f.get("violated_law_article", ""),
                        f.get("legal_reasoning", ""),
                        f.get("suggested_draft_revision", ""),
                    ),
                )
            conn.commit()

    def find_candidate_overlaps(
        self,
        draft_provisions: list[ParsedProvision],
        draft_embeddings: np.ndarray,
        draft_definitions: list[ParsedDefinition],
        threshold: float = 0.62,
        top_k: int = 3,
    ) -> list[CandidateOverlap]:
        candidates: list[CandidateOverlap] = []
        seen: set[tuple[str, str]] = set()
        draft_def_by_prov = {d.provision_id: d for d in draft_definitions}

        with self._connect() as conn, conn.cursor() as cur:
            for idx, d_prov in enumerate(draft_provisions):
                vec = draft_embeddings[idx].tolist()
                d_def = draft_def_by_prov.get(d_prov.id)
                if d_def:
                    cur.execute(
                        """
                        SELECT p.id::text, p.act_id::text, a.title, p.provision_code,
                               p.article_title, p.raw_text, p.contextual_text,
                               1 - (p.embedding <=> %s::vector) AS cos_sim
                        FROM legal_definitions d
                        JOIN legal_provisions p ON d.provision_id = p.id
                        JOIN legal_acts a ON p.act_id = a.id
                        WHERE a.is_draft = FALSE AND d.normalized_term = %s
                        """,
                        (vec, d_def.normalized_term),
                    )
                    for row in cur.fetchall():
                        pair = (d_prov.id, row[0])
                        if pair in seen:
                            continue
                        seen.add(pair)
                        cos_val = float(row[7] or 0.0)
                        lex_val = lexical_jaccard(d_prov.raw_text, row[5])
                        candidates.append(
                            CandidateOverlap(
                                draft_provision_id=d_prov.id,
                                draft_provision_code=d_prov.provision_code,
                                draft_raw_text=d_prov.raw_text,
                                draft_contextual_text=d_prov.contextual_text,
                                draft_article_title=d_prov.article_title,
                                matched_act_id=row[1],
                                matched_act_title=row[2],
                                matched_provision_id=row[0],
                                matched_provision_code=row[3],
                                matched_raw_text=row[5],
                                matched_contextual_text=row[6],
                                matched_article_title=row[4],
                                cosine_similarity=round(cos_val, 4),
                                lexical_similarity=lex_val,
                                combined_score=round(max(cos_val, 0.85), 4),
                                term_match=d_def.term,
                            )
                        )

                cur.execute(
                    """
                    SELECT p.id::text, p.act_id::text, a.title, p.provision_code,
                           p.article_title, p.raw_text, p.contextual_text,
                           1 - (p.embedding <=> %s::vector) AS cos_sim
                    FROM legal_provisions p
                    JOIN legal_acts a ON p.act_id = a.id
                    WHERE a.is_draft = FALSE AND p.embedding IS NOT NULL
                    ORDER BY p.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec, vec, max(top_k * 3, 10)),
                )
                added = 0
                for row in cur.fetchall():
                    cos_val = float(row[7] or 0.0)
                    lex_val = lexical_jaccard(d_prov.raw_text, row[5])
                    if cos_val < threshold and not (cos_val >= threshold - 0.06 and lex_val >= 0.30):
                        continue
                    pair = (d_prov.id, row[0])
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
                            matched_act_id=row[1],
                            matched_act_title=row[2],
                            matched_provision_id=row[0],
                            matched_provision_code=row[3],
                            matched_raw_text=row[5],
                            matched_contextual_text=row[6],
                            matched_article_title=row[4],
                            cosine_similarity=round(cos_val, 4),
                            lexical_similarity=lex_val,
                            combined_score=round(max(cos_val, 0.82 * cos_val + 0.18 * lex_val), 4),
                            term_match=None,
                        )
                    )
                    added += 1
                    if added >= top_k:
                        break

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        return candidates


def create_legal_store(database_url: Optional[str] = None) -> Any:
    """Connect to production PostgreSQL/pgvector via DATABASE_URL; allow explicit sqlite:// only for isolated tests."""
    url = (
        database_url
        or os.getenv("DATABASE_URL")
        or "postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db"
    ).strip()
    if url.startswith("postgresql://") or url.startswith("postgres://"):
        from db.postgres_store import PostgresLegalStore as ProdPostgresLegalStore

        pg = ProdPostgresLegalStore(url)
        pg.init_schema()
        return pg

    if url.startswith("sqlite:///"):
        sqlite_path = Path(url.replace("sqlite:///", "", 1))
        store = SQLiteLegalStore(sqlite_path)
        store.init_schema()
        return store

    raise ValueError(f"Unsupported DATABASE_URL scheme: {url}")
