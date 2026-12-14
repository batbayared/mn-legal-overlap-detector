"""Multi-hop Knowledge Graph Analyzer for Mongolian Legislative Mandate Collisions & Cascade Impacts."""

from __future__ import annotations

import re
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from ai.gap_detector import (
    KHTTKH_SOURCE_URL,
    PRELIMINARY_DISCLAIMER_MN,
    resolve_verified_legalinfo_url,
)
from mn_legal_overlap_mvp import (
    LAW_REF_RE,
    STATE_ORGAN_PATTERNS,
    KGEdge,
    KGEntity,
    ParsedActResult,
    ParsedProvision,
    lexical_jaccard,
    normalize_term,
)

# Executive / implementing agencies eligible for Mandate Collision detection
IMPLEMENTING_AGENCY_NAMES = {
    "төрийн захиргааны төв байгууллага",
    "төрийн захиргааны байгууллага",
    "засгийн газар",
    "засаг дарга",
    "иргэдийн төлөөлөгчдийн хурал",
}

DOMAIN_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "Байгаль орчин, экологи",
        (
            "байгаль орч",
            "байгалийн баялаг",
            "экологи",
            "нөхөн сэргээ",
            "байгаль орчинд нөлөөлөх",
            "бохирдол",
            "хог хаягдал",
            "усны",
            "ой",
        ),
    ),
    (
        "Тусгай зөвшөөрөл, мэдэгдэл",
        (
            "тусгай зөвшөөрөл",
            "энгийн зөвшөөрөл",
            "зөвшөөрөл",
            "мэдэгдэл",
            "лиценз",
            "гэрчилгээ",
        ),
    ),
    (
        "Хяналт шалгалт, мөрдүүлэлт",
        (
            "улсын хяналт",
            "хяналт тави",
            "хяналт шалгалт",
            "байцаагч",
            "хуулийн хэрэгжилт",
        ),
    ),
    (
        "Төсөв, санхүү, татвар",
        (
            "төсөв",
            "санхүү",
            "татвар",
            "хураамж",
            "төлбөр",
            "хөрөнгө оруулалт",
            "бонд",
            "зээл",
        ),
    ),
    (
        "Цахим засаглал, бүртгэл",
        (
            "цахим",
            "мэдээллийн сан",
            "бүртгэл",
            "кибер",
            "өгөгдөл",
            "платформ",
        ),
    ),
    (
        "Газар, хот байгуулалт, барилга",
        (
            "газрын",
            "газар эзэмш",
            "газар ашигл",
            "газар өмчл",
            "газар олго",
            "газрын тухай",
            "хот байгуулалт",
            "барилга",
            "кадастр",
            "төлөвлөлт",
        ),
    ),
    (
        "Уул уурхай, эрчим хүч, дэд бүтэц",
        (
            "уул уурхай",
            "ашигт малтмал",
            "эрчим хүч",
            "дэд бүтэц",
            "тээвэр",
            "зам",
        ),
    ),
    (
        "Эрүүл мэнд, хөдөлмөр, нийгмийн хамгаалал",
        (
            "эрүүл мэнд",
            "хөдөлмөр",
            "нийгмийн даатгал",
            "нийгмийн хамгаалал",
            "эмнэлэг",
        ),
    ),
    (
        "Боловсрол, шинжлэх ухаан, соёл",
        (
            "боловсрол",
            "шинжлэх ухаан",
            "соёл",
            "сургалт",
            "судалгаа",
        ),
    ),
]

ACTION_HINTS: tuple[str, ...] = (
    "хяналт",
    "зөвшөөрөл",
    "журам батал",
    "бүртгэх",
    "үнэлгээ",
    "бодлого",
    "хэрэгжүүл",
    "зохицуул",
    "нөхөн сэргээ",
)

HUB_LAW_HINTS = (
    "зөвшөөрөл, мэдэгдлийн тухай хууль",
    "зөвшөөрлийн тухай хууль",
    "байгаль орчныг хамгаалах тухай хууль",
    "төсвийн тухай хууль",
    "төрийн албаны тухай хууль",
    "зөрчлийн тухай хууль",
    "эрүүгийн хууль",
)


def _canonicalize_law_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name).strip()
    cleaned = re.sub(
        r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
        " тухай хууль",
        cleaned,
        flags=re.IGNORECASE,
    )
    return normalize_term(cleaned)


def extract_domain_labels(text: str, article_title: str = "") -> list[str]:
    """Extract functional regulatory domain labels from a Mongolian legal provision."""
    combined = f"{article_title} {text}".lower()
    # Prevent "Засгийн газар" from matching land-related keywords
    combined_for_domain = re.sub(r"засгийн\s+газ(?:ар|рын|арт|раас)", " ", combined)
    matched: list[str] = []
    for label, kws in DOMAIN_KEYWORDS:
        if any(kw in combined_for_domain for kw in kws):
            matched.append(label)
    if matched:
        return matched
    # Fallback: extract qualifier before "асуудал эрхэлсэн"
    qual = re.search(r"([а-яөүё\s]{3,45})\s+асуудал\s+эрхэлсэн", combined_for_domain)
    if qual:
        phrase = re.sub(r"\s+", " ", qual.group(1)).strip().capitalize()
        return [phrase]
    if article_title.strip():
        return [article_title.strip()]
    return ["Ерөнхий төрийн удирдлага"]


def _extract_law_references(text: str, known_titles: list[str] | None = None) -> list[str]:
    """Extract referenced Mongolian law titles, including titles with commas like 'Зөвшөөрөл, мэдэгдлийн тухай хууль'."""
    found: list[str] = []
    seen_norms: set[str] = set()
    low = text.lower()

    # 1. Exact stem match against known active/hub law titles (handles commas & conjunctions accurately)
    for title in list(known_titles or []) + list(HUB_LAW_HINTS):
        stem = re.sub(r"\s+тухай\s+хууль$", "", title.strip(), flags=re.IGNORECASE)
        if not stem or len(stem) < 4:
            continue
        if re.search(rf"{re.escape(stem.lower())}\s+тухай\s+хуул", low):
            norm = _canonicalize_law_name(title)
            if norm not in seen_norms:
                seen_norms.add(norm)
                found.append(title.strip())

    # 2. Regex extraction splitting on conjunctions so adjacent laws are not merged
    for segment in re.split(r"\s+(?:болон|эсхүл|ба|мөн)\s+", text):
        for ref_match in LAW_REF_RE.findall(segment):
            ref_clean = re.sub(r"\s+", " ", ref_match).strip()
            ref_clean = re.sub(
                r"\s+тухай\s+хуул(?:ь|ийн|ийг|иар|ид|д|иас)?$",
                " тухай хууль",
                ref_clean,
            )
            norm = _canonicalize_law_name(ref_clean)
            if norm not in seen_norms:
                seen_norms.add(norm)
                found.append(ref_clean)
    return found


def _extract_action_tags(text: str) -> set[str]:
    low = text.lower()
    return {hint for hint in ACTION_HINTS if hint in low}


@dataclass
class KGOverlapInsight:
    """Knowledge-graph insight for mandate collisions or multi-hop cascade impacts."""

    insight_type: str  # "MANDATE_COLLISION" | "CASCADE_IMPACT"
    severity: str
    agency_name: str
    domain_label: str
    involved_laws: list[str]
    path_description: str
    recommendation: str
    source_urls: list[str]
    disclaimer: str = PRELIMINARY_DISCLAIMER_MN
    verbatim_source_text: str = ""
    source_url: str = KHTTKH_SOURCE_URL

    def to_dict(self) -> dict[str, Any]:
        """Serialize KG insight to dictionary."""
        return {
            "insight_type": self.insight_type,
            "severity": self.severity,
            "agency_name": self.agency_name,
            "domain_label": self.domain_label,
            "involved_laws": list(self.involved_laws),
            "path_description": self.path_description,
            "recommendation": self.recommendation,
            "source_urls": list(self.source_urls),
            "disclaimer": self.disclaimer,
            "verbatim_source_text": self.verbatim_source_text,
            "source_url": self.source_url,
        }


@dataclass
class _NormalizedActNode:
    title: str
    norm_title: str
    source_url: str
    is_draft: bool
    provisions: dict[str, ParsedProvision] = field(default_factory=dict)
    mandates: list[dict[str, Any]] = field(default_factory=list)
    references: list[dict[str, Any]] = field(default_factory=list)
    defined_terms: set[str] = field(default_factory=set)


KGLLMEnricher = Callable[
    [list[KGOverlapInsight], ParsedActResult, list[dict[str, Any]]],
    Awaitable[list[KGOverlapInsight]],
]


class KnowledgeGraphAnalyzer:
    """Multi-hop Knowledge Graph analyzer for mandate collisions and cascade impacts."""

    def __init__(
        self,
        use_llm: bool = False,
        llm_enricher: Optional[KGLLMEnricher] = None,
    ) -> None:
        self.use_llm = use_llm
        self.llm_enricher = llm_enricher

    def _normalize_parsed_act(
        self,
        parsed: ParsedActResult,
        source_url: str,
        is_draft: bool,
        known_titles: Optional[list[str]] = None,
    ) -> _NormalizedActNode:
        norm_title = _canonicalize_law_name(parsed.title)
        node = _NormalizedActNode(
            title=parsed.title,
            norm_title=norm_title,
            source_url=source_url,
            is_draft=is_draft,
            defined_terms={d.normalized_term for d in parsed.definitions if d.normalized_term},
        )
        for prov in parsed.provisions:
            node.provisions[prov.id] = prov

        ent_by_id: dict[str, KGEntity] = {e.id: e for e in parsed.entities}
        seen_mandates: set[tuple[str, str]] = set()
        seen_refs: set[tuple[str, str]] = set()

        for edge in parsed.edges:
            target = ent_by_id.get(edge.target_entity_id)
            if target is None:
                continue
            edge_prov: Optional[ParsedProvision] = node.provisions.get(edge.provision_id or "")
            prov_code = edge_prov.provision_code if edge_prov else ""
            raw_text = edge_prov.raw_text if edge_prov else ""
            art_title = edge_prov.article_title if edge_prov else ""

            if edge.relation_type == "ASSIGNS_MANDATE_TO":
                norm_ag = normalize_term(target.name)
                key = (norm_ag, prov_code or raw_text[:60])
                if key not in seen_mandates:
                    seen_mandates.add(key)
                    node.mandates.append(
                        {
                            "agency_name": target.name,
                            "norm_agency": norm_ag,
                            "provision_code": prov_code,
                            "raw_text": raw_text,
                            "article_title": art_title,
                            "domains": extract_domain_labels(raw_text, art_title),
                            "actions": _extract_action_tags(raw_text),
                        }
                    )
            elif edge.relation_type == "REFERENCES_LAW":
                ref_norm = _canonicalize_law_name(target.name)
                if ref_norm and ref_norm != norm_title:
                    key = (ref_norm, prov_code or raw_text[:60])
                    if key not in seen_refs:
                        seen_refs.add(key)
                        node.references.append(
                            {
                                "target_title": target.name,
                                "target_norm": ref_norm,
                                "provision_code": prov_code,
                                "raw_text": raw_text,
                            }
                        )

        # Fallback extraction from provisions if edges were empty or incomplete
        for prov in parsed.provisions:
            for organ_name, organ_re in STATE_ORGAN_PATTERNS:
                if organ_re.search(prov.raw_text):
                    norm_ag = normalize_term(organ_name)
                    key = (norm_ag, prov.provision_code or prov.raw_text[:60])
                    if key not in seen_mandates:
                        seen_mandates.add(key)
                        node.mandates.append(
                            {
                                "agency_name": organ_name,
                                "norm_agency": norm_ag,
                                "provision_code": prov.provision_code,
                                "raw_text": prov.raw_text,
                                "article_title": prov.article_title,
                                "domains": extract_domain_labels(prov.raw_text, prov.article_title),
                                "actions": _extract_action_tags(prov.raw_text),
                            }
                        )
            for ref_clean in _extract_law_references(prov.raw_text, known_titles=known_titles):
                ref_norm = _canonicalize_law_name(ref_clean)
                if ref_norm and ref_norm != norm_title:
                    key = (ref_norm, prov.provision_code or prov.raw_text[:60])
                    if key not in seen_refs:
                        seen_refs.add(key)
                        node.references.append(
                            {
                                "target_title": ref_clean,
                                "target_norm": ref_norm,
                                "provision_code": prov.provision_code,
                                "raw_text": prov.raw_text,
                            }
                        )
        return node

    def _normalize_act_dict(
        self,
        item: dict[str, Any],
        known_titles: Optional[list[str]] = None,
    ) -> _NormalizedActNode:
        title = str(item.get("title") or item.get("act_title") or "Тодорхойгүй хууль").strip()
        src_url = resolve_verified_legalinfo_url(
            law_title=title,
            explicit_url=item.get("source_url") or item.get("url"),
            law_id=item.get("law_id"),
        )
        parsed_obj = item.get("parsed")
        if isinstance(parsed_obj, ParsedActResult):
            return self._normalize_parsed_act(parsed_obj, src_url, is_draft=False, known_titles=known_titles)

        provisions: list[ParsedProvision] = []
        for idx, raw_p in enumerate(item.get("provisions") or [], start=1):
            if isinstance(raw_p, ParsedProvision):
                provisions.append(raw_p)
            elif isinstance(raw_p, dict):
                provisions.append(
                    ParsedProvision(
                        id=str(raw_p.get("id") or f"p-{idx}-{uuid.uuid4().hex[:6]}"),
                        provision_code=str(raw_p.get("provision_code") or f"{idx}.1"),
                        hierarchy_level=str(raw_p.get("hierarchy_level") or "paragraph"),
                        chapter_title=str(raw_p.get("chapter_title") or ""),
                        article_number=str(raw_p.get("article_number") or str(idx)),
                        article_title=str(raw_p.get("article_title") or ""),
                        paragraph_number=str(raw_p.get("paragraph_number") or ""),
                        raw_text=str(raw_p.get("raw_text") or raw_p.get("text") or ""),
                        contextual_text=str(raw_p.get("contextual_text") or raw_p.get("raw_text") or ""),
                    )
                )

        entities: list[KGEntity] = []
        for idx, raw_e in enumerate(item.get("entities") or [], start=1):
            if isinstance(raw_e, KGEntity):
                entities.append(raw_e)
            elif isinstance(raw_e, dict):
                name = str(raw_e.get("name") or "")
                entities.append(
                    KGEntity(
                        id=str(raw_e.get("id") or f"e-{idx}"),
                        name=name,
                        normalized_name=str(raw_e.get("normalized_name") or normalize_term(name)),
                        entity_type=str(raw_e.get("entity_type") or "STATE_ORGAN"),
                    )
                )

        edges: list[KGEdge] = []
        for idx, raw_edge in enumerate(item.get("edges") or [], start=1):
            if isinstance(raw_edge, KGEdge):
                edges.append(raw_edge)
            elif isinstance(raw_edge, dict):
                edges.append(
                    KGEdge(
                        id=str(raw_edge.get("id") or f"edge-{idx}"),
                        source_entity_id=str(raw_edge.get("source_entity_id") or ""),
                        target_entity_id=str(raw_edge.get("target_entity_id") or ""),
                        relation_type=str(raw_edge.get("relation_type") or ""),
                        provision_id=raw_edge.get("provision_id"),
                    )
                )

        synthetic_parsed = ParsedActResult(
            title=title,
            provisions=provisions,
            entities=entities,
            edges=edges,
        )
        node = self._normalize_parsed_act(synthetic_parsed, src_url, is_draft=False, known_titles=known_titles)

        # Support shorthand mandates & referenced_laws fields in active_acts_graph
        for m in item.get("mandates") or []:
            if isinstance(m, str):
                ag_name = m
                m_text = ""
                m_code = ""
                m_domains = [title]
            elif isinstance(m, dict):
                ag_name = str(m.get("agency_name") or m.get("agency") or "")
                m_text = str(m.get("raw_text") or m.get("text") or "")
                m_code = str(m.get("provision_code") or "")
                m_domains = (
                    [str(m["domain"])]
                    if m.get("domain")
                    else extract_domain_labels(m_text, str(m.get("article_title") or ""))
                )
            else:
                continue
            if ag_name:
                node.mandates.append(
                    {
                        "agency_name": ag_name,
                        "norm_agency": normalize_term(ag_name),
                        "provision_code": m_code,
                        "raw_text": m_text,
                        "article_title": "",
                        "domains": m_domains,
                        "actions": _extract_action_tags(m_text),
                    }
                )

        for ref in item.get("referenced_laws") or item.get("references") or []:
            if isinstance(ref, str):
                r_title = ref
                r_code = ""
                r_text = ""
            elif isinstance(ref, dict):
                r_title = str(ref.get("law_title") or ref.get("title") or ref.get("target_title") or "")
                r_code = str(ref.get("provision_code") or "")
                r_text = str(ref.get("raw_text") or "")
            else:
                continue
            r_norm = _canonicalize_law_name(r_title)
            if r_norm and r_norm != node.norm_title:
                if not any(existing["target_norm"] == r_norm for existing in node.references):
                    node.references.append(
                        {
                            "target_title": r_title,
                            "target_norm": r_norm,
                            "provision_code": r_code,
                            "raw_text": r_text,
                        }
                    )

        for defn in item.get("definitions") or []:
            if isinstance(defn, dict) and defn.get("term"):
                node.defined_terms.add(normalize_term(str(defn["term"])))
            elif isinstance(defn, str):
                node.defined_terms.add(normalize_term(defn))

        return node

    def analyze(
        self,
        draft_parsed: ParsedActResult,
        active_acts_graph: list[dict[str, Any]],
        overlap_findings: Optional[list[dict[str, Any]]] = None,
    ) -> list[KGOverlapInsight]:
        """Build multi-hop KG over draft + active laws and detect mandate collisions & cascade impacts."""
        known_titles = [
            str(a.get("title") or a.get("act_title") or "")
            for a in active_acts_graph
            if a.get("title") or a.get("act_title")
        ]
        draft_node = self._normalize_parsed_act(
            draft_parsed,
            source_url=KHTTKH_SOURCE_URL,
            is_draft=True,
            known_titles=known_titles,
        )
        active_nodes: list[_NormalizedActNode] = [
            self._normalize_act_dict(act_dict, known_titles=known_titles)
            for act_dict in active_acts_graph
        ]
        node_by_norm: dict[str, _NormalizedActNode] = {n.norm_title: n for n in active_nodes}

        insights: list[KGOverlapInsight] = []

        # ------------------------------------------------------------------
        # 1. Mandate Collision Detection (Draft vs Active Laws)
        # ------------------------------------------------------------------
        # Group collisions by (norm_agency, shared_domain)
        collision_groups: dict[tuple[str, str], dict[str, Any]] = {}

        for d_m in draft_node.mandates:
            norm_ag = d_m["norm_agency"]
            if norm_ag not in IMPLEMENTING_AGENCY_NAMES and not any(
                base in norm_ag for base in IMPLEMENTING_AGENCY_NAMES
            ):
                continue

            for a_node in active_nodes:
                for a_m in a_node.mandates:
                    if a_m["norm_agency"] != norm_ag and norm_ag not in a_m["norm_agency"] and a_m["norm_agency"] not in norm_ag:
                        continue
                    shared_domains = [d for d in d_m["domains"] if d in a_m["domains"]]
                    # Strip agency name before measuring subject-matter lexical similarity
                    d_subj = re.sub(re.escape(norm_ag), " ", d_m["raw_text"].lower())
                    a_subj = re.sub(re.escape(a_m["norm_agency"]), " ", a_m["raw_text"].lower())
                    lex = lexical_jaccard(d_subj, a_subj) if (d_subj.strip() and a_subj.strip()) else 0.0
                    shared_actions = d_m["actions"] & a_m["actions"]
                    fallback_domain = "Ерөнхий төрийн удирдлага"
                    both_specific = (
                        fallback_domain not in d_m["domains"]
                        and fallback_domain not in a_m["domains"]
                    )
                    if both_specific and not shared_domains:
                        continue
                    if not shared_domains and lex < 0.25:
                        continue

                    domain_label = shared_domains[0] if shared_domains else d_m["domains"][0]
                    group_key = (norm_ag, domain_label)
                    entry = collision_groups.setdefault(
                        group_key,
                        {
                            "agency_name": d_m["agency_name"],
                            "domain_label": domain_label,
                            "draft_mandate": d_m,
                            "active_hits": [],
                            "seen_acts": set(),
                        },
                    )
                    if a_node.norm_title not in entry["seen_acts"]:
                        entry["seen_acts"].add(a_node.norm_title)
                        entry["active_hits"].append((a_node, a_m, lex, bool(shared_actions)))

        for entry in collision_groups.values():
            d_m = entry["draft_mandate"]
            active_hits = entry["active_hits"]
            involved_laws = [draft_node.title] + [a_node.title for a_node, _, _, _ in active_hits]
            source_urls = list(dict.fromkeys(a_node.source_url for a_node, _, _, _ in active_hits))

            path_parts = [
                f"«{draft_node.title}» ({d_m['provision_code'] or 'төсөл'}) "
                f"--[ASSIGNS_MANDATE_TO ({entry['domain_label']})]--> ({entry['agency_name']})"
            ]
            excerpt_parts = []
            if d_m["raw_text"]:
                excerpt_parts.append(f"[Төсөл {d_m['provision_code']}]: {d_m['raw_text']}")

            any_high = len(active_hits) >= 2
            for a_node, a_m, lex, has_shared_action in active_hits:
                if lex >= 0.22 or has_shared_action:
                    any_high = True
                path_parts.append(
                    f"({entry['agency_name']}) <--[ASSIGNS_MANDATE_TO ({entry['domain_label']})]-- "
                    f"«{a_node.title}» ({a_m['provision_code'] or 'заалт'})"
                )
                if a_m["raw_text"]:
                    excerpt_parts.append(f"[{a_node.title} {a_m['provision_code']}]: {a_m['raw_text']}")

            if not excerpt_parts:
                excerpt_parts.append(f"«{draft_node.title}» -> {entry['agency_name']}")

            insights.append(
                KGOverlapInsight(
                    insight_type="MANDATE_COLLISION",
                    severity="HIGH" if any_high else "MEDIUM",
                    agency_name=entry["agency_name"],
                    domain_label=entry["domain_label"],
                    involved_laws=involved_laws,
                    path_description=" | ".join(path_parts),
                    recommendation=(
                        f"«{entry['agency_name']}»-ын «{entry['domain_label']}» чиглэлийн бүрэн эрхийг "
                        f"хүчин төгөлдөр {', '.join(a.title for a, _, _, _ in active_hits)}-тай давхардуулахгүйн тулд "
                        "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлд нийцүүлэн чиг үүргийг зааглах, "
                        "эсхүл дагалдах хуулийн төслөөр бүрэн эрхийг уялдуулах."
                    ),
                    source_urls=source_urls,
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=" | ".join(excerpt_parts),
                    source_url=source_urls[0] if source_urls else KHTTKH_SOURCE_URL,
                )
            )

        # ------------------------------------------------------------------
        # 2. Multi-hop Cascade Impact Detection
        # ------------------------------------------------------------------
        forward_refs: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        reverse_refs: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

        for a_node in active_nodes:
            for ref in a_node.references:
                t_norm = ref["target_norm"]
                forward_refs[a_node.norm_title].append((t_norm, ref["provision_code"], ref["raw_text"]))
                reverse_refs[t_norm].append((a_node.norm_title, ref["provision_code"], ref["raw_text"]))

        # Identify directly impacted/referenced active laws from the draft
        direct_impacts: dict[str, dict[str, Any]] = {}

        def _register_direct(act_norm: str, relation: str, excerpt: str, code: str) -> None:
            if act_norm not in node_by_norm:
                return
            existing = direct_impacts.get(act_norm)
            if existing is None or relation == "ALTERS_OR_CONTRADICTS":
                direct_impacts[act_norm] = {
                    "relation": relation,
                    "excerpt": excerpt,
                    "code": code,
                }

        # (a) Explicit REFERENCES_LAW from draft
        for ref in draft_node.references:
            _register_direct(
                ref["target_norm"],
                "REFERENCES_LAW",
                ref["raw_text"],
                ref["provision_code"],
            )

        # (b) Draft title or overlap findings altering/contradicting a hub/active law
        draft_norm_title = draft_node.norm_title
        for a_node in active_nodes:
            stem = re.sub(r"\s+тухай\s+хууль$", "", a_node.norm_title).strip()
            if stem and len(stem) >= 5 and stem in draft_norm_title and a_node.norm_title != draft_norm_title:
                first_txt = next(iter(draft_node.provisions.values())).raw_text if draft_node.provisions else draft_node.title
                _register_direct(a_node.norm_title, "ALTERS_OR_CONTRADICTS", first_txt, "")

            # Shared statutory definitions or explicit norm tension with hub laws
            if draft_node.defined_terms & a_node.defined_terms:
                first_txt = next(iter(draft_node.provisions.values())).raw_text if draft_node.provisions else draft_node.title
                _register_direct(a_node.norm_title, "ALTERS_OR_CONTRADICTS", first_txt, "")

            # Domain-level contradiction/impact on hub laws (e.g. permit/environment hub laws)
            if any(hub in a_node.norm_title for hub in HUB_LAW_HINTS):
                draft_text_all = " ".join(p.raw_text for p in draft_parsed.provisions).lower()
                if "зөвшөөрөл" in a_node.norm_title and ("тусгай зөвшөөрөл" in draft_text_all or "зөвшөөрөл" in draft_text_all):
                    prov_hit = next(
                        (p for p in draft_parsed.provisions if "зөвшөөрөл" in p.raw_text.lower()),
                        None,
                    )
                    if prov_hit:
                        _register_direct(
                            a_node.norm_title,
                            "ALTERS_OR_CONTRADICTS",
                            prov_hit.raw_text,
                            prov_hit.provision_code,
                        )
                elif "байгаль орч" in a_node.norm_title and "байгаль орч" in draft_text_all:
                    prov_hit = next(
                        (p for p in draft_parsed.provisions if "байгаль орч" in p.raw_text.lower()),
                        None,
                    )
                    if prov_hit:
                        _register_direct(
                            a_node.norm_title,
                            "ALTERS_OR_CONTRADICTS",
                            prov_hit.raw_text,
                            prov_hit.provision_code,
                        )

        if overlap_findings:
            for f in overlap_findings:
                otype = str(f.get("overlap_type") or "")
                if otype in {"NORM_CONTRADICTION", "EXACT_DUPLICATE", "TERM_CONFLICT", "MANDATE_OVERLAP"}:
                    m_title = str(f.get("matched_act_title") or "")
                    m_norm = _canonicalize_law_name(m_title)
                    _register_direct(
                        m_norm,
                        "ALTERS_OR_CONTRADICTS",
                        str(f.get("draft_raw_text") or f.get("matched_raw_text") or ""),
                        str(f.get("draft_provision_code") or ""),
                    )

        # Traverse 2-hop+ cascade impacts from each directly impacted act
        for hub_norm, impact_info in direct_impacts.items():
            hub_node = node_by_norm[hub_norm]

            # Reverse BFS: acts that reference/depend on the impacted hub law (Act <- Dependent1 <- Dependent2)
            downstream_chains: list[list[str]] = []
            visited_rev: set[str] = {hub_norm, draft_norm_title}
            queue: deque[tuple[str, list[str]]] = deque([(hub_norm, [hub_node.title])])
            dependent_excerpts: list[str] = []

            while queue:
                curr_norm, chain = queue.popleft()
                if len(chain) >= 4:
                    continue
                for dep_norm, dep_code, dep_raw in reverse_refs.get(curr_norm, []):
                    if dep_norm in visited_rev:
                        continue
                    visited_rev.add(dep_norm)
                    dep_node = node_by_norm.get(dep_norm)
                    dep_title = dep_node.title if dep_node else dep_norm
                    new_chain = chain + [dep_title]
                    downstream_chains.append(new_chain)
                    if dep_raw:
                        dependent_excerpts.append(f"[{dep_title} {dep_code}]: {dep_raw}")
                    queue.append((dep_norm, new_chain))

            # Forward BFS: transitive references (Draft -> Hub -> Target2)
            transitive_chains: list[list[str]] = []
            visited_fwd: set[str] = {hub_norm, draft_norm_title}
            fwd_queue: deque[tuple[str, list[str]]] = deque([(hub_norm, [hub_node.title])])
            while fwd_queue:
                curr_norm, chain = fwd_queue.popleft()
                if len(chain) >= 4:
                    continue
                for tgt_norm, tgt_code, tgt_raw in forward_refs.get(curr_norm, []):
                    if tgt_norm in visited_fwd:
                        continue
                    visited_fwd.add(tgt_norm)
                    tgt_node = node_by_norm.get(tgt_norm)
                    tgt_title = tgt_node.title if tgt_node else tgt_norm
                    new_chain = chain + [tgt_title]
                    transitive_chains.append(new_chain)
                    if tgt_raw:
                        dependent_excerpts.append(f"[{hub_node.title} {tgt_code}]: {tgt_raw}")
                    fwd_queue.append((tgt_norm, new_chain))

            if not downstream_chains and not transitive_chains:
                continue

            cascade_laws: list[str] = [draft_node.title, hub_node.title]
            for ch in downstream_chains + transitive_chains:
                for title in ch:
                    if title not in cascade_laws:
                        cascade_laws.append(title)

            cascade_urls: list[str] = []
            for title in cascade_laws[1:]:
                n = node_by_norm.get(_canonicalize_law_name(title))
                url = n.source_url if n else resolve_verified_legalinfo_url(title)
                if url not in cascade_urls:
                    cascade_urls.append(url)

            path_segments: list[str] = []
            rel_label = impact_info["relation"]
            for ch in downstream_chains:
                path_segments.append(
                    f"«{draft_node.title}» --[{rel_label}]--> «{ch[0]}» "
                    + " ".join(f"<--[REFERENCES_LAW]-- «{nxt}»" for nxt in ch[1:])
                )
            for ch in transitive_chains:
                path_segments.append(
                    f"«{draft_node.title}» --[{rel_label}]--> «{ch[0]}» "
                    + " ".join(f"--[REFERENCES_LAW]--> «{nxt}»" for nxt in ch[1:])
                )

            domain_labels = extract_domain_labels(
                f"{hub_node.title} {impact_info['excerpt']}",
                hub_node.title,
            )
            excerpt_parts = []
            if impact_info["excerpt"]:
                code_lbl = impact_info["code"] or "төсөл"
                excerpt_parts.append(f"[Төсөл {code_lbl}]: {impact_info['excerpt']}")
            excerpt_parts.extend(dependent_excerpts[:3])
            verbatim = " | ".join(excerpt_parts) if excerpt_parts else draft_node.title

            is_high = rel_label == "ALTERS_OR_CONTRADICTS" or bool(downstream_chains)
            downstream_names = [ch[-1] for ch in downstream_chains]
            insights.append(
                KGOverlapInsight(
                    insight_type="CASCADE_IMPACT",
                    severity="HIGH" if is_high else "MEDIUM",
                    agency_name="Холбогдох төрийн байгууллага / Хууль хоорондын уялдаа",
                    domain_label=domain_labels[0],
                    involved_laws=cascade_laws,
                    path_description=" ; ".join(path_segments),
                    recommendation=(
                        f"Төсөл нь суурь/зангилаа хууль болох «{hub_node.title}»-д нөлөөлж байгаа тул "
                        f"түүнээс иш татан хамаардаг {', '.join(downstream_names or [c[-1] for c in transitive_chains])} "
                        "зэрэг хуульд олон шатлалт дам нөлөөлөл үүсэх эрсдэлтэй. Хууль тогтоомжийн тухай хуулийн "
                        "16.3, 29 дүгээр зүйлийн дагуу дагалдах хуулийн уялдааг хамт шалгаж шийдвэрлэх."
                    ),
                    source_urls=cascade_urls,
                    disclaimer=PRELIMINARY_DISCLAIMER_MN,
                    verbatim_source_text=verbatim,
                    source_url=cascade_urls[0] if cascade_urls else hub_node.source_url,
                )
            )

        return insights

    async def analyze_with_optional_llm(
        self,
        draft_parsed: ParsedActResult,
        active_acts_graph: list[dict[str, Any]],
        overlap_findings: Optional[list[dict[str, Any]]] = None,
        use_llm: Optional[bool] = None,
    ) -> list[KGOverlapInsight]:
        """Run deterministic KG analysis and optionally invoke an async LLM enrichment hook."""
        insights = self.analyze(draft_parsed, active_acts_graph, overlap_findings=overlap_findings)
        should_use_llm = self.use_llm if use_llm is None else use_llm
        if should_use_llm and self.llm_enricher is not None:
            return await self.llm_enricher(insights, draft_parsed, active_acts_graph)
        return insights
