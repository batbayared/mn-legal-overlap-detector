"""Ontology-Grounded Multi-Hop Graph RAG Engine for Mongolian Legislative Overlap Detection."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Optional, Sequence

import numpy as np

from ai.gap_detector import PRELIMINARY_DISCLAIMER_MN, resolve_verified_legalinfo_url
from ai.ontology_engine import DraftOntologyResult, OntologyAnythingEngine
from db.postgres_store import CandidateOverlapWithSource
from llm_overlap_auditor import is_standard_legislative_boilerplate, is_valid_cross_reference
from mn_legal_overlap_mvp import (
    MN_STOPWORDS,
    CandidateOverlap,
    ParsedActResult,
    lexical_jaccard,
)
from ontology.statutory_extractor import (
    extract_statutory_ontology_from_provisions,
    normalize_act_title,
    normalize_entity_name,
)

ENTITY_BASE_WEIGHT: dict[str, float] = {
    "LegalTerm": 1.00,
    "PermitLicense": 0.90,
    "DelegatedAct": 0.85,
    "Prohibition": 0.82,
    "LegalAct": 0.78,
    "Competence": 0.72,
    "StateOrgan": 0.68,
    "Sanction": 0.52,
}

ENTITY_TYPE_LABELS_MN: dict[str, str] = {
    "LegalAct": "Хууль / Акт",
    "StateOrgan": "Төрийн байгууллага",
    "LegalTerm": "Нэр томьёо",
    "Competence": "Чиг үүрэг / Бүрэн эрх",
    "Prohibition": "Хориглолт",
    "Sanction": "Хариуцлага",
    "PermitLicense": "Зөвшөөрөл / Гэрчилгээ",
    "DelegatedAct": "Шилжүүлсэн дэд акт",
}

RELATION_TYPE_LABELS_MN: dict[str, str] = {
    "DEFINES_TERM": "Нэр томьёо тодорхойлно",
    "ASSIGNS_COMPETENCE": "Байгууллагад эрх олгоно",
    "EXERCISES_COMPETENCE": "Чиг үүрэг хэрэгжүүлнэ",
    "IMPOSES_PROHIBITION": "Хориглолт тогтооно",
    "SANCTIONS_PROHIBITION": "Зөрчилд хариуцлага тооцно",
    "REQUIRES_PERMIT": "Зөвшөөрөл шаардана",
    "ISSUES_PERMIT": "Зөвшөөрөл олгоно",
    "DELEGATES_RULEMAKING": "Журам батлах эрх шилжүүлнэ",
    "CITES_ACT": "Хууль иш татна",
}


def _hub_idf_weight(entity_type: str, source_act_count: int) -> float:
    base = ENTITY_BASE_WEIGHT.get(entity_type, 0.65)
    idf = min(1.0, 1.40 / math.log2(2.0 + max(1, int(source_act_count or 1))))
    return round(base * idf, 4)


def _parse_pg_vec(emb_str: Any) -> Optional[np.ndarray]:
    if emb_str is None:
        return None
    if isinstance(emb_str, np.ndarray):
        return emb_str.astype(np.float32)
    s = str(emb_str).strip("[]")
    if not s:
        return None
    arr = np.fromstring(s, sep=",", dtype=np.float32)
    return arr if arr.size > 0 else None


def _path_kind_from_entity(entity_type: str) -> str:
    return {
        "LegalTerm": "TERM_CONFLICT_LINK",
        "StateOrgan": "MANDATE_COLLISION",
        "Competence": "MANDATE_COLLISION",
        "PermitLicense": "PERMIT_OVERLAP",
        "DelegatedAct": "DELEGATION_OVERLAP",
        "Prohibition": "PROHIBITION_OVERLAP",
        "LegalAct": "CITATION_CASCADE",
        "Sanction": "SANCTION_LINK",
    }.get(entity_type, "ONTOLOGY_LINK")


def _select_balanced_paths(
    paths: list[dict[str, Any]],
    *,
    max_out: int,
    hop2_cap: int,
) -> list[dict[str, Any]]:
    """Keep highest-scoring paths while guaranteeing multi-hop representation up to `hop2_cap`."""
    sorted_paths = sorted(paths, key=lambda p: (-float(p["score"]), int(p["hop_count"])))
    if len(sorted_paths) <= max_out:
        return sorted_paths
    hop1_cap = max(0, max_out - hop2_cap)
    hop1 = [p for p in sorted_paths if int(p.get("hop_count") or 1) == 1]
    hop2 = [p for p in sorted_paths if int(p.get("hop_count") or 1) >= 2]
    selected: list[dict[str, Any]] = []
    seen_obj_ids: set[int] = set()
    for p in hop1[:hop1_cap] + hop2[:hop2_cap]:
        selected.append(p)
        seen_obj_ids.add(id(p))
    for p in sorted_paths:
        if len(selected) >= max_out:
            break
        if id(p) not in seen_obj_ids:
            selected.append(p)
            seen_obj_ids.add(id(p))
    selected.sort(key=lambda p: (-float(p["score"]), int(p["hop_count"])))
    return selected[:max_out]


def _extract_inmemory_ontology_neighborhood(
    store: Any,
    terms: Sequence[tuple[str, str]],
    fuzzy_queries: Sequence[str],
    *,
    sector: Optional[str] = None,
    hops: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build an ephemeral ontology neighborhood for InMemoryJobStore / SQLiteLegalStore tests."""
    acts_by_id: dict[str, dict[str, Any]] = {}
    provs_by_act: dict[str, list[dict[str, Any]]] = defaultdict(list)
    defs_by_act: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if hasattr(store, "_acts") and hasattr(store, "_provisions"):
        for aid, act in getattr(store, "_acts", {}).items():
            if act.get("is_draft"):
                continue
            if sector and act.get("sector") != sector:
                continue
            acts_by_id[str(aid)] = dict(act)
        for p in getattr(store, "_provisions", []):
            aid = str(p.get("act_id") or "")
            if aid in acts_by_id:
                provs_by_act[aid].append(dict(p))
        for _norm, items in getattr(store, "_definitions", {}).items():
            for d in items:
                aid = str(d.get("act_id") or "")
                if aid in acts_by_id:
                    defs_by_act[aid].append(
                        {
                            "term": d.get("term", ""),
                            "definition_text": d.get("prov", {}).get("raw_text", ""),
                            "provision_id": d.get("provision_id", ""),
                        }
                    )
    elif hasattr(store, "_connect") or hasattr(store, "conn"):
        def _read_sqlite(conn: Any) -> None:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, title, act_type, source_url, law_id FROM legal_acts WHERE is_draft = 0"
            )
            for aid, title, atype, surl, lid in cur.fetchall():
                acts_by_id[str(aid)] = {
                    "id": str(aid),
                    "title": title,
                    "act_type": atype,
                    "source_url": surl,
                    "law_id": lid,
                }
            cur.execute(
                "SELECT id, act_id, provision_code, article_number, article_title, raw_text, contextual_text "
                "FROM legal_provisions"
            )
            for pid, aid, pcode, anum, atitle, rtxt, ctxt in cur.fetchall():
                if str(aid) in acts_by_id:
                    provs_by_act[str(aid)].append(
                        {
                            "id": str(pid),
                            "act_id": str(aid),
                            "act_title": acts_by_id[str(aid)]["title"],
                            "source_url": acts_by_id[str(aid)].get("source_url") or "",
                            "provision_code": pcode,
                            "article_number": anum,
                            "article_title": atitle,
                            "raw_text": rtxt,
                            "contextual_text": ctxt,
                        }
                    )
            cur.execute("SELECT act_id, term, definition_text, provision_id FROM legal_definitions")
            for aid, term, dtxt, pid in cur.fetchall():
                if str(aid) in acts_by_id:
                    defs_by_act[str(aid)].append(
                        {"term": term, "definition_text": dtxt, "provision_id": str(pid or "")}
                    )

        if hasattr(store, "_connect"):
            with store._connect() as conn:
                _read_sqlite(conn)
        else:
            _read_sqlite(store.conn)

    if not acts_by_id:
        return [], {"entities": [], "relations": [], "provisions": []}

    ent_registry: dict[str, dict[str, Any]] = {}
    ent_act_sets: dict[str, set[str]] = defaultdict(set)
    all_relations: list[dict[str, Any]] = []
    all_mentions: list[dict[str, Any]] = []
    prov_lookup: dict[str, dict[str, Any]] = {}

    for aid, act in acts_by_id.items():
        provs = provs_by_act.get(aid, [])
        for p in provs:
            prov_lookup[str(p["id"])] = {
                "id": str(p["id"]),
                "act_id": aid,
                "act_title": act.get("title") or "",
                "source_url": act.get("source_url") or "",
                "sector": act.get("sector") or "",
                "law_id": act.get("law_id") or "",
                "provision_code": p.get("provision_code") or "",
                "article_title": p.get("article_title") or "",
                "raw_text": p.get("raw_text") or "",
                "contextual_text": p.get("contextual_text") or p.get("raw_text") or "",
                "embedding": p.get("embedding"),
            }
        bundle = extract_statutory_ontology_from_provisions(
            act_title=str(act.get("title") or ""),
            provisions=provs,
            definitions=defs_by_act.get(aid, []),
            act_type=str(act.get("act_type") or "Хууль"),
            sector=act.get("sector"),
            law_id=act.get("law_id"),
        )
        for e in bundle.entities:
            ck = e["canonical_key"]
            ent_act_sets[ck].add(aid)
            if ck not in ent_registry:
                ent_registry[ck] = {
                    "id": ck,
                    "canonical_key": ck,
                    "entity_type": e["entity_type"],
                    "name": e["name"],
                    "normalized_name": e["normalized_name"],
                    "properties_json": e["properties"],
                    "source_act_count": 1,
                }
        for r in bundle.relations:
            all_relations.append({**r, "act_id": aid, "act_title": act.get("title") or "", "source_url": act.get("source_url") or ""})
        for m in bundle.mentions:
            all_mentions.append({**m, "act_id": aid})

    for ck, aset in ent_act_sets.items():
        ent_registry[ck]["source_act_count"] = max(1, len(aset))

    wanted_keys = {f"{et}:{nm}" for et, nm in terms if et and nm}
    wanted_norms = {nm for _et, nm in terms if nm}
    fuzzy_low = [q.lower().strip() for q in fuzzy_queries if len(q.strip()) >= 3]

    matched: list[dict[str, Any]] = []
    matched_ids: set[str] = set()
    for ck, ent in ent_registry.items():
        score = 0.0
        kind = ""
        if ck in wanted_keys:
            score = 1.0
            kind = "exact"
        elif ent["normalized_name"] in wanted_norms:
            score = 0.95
            kind = "exact_norm"
        elif any(fq in ent["name"].lower() or ent["normalized_name"] in fq for fq in fuzzy_low):
            score = 0.72
            kind = "fuzzy"
        if score > 0:
            matched.append({**ent, "match_kind": kind, "match_score": score})
            matched_ids.add(ck)

    if not matched_ids:
        return [], {"entities": [], "relations": [], "provisions": []}

    frontier = set(matched_ids)
    seen = set(matched_ids)
    selected_rels: list[dict[str, Any]] = []
    selected_prov_ids: set[str] = set()

    for hop in range(1, max(1, int(hops)) + 1):
        next_f: set[str] = set()
        for idx, r in enumerate(all_relations):
            sk = r["source_key"]
            tk = r["target_key"]
            if sk in frontier or tk in frontier:
                se = ent_registry.get(sk, {})
                te = ent_registry.get(tk, {})
                selected_rels.append(
                    {
                        "id": f"mem_r_{hop}_{idx}",
                        "source_entity_id": sk,
                        "target_entity_id": tk,
                        "relation_type": r["relation_type"],
                        "act_id": r["act_id"],
                        "act_title": r["act_title"],
                        "source_url": r["source_url"],
                        "provision_id": r.get("provision_id"),
                        "provision_code": r.get("provision_code") or "",
                        "evidence_quote": r.get("evidence_quote") or "",
                        "locator": r.get("locator") or "",
                        "confidence": r.get("confidence", 1.0),
                        "verified": True,
                        "strategy": r.get("strategy") or "mn_legal_statutory",
                        "source_name": se.get("name", sk),
                        "source_type": se.get("entity_type", ""),
                        "source_act_count": se.get("source_act_count", 1),
                        "target_name": te.get("name", tk),
                        "target_type": te.get("entity_type", ""),
                        "target_act_count": te.get("source_act_count", 1),
                        "hop": hop,
                    }
                )
                if r.get("provision_id"):
                    selected_prov_ids.add(str(r["provision_id"]))
                if sk not in seen:
                    seen.add(sk)
                    next_f.add(sk)
                if tk not in seen:
                    seen.add(tk)
                    next_f.add(tk)
        frontier = next_f

    for m in all_mentions:
        if m["canonical_key"] in matched_ids and m.get("provision_id"):
            selected_prov_ids.add(str(m["provision_id"]))

    provisions = [prov_lookup[pid] for pid in selected_prov_ids if pid in prov_lookup]
    entities = [ent_registry[eid] for eid in seen if eid in ent_registry]
    return matched, {"entities": entities, "relations": selected_rels, "provisions": provisions}


class LegalGraphRAGEngine:
    """Multi-hop Ontology + Graph RAG retrieval, RRF consensus fusion, and interactive query engine."""

    def __init__(self, ontology_engine: Optional[OntologyAnythingEngine] = None) -> None:
        self.ontology_engine = ontology_engine or OntologyAnythingEngine()

    def _build_mermaid(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        max_edges: int = 45,
    ) -> str:
        lines = ["graph LR"]
        id_map: dict[str, str] = {}
        for i, n in enumerate(nodes[:40]):
            nid = f"n{i}"
            id_map[str(n["id"])] = nid
            lbl = str(n.get("label") or n.get("name") or "").replace('"', "'")[:56]
            etype = str(n.get("type") or n.get("entity_type") or "")
            lines.append(f'  {nid}["{lbl}<br/><i>{etype}</i>"]')
        cnt = 0
        for e in edges:
            if cnt >= max_edges:
                break
            sid = id_map.get(str(e.get("source")))
            tid = id_map.get(str(e.get("target")))
            if not sid or not tid or sid == tid:
                continue
            rlbl = str(e.get("relation_type") or "RELATED").replace('"', "'")
            lines.append(f'  {sid} -->|"{rlbl}"| {tid}')
            cnt += 1
        return "\n".join(lines)

    def retrieve_and_fuse(
        self,
        parsed: ParsedActResult,
        draft_ontology: DraftOntologyResult,
        vector_candidates: list[CandidateOverlap],
        store: Any,
        draft_embeddings: Optional[np.ndarray] = None,
        *,
        sector: Optional[str] = None,
        exclude_law_id: Optional[str] = None,
        max_graph_candidates_per_prov: int = 2,
        max_total_graph_candidates: int = 20,
    ) -> tuple[list[CandidateOverlap], dict[str, Any]]:
        """Retrieve 1-hop & 2-hop ontology paths from corpus, fuse with vector candidates, and build Graph RAG payload."""
        # Collect searchable entity terms from draft ontology (excluding the draft root itself)
        draft_root_norm = normalize_act_title(parsed.title)
        lookup_terms: list[tuple[str, str]] = []
        fuzzy_queries: list[str] = []
        draft_ent_by_ckey: dict[str, dict[str, Any]] = {}

        for ent in draft_ontology.entities:
            ck = str(ent.get("canonical_key") or "")
            etype = str(ent.get("entity_type") or "")
            norm = str(ent.get("normalized_name") or "")
            name = str(ent.get("name") or "")
            if etype == "LegalAct" and norm == draft_root_norm:
                continue
            if etype and norm:
                lookup_terms.append((etype, norm))
                draft_ent_by_ckey[ck] = ent
            if name and etype in {"LegalTerm", "PermitLicense", "DelegatedAct", "LegalAct", "StateOrgan"}:
                fuzzy_queries.append(name)

        if not lookup_terms:
            return list(vector_candidates), self._empty_payload(draft_ontology)

        if hasattr(store, "find_ontology_entities") and hasattr(store, "get_ontology_neighborhood"):
            matched_entities = store.find_ontology_entities(lookup_terms, fuzzy_queries=fuzzy_queries, limit=60)
            matched_ids = [m["id"] for m in matched_entities]
            neighborhood = store.get_ontology_neighborhood(
                matched_ids,
                sector=sector,
                exclude_law_id=exclude_law_id,
                hops=2,
                limit_relations=240,
                limit_provisions=140,
                include_embeddings=draft_embeddings is not None,
            )
        else:
            matched_entities, neighborhood = _extract_inmemory_ontology_neighborhood(
                store,
                lookup_terms,
                fuzzy_queries,
                sector=sector,
                hops=2,
            )

        # Map matched corpus entity IDs back to draft entity info
        matched_by_ckey: dict[str, dict[str, Any]] = {}
        matched_by_id: dict[str, dict[str, Any]] = {}
        for me in matched_entities:
            matched_by_ckey[str(me["canonical_key"])] = me
            matched_by_id[str(me["id"])] = me

        # Build draft provision -> draft canonical keys map
        draft_prov_by_id = {p.id: p for p in parsed.provisions}
        draft_prov_idx = {p.id: idx for idx, p in enumerate(parsed.provisions)}
        prov_to_draft_keys: dict[str, set[str]] = defaultdict(set)
        for m in draft_ontology.mentions:
            pid = str(m.get("provision_id") or "")
            ck = str(m.get("canonical_key") or "")
            if pid and ck in draft_ent_by_ckey:
                prov_to_draft_keys[pid].add(ck)

        # Fallback: match draft entity provision_codes to provision IDs
        pcode_to_pid = {p.provision_code: p.id for p in parsed.provisions}
        for ck, ent in draft_ent_by_ckey.items():
            for pc in ent.get("provision_codes") or []:
                mapped_pid = pcode_to_pid.get(pc)
                if mapped_pid:
                    prov_to_draft_keys[mapped_pid].add(ck)

        # Index corpus neighborhood relations & provisions
        corp_provs_by_id: dict[str, dict[str, Any]] = {
            str(p["id"]): p for p in neighborhood.get("provisions", [])
        }
        corp_rels = neighborhood.get("relations", [])

        # Map corpus entity_id -> list of incident relations (with hop, act, provision_id)
        corp_rels_by_ent: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in corp_rels:
            corp_rels_by_ent[str(r["source_entity_id"])].append(r)
            corp_rels_by_ent[str(r["target_entity_id"])].append(r)

        # Score candidate (draft_prov_id, corp_prov_id) pairs discovered via 1-hop and 2-hop graph paths
        pair_signals: dict[tuple[str, str], dict[str, Any]] = {}
        graph_paths_out: list[dict[str, Any]] = []
        seen_path_sigs: set[tuple[str, str, str, str]] = set()
        connected_acts_map: dict[str, dict[str, Any]] = {}

        for d_pid, d_ckeys in prov_to_draft_keys.items():
            d_prov = draft_prov_by_id.get(d_pid)
            if d_prov is None:
                continue
            if is_standard_legislative_boilerplate(d_prov.raw_text) or is_valid_cross_reference(d_prov.raw_text):
                continue

            for ck in d_ckeys:
                me = matched_by_ckey.get(ck)
                if not me:
                    continue
                ent_id = str(me["id"])
                ent_name = str(me["name"])
                ent_type = str(me["entity_type"])
                src_acts = int(me.get("source_act_count") or 1)
                w_ent = _hub_idf_weight(ent_type, src_acts) * float(me.get("match_score") or 1.0)

                for rel in corp_rels_by_ent.get(ent_id, []):
                    c_pid = str(rel.get("provision_id") or "")
                    c_prov = corp_provs_by_id.get(c_pid) if c_pid else None
                    act_id = str(rel.get("act_id") or (c_prov.get("act_id") if c_prov else "") or "")
                    act_title = str(rel.get("act_title") or (c_prov.get("act_title") if c_prov else "") or "")
                    rel_lbl = str(rel.get("relation_type") or "RELATED")
                    other_id = (
                        str(rel.get("target_entity_id"))
                        if str(rel.get("source_entity_id")) == ent_id
                        else str(rel.get("source_entity_id"))
                    )
                    other_name = (
                        str(rel.get("target_name") or "")
                        if str(rel.get("source_entity_id")) == ent_id
                        else str(rel.get("source_name") or "")
                    )
                    other_type = (
                        str(rel.get("target_type") or "")
                        if str(rel.get("source_entity_id")) == ent_id
                        else str(rel.get("source_type") or "")
                    )
                    other_acts = int(
                        (rel.get("target_act_count") if str(rel.get("source_entity_id")) == ent_id else rel.get("source_act_count"))
                        or 1
                    )

                    if c_prov and normalize_act_title(act_title) != draft_root_norm:
                        hop = int(rel.get("hop") or 1)
                        if ent_type == "StateOrgan" and src_acts > 250 and hop == 1:
                            hop_weight = w_ent * 0.55
                        else:
                            hop_weight = w_ent * (1.0 if hop == 1 else 0.85)

                        if hop >= 2 and other_type and other_type != "LegalAct":
                            hop_weight = max(hop_weight, 0.72 * _hub_idf_weight(other_type, other_acts))

                        pair_key = (d_pid, c_pid)
                        rec = pair_signals.setdefault(
                            pair_key,
                            {
                                "draft_prov": d_prov,
                                "corp_prov": c_prov,
                                "entities": [],
                                "entity_weights": [],
                                "paths": [],
                                "max_hop": hop,
                            },
                        )
                        if ent_name not in rec["entities"]:
                            rec["entities"].append(ent_name)
                            rec["entity_weights"].append(hop_weight)

                        c_pcode = str(c_prov.get("provision_code") or rel.get("provision_code") or "")
                        if hop == 1:
                            path_str = (
                                f"[Төсөл §{d_prov.provision_code}] → ({ent_name}: {ENTITY_TYPE_LABELS_MN.get(ent_type, ent_type)}) "
                                f"←({rel_lbl})— [{act_title} §{c_pcode}]"
                            )
                        else:
                            path_str = (
                                f"[Төсөл §{d_prov.provision_code}] → ({ent_name}) —({rel_lbl})→ "
                                f"({other_name}) ← [{act_title} §{c_pcode}]"
                            )
                        if path_str not in rec["paths"]:
                            rec["paths"].append(path_str)

                        act_url = resolve_verified_legalinfo_url(act_title, str(c_prov.get("source_url") or rel.get("source_url") or ""))
                        psig = (d_prov.provision_code, ent_name, act_title, c_pcode)
                        if psig not in seen_path_sigs and len(graph_paths_out) < 400:
                            seen_path_sigs.add(psig)
                            graph_paths_out.append(
                                {
                                    "hop_count": hop,
                                    "path_kind": _path_kind_from_entity(ent_type),
                                    "score": round(min(1.0, hop_weight), 4),
                                    "draft_provision_code": d_prov.provision_code,
                                    "shared_entity": ent_name,
                                    "shared_entity_type": ent_type,
                                    "relation_type": rel_lbl,
                                    "target_entity": other_name,
                                    "matched_act_id": act_id,
                                    "matched_act_title": act_title,
                                    "matched_provision_code": c_pcode,
                                    "matched_source_url": act_url,
                                    "draft_quote": d_prov.raw_text[:220],
                                    "corpus_quote": str(rel.get("evidence_quote") or c_prov.get("raw_text") or "")[:220],
                                    "path_text": path_str,
                                }
                            )

                        if act_id:
                            ca = connected_acts_map.setdefault(
                                act_id,
                                {
                                    "act_id": act_id,
                                    "title": act_title,
                                    "source_url": act_url,
                                    "sector": str(c_prov.get("sector") or rel.get("sector") or ""),
                                    "shared_entities": [],
                                    "hit_count": 0,
                                    "max_score": 0.0,
                                },
                            )
                            ca["hit_count"] += 1
                            ca["max_score"] = max(ca["max_score"], round(min(1.0, hop_weight), 4))
                            if ent_name not in ca["shared_entities"]:
                                ca["shared_entities"].append(ent_name)

                    # True 2-hop expansion through non-mega-hub intermediate neighbor `other_id`
                    if (
                        other_id
                        and other_id != ent_id
                        and other_acts <= 200
                        and (other_type != "LegalAct" or rel_lbl == "CITES_ACT")
                    ):
                        hop2_weight = min(0.88, 0.78 * _hub_idf_weight(other_type, other_acts))
                        for rel2 in corp_rels_by_ent.get(other_id, [])[:12]:
                            if str(rel2.get("id")) == str(rel.get("id")) or str(rel2.get("act_id")) == act_id:
                                continue
                            c_pid2 = str(rel2.get("provision_id") or "")
                            c_prov2 = corp_provs_by_id.get(c_pid2) if c_pid2 else None
                            if not c_prov2:
                                continue
                            act2_id = str(rel2.get("act_id") or c_prov2.get("act_id") or "")
                            act2_title = str(rel2.get("act_title") or c_prov2.get("act_title") or "")
                            if normalize_act_title(act2_title) == draft_root_norm:
                                continue

                            rel2_lbl = str(rel2.get("relation_type") or "RELATED")
                            c_pcode2 = str(c_prov2.get("provision_code") or rel2.get("provision_code") or "")
                            path2_str = (
                                f"[Төсөл §{d_prov.provision_code}] → ({ent_name}) —({rel_lbl})→ "
                                f"({other_name}) ←({rel2_lbl})— [{act2_title} §{c_pcode2}]"
                            )
                            pk2 = (d_pid, c_pid2)
                            rec2 = pair_signals.setdefault(
                                pk2,
                                {
                                    "draft_prov": d_prov,
                                    "corp_prov": c_prov2,
                                    "entities": [],
                                    "entity_weights": [],
                                    "paths": [],
                                    "max_hop": 2,
                                },
                            )
                            bridge_label = other_name or ent_name
                            if bridge_label not in rec2["entities"]:
                                rec2["entities"].append(bridge_label)
                                rec2["entity_weights"].append(hop2_weight)
                            if path2_str not in rec2["paths"]:
                                rec2["paths"].append(path2_str)

                            act2_url = resolve_verified_legalinfo_url(
                                act2_title, str(c_prov2.get("source_url") or rel2.get("source_url") or "")
                            )
                            psig2 = (d_prov.provision_code, f"2:{ent_name}->{bridge_label}", act2_title, c_pcode2)
                            if psig2 not in seen_path_sigs and len(graph_paths_out) < 400:
                                seen_path_sigs.add(psig2)
                                graph_paths_out.append(
                                    {
                                        "hop_count": 2,
                                        "path_kind": _path_kind_from_entity(other_type or ent_type),
                                        "score": round(min(1.0, hop2_weight), 4),
                                        "draft_provision_code": d_prov.provision_code,
                                        "shared_entity": bridge_label,
                                        "shared_entity_type": other_type or ent_type,
                                        "relation_type": rel2_lbl,
                                        "target_entity": ent_name,
                                        "matched_act_id": act2_id,
                                        "matched_act_title": act2_title,
                                        "matched_provision_code": c_pcode2,
                                        "matched_source_url": act2_url,
                                        "draft_quote": d_prov.raw_text[:220],
                                        "corpus_quote": str(rel2.get("evidence_quote") or c_prov2.get("raw_text") or "")[:220],
                                        "path_text": path2_str,
                                    }
                                )
                            if act2_id:
                                ca2 = connected_acts_map.setdefault(
                                    act2_id,
                                    {
                                        "act_id": act2_id,
                                        "title": act2_title,
                                        "source_url": act2_url,
                                        "sector": str(c_prov2.get("sector") or rel2.get("sector") or ""),
                                        "shared_entities": [],
                                        "hit_count": 0,
                                        "max_score": 0.0,
                                    },
                                )
                                ca2["hit_count"] += 1
                                ca2["max_score"] = max(ca2["max_score"], round(min(1.0, hop2_weight), 4))
                                if bridge_label not in ca2["shared_entities"]:
                                    ca2["shared_entities"].append(bridge_label)

        # Fuse with existing vector_candidates & promote high-specificity Graph-only candidates
        fused_candidates: list[CandidateOverlap] = []
        existing_pairs: set[tuple[str, str]] = set()

        for cand in vector_candidates:
            pk = (cand.draft_provision_id, cand.matched_provision_id)
            existing_pairs.add(pk)
            sig = pair_signals.get(pk)
            if sig:
                best_w = max(sig["entity_weights"]) if sig["entity_weights"] else 0.0
                multi_bonus = 0.10 * min(3, max(0, len(sig["entities"]) - 1))
                g_score = round(min(1.0, best_w + multi_bonus), 4)
                cand.retrieval_source = "hybrid+graph_rag"
                cand.graph_score = g_score
                cand.graph_paths = sig["paths"][:4]
                cand.shared_entities = sig["entities"][:6]
                cand.combined_score = round(min(1.0, cand.combined_score + min(0.14, 0.16 * g_score)), 4)
            fused_candidates.append(cand)

        # Score and add Graph-only pairs not yet retrieved by vector search
        graph_only_scored: list[tuple[float, CandidateOverlap]] = []
        for (d_pid, c_pid), sig in pair_signals.items():
            if (d_pid, c_pid) in existing_pairs:
                continue
            d_prov = sig["draft_prov"]
            c_prov = sig["corp_prov"]
            best_w = max(sig["entity_weights"]) if sig["entity_weights"] else 0.0
            multi_bonus = 0.12 * min(3, max(0, len(sig["entities"]) - 1))
            g_score = round(min(1.0, best_w + multi_bonus), 4)
            lex_val = lexical_jaccard(d_prov.raw_text, str(c_prov.get("raw_text") or ""))

            if g_score < 0.45 and not (g_score >= 0.32 and lex_val >= 0.18):
                continue

            cos_val = 0.0
            if draft_embeddings is not None:
                d_idx = draft_prov_idx.get(d_pid)
                c_vec = _parse_pg_vec(c_prov.get("embedding_str") or c_prov.get("embedding"))
                if d_idx is not None and c_vec is not None and c_vec.size == draft_embeddings.shape[1]:
                    cos_val = float(max(0.0, min(1.0, float(np.dot(draft_embeddings[d_idx], c_vec)))))

            comb = round(min(0.96, 0.56 * g_score + 0.28 * cos_val + 0.16 * lex_val), 4)
            act_title = str(c_prov.get("act_title") or "")
            act_url = resolve_verified_legalinfo_url(act_title, str(c_prov.get("source_url") or ""))
            term_match_str = None
            for en in sig["entities"]:
                me = next((m for m in matched_entities if m["name"] == en), None)
                if me and me.get("entity_type") == "LegalTerm":
                    term_match_str = en
                    break

            cand_obj = CandidateOverlapWithSource(
                draft_provision_id=d_pid,
                draft_provision_code=d_prov.provision_code,
                draft_raw_text=d_prov.raw_text,
                draft_contextual_text=d_prov.contextual_text,
                draft_article_title=d_prov.article_title,
                matched_act_id=str(c_prov.get("act_id") or ""),
                matched_act_title=act_title,
                matched_source_url=act_url,
                matched_provision_id=c_pid,
                matched_provision_code=str(c_prov.get("provision_code") or ""),
                matched_raw_text=str(c_prov.get("raw_text") or ""),
                matched_contextual_text=str(c_prov.get("contextual_text") or c_prov.get("raw_text") or ""),
                matched_article_title=str(c_prov.get("article_title") or ""),
                cosine_similarity=round(cos_val, 4),
                lexical_similarity=lex_val,
                combined_score=comb,
                term_match=term_match_str,
                retrieval_source="graph_rag",
                graph_score=g_score,
                graph_paths=sig["paths"][:4],
                shared_entities=sig["entities"][:6],
            )
            graph_only_scored.append((comb, cand_obj))

        graph_only_scored.sort(key=lambda item: item[0], reverse=True)
        added_per_prov: dict[str, int] = defaultdict(int)
        graph_candidates_added = 0
        for _score, g_cand in graph_only_scored:
            if graph_candidates_added >= max_total_graph_candidates:
                break
            if added_per_prov[g_cand.draft_provision_id] >= max_graph_candidates_per_prov:
                continue
            added_per_prov[g_cand.draft_provision_id] += 1
            fused_candidates.append(g_cand)
            graph_candidates_added += 1

        fused_candidates.sort(key=lambda c: c.combined_score, reverse=True)

        # Build bounded SVG/UI visualization subgraph: Draft Root -> Shared Entities -> Connected Laws
        top_paths = _select_balanced_paths(graph_paths_out, max_out=40, hop2_cap=12)
        connected_laws = sorted(
            connected_acts_map.values(),
            key=lambda x: (-float(x["max_score"]), -int(x["hit_count"])),
        )[:25]

        subgraph_nodes: list[dict[str, Any]] = [
            {
                "id": "draft:root",
                "label": parsed.title,
                "type": "DraftBill",
                "column": "draft",
                "source_act_count": 1,
                "verified": True,
            }
        ]
        seen_sub_nodes: set[str] = {"draft:root"}
        subgraph_edges: list[dict[str, Any]] = []
        seen_sub_edges: set[tuple[str, str, str]] = set()

        for ent in draft_ontology.entities[:24]:
            ck = str(ent["canonical_key"])
            if ent.get("entity_type") == "LegalAct" and ent.get("normalized_name") == draft_root_norm:
                continue
            nid = f"ent:{ck}"
            is_matched = ck in matched_by_ckey
            if nid not in seen_sub_nodes:
                seen_sub_nodes.add(nid)
                subgraph_nodes.append(
                    {
                        "id": nid,
                        "entity_id": matched_by_ckey[ck]["id"] if is_matched else "",
                        "label": ent["name"],
                        "type": ent["entity_type"],
                        "column": "entity",
                        "matched": is_matched,
                        "source_act_count": matched_by_ckey[ck]["source_act_count"] if is_matched else 1,
                        "evidence": ent.get("evidence") or "",
                        "verified": bool(ent.get("verified", True)),
                    }
                )
            ek = ("draft:root", nid, "CONTAINS")
            if ek not in seen_sub_edges:
                seen_sub_edges.add(ek)
                subgraph_edges.append(
                    {
                        "source": "draft:root",
                        "target": nid,
                        "relation_type": "EXTRACTED",
                        "hop": 1,
                        "evidence": ent.get("evidence") or "",
                    }
                )

        for p in top_paths[:35]:
            ent_ck = next(
                (ck for ck, e in draft_ent_by_ckey.items() if e["name"] == p["shared_entity"]),
                None,
            )
            ent_nid = f"ent:{ent_ck}" if ent_ck else f"ent:{p['shared_entity']}"
            law_nid = f"law:{p['matched_act_id'] or p['matched_act_title']}"
            if ent_nid not in seen_sub_nodes and len(subgraph_nodes) < 48:
                seen_sub_nodes.add(ent_nid)
                subgraph_nodes.append(
                    {
                        "id": ent_nid,
                        "label": p["shared_entity"],
                        "type": p["shared_entity_type"],
                        "column": "entity",
                        "matched": True,
                        "verified": True,
                    }
                )
            if law_nid not in seen_sub_nodes and len(subgraph_nodes) < 55:
                seen_sub_nodes.add(law_nid)
                subgraph_nodes.append(
                    {
                        "id": law_nid,
                        "label": p["matched_act_title"],
                        "type": "LegalAct",
                        "column": "law",
                        "source_url": p["matched_source_url"],
                        "verified": True,
                    }
                )
            ek2 = (ent_nid, law_nid, p["relation_type"])
            if ek2 not in seen_sub_edges and ent_nid in seen_sub_nodes and law_nid in seen_sub_nodes:
                seen_sub_edges.add(ek2)
                subgraph_edges.append(
                    {
                        "source": ent_nid,
                        "target": law_nid,
                        "relation_type": p["relation_type"],
                        "hop": p["hop_count"],
                        "provision_code": p["matched_provision_code"],
                        "evidence": p["corpus_quote"],
                        "source_url": p["matched_source_url"],
                    }
                )

        hybrid_fused_cnt = sum(1 for c in fused_candidates if getattr(c, "retrieval_source", "") == "hybrid+graph_rag")
        mermaid_txt = self._build_mermaid(subgraph_nodes, subgraph_edges)

        payload: dict[str, Any] = {
            "engine": draft_ontology.engine,
            "engine_version": draft_ontology.engine_version,
            "strategy": draft_ontology.strategy,
            "schema_mode": draft_ontology.schema_mode,
            "used_llm": draft_ontology.used_llm,
            "stats": {
                "draft_entities": len(draft_ontology.entities),
                "draft_relations": len(draft_ontology.relations),
                "verified_facts": draft_ontology.verified_facts,
                "held_facts": draft_ontology.held_facts,
                "matched_corpus_entities": len(matched_entities),
                "graph_paths": len(graph_paths_out),
                "graph_candidates_added": graph_candidates_added,
                "hybrid_graph_fused": hybrid_fused_cnt,
            },
            "draft_entities": draft_ontology.entities[:80],
            "draft_relations": draft_ontology.relations[:120],
            "held": draft_ontology.held[:40],
            "matched_entities": [
                {
                    "id": m["id"],
                    "entity_type": m["entity_type"],
                    "name": m["name"],
                    "source_act_count": m.get("source_act_count", 1),
                    "match_kind": m.get("match_kind", "exact"),
                    "match_score": m.get("match_score", 1.0),
                }
                for m in matched_entities[:40]
            ],
            "paths": top_paths,
            "connected_laws": connected_laws,
            "subgraph": {"nodes": subgraph_nodes, "edges": subgraph_edges},
            "mermaid": mermaid_txt,
            "warnings": draft_ontology.warnings,
        }
        return fused_candidates, payload

    def _empty_payload(self, draft_ontology: DraftOntologyResult) -> dict[str, Any]:
        return {
            "engine": draft_ontology.engine,
            "engine_version": draft_ontology.engine_version,
            "strategy": draft_ontology.strategy,
            "schema_mode": draft_ontology.schema_mode,
            "used_llm": draft_ontology.used_llm,
            "stats": {
                "draft_entities": len(draft_ontology.entities),
                "draft_relations": len(draft_ontology.relations),
                "verified_facts": draft_ontology.verified_facts,
                "held_facts": draft_ontology.held_facts,
                "matched_corpus_entities": 0,
                "graph_paths": 0,
                "graph_candidates_added": 0,
                "hybrid_graph_fused": 0,
            },
            "draft_entities": draft_ontology.entities[:80],
            "draft_relations": draft_ontology.relations[:120],
            "held": draft_ontology.held[:40],
            "matched_entities": [],
            "paths": [],
            "connected_laws": [],
            "subgraph": {"nodes": [], "edges": []},
            "mermaid": "graph LR",
            "warnings": draft_ontology.warnings,
        }

    def query(
        self,
        query_text: str,
        store: Any,
        *,
        sector: Optional[str] = None,
        hops: int = 2,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Interactive Graph RAG query across the 720-law ontology corpus."""
        clean_q = (query_text or "").strip()
        if not clean_q:
            return {
                "query": "",
                "extracted_entities": [],
                "matched_entities": [],
                "paths": [],
                "connected_laws": [],
                "grounded_provisions": [],
                "subgraph": {"nodes": [], "edges": []},
                "mermaid": "graph LR",
                "disclaimer": PRELIMINARY_DISCLAIMER_MN,
            }

        bundle = extract_statutory_ontology_from_provisions(
            act_title="Лавлагаа",
            provisions=[{"id": "q0", "provision_code": "1.1", "raw_text": clean_q}],
            act_type="Хуулийн төсөл",
        )
        terms: list[tuple[str, str]] = [
            (e["entity_type"], e["normalized_name"])
            for e in bundle.entities
            if not (e["entity_type"] == "LegalAct" and e["normalized_name"] == normalize_act_title("Лавлагаа"))
        ]

        # Add full query + meaningful Cyrillic keywords for fuzzy/exact entity matching
        fuzzy_queries: list[str] = [clean_q]
        words = [
            w for w in re.findall(r"[А-ЯӨҮЁа-яөүёA-Za-z0-9\-]{3,}", clean_q)
            if w.lower() not in MN_STOPWORDS
        ]
        if len(words) >= 2:
            for i in range(len(words) - 1):
                phrase = f"{words[i]} {words[i + 1]}"
                fuzzy_queries.append(phrase)
                terms.append(("", normalize_entity_name(phrase)))
        for w in words[:8]:
            terms.append(("", normalize_entity_name(w)))
            fuzzy_queries.append(w)

        if hasattr(store, "find_ontology_entities") and hasattr(store, "get_ontology_neighborhood"):
            matched_entities = store.find_ontology_entities(terms, fuzzy_queries=fuzzy_queries, limit=30)
            matched_ids = [m["id"] for m in matched_entities]
            neighborhood = store.get_ontology_neighborhood(
                matched_ids,
                sector=sector,
                hops=hops,
                limit_relations=160,
                limit_provisions=max(40, int(limit) * 2),
                include_embeddings=False,
            )
        else:
            matched_entities, neighborhood = _extract_inmemory_ontology_neighborhood(
                store,
                terms,
                fuzzy_queries,
                sector=sector,
                hops=hops,
            )

        provs_by_id = {str(p["id"]): p for p in neighborhood.get("provisions", [])}
        rels = neighborhood.get("relations", [])

        paths: list[dict[str, Any]] = []
        laws_map: dict[str, dict[str, Any]] = {}
        subgraph_nodes: list[dict[str, Any]] = [
            {"id": "query:root", "label": clean_q[:60], "type": "Query", "column": "draft"}
        ]
        seen_nodes: set[str] = {"query:root"}
        subgraph_edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        for me in matched_entities[:16]:
            nid = f"ent:{me['id']}"
            if nid not in seen_nodes:
                seen_nodes.add(nid)
                subgraph_nodes.append(
                    {
                        "id": nid,
                        "entity_id": me["id"],
                        "label": me["name"],
                        "type": me["entity_type"],
                        "column": "entity",
                        "source_act_count": me.get("source_act_count", 1),
                    }
                )
            ek = ("query:root", nid, "QUERY_MATCH")
            if ek not in seen_edges:
                seen_edges.add(ek)
                subgraph_edges.append({"source": "query:root", "target": nid, "relation_type": "MATCHED", "hop": 0})

        matched_id_set = {str(m["id"]) for m in matched_entities}
        for r in rels:
            act_id = str(r.get("act_id") or "")
            act_title = str(r.get("act_title") or "")
            act_url = resolve_verified_legalinfo_url(act_title, str(r.get("source_url") or ""))
            src_id = str(r["source_entity_id"])
            tgt_id = str(r["target_entity_id"])
            anchor_id = src_id if src_id in matched_id_set else tgt_id
            other_id = tgt_id if anchor_id == src_id else src_id
            anchor_name = r.get("source_name") if anchor_id == src_id else r.get("target_name")
            other_name = r.get("target_name") if anchor_id == src_id else r.get("source_name")
            score = _hub_idf_weight(
                str(r.get("target_type") or r.get("source_type") or "StateOrgan"),
                int(r.get("target_act_count") or r.get("source_act_count") or 1),
            )

            paths.append(
                {
                    "hop_count": int(r.get("hop") or 1),
                    "score": score,
                    "relation_type": r.get("relation_type"),
                    "source_entity": r.get("source_name"),
                    "target_entity": r.get("target_name"),
                    "act_id": act_id,
                    "act_title": act_title,
                    "provision_code": r.get("provision_code") or "",
                    "source_url": act_url,
                    "evidence_quote": r.get("evidence_quote") or "",
                    "path_text": f"({anchor_name}) —[{r.get('relation_type')}]→ ({other_name}) · {act_title} §{r.get('provision_code') or ''}",
                }
            )

            if act_id:
                ca = laws_map.setdefault(
                    act_id,
                    {
                        "act_id": act_id,
                        "title": act_title,
                        "source_url": act_url,
                        "sector": r.get("sector") or "",
                        "hit_count": 0,
                        "max_score": 0.0,
                        "shared_entities": [],
                    },
                )
                ca["hit_count"] += 1
                ca["max_score"] = max(ca["max_score"], score)
                for nm in (anchor_name, other_name):
                    if nm and nm not in ca["shared_entities"]:
                        ca["shared_entities"].append(nm)

            e_nid = f"ent:{anchor_id}"
            l_nid = f"law:{act_id}"
            if e_nid in seen_nodes and l_nid not in seen_nodes and len(subgraph_nodes) < 48:
                seen_nodes.add(l_nid)
                subgraph_nodes.append(
                    {
                        "id": l_nid,
                        "label": act_title,
                        "type": "LegalAct",
                        "column": "law",
                        "source_url": act_url,
                    }
                )
            if e_nid in seen_nodes and l_nid in seen_nodes:
                ek2 = (e_nid, l_nid, str(r.get("relation_type") or ""))
                if ek2 not in seen_edges and len(subgraph_edges) < 75:
                    seen_edges.add(ek2)
                    subgraph_edges.append(
                        {
                            "source": e_nid,
                            "target": l_nid,
                            "relation_type": r.get("relation_type"),
                            "hop": int(r.get("hop") or 1),
                            "provision_code": r.get("provision_code") or "",
                            "evidence": r.get("evidence_quote") or "",
                            "source_url": act_url,
                        }
                    )
            _ = other_id

        max_out = max(1, int(limit) * 2)
        balanced_paths = _select_balanced_paths(
            paths,
            max_out=max_out,
            hop2_cap=max(6, int(max_out * 0.35)),
        )
        grounded_provs = []
        for p in list(provs_by_id.values())[: int(limit)]:
            grounded_provs.append(
                {
                    "provision_id": p["id"],
                    "act_id": p["act_id"],
                    "act_title": p["act_title"],
                    "provision_code": p.get("provision_code") or "",
                    "article_title": p.get("article_title") or "",
                    "raw_text": p.get("raw_text") or "",
                    "sector": p.get("sector") or "",
                    "source_url": resolve_verified_legalinfo_url(p["act_title"], p.get("source_url") or ""),
                }
            )

        connected_laws = sorted(
            laws_map.values(),
            key=lambda x: (-float(x["max_score"]), -int(x["hit_count"])),
        )[: int(limit)]

        return {
            "query": clean_q,
            "extracted_entities": [
                e for e in bundle.entities
                if not (e["entity_type"] == "LegalAct" and e["normalized_name"] == normalize_act_title("Лавлагаа"))
            ],
            "matched_entities": [
                {
                    "id": m["id"],
                    "entity_type": m["entity_type"],
                    "name": m["name"],
                    "source_act_count": m.get("source_act_count", 1),
                    "match_kind": m.get("match_kind", "exact"),
                    "match_score": m.get("match_score", 1.0),
                }
                for m in matched_entities
            ],
            "paths": balanced_paths,
            "connected_laws": connected_laws,
            "grounded_provisions": grounded_provs,
            "subgraph": {"nodes": subgraph_nodes, "edges": subgraph_edges},
            "mermaid": self._build_mermaid(subgraph_nodes, subgraph_edges),
            "disclaimer": PRELIMINARY_DISCLAIMER_MN,
        }
