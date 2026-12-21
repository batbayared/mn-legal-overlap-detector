"""Wrapper around the stateless `ontology-anything` CLI with Mongolian schema & plugin support."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from mn_legal_overlap_mvp import ParsedActResult
from ontology.statutory_extractor import (
    extract_statutory_ontology_from_provisions,
    normalize_act_title,
    normalize_entity_name,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = _PROJECT_ROOT / "ontology" / "mn_legal_schema.yaml"
DEFAULT_PLUGIN_PATH = _PROJECT_ROOT / "ontology" / "mn_legal_plugin.py"
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "ontology" / "ontology_config.toml"

_ALLOWED_EXPORT_FORMATS = {"property_graph", "mermaid", "turtle", "json_ld", "graphml"}


def resolve_ontology_anything_bin() -> Optional[str]:
    """Locate the `ontology-anything` binary from env, PATH, or standard install locations."""
    env_bin = (os.getenv("ONTOLOGY_ANYTHING_BIN") or "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    which_bin = shutil.which("ontology-anything")
    if which_bin:
        return which_bin
    for candidate in (
        Path("/usr/local/bin/ontology-anything"),
        Path.home() / ".local" / "bin" / "ontology-anything",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


@dataclass
class DraftOntologyResult:
    """Merged verified ontology extracted from a draft bill."""

    engine: str = "ontology-anything"
    engine_version: str = ""
    strategy: str = "mn_legal_statutory"
    schema_mode: str = "strict"
    used_llm: bool = False
    entities: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    mentions: list[dict[str, Any]] = field(default_factory=list)
    held: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verified_facts: int = 0
    held_facts: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class OntologyAnythingEngine:
    """Invokes `ontology-anything` CLI with deterministic + optional OpenRouter hybrid enrichment."""

    def __init__(
        self,
        binary_path: Optional[str] = None,
        schema_path: Optional[Path] = None,
        plugin_path: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self.binary_path = binary_path if binary_path is not None else resolve_ontology_anything_bin()
        self.schema_path = Path(schema_path or DEFAULT_SCHEMA_PATH)
        self.plugin_path = Path(plugin_path or DEFAULT_PLUGIN_PATH)
        self.config_path = Path(config_path or DEFAULT_CONFIG_PATH)
        self._cached_status: Optional[dict[str, Any]] = None

    def status(self, force_refresh: bool = False) -> dict[str, Any]:
        """Return availability and version of the `ontology-anything` CLI binary."""
        if self._cached_status is not None and not force_refresh:
            return dict(self._cached_status)
        bin_path = self.binary_path or resolve_ontology_anything_bin()
        self.binary_path = bin_path
        if not bin_path:
            st = {
                "available": False,
                "version": "",
                "binary_path": "",
                "schema_path": str(self.schema_path),
                "plugin_path": str(self.plugin_path),
            }
            self._cached_status = st
            return dict(st)

        version_str = ""
        avail = False
        try:
            proc = subprocess.run(
                [bin_path, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                avail = True
                version_str = (proc.stdout or proc.stderr or "").strip()
        except Exception as exc:
            logger.warning("ontology-anything --version check failed: %s", exc)

        st = {
            "available": avail,
            "version": version_str,
            "binary_path": bin_path,
            "schema_path": str(self.schema_path),
            "plugin_path": str(self.plugin_path),
        }
        self._cached_status = st
        return dict(st)

    def _run_cli_extract(
        self,
        text: str,
        *,
        title: str,
        strategy: str,
        mode: str = "strict",
        output_format: str = "property_graph",
        llm_model: Optional[str] = None,
        timeout_secs: int = 45,
    ) -> tuple[Optional[dict[str, Any] | str], Optional[str]]:
        bin_path = self.binary_path or resolve_ontology_anything_bin()
        if not bin_path:
            return None, "ontology-anything CLI суугаагүй байна"

        if output_format not in _ALLOWED_EXPORT_FORMATS:
            output_format = "property_graph"

        with tempfile.TemporaryDirectory(prefix="oa_draft_") as tmpdir:
            in_path = Path(tmpdir) / "draft.txt"
            payload_text = f"ХУУЛИЙН НЭР: {title}\n{text}" if not text.lstrip().startswith("ХУУЛИЙН НЭР:") else text
            in_path.write_text(payload_text, encoding="utf-8")

            cmd = [
                bin_path,
                "extract",
                str(in_path),
                "--schema",
                str(self.schema_path),
                "--strategy",
                strategy,
                "-m",
                mode,
                "--title",
                title,
                "-f",
                output_format,
            ]
            if llm_model and llm_model not in {"auto", "two-tier-default"}:
                cmd.extend(["--model", str(llm_model)])

            env = os.environ.copy()
            if self.config_path.is_file():
                env["ONTOLOGY_CONFIG"] = str(self.config_path)

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=timeout_secs,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return None, f"ontology-anything ({strategy}) хугацаа хэтэрлээ ({timeout_secs}с)"
            except Exception as exc:
                return None, f"ontology-anything ({strategy}) алдаа: {exc}"

            if proc.returncode not in (0, 3):
                err_tail = (proc.stderr or proc.stdout or "").strip()[-240:]
                return None, f"ontology-anything ({strategy}) код {proc.returncode}: {err_tail}"

            stdout = (proc.stdout or "").strip()
            if output_format in {"mermaid", "turtle", "graphml"}:
                return stdout, None
            try:
                return json.loads(stdout), None
            except json.JSONDecodeError as exc:
                return None, f"ontology-anything JSON алдаа: {exc}"

    def extract_draft_ontology(
        self,
        parsed: ParsedActResult,
        full_text: str,
        *,
        use_llm: bool = False,
        llm_model: Optional[str] = None,
        timeout_secs: int = 45,
    ) -> DraftOntologyResult:
        """Extract verified ontology from a draft bill via `ontology-anything` CLI + provision mapping."""
        st = self.status()
        warnings: list[str] = []

        # Build canonical provision-aligned statutory bundle (always has exact provision_id & provision_code)
        stat_bundle = extract_statutory_ontology_from_provisions(
            act_title=parsed.title,
            provisions=parsed.provisions,
            definitions=parsed.definitions,
            act_type="Хуулийн төсөл",
        )

        # Format clean text with provision markers for `ontology-anything` CLI verification
        if parsed.provisions:
            formatted_lines = [f"ХУУЛИЙН НЭР: {parsed.title}"]
            for p in parsed.provisions:
                prefix = f"{p.provision_code}. " if p.provision_code and not p.raw_text.startswith(p.provision_code) else ""
                formatted_lines.append(f"{prefix}{p.raw_text}")
            cli_text = "\n".join(formatted_lines)
        else:
            cli_text = full_text

        entities_by_key: dict[str, dict[str, Any]] = {
            e["canonical_key"]: {
                **e,
                "by": "source",
                "verified": True,
                "provision_codes": [],
            }
            for e in stat_bundle.entities
        }
        prov_codes_by_ent: dict[str, list[str]] = {}
        for m in stat_bundle.mentions:
            ck = m["canonical_key"]
            pc = str(m.get("provision_code") or "")
            if pc:
                lst = prov_codes_by_ent.setdefault(ck, [])
                if pc not in lst:
                    lst.append(pc)
        for ck, ent in entities_by_key.items():
            ent["provision_codes"] = prov_codes_by_ent.get(ck, [])

        relations_out: list[dict[str, Any]] = list(stat_bundle.relations)
        seen_rel: set[tuple[str, str, str, str]] = {
            (r["relation_type"], r["source_key"], r["target_key"], r.get("provision_code") or "")
            for r in relations_out
        }
        held_items: list[dict[str, Any]] = []
        cli_meta: dict[str, Any] = {}

        # Pass 1: Run `ontology-anything` CLI with `mn_legal_plugin.py` (0 MNT, exact evidence check)
        if st["available"] and self.plugin_path.is_file():
            pg_data, err = self._run_cli_extract(
                cli_text,
                title=parsed.title,
                strategy=str(self.plugin_path),
                mode="strict",
                output_format="property_graph",
                timeout_secs=timeout_secs,
            )
            if err:
                warnings.append(err)
            elif isinstance(pg_data, dict):
                cli_meta = dict(pg_data.get("meta") or {})
                held_items.extend(list(pg_data.get("held") or []))
                # Annotate verified status from ontology-anything verifier
                verified_keys: set[str] = set()
                for ce in pg_data.get("entities") or []:
                    etype = str(ce.get("type") or "")
                    props = dict(ce.get("properties") or {})
                    ename = str(props.get("name") or "").strip()
                    if not etype or not ename:
                        continue
                    norm = normalize_act_title(ename) if etype == "LegalAct" else normalize_entity_name(ename)
                    ck = f"{etype}:{norm}"
                    provs = ce.get("provenance") or []
                    is_ver = all(bool(p.get("verified", True)) for p in provs) if provs else True
                    if is_ver:
                        verified_keys.add(ck)
                    if ck in entities_by_key:
                        entities_by_key[ck]["verified"] = is_ver
                        entities_by_key[ck]["by"] = str(ce.get("by") or "source")

        # Pass 2: Hybrid OpenRouter `grounded_v17` enrichment (ONLY when use_llm=True and API key present)
        ai_mode = (os.getenv("AI_MODE") or "cloud").strip().lower()
        openrouter_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
        used_llm = False
        active_strategy = "mn_legal_statutory"
        active_mode = "strict"

        if use_llm and ai_mode != "offline" and openrouter_key and st["available"]:
            # Budget-bounded excerpt so single draft stays fast (<30s); use fast config model unless overridden
            capped_text = cli_text[:18000]
            eff_model = (os.getenv("ONTOLOGY_LLM_MODEL") or "").strip() or None
            _ = llm_model
            llm_pg, llm_err = self._run_cli_extract(
                capped_text,
                title=parsed.title,
                strategy="grounded_v17",
                mode="hybrid",
                output_format="property_graph",
                llm_model=eff_model,
                timeout_secs=timeout_secs,
            )
            if llm_err:
                warnings.append(f"LLM онтологи баяжуулалт алгаслаа: {llm_err}")
            elif isinstance(llm_pg, dict):
                used_llm = True
                active_strategy = "mn_legal_statutory+grounded_v17"
                active_mode = "hybrid"
                held_items.extend(list(llm_pg.get("held") or []))

                id_to_ckey: dict[str, str] = {}
                for le in llm_pg.get("entities") or []:
                    lid = str(le.get("id") or "")
                    etype = str(le.get("type") or "")
                    props = dict(le.get("properties") or {})
                    ename = str(props.get("name") or "").strip()
                    if not etype or not ename:
                        continue
                    norm = normalize_act_title(ename) if etype == "LegalAct" else normalize_entity_name(ename)
                    ck = f"{etype}:{norm}"
                    if lid:
                        id_to_ckey[lid] = ck
                    provs = le.get("provenance") or []
                    ev = str((provs[0].get("evidence") if provs else "") or ename)
                    is_ver = any(bool(p.get("verified", True)) for p in provs) if provs else True
                    if not is_ver:
                        continue
                    if ck not in entities_by_key:
                        entities_by_key[ck] = {
                            "canonical_key": ck,
                            "entity_type": etype,
                            "name": ename,
                            "normalized_name": norm,
                            "properties": props,
                            "evidence": ev[:220],
                            "by": str(le.get("by") or "ai:grounded_v17"),
                            "verified": True,
                            "provision_codes": [],
                        }

                for lr in llm_pg.get("relations") or []:
                    rtype = str(lr.get("type") or "").strip()
                    src_ck = id_to_ckey.get(str(lr.get("source_id") or ""))
                    tgt_ck = id_to_ckey.get(str(lr.get("target_id") or ""))
                    if not rtype or not src_ck or not tgt_ck or src_ck == tgt_ck:
                        continue
                    provs = lr.get("provenance") or []
                    ev = str((provs[0].get("evidence") if provs else "") or "")
                    rk = (rtype, src_ck, tgt_ck, "")
                    # Also avoid duplicating same triple even with provision_code
                    if rk in seen_rel or any(
                        r["relation_type"] == rtype and r["source_key"] == src_ck and r["target_key"] == tgt_ck
                        for r in relations_out
                    ):
                        continue
                    seen_rel.add(rk)
                    relations_out.append(
                        {
                            "relation_type": rtype,
                            "source_key": src_ck,
                            "target_key": tgt_ck,
                            "provision_id": None,
                            "provision_code": "",
                            "evidence_quote": ev[:360],
                            "locator": "LLM grounded_v17",
                            "confidence": float(lr.get("confidence") or 0.9),
                            "verified": True,
                            "strategy": "grounded_v17",
                        }
                    )

        entities_list = list(entities_by_key.values())
        verified_cnt = sum(1 for e in entities_list if e.get("verified", True)) + sum(
            1 for r in relations_out if r.get("verified", True)
        )

        return DraftOntologyResult(
            engine="ontology-anything" if st["available"] else "statutory_fallback",
            engine_version=st["version"] or "fallback",
            strategy=active_strategy,
            schema_mode=active_mode,
            used_llm=used_llm,
            entities=entities_list,
            relations=relations_out,
            mentions=stat_bundle.mentions,
            held=held_items,
            warnings=warnings,
            verified_facts=verified_cnt,
            held_facts=len(held_items),
            meta=cli_meta,
        )

    def export_formatted(
        self,
        raw_text: str,
        *,
        title: str = "Хуулийн төсөл",
        output_format: str = "property_graph",
        use_llm: bool = False,
        llm_model: Optional[str] = None,
        timeout_secs: int = 45,
    ) -> dict[str, Any]:
        """Extract ontology in any supported `ontology-anything` format (`property_graph`, `mermaid`, `turtle`, `json_ld`, `graphml`)."""
        fmt = output_format if output_format in _ALLOWED_EXPORT_FORMATS else "property_graph"
        ai_mode = (os.getenv("AI_MODE") or "cloud").strip().lower()
        openrouter_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()

        use_grounded = bool(use_llm and ai_mode != "offline" and openrouter_key)
        strategy = "grounded_v17" if use_grounded else str(self.plugin_path)
        mode = "hybrid" if use_grounded else "strict"

        st = self.status()
        if not st["available"]:
            # Pure fallback for property_graph / mermaid when CLI binary is missing
            lines = [{"id": f"l{i}", "provision_code": str(i + 1), "raw_text": ln.strip()} for i, ln in enumerate(raw_text.splitlines()) if ln.strip()]
            bundle = extract_statutory_ontology_from_provisions(act_title=title, provisions=lines, act_type="Хуулийн төсөл")
            if fmt == "mermaid":
                m_lines = ["graph LR"]
                id_map = {e["canonical_key"]: f"n_{i}" for i, e in enumerate(bundle.entities)}
                for e in bundle.entities:
                    nid = id_map[e["canonical_key"]]
                    safe_lbl = e["name"].replace('"', "'")
                    m_lines.append(f'  {nid}["{safe_lbl}<br/><i>{e["entity_type"]}</i>"]')
                for r in bundle.relations:
                    s_id = id_map.get(r["source_key"])
                    t_id = id_map.get(r["target_key"])
                    if s_id and t_id:
                        m_lines.append(f'  {s_id} -->|"{r["relation_type"]}"| {t_id}')
                return {"format": fmt, "engine": "statutory_fallback", "content": "\n".join(m_lines)}
            return {
                "format": "property_graph",
                "engine": "statutory_fallback",
                "data": {"entities": bundle.entities, "relations": bundle.relations, "held": []},
            }

        res, err = self._run_cli_extract(
            raw_text,
            title=title,
            strategy=strategy,
            mode=mode,
            output_format=fmt,
            llm_model=llm_model,
            timeout_secs=timeout_secs,
        )
        if err and use_grounded:
            # Retry deterministically if LLM failed
            res, err = self._run_cli_extract(
                raw_text,
                title=title,
                strategy=str(self.plugin_path),
                mode="strict",
                output_format=fmt,
                timeout_secs=timeout_secs,
            )
        if err:
            raise RuntimeError(err)

        if isinstance(res, str):
            return {"format": fmt, "engine": "ontology-anything", "version": st["version"], "content": res}
        return {"format": fmt, "engine": "ontology-anything", "version": st["version"], "data": res}
