#!/usr/bin/env python3
"""Zero-cost (0 MNT) 720-law corpus ontology builder using ontology-anything + Mongolian statutory rules."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.ontology_engine import DEFAULT_PLUGIN_PATH, DEFAULT_SCHEMA_PATH, resolve_ontology_anything_bin  # noqa: E402
from db.postgres_store import PostgresLegalStore  # noqa: E402
from mn_legal_overlap_mvp import ParsedProvision  # noqa: E402
from ontology.statutory_extractor import extract_statutory_ontology_from_provisions  # noqa: E402


def _verify_with_ontology_anything(sample_acts: list[dict[str, Any]], dry_run: bool = False) -> None:
    bin_path = resolve_ontology_anything_bin()
    if not bin_path:
        print("[warn] ontology-anything binary not found; skipping CLI verification.")
        return

    with tempfile.TemporaryDirectory(prefix="oa_corpus_verify_") as tmpdir:
        tmp = Path(tmpdir)
        # 1. Verify schema + CSV zero-call path via `ontology-anything extract --offline`
        csv_path = tmp / "sample_acts.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "act_type", "sector", "law_id"])
            for act in sample_acts[:5]:
                writer.writerow([act["title"], act.get("act_type") or "Хууль", act.get("sector") or "Бусад", act.get("law_id") or ""])
        proc_csv = subprocess.run(
            [
                bin_path,
                "extract",
                str(csv_path),
                "--schema",
                str(DEFAULT_SCHEMA_PATH),
                "--offline",
                "-f",
                "property_graph",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc_csv.returncode != 0:
            raise RuntimeError(f"ontology-anything offline schema check failed: {proc_csv.stderr}")
        print(f"[ok] ontology-anything --offline schema check passed on {len(sample_acts[:5])} sample acts.")

        # 2. Verify Mongolian plugin CLI on sample provisions
        if sample_acts and not dry_run:
            first = sample_acts[0]
            txt_path = tmp / "sample_law.txt"
            sample_lines = [f"ХУУЛИЙН НЭР: {first['title']}"] + [
                f"{p['provision_code']}. {p['raw_text']}" for p in first["provisions"][:25]
            ]
            txt_path.write_text("\n".join(sample_lines), encoding="utf-8")
            proc_plug = subprocess.run(
                [
                    bin_path,
                    "extract",
                    str(txt_path),
                    "--schema",
                    str(DEFAULT_SCHEMA_PATH),
                    "--strategy",
                    str(DEFAULT_PLUGIN_PATH),
                    "-m",
                    "strict",
                    "--title",
                    first["title"],
                    "-f",
                    "property_graph",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc_plug.returncode not in (0, 3):
                raise RuntimeError(f"ontology-anything plugin verification failed: {proc_plug.stderr}")
            print(f"[ok] ontology-anything plugin CLI check passed on «{first['title']}».")


def build_corpus_ontology(
    *,
    dsn: Optional[str] = None,
    limit: Optional[int] = None,
    act_id: Optional[str] = None,
    verify_sample: int = 5,
    dry_run: bool = False,
) -> dict[str, Any]:
    load_dotenv(ROOT / ".env", override=False)
    resolved_dsn = (dsn or os.getenv("DATABASE_URL") or "").strip()
    store = PostgresLegalStore(resolved_dsn)
    t0 = time.monotonic()

    try:
        store.init_schema()
        with store._connect() as conn, conn.cursor() as cur:
            clauses = ["is_draft = FALSE", "status = 'active'"]
            params: list[Any] = []
            if act_id:
                clauses.append("id = %s::uuid")
                params.append(act_id)
            where_sql = " AND ".join(clauses)
            limit_sql = f"LIMIT {int(limit)}" if limit else ""
            cur.execute(
                f"""
                SELECT id::text, title, act_type, law_id, sector
                FROM legal_acts
                WHERE {where_sql}
                ORDER BY created_at ASC
                {limit_sql}
                """,
                params,
            )
            acts = [
                {
                    "id": str(r[0]),
                    "title": str(r[1]),
                    "act_type": str(r[2] or "Хууль"),
                    "law_id": str(r[3] or ""),
                    "sector": str(r[4] or ""),
                }
                for r in cur.fetchall()
            ]

        total_acts = len(acts)
        print(f"[info] Building corpus ontology for {total_acts} active acts (0 MNT deterministic mode)...")

        sample_for_cli: list[dict[str, Any]] = []
        total_rels_written = 0
        total_mentions_written = 0

        for idx, act in enumerate(acts, start=1):
            aid = act["id"]
            with store._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, provision_code, article_number, raw_text
                    FROM legal_provisions
                    WHERE act_id = %s::uuid
                    ORDER BY article_number NULLS LAST, provision_code
                    """,
                    (aid,),
                )
                provs = [
                    {
                        "id": str(r[0]),
                        "provision_code": str(r[1] or ""),
                        "article_number": str(r[2] or ""),
                        "raw_text": str(r[3] or ""),
                    }
                    for r in cur.fetchall()
                ]
                cur.execute(
                    """
                    SELECT term, definition_text, provision_id::text
                    FROM legal_definitions
                    WHERE act_id = %s::uuid
                    """,
                    (aid,),
                )
                defs = [
                    {
                        "term": str(r[0] or ""),
                        "definition_text": str(r[1] or ""),
                        "provision_id": str(r[2] or ""),
                    }
                    for r in cur.fetchall()
                ]

            if verify_sample > 0 and len(sample_for_cli) < verify_sample and provs:
                sample_for_cli.append({**act, "provisions": provs})

            bundle = extract_statutory_ontology_from_provisions(
                act_title=act["title"],
                provisions=provs,
                definitions=defs,
                act_type=act["act_type"],
                sector=act["sector"] or None,
                law_id=act["law_id"] or None,
            )

            if not dry_run:
                res = store.upsert_act_ontology(
                    aid,
                    bundle.entities,
                    bundle.relations,
                    bundle.mentions,
                    extractor="ontology-anything+mn_legal_statutory",
                )
                total_rels_written += res["relations"]
                total_mentions_written += res["mentions"]

            if idx % 50 == 0 or idx == total_acts:
                elapsed = time.monotonic() - t0
                print(
                    f"[{idx}/{total_acts}] acts processed ({elapsed:.1f}s) · "
                    f"relations={total_rels_written} · mentions={total_mentions_written}"
                )

        if verify_sample > 0 and sample_for_cli:
            _verify_with_ontology_anything(sample_for_cli, dry_run=dry_run)

        final_stats = store.ontology_stats()
        elapsed = time.monotonic() - t0
        print(
            f"[done] Completed in {elapsed:.1f}s · indexed_acts={final_stats['indexed_acts']} · "
            f"entities={final_stats['total_entities']} · relations={final_stats['total_relations']} · "
            f"mentions={final_stats['total_mentions']}"
        )
        print(f"       By entity type: {final_stats['by_entity_type']}")
        print(f"       By relation type: {final_stats['by_relation_type']}")
        _ = ParsedProvision
        return final_stats
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 720-law corpus ontology via ontology-anything (0 MNT).")
    parser.add_argument("--dsn", default=None, help="PostgreSQL DSN (defaults to DATABASE_URL)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of active acts to process")
    parser.add_argument("--act-id", default=None, help="Process a single act UUID")
    parser.add_argument("--verify-sample", type=int, default=5, help="Sample acts to verify via ontology-anything CLI")
    parser.add_argument("--dry-run", action="store_true", help="Extract without writing to PostgreSQL")
    args = parser.parse_args()

    build_corpus_ontology(
        dsn=args.dsn,
        limit=args.limit,
        act_id=args.act_id,
        verify_sample=args.verify_sample,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
