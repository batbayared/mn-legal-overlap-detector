"""Benchmark PostgreSQL 16 + pgvector HNSW + tsvector + pg_trgm with 50,000 synthetic 1024D provisions."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from alembic.config import Config
from pgvector.psycopg import register_vector

from alembic import command

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mn_legal_overlap_mvp import EMBEDDING_DIM  # noqa: E402

DEFAULT_DSN = "postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db"

MONGOLIAN_CLAUSES = [
    "Төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг эрх бүхий байгууллагаар заавал хийлгэнэ.",
    "Төрийн захиргааны төв байгууллага тусгай зөвшөөрөл олгох, сунгах, түдгэлзүүлэх, хүчингүй болгох шийдвэр гаргана.",
    "Ашигт малтмал хайх болон ашиглах тусгай зөвшөөрлийг хуульд заасан журмаар ажлын 10 өдрийн дотор олгоно.",
    "Ажил олгогч нь ажилтны хөдөлмөрийн аюулгүй байдал, эрүүл ахуйн шаардлагыг бүрэн хангах үүрэгтэй.",
    "Татвар төлөгч нь тайлант хугацааны орлого, зарлагын мэдээллийг цахим системд хугацаанд нь тайлагнана.",
    "Засгийн газар улсын төсвийн хөрөнгө оруулалтын бодлого, хэрэгжилтэд хяналт тавьж ажиллана.",
    "Зөвшөөрөлгүйгээр байгалийн баялаг ашиглах, хууль бус олборлолт явуулахыг хатуу хориглоно.",
    "Худалдан авах ажиллагааны нээлттэй тендер шалгаруулалтыг ил тод, шударга өрсөлдөөний зарчмаар зохион байгуулна.",
]

SECTORS = ["environment", "mining", "tax", "labor", "procurement", "governance"]

SUBJECTS = [
    "Төсөл хэрэгжүүлэгч", "Аж ахуйн нэгж", "Тусгай зөвшөөрөл эзэмшигч",
    "Татвар төлөгч", "Ажил олгогч", "Хөрөнгө оруулагч",
    "Төрийн захиргааны төв байгууллага", "Орон нутгийн өөрөө удирдах байгууллага",
    "Санхүүгийн зохицуулах хороо", "Ашигт малтмал олборлогч",
]
OBLIGATIONS = [
    "байгаль орчинд нөлөөлөх байдлын нарийвчилсан үнэлгээг заавал хийлгэнэ",
    "тусгай зөвшөөрөл олгох болон сунгах шийдвэрийг ажлын 10 өдрийн дотор гаргана",
    "жилийн санхүүгийн тайланг цахим системд хугацаанд нь ил тод тайлагнана",
    "хөдөлмөрийн аюулгүй байдал, эрүүл ахуйн стандарт шаардлагыг хангаж ажиллана",
    "нөхөн сэргээлтийн барьцаа хөрөнгийг тусгай дансанд урьдчилан байршуулна",
    "тендер шалгаруулалтын баримт бичгийг нийтэд нээлттэй мэдээлнэ",
    "хууль бус олборлолт, зөвшөөрөлгүй үйл ажиллагаа явуулахыг хатуу хориглоно",
    "улсын төсвийн хөрөнгө оруулалтын гүйцэтгэлд хөндлөнгийн аудит хийлгэнэ",
]
MODIFIERS = [
    "Монгол Улсын хууль тогтоомжид заасны дагуу",
    "эрх бүхий байгууллагын баталсан журмын хүрээнд",
    "жил бүрийн эхний улиралд багтаан",
    "гэрээнд заасан хугацаа, нөхцөлийг баримтлан",
    "холбогдох салбарын стандартын дагуу",
    "байгаль орчин, нийгмийн нөлөөллийг харгалзан",
    "олон нийтийн оролцоо, хяналтыг хангах замаар",
    "цахим бүртгэлийн нэгдсэн санд бүртгүүлсний үндсэн дээр",
]


def _normalize_sqlalchemy_url(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql+psycopg://" + dsn[len("postgres://") :]
    if dsn.startswith("postgresql://"):
        return "postgresql+psycopg://" + dsn[len("postgresql://") :]
    return dsn


def _run_migrations(dsn: str) -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", _normalize_sqlalchemy_url(dsn))
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")


def _generate_clustered_vectors(
    total: int,
    dim: int,
    n_clusters: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate L2-normalized clustered synthetic 1024D vectors at zero API cost."""
    rng = np.random.default_rng(seed)
    centroids = rng.standard_normal((n_clusters, dim), dtype=np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    cluster_ids = rng.integers(0, n_clusters, size=total)
    noise = rng.standard_normal((total, dim), dtype=np.float32) * np.float32(0.01)
    vecs = centroids[cluster_ids] + noise
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = (vecs / np.where(norms == 0.0, 1.0, norms)).astype(np.float32)
    return vecs, centroids


def _bulk_load(
    dsn: str,
    total_provisions: int = 50_000,
    acts_count: int = 500,
    batch_size: int = 2_500,
) -> tuple[list[str], np.ndarray]:
    """Bulk-load synthetic acts and 50,000 provisions using PostgreSQL COPY."""
    t0 = time.perf_counter()
    vecs, _ = _generate_clustered_vectors(total_provisions, EMBEDDING_DIM)
    provs_per_act = total_provisions // acts_count

    act_ids: list[str] = [str(uuid.uuid4()) for _ in range(acts_count)]
    prov_ids: list[str] = [str(uuid.uuid4()) for _ in range(total_provisions)]

    with psycopg.connect(dsn) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM legal_acts WHERE law_id LIKE 'bench-%';")

            act_rows = []
            for a_idx, aid in enumerate(act_ids):
                sector = SECTORS[a_idx % len(SECTORS)]
                act_rows.append(
                    (
                        aid,
                        f"Бенчмарк туршилтын хууль #{a_idx + 1}",
                        "Хууль",
                        f"https://legalinfo.mn/mn/detail?lawId=bench-{a_idx + 1}",
                        f"bench-{a_idx + 1:04d}",
                        "2025-01-15",
                        "2025-02-01",
                        "active",
                        1,
                        sector,
                        f"hash-bench-{a_idx + 1}",
                        False,
                    )
                )
            cur.executemany(
                """
                INSERT INTO legal_acts (
                    id, title, act_type, source_url, law_id, adopted_date,
                    effective_date, status, version, sector, content_hash, is_draft
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                act_rows,
            )

            copy_sql = (
                "COPY legal_provisions ("
                "id, act_id, provision_code, hierarchy_level, chapter_title, "
                "article_number, article_title, paragraph_number, raw_text, "
                "contextual_text, embedding"
                ") FROM STDIN (FORMAT BINARY)"
            )
            with cur.copy(copy_sql) as copy:
                copy.set_types(
                    [
                        "uuid",
                        "uuid",
                        "text",
                        "text",
                        "text",
                        "text",
                        "text",
                        "text",
                        "text",
                        "text",
                        "vector",
                    ]
                )
                for idx in range(total_provisions):
                    a_idx = min(idx // provs_per_act, acts_count - 1)
                    act_uuid = uuid.UUID(act_ids[a_idx])
                    pid = uuid.UUID(prov_ids[idx])
                    art_num = str((idx % 40) + 1)
                    para_num = str((idx % 5) + 1)
                    code = f"{art_num}.{para_num}"
                    subj = SUBJECTS[idx % len(SUBJECTS)]
                    mod = MODIFIERS[(idx // len(SUBJECTS)) % len(MODIFIERS)]
                    obl = OBLIGATIONS[(idx // (len(SUBJECTS) * len(MODIFIERS))) % len(OBLIGATIONS)]
                    raw = f"{code}. {subj} нь {mod} {obl}. (Акт #{a_idx + 1}, бүртгэл {idx})"
                    ctx = f"[Хууль: Бенчмарк #{a_idx + 1}] [{art_num}-р зүйл] {raw}"
                    copy.write_row(
                        (
                            pid,
                            act_uuid,
                            code,
                            "paragraph",
                            "НЭГДҮГЭЭР БҮЛЭГ",
                            art_num,
                            "Ерөнхий зохицуулалт",
                            para_num,
                            raw,
                            ctx,
                            vecs[idx],
                        )
                    )
                    if (idx + 1) % batch_size == 0:
                        pass

            conn.commit()

        with conn.cursor() as cur:
            cur.execute("ANALYZE legal_acts;")
            cur.execute("ANALYZE legal_provisions;")
            conn.commit()

    elapsed = time.perf_counter() - t0
    print(f"Loaded {total_provisions} provisions across {acts_count} acts + ANALYZE in {elapsed:.2f}s")
    return prov_ids, vecs


def _run_benchmark(
    dsn: str,
    prov_ids: list[str],
    vecs: np.ndarray,
    n_queries: int = 20,
    ef_search: int = 64,
) -> dict[str, Any]:
    """Execute EXPLAIN (ANALYZE, BUFFERS) and 20 hybrid queries, measuring latency and recall@5."""
    rng = np.random.default_rng(123)
    sample_indices = rng.choice(len(prov_ids), size=n_queries, replace=False)

    # Create slightly perturbed query vectors around real corpus vectors
    query_vecs = []
    for s_idx in sample_indices:
        q = vecs[s_idx] + rng.standard_normal(EMBEDDING_DIM, dtype=np.float32) * np.float32(0.005)
        q /= np.linalg.norm(q)
        query_vecs.append(q.astype(np.float32))
    query_mat = np.vstack(query_vecs)

    # Exact brute-force top-5 cosine ground truth in NumPy
    sim_matrix = query_mat @ vecs.T
    exact_top5_indices = np.argsort(sim_matrix, axis=1)[:, -5:][:, ::-1]

    hybrid_sql = """
        WITH vec_hits AS (
            SELECT p.id
            FROM legal_provisions p
            WHERE p.embedding IS NOT NULL
            ORDER BY p.embedding <=> %(vec)s::vector
            LIMIT 25
        ),
        tsv_hits AS (
            SELECT p.id
            FROM legal_provisions p
            WHERE p.tsv @@ plainto_tsquery('simple', %(ts_q)s)
            ORDER BY ts_rank_cd(p.tsv, plainto_tsquery('simple', %(ts_q)s)) DESC
            LIMIT 10
        ),
        trgm_hits AS (
            SELECT p.id
            FROM legal_provisions p
            WHERE p.raw_text %% %(trgm_q)s
            ORDER BY similarity(p.raw_text, %(trgm_q)s) DESC
            LIMIT 10
        ),
        candidate_ids AS (
            SELECT id FROM vec_hits
            UNION
            SELECT id FROM tsv_hits
            UNION
            SELECT id FROM trgm_hits
        )
        SELECT p.id::text,
               a.source_url,
               1.0 - (p.embedding <=> %(vec)s::vector) AS cos_sim,
               ts_rank_cd(p.tsv, plainto_tsquery('simple', %(ts_q)s)) AS tsv_rank,
               similarity(p.raw_text, %(trgm_q)s) AS trgm_sim
        FROM candidate_ids c
        JOIN legal_provisions p ON p.id = c.id
        JOIN legal_acts a ON p.act_id = a.id
        WHERE a.is_draft = FALSE AND a.status = 'active'
        ORDER BY p.embedding <=> %(vec)s::vector
        LIMIT 5;
    """

    pure_hnsw_sql = """
        SELECT p.id::text, 1.0 - (p.embedding <=> %(vec)s::vector) AS cos_sim
        FROM legal_provisions p
        JOIN legal_acts a ON p.act_id = a.id
        WHERE a.is_draft = FALSE AND a.status = 'active' AND p.embedding IS NOT NULL
        ORDER BY p.embedding <=> %(vec)s::vector
        LIMIT 5;
    """

    latencies_ms: list[float] = []
    recalls: list[float] = []
    explain_lines: list[str] = []

    with psycopg.connect(dsn) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {ef_search};")
            cur.execute("SET pg_trgm.similarity_threshold = 0.45;")

            # EXPLAIN (ANALYZE, BUFFERS) on hybrid query
            explain_params = {
                "vec": query_vecs[0],
                "ts_q": "байгаль орчинд үнэлгээ",
                "trgm_q": f"{SUBJECTS[0]} нь {MODIFIERS[0]} {OBLIGATIONS[0]}.",
            }
            cur.execute(f"EXPLAIN (ANALYZE, BUFFERS) {hybrid_sql}", explain_params)
            explain_lines = [row[0] for row in cur.fetchall()]

            for i, q_vec in enumerate(query_vecs):
                s_i = int(sample_indices[i])
                trgm_q = (
                    f"{SUBJECTS[s_i % len(SUBJECTS)]} нь "
                    f"{MODIFIERS[(s_i // len(SUBJECTS)) % len(MODIFIERS)]} "
                    f"{OBLIGATIONS[(s_i // (len(SUBJECTS) * len(MODIFIERS))) % len(OBLIGATIONS)]}."
                )
                params = {
                    "vec": q_vec,
                    "ts_q": "байгаль орчинд үнэлгээ" if i % 2 == 0 else "тусгай зөвшөөрөл олгох",
                    "trgm_q": trgm_q,
                }
                t_start = time.perf_counter()
                cur.execute(hybrid_sql, params)
                _ = cur.fetchall()
                t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                latencies_ms.append(t_elapsed_ms)

                # Verify pure HNSW top-5 recall against brute-force cosine ground truth
                cur.execute(pure_hnsw_sql, {"vec": q_vec})
                pg_top5_ids = {row[0] for row in cur.fetchall()}
                gt_top5_ids = {prov_ids[idx] for idx in exact_top5_indices[i]}
                recalls.append(len(pg_top5_ids & gt_top5_ids) / 5.0)

    explain_text = "\n".join(explain_lines)
    hnsw_used = "idx_legal_provisions_embedding_hnsw" in explain_text
    tsv_gin_used = "idx_legal_provisions_tsv_gin" in explain_text
    trgm_gin_used = "idx_legal_provisions_raw_text_trgm" in explain_text

    return {
        "total_vectors": len(prov_ids),
        "dim": EMBEDDING_DIM,
        "ef_search": ef_search,
        "queries": n_queries,
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "mean_ms": round(float(np.mean(latencies_ms)), 2),
        "recall_at_5": round(float(np.mean(recalls)), 4),
        "hnsw_index_used": hnsw_used,
        "tsv_gin_index_used": tsv_gin_used,
        "trgm_gin_index_used": trgm_gin_used,
        "explain_plan": explain_lines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pgvector HNSW + hybrid search on 50k 1024D provisions.")
    parser.add_argument("--dsn", default=os.getenv("DATABASE_URL", DEFAULT_DSN))
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--keep", action="store_true", help="Keep synthetic benchmark rows after run.")
    args = parser.parse_args()

    _run_migrations(args.dsn)
    prov_ids, vecs = _bulk_load(args.dsn, total_provisions=args.count)
    metrics = _run_benchmark(args.dsn, prov_ids, vecs, n_queries=args.queries)

    if not args.keep:
        with psycopg.connect(args.dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM legal_acts WHERE law_id LIKE 'bench-%';")
            conn.commit()

    print("\n=== EXPLAIN (ANALYZE, BUFFERS) ===")
    for ln in metrics.pop("explain_plan"):
        print(ln)
    print("\n=== BENCHMARK METRICS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
