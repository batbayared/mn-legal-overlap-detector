# AGENTS.md — MN Legal Overlap AI (`mn-legal-overlap-detector`)

Mongolian Legislative Overlap, Conflict, Contradiction & Gap Detection AI System (`v2.1.0`).
Built with **FastAPI + Celery/Redis + PostgreSQL 16 (`pgvector`) + OpenRouter / On-Prem AI**.

---

## 1. Orca Worktree Bootstrap

Run this first inside any newly created Orca worktree:

```bash
./scripts/orca_worktree_setup.sh
```

It is idempotent and symlinks `.venv`, `.env`, and `data/` from the main checkout (`<1s`, without duplicating the Python virtualenv or PostgreSQL data).

---

## 2. Architecture & Module Map

- **`main.py`** — FastAPI REST API (`GET /health`, `/api/v1/auth/login`, `/api/v1/jobs/audit`, `/api/v1/jobs/{id}/stream`, `/api/v1/drafts/audit/*`, `/api/v1/exports/*`, `/api/v1/corpus/*`, `/api/v1/models`) + static Web UI mount.
- **`llm_overlap_auditor.py`** — 8-class legislative overlap/conflict auditor (`EXACT_DUPLICATE`, `MANDATE_OVERLAP`, `NORM_CONTRADICTION`, `TERM_CONFLICT`, `HIERARCHY_CONFLICT`, `BROKEN_CITATION`, `INTERNAL_CONFLICT`, `NO_OVERLAP`), loop-safe `get_client()` / `aclose()`, and truncated-JSON salvager `parse_json_object_list()`.
- **`mn_legal_overlap_mvp.py`** — Mongolian statutory structure parser (`Бүлэг → Зүйл → Хэсэг → Заалт`) and adaptive `baai/bge-m3` / `local` / `mock` embedding provider (`1024D`).
- **`legalinfo_cleaner.py`** — `legalinfo.mn` HTML and `.docx` text cleaner (strips decrees/headers, tables by default, signatures, amendment footnotes; splits inline numbered clauses).
- **`ai/`**:
  - `gap_detector.py` — Deterministic + batched LLM structural gap analyzer grounded in ХТтХ 16.3, 28, 29, 30, 31.
  - `methodology_analyzer.py` — `0₮` deterministic v2.1 engine: document type detection (`law_draft` vs `subordinate_act`), 5D evaluation matrix, ХЗДХС-84 `7.3.6` prohibition–sanction check, ЗЕХ `40.2.3`/`40.3` delegation & subordinate-act checks.
  - `kg_analyzer.py` — Agency mandate collision & cascade dependency graph analyzer.
  - `zzs_generator.py` — Parliamentary ЗЗС (Зарчмын зөрүүтэй санал) & Companion Bill wording generator (`batch_size = 3` + single-item retry fallback).
  - `reranker.py` — Stage-2 candidate reranker filtering pairs before LLM calls.
  - `runtime_provider.py` — Cloud (OpenRouter) vs On-Prem (`vLLM`/`Ollama`, zero-egress) runtime resolver.
- **`workers/`** — Celery app (`celery_app.py`), async/sync orchestrator (`tasks.py`), SSE stream (`sse_stream.py`).
- **`db/` & `alembic/`** — PostgreSQL 16 + `pgvector` HNSW + GIN/trgm hybrid search (`postgres_store.py`), schema migrations, `audit_jobs`, `audit_runs`, `users`, `audit_logs`.
- **`corpus/`** — `legalinfo.mn` batch crawler, incremental content-hash sync, extended parser (lettered subclauses `а/`, `б/`, annex tables), sector classifier.
- **`exports/`** — MNS 5140-2021 compliant `.docx` & `.pdf` legal opinion generator (`mns5140_report.py`) and Track-Changes/Comments Redline `.docx` (`redline_docx.py`).
- **`security/`** — JWT + RBAC (`Admin`, `Lawyer`, `Reader`), CLI user management (`security/cli.py`), upload hardening (`validators.py`: magic bytes, zip-bomb, anti-XXE, PDF text extraction + empty scanned-PDF 422 guard), audit logging.
- **`static/`** — Side-by-Side Diff Web UI (`index.html`, `app.js`, `styles.css`).
- **`tests/` & `eval/`** — 146 unit/integration tests and 66-case golden benchmark (`eval/run_benchmark.py`).

---

## 3. Standard Verification Commands

Always run these cost-free checks after edits:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/mypy .
.venv/bin/python eval/run_benchmark.py
```

---

## 4. Docker & Live Corpus Rules (CRITICAL)

- **Live Database:** `mn_legal_pgvector` (`mn_legal_db`, port `5432`) stores **720 active Mongolian laws / 130,022 provisions** in Docker volume `mn-legal-overlap-detector_pgvector_data` (~2.57 GB).
  - **NEVER** run `docker compose down -v` or drop/truncate `legal_acts` / `legal_provisions`.
- **Rebuild & Restart Services** (always from the main repo root):
  ```bash
  docker compose up -d --build api worker
  curl -fsS http://127.0.0.1:8080/health
  ```
- **External Read-Only DB Role:** `mn_legal_ro` has `SELECT`-only privileges on `legal_acts`, `legal_provisions`, `legal_definitions`, `kg_entities`, and `kg_edges`.

---

## 5. Hard Safety & Engineering Invariants

1. **No Unapproved Paid Bulk LLM/Embedding Runs:** Never run paid OpenRouter calls across the 720+ law corpus without explicit human approval. Keep all automated tests offline/cost-free (`EMBEDDING_PROVIDER=mock`, `OPENROUTER_API_KEY=""`).
2. **Protect Secrets:** Never commit, log, or print `.env`, `OPENROUTER_API_KEY`, `JWT_SECRET_KEY`, database passwords, or `~/.herenow/credentials`.
3. **Contract Invariants:**
   - Keep `batch_size = 3` in `ai/zzs_generator.py` (`test_zzs_generator_chunks_large_proposal_list_and_salvages_truncated_json` asserts 3 chunks across 8 proposals).
   - Keep `auditor.client = mock` setter behavior (`_owns_client = False`) in `llm_overlap_auditor.py`.
   - Every overlap/gap finding and report must include verbatim source text, verified `legalinfo.mn` URLs, and the preliminary legal-review disclaimer (`PRELIMINARY_DISCLAIMER_MN`).
