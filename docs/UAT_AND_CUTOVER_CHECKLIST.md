# UAT & Production v2.0.0 Cutover Checklist

This document defines the User Acceptance Testing (UAT) protocol across 5–10 representative Mongolian legislative bills and the Production Cutover checklist for **MN Legislative Overlap Detector v2.0.0**.

---

## Part 1: User Acceptance Testing (UAT) — 5 to 10 Real Bills

### UAT Test Matrix (Target: Minimum 5, Recommended 8–10 Real Bills)

Execute each bill end-to-end with legal reviewers/analysts (`lawyer / analyst` role) and system administrators (`admin` role) on staging before production cutover.

| # | Bill / Test Case | Input Mode | Key Capabilities Verified | Expected Outcome | Status | Sign-off |
|---|---|---|---|---|---|---|
| 1 | **Ногоон хөрөнгө оруулалт ба байгаль орчны зөвшөөрлийн тухай хуулийн төсөл** (Sample / Real Permit Bill) | `.docx` upload | Upload validation, `EXACT_DUPLICATE` + `NORM_CONTRADICTION`, Side-by-Side Diff, `legalinfo.mn` link | Correct citations (e.g., БОАЖЯ / БОНБҮ, Зөвшөөрлийн хууль), Diff highlights match | ☐ Pass / ☐ Fail | |
| 2 | **Татварын ерөнхий хуульд нэмэлт, өөрчлөлт оруулах тухай хуулийн төсөл** | `.pdf` upload | PDF text extraction, footnote stripping, `TERM_CONFLICT` detection | Clean Cyrillic extraction without header/footer artifacts; term conflicts flagged | ☐ Pass / ☐ Fail | |
| 3 | **Төрийн албаны болон чиг үүргийн давхцалтай салбарын хуулийн төсөл** | `.docx` upload | `MANDATE_OVERLAP`, **KG Insights** (agency-mandate overlap graph) | Overlapping agency mandates surfaced in Findings + KG Insights sub-tab | ☐ Pass / ☐ Fail | |
| 4 | **Шинэ салбарын анхдагч хуулийн төсөл (жишээ: Дижитал/Хиймэл оюуны зохицуулалт)** | `.docx` + Async Job (`/api/v1/jobs/audit`) | Celery worker + **SSE live progress** (`/api/v1/jobs/{job_id}/stream`), **Gaps** detector | SSE progress streams cleanly without buffering; missing cross-references flagged in Gaps | ☐ Pass / ☐ Fail | |
| 5 | **Зарчмын зөрүүтэй санал ба дагалдах хуулийн багц төсөл** | Pasted text (`/api/v1/drafts/audit/text`) | **ZZS & Companion Bills** generation, MNS 5140-2021 `.docx` & `.pdf` export | Companion bill list + ZZS wording generated; MNS 5140-2021 `.docx`/`.pdf` render Cyrillic cleanly | ☐ Pass / ☐ Fail | |
| 6 | **Дахин боловсруулсан төсөл (v1 vs v2 харьцуулалт)** | Two `.docx` versions | Audit history (`/api/v1/audits/history`) + Version compare (`/api/v1/audits/compare`) | Correctly separates `resolved`, `remaining`, and `new` findings | ☐ Pass / ☐ Fail | |
| 7 | **Хуульч-Шинжээч хяналт ба Redline экспорт** | `.docx` + `lawyer / analyst` review | `PATCH /api/v1/findings/{id}/review` (`confirmed` / `false_positive`) + `POST /api/v1/exports/redline/docx` | Review status & notes persist in DB; downloaded Redline `.docx` opens cleanly in Word | ☐ Pass / ☐ Fail | |
| 8 | **RBAC, ДАН SSO ба Аудитын бүртгэл** *(Recommended)* | Auth flow | JWT login, ДАН callback, `reader` vs `lawyer / analyst` vs `admin` access denial (403), `/api/v1/admin/audit-logs` | `reader` blocked from review/admin; all actions logged with user + IP | ☐ Pass / ☐ Fail | |
| 9 | **Аюулгүй байдлын сөрөг тест (Corrupted / Spoofed Upload)** *(Recommended)* | Invalid `.docx`/`.pdf` | Magic-byte / zip-bomb / XXE rejection (`415` / `400`) | Malformed files rejected cleanly without server error (no 500) | ☐ Pass / ☐ Fail | |
| 10 | **On-Premise Zero-Egress туршилт** *(Recommended)* | `AI_MODE=onprem` | Local `BAAI/bge-m3` + Ollama/vLLM inference with outbound internet blocked | Full audit completes with zero external OpenRouter network calls | ☐ Pass / ☐ Fail | |

### UAT Exit Criteria
- [ ] Minimum **5 real/representative bills** tested with **0 blocking (P0/P1) defects**.
- [ ] Legal reviewer (`lawyer / analyst`) confirms citation accuracy, two-tier cloud LLM routing (`google/gemini-2.5-flash-lite` fast screening + `qwen/qwen-2.5-72b-instruct` deep legal reasoning), and preliminary disclaimer visibility on UI + exports.
- [ ] MNS 5140-2021 `.docx`, `.pdf`, and Redline `.docx` open without font corruption in Microsoft Word / LibreOffice / PDF viewers.
- [ ] Golden benchmark accuracy remains >= 95% (`python eval/run_benchmark.py`: 0% hallucination rate).

---

## Part 2: Production Cutover Checklist (`v2.0.0`)

### Phase A: Pre-Cutover (T-24h to T-1h)
- [ ] **CI/CD Green:** `.github/workflows/ci.yml` (`lint-type-test` and `docker-build`) passed on release commit/tag `v2.0.0`.
- [ ] **Secret Hygiene:** Tracked repo scan confirms zero leaked keys; production secrets stored in GCP Secret Manager / Kubernetes `Secret` / protected `.env` (never committed).
- [ ] **Env Verification:** `AUTH_REQUIRED=true`, `DEV_SEED_USERS=false`, `JWT_SECRET_KEY` rotated (64+ hex chars), `LLM_FAST_MODEL=google/gemini-2.5-flash-lite`, `LLM_MODEL=qwen/qwen-2.5-72b-instruct`, `ALLOWED_ORIGINS` restricted to production domain(s), `DAN_CLIENT_ID`/`DAN_CLIENT_SECRET` configured.
- [ ] **Database Backup:** Full pre-upgrade backup captured and SHA-256 verified:
  ```bash
  ./db/backup_restore.sh backup /var/backups/mn_legal
  ```
- [ ] **Schema Migration Dry-Run:** Verified `alembic upgrade head` (`0001` -> `0003`) on staging clone of production DB.
- [ ] **Load Test Baseline:** Ran `scripts/load_test.py` against staging (`--concurrency 15 --requests 60 --mode health`, error rate `0%`, `p95_ms < 200ms`).
- [ ] **Corpus Ready:** Legalinfo corpus synchronized (`scripts/corpus_sync.py --category-id 27`) and verified in `legal_acts` / `legal_provisions`.

### Phase B: Cutover Execution (Maintenance Window)
- [ ] **1. Freeze writes / announce maintenance window** to active users.
- [ ] **2. Provision VPS & Pull/build `v2.0.0` images** (`Dockerfile` + `Dockerfile.worker`):
  - On a fresh Ubuntu 22.04/24.04 host, run `sudo ./deploy/vps_setup.sh` (installs Docker Engine, Compose plugin, Nginx/Certbot prerequisites, validates `.env`, runs `docker compose -f docker-compose.prod.yml up -d --build`, `alembic upgrade head`, and `python -m security.cli create-admin`).
  - Or on an existing host:
    ```bash
    docker compose -f docker-compose.prod.yml build
    ```
- [ ] **3. Run database migrations** (`0001` -> `0003`) before starting new API/worker pods:
  ```bash
  alembic upgrade head
  ```
- [ ] **4. Deploy production stack & create initial admin** (Docker Compose / Kubernetes / Cloud Run):
  ```bash
  docker compose -f docker-compose.prod.yml up -d
  docker compose -f docker-compose.prod.yml exec api python -m security.cli create-admin --username admin --password '<STRONG_PASSWORD>'
  # OR: kubectl apply -f deploy/k8s/deployment.yaml
  ```
- [ ] **5. Verify container & pod health:**
  - `GET /health` returns `200 OK` with `"status": "ok"`, `"version": "2.0.0"`, `"backend": "postgres"`.
  - Celery worker connected to Redis (`workers.celery_app.is_redis_available() == True`).
  - Nginx serves HTTPS, `/static/` assets, and `/api/v1/jobs/{job_id}/stream` SSE without buffering.

### Phase C: Post-Cutover Smoke Verification (T+0 to T+30m)
- [ ] **Automated Production Smoke Suite:** Run `scripts/uat_prod_smoke.py` against the live/staging URL (`AUTH_REQUIRED=true` login, audit run persistence, exports, RBAC checks).
- [ ] **Auth & RBAC Check:** Log in via `/api/v1/auth/login` (or ДАН SSO); verify unauthenticated `POST /api/v1/drafts/audit/text` returns `401`.
- [ ] **Demo & Live Audit Check:** Run `GET /api/v1/demo` and one end-to-end `.docx` async job (`POST /api/v1/jobs/audit` + SSE stream).
- [ ] **Export Check:** Download MNS 5140-2021 `.docx`, `.pdf`, and Redline `.docx` through production Nginx/Ingress.
- [ ] **Audit Log & Telemetry Check:** Verify `GET /api/v1/admin/audit-logs` records post-cutover events and Sentry (if enabled in cloud mode) shows zero startup errors.
- [ ] **Load Sanity Check:** Run `.venv/bin/python scripts/load_test.py --url https://<PROD_DOMAIN> --concurrency 15 --requests 60 --mode health` and archive metrics.
- [ ] **Maintenance Crons Active:** Run `sudo ./deploy/install_crons.sh` to schedule daily `db/backup_restore.sh backup`, daily `scripts/purge_expired_audits.py`, and weekly `scripts/corpus_sync.py --cron --category-id 27` incremental sync, plus offsite archival (`S3`/`rclone`).

### Phase D: Rollback Procedure (If Critical Failure Occurs)
1. Stop `v2.0.0` API and worker traffic (`docker compose -f docker-compose.prod.yml stop api worker` or `kubectl rollout undo`).
2. If schema rollback is required, restore the pre-cutover dump:
   ```bash
   ./db/backup_restore.sh restore /var/backups/mn_legal/mn_legal_db_<PRE_CUTOVER>.dump
   ```
3. Redeploy the previous stable release tag and verify `/health`.

### Sign-Off
| Role | Name | Date | Signature / Approval |
|---|---|---|---|
| Engineering / DevOps Lead | | | |
| Lead Legal Analyst (UAT) | | | |
| Security / Privacy Officer | | | |
| Release Manager | | | |
