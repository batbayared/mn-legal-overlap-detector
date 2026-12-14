# Системийн администраторын гарын авлага (v2.0.0)

Энэхүү гарын авлага нь **Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем (v2.0.0)**-ийг үйлдвэрлэлийн (Production) болон дотоод сүлжээний (On-Premise Zero-Egress) орчинд суулгах, ажиллуулах, өгөгдлийн сан удирдах, нөөцлөх, хянах зааврыг агуулна.

---

## 1. Системийн архитектур ба бүрэлдэхүүн

`docker-compose.prod.yml` болон `deploy/k8s/deployment.yaml` нь дараах салангид үйлчилгээнүүдээс бүрдэнэ:
- **`nginx`**: Урвуу прокси (`deploy/nginx.conf`), `15MB` хүртэл файл байршуулалт, `/static/` кэш, `/api/v1/jobs/` SSE урсгалд `proxy_buffering off`.
- **`api`** (`Dockerfile`): Python 3.12-slim + FastAPI + Uvicorn (2 worker, non-root `appuser`, `8080` порт, `/health` шалгалт).
- **`worker`** (`Dockerfile.worker`): Celery worker (`celery -A workers.celery_app worker --loglevel=info --concurrency=4`), урт хугацааны төслийн шинжилгээ ба SSE явц дамжуулалт.
- **`db`**: `pgvector/pgvector:pg16` — 1024 хэмжээст вектор HNSW индекс (`pgvector`) болон Монгол текстийн бүтэн бичвэрийн/триграм хайлт (`pg_trgm`).
- **`redis`**: `redis:7-alpine` — Celery broker/backend ба SSE төлөвийн суваг (`appendonly yes`).
- **`ollama` / `vllm`** *(сонголтоор `--profile onprem` эсвэл `--profile onprem-vllm`)*: Дотоод сүлжээнд ажиллах LLM сервер.

---

## 2. Орчны хувьсагчид (`.env`) бэлтгэх

```bash
cp .env.example .env
```

Дараах заавал солих утгуудыг тохируулна уу:
- `POSTGRES_PASSWORD`, `DATABASE_URL`: PostgreSQL 16 холболтын мөр.
- `JWT_SECRET_KEY`: `python -c "import secrets; print(secrets.token_hex(32))"` командаар үүсгэсэн хүчтэй санамсаргүй түлхүүр.
- `AUTH_REQUIRED=true`: Үйлдвэрлэлийн орчинд заавал `true` байна. (`DEV_SEED_USERS=false` байх ёстой).
- `ALLOWED_ORIGINS`: Зөвшөөрөгдсөн домейн жагсаалт (тухайлбал `https://legal-audit.gov.mn`). `*` бүү ашиглаарай.
- `DAN_CLIENT_ID`, `DAN_CLIENT_SECRET`, `DAN_REDIRECT_URI`: `sso.gov.mn` ДАН OAuth2 мэдээлэл.
- `SENTRY_DSN`: Алдаа, гүйцэтгэлийн телеметрийн холбоос.

---

## 3. PostgreSQL + pgvector ба Alembic миграци

Системийг анх асаах болон шинэчлэл бүрийн дараа өгөгдлийн сангийн схемийг Alembic-аар шинэчилнэ:

```bash
# Орчны хувьсагчийн DATABASE_URL ашиглан бүх миграцийг ажиллуулах
alembic upgrade head

# Одоогийн хувилбарыг шалгах
alembic current
```

Хэрэв FastAPI эхлүүлсний дараа админ эрхээр индекс болон анхдагч хүснэгтийг баталгаажуулах бол:
```bash
curl -X POST http://127.0.0.1:8080/api/v1/db/init \
  -H "Authorization: Bearer <ADMIN_JWT_TOKEN>"
```

Гүйцэтгэлийн шалгалт (`50,000` заалт дээр HNSW + GIN индексийн тест):
```bash
python scripts/benchmark_pgvector.py --count 50000 --queries 20
```

---

## 4. Хуулийн сан синхрончлол (`scripts/corpus_sync.py`)

`scripts/corpus_sync.py` нь `legalinfo.mn`-ээс хууль тогтоомжийг татаж, SHA-256 хэшээр зөвхөн өөрчлөгдсөн актыг шинэчлэх бөгөөд **төлбөртэй бөөнөөр индексжүүлэлтийг санамсаргүй ажиллуулахаас хамгаалсан**:

```bash
# 1. Төлбөрийн урьдчилсан тооцоо гаргах (API дуудахгүй)
python scripts/corpus_sync.py --estimate-cost --num-acts 800

# 2. Оффлайн жишээ өгөгдлөөр 0 зардлаар шалгах
python scripts/corpus_sync.py --fixtures --json

# 3. Хуурай шалгалт (DB болон төлбөртэй API руу бичихгүй)
python scripts/corpus_sync.py --dry-run --max-pages 5

# 4. Хуваарьт cron шалгалт (төлбөртэй API зөвшөөрөлгүй бол татгалзана)
python scripts/corpus_sync.py --cron --state-file /app/data/sync_state.json

# 5. Албан ёсоор зөвшөөрсөн бөөнөөр синхрончлол
python scripts/corpus_sync.py --approve-paid-bulk --state-file /app/data/sync_state.json
```

---

## 5. Өгөгдлийн сангийн нөөцлөлт ба сэргээлт (Backup & Restore)

Нарийвчилсан runbook нь [`docs/RUNBOOK_BACKUP_RESTORE.md`](RUNBOOK_BACKUP_RESTORE.md) файлд байгаа бөгөөд үндсэн командууд:

```bash
# Custom-format шахагдсан dump + .sha256 шалгах нийлбэр үүсгэх
./db/backup_restore.sh backup /var/backups/mn_legal

# Нөөц хуулбараас сэргээх (SHA-256 шалгана)
./db/backup_restore.sh restore /var/backups/mn_legal/mn_legal_db_<TIMESTAMP>.dump
```

Өдөр бүр UTC 02:30 (Улаанбаатарын цагаар 10:30)-д cron-оор нөөц авч, 14 хоногоос дээш хугацааны хуучин dump-уудыг цэвэрлэн S3 эсвэл `rclone`-оор offsite хуулбар хадгалахыг зөвлөнө. Улирал бүр DR (Disaster Recovery) сэргээлтийн сургуулилт хийнэ.

---

## 6. RBAC, Аюулгүй байдал ба Аудитын бүртгэл

- **Эрхийн түвшин (`security/auth.py`)**:
  - `admin`: Бүх эрх, `/api/v1/db/init`, `/api/v1/admin/audit-logs`.
  - `analyst`: Төсөл шалгах, илэрц баталгаажуулах (`PATCH /api/v1/findings/{id}/review`), хуулийн санд акт оруулах.
  - `reader`: Унших, шалгах, экспорт хийх.
- **Хурдны хязгаарлалт (`slowapi`)**: Нийт API дээр `120/minute`, текст шинжилгээн дээр `30/minute`.
- **Аудитын лог**: Хэрэглэгчийн нэвтрэлт, баримт шалгалт, шинжээчийн шийдвэр бүр PostgreSQL `audit_logs` хүснэгтэд IP хаяг, хэрэглэгч, хугацааны хамт бичигдэнэ (`GET /api/v1/admin/audit-logs?limit=100`).

---

## 7. On-Premise Zero-Egress горим (Гадаад сүлжээгүй орчин)

Төрийн нууц болон дотоод хэлэлцүүлгийн төслийг гадаад үүлэн сервер рүү **огт илгээхгүйгээр** ажиллуулах бол:

1. Дотоод вектор эмбеддинг багц суулгаж зураг үүсгэх:
   ```bash
   INSTALL_LOCAL_EMBEDDINGS=true docker compose -f docker-compose.prod.yml --profile onprem build
   ```
2. `.env` файлд доорх тохиргоог хийх:
   ```dotenv
   AI_MODE=onprem
   OPENROUTER_API_KEY=
   EMBEDDING_PROVIDER=local
   LOCAL_EMBEDDING_MODEL=BAAI/bge-m3
   ONPREM_LLM_BASE_URL=http://ollama:11434/v1
   ONPREM_LLM_MODEL=qwen2.5:32b-instruct
   ```
3. `ollama` профилтайгаар асааж загварыг татах:
   ```bash
   docker compose -f docker-compose.prod.yml --profile onprem up -d
   docker exec mn_legal_ollama_onprem ollama pull qwen2.5:32b-instruct
   ```
4. Гадаад сүлжээний egress-ийг firewall / Kubernetes `NetworkPolicy`-оор хааж, `GET /health` дээр `llm_configured: false` эсвэл дотоод endpoint ажиллаж буйг баталгаажуулна.

---

## 8. Хяналт ба Telemetry

- **Эрүүл мэндийн шалгалт (`GET /health`)**: API хувилбар (`2.0.0`), өгөгдлийн сангийн backend (`postgres` / `sqlite`), эмбеддингийн горим, сул RAM, нийт хууль ба заалтын тоог буцаана.
- **Sentry Telemetry**: `.env` дээр `SENTRY_DSN` тохируулснаар алдаа болон удаашралтай хүсэлтийг хянана (On-Premise zero-egress горимд `SENTRY_DSN`-ийг хоосон үлдээх эсвэл дотоод Sentry instance заана).
- **Ачааллын шалгалт (`scripts/load_test.py`)**:
  ```bash
  .venv/bin/python scripts/load_test.py --url http://127.0.0.1:8080 --concurrency 15 --requests 60 --mode health
  .venv/bin/python scripts/load_test.py --url http://127.0.0.1:8080 --concurrency 10 --requests 30 --mode text-audit --token "<JWT>"
  ```
