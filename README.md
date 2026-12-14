# Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем
### Mongolian Legislative Overlap, Gap & Contradiction Detection System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20HNSW-336791.svg)](https://github.com/pgvector/pgvector)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-baai%2Fbge--m3%20%7C%20qwen--2.5--72b-6366f1.svg)](https://openrouter.ai/)
[![Vercel Live](https://img.shields.io/badge/Vercel-Live%20Production-000000.svg?logo=vercel)](https://mn-legal-overlap-detector.vercel.app)

> 🌐 **Шууд турших (Live Production URL):** https://mn-legal-overlap-detector.vercel.app

---

## 1. Зорилго ба Хууль зүйн үндэслэл / Overview & Legal Basis

Энэхүү систем нь Монгол Улсын Улсын Их Хуралд өргөн мэдүүлэхээр боловсруулж буй **хуулийн төслийг (`.docx`)** хүчин төгөлдөр мөрдөгдөж буй хууль тогтоомжтой (`Legalinfo.mn`) харьцуулан **давхардал, зөрчилдөөн, чиг үүргийн давхцал болон нэр томьёоны зөрүүг** хиймэл оюун ухаан, вектор хайлт болон лексик шинжилгээний тусламжтайгаар автоматаар илрүүлэх зориулалттай.

Шинжилгээний хууль зүйн шалгуур нь **Монгол Улсын "Хууль тогтоомжийн тухай хууль"-ийн 29, 30 дугаар зүйлд** үндэслэдэг:
- **29 дүгээр зүйл:** Хуулийн төсөл нь хүчин төгөлдөр хуультай зөрчилдөхгүй, хүчин төгөлдөр хуулиар нэгэнт зохицуулсан харилцааг давхардуулан тусгахгүй, хуулийн нэр томьёо нэг мөр байх.
- **30 дугаар зүйл:** Өөр хуулиар зохицуулсан хэм хэмжээг хуулан давхардуулахын оронд тухайн хуулийн зүйл, заалт руу **шууд ишлэл** хийж томьёолох.

> This system parses Mongolian statutory drafts (`.docx`) and active legislation (`Legalinfo.mn`) into a hierarchical legal corpus (*Chapter → Article → Paragraph → Clause*), embeds them with 1024-dimensional multilingual vectors (`baai/bge-m3`), retrieves candidate overlaps via cosine + Mongolian suffix-stemmed lexical similarity + statutory definition matching, and audits each candidate pair using an OpenRouter LLM grounded in Articles 29–30 of Mongolia's *Law on Legislation*.

---

## 2. Системийн архитектур / Architecture

| Модуль / Module | Үүрэг / Responsibility |
| --- | --- |
| [`legalinfo_cleaner.py`](legalinfo_cleaner.py) | `Legalinfo.mn` HTML (`httpx` + `BeautifulSoup` + optional Playwright fallback) болон `.docx` файлаас төрийн сүлд, гарын үсэг, `Хэвлэх` товч, `/Энэ хэсгийг .../` нэмэлт өөрчлөлтийн тайлбар, хавсралт хүснэгтийг (`keep_tables=False`) цэвэрлэж, мөр тусгаарлана. |
| [`mn_legal_overlap_mvp.py`](mn_legal_overlap_mvp.py) | *Бүлэг → Зүйл → Хэсэг → Заалт* бүтцээр задалж (`contextual_text`), нэр томьёоны тодорхойлолт (`"..." гэж ...`) болон Knowledge Graph (төрийн байгууллага, хуулийн ишлэл) үүсгэнэ. **Adaptive Dual-Mode Embedding** (`openrouter` `baai/bge-m3` 1024D бага RAM горим болон `local` `BAAI/bge-m3` горим) + **PostgreSQL 16 `pgvector` HNSW / `tsvector` GIN** ба локал **SQLite + NumPy cosine** хадгалалттай. |
| [`llm_overlap_auditor.py`](llm_overlap_auditor.py) | OpenRouter API (`qwen/qwen-2.5-72b-instruct`, fallback `openai/gpt-4o-mini`) ашиглан Pydantic хатуу схемээр (`LegalAuditResult`) 5 ангилалд ангилж, шууд ишлэлийн томьёолол (`suggested_draft_revision`) санал болгоно. |
| [`main.py`](main.py) | FastAPI REST API (`asyncio.to_thread` + `asyncio.Semaphore(5)` зэрэгцээ шалгалт) болон статик веб интерфэйс. |
| [`static/index.html`](static/index.html) | Drag-and-drop `.docx` байршуулалт, босго гулсуур, KPI карт, шүүлтүүр, Монгол хэлний нөхцөлд тэсвэртэй **Side-by-Side Diff** харьцуулалт, нэг товшилтоор хуулах товч, JSON тайлан таталт, Демо горим. |

### Илрүүлэх ангиллууд / Overlap Categories
1. **`EXACT_DUPLICATE`** — Хүчин төгөлдөр хуулийн заалтыг үгчлэн буюу агуулгаар нь давхардуулсан.
2. **`NORM_CONTRADICTION`** — Хориглолт, зөвшөөрөл, хугацаа, тоон хязгаартай шууд зөрчилдсөн.
3. **`MANDATE_OVERLAP`** — Төрийн байгууллага, яам, эрх бүхий этгээдийн чиг үүргийг давхардуулсан.
4. **`TERM_CONFLICT`** — Хуульчилсан нэр томьёог өөр утгаар дахин тодорхойлсон.
5. **`NO_OVERLAP`** — Давхардал, зөрчилгүй.

---

## 3. Хурдан суулгалт ба Ажиллуулах заавар / Quick Start

### A. Локал орчин (macOS / Linux)
```bash
git clone https://github.com/batbayared/mn-legal-overlap-detector.git
cd mn-legal-overlap-detector

uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

cp .env.example .env
# .env файлд OPENROUTER_API_KEY утгаа оруулна уу

# 1. Legalinfo.mn-ээс бодит 3 хуулийг татаж индекслэх
.venv/bin/python scripts/ingest_real_laws.py

# 2. Жишээ төсөл .docx үүсгэх
.venv/bin/python scripts/generate_sample_drafts.py

# 3. Сервер асаах
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8080
```
Дараа нь хөтөч дээр **http://127.0.0.1:8080** хаягаар нэвтэрнэ үү.

### B. Docker Compose (`pgvector/pgvector:pg16` + FastAPI)
```bash
cp .env.example .env
# .env дотор OPENROUTER_API_KEY тохируулна
docker compose up --build -d
```
PostgreSQL 16 + `pgvector` HNSW индекс болон FastAPI API автоматаар `http://localhost:8080` дээр асна.

### C. Локал CPU/GPU Embedding (`BAAI/bge-m3`) ашиглах бол
```bash
.venv/bin/pip install -r requirements-local-embeddings.txt
# .env дотор EMBEDDING_PROVIDER=local гэж тохируулна
```
`EMBEDDING_PROVIDER=auto` үед чөлөөт RAM < 6 GB болон `OPENROUTER_API_KEY` байвал OpenRouter `baai/bge-m3` API горим автоматаар сонгогдож санах ой хэмнэнэ.

---

## 4. REST API Төгсгөлүүд / Endpoints

- `GET /health` — Системийн төлөв, өгөгдлийн сангийн backend, embedding загвар болон индекслэгдсэн тоо
- `POST /api/v1/db/init` — Өгөгдлийн сангийн 6 хүснэгт (`legal_acts`, `legal_provisions`, `legal_definitions`, `kg_entities`, `kg_edges`, `overlap_findings`) үүсгэх
- `GET /api/v1/laws` — Индекслэгдсэн хуулиудын жагсаалт
- `POST /api/v1/laws/ingest/url` — `Legalinfo.mn` холбоосоор хууль татаж индекслэх
- `POST /api/v1/laws/ingest/docx` — `.docx` форматаар хууль оруулж индекслэх
- `POST /api/v1/drafts/audit/docx` — Хуулийн төслийн `.docx` файлыг шалгаж JSON дүгнэлт буцаах
- `GET /api/v1/demo` — Бүх 4 ангиллыг харуулсан жишээ өгөгдөл

---

## 5. Шалгалтын бодит үр дүн / Verified E2E Results

### Индекслэгдсэн бодит хуулиуд (`Legalinfo.mn` — v1.1.0)
1. **Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль** (`lawId=8665`) — 157 заалт, 13 нэр томьёо
2. **Зөвшөөрөл, мэдэгдлийн тухай хууль** (`lawId=16530780109311`) — 254 заалт, 4 нэр томьёо
3. **Байгаль орчныг хамгаалах тухай хууль** (`lawId=8935`) — 504 заалт (`1/`, `2/` дэд заалтууд бүрэн задарсан), 13 нэр томьёо
- **Нийт индекс:** **3 хууль / 915 заалт / 30 нэр томьёоны тодорхойлолт / 80 KG объект**
- **Автомат тест (`pytest`):** `12/12 passed`
- **Цэвэр ишлэлтэй төсөл (`clean_amendment_draft.docx`):** `0` хуурамч илэрц (False Positive = 0%)
- **Туршилтын төсөл (`test_draft_law.docx`):** `9` заалтаас `7` илэрц (`4 HIGH`, `3 MEDIUM`; `1 EXACT_DUPLICATE`, `2 NORM_CONTRADICTION`, `1 TERM_CONFLICT`, `3 MANDATE_OVERLAP`)

### Дэлгэцийн агшин / UI Screenshots

![Хянах самбар ба KPI үзүүлэлт](docs/screenshots/01_audit_dashboard.png)

![Side-by-Side Diff болон Шууд ишлэлийн томьёолол](docs/screenshots/02_side_by_side_diff.png)
