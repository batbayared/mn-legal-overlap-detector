# Offline / Air-Gapped орчинд нүүлгэх гарын авлага (v2.0.0)

Энэхүү гарын авлага нь **Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем (v2.0.0)**-ийг интернэтэд холбогдсон туршилт/бэлтгэл орчноос гадаад сүлжээгүй (**air-gapped / zero-egress**) дотоод сервер рүү шилжүүлэх заавар юм.

---

## 1. Онлайнаар бэлтгэж багцлах (`export`)

1. Интернэттэй машин дээр Docker image болон өгөгдлийн сангийн хуулбарыг бэлдэнэ (хүчинтэй 720 хууль, 130,022 заалт):
   ```bash
   docker compose -f docker-compose.prod.yml -f docker-compose.offline.yml build
   ./scripts/offline_bundle.sh export /tmp/mn_legal_offline_bundle --include-images
   ```
   *(Хэрэв бэлэн SHA-256 баталгаажсан `.dump` файл байвал `--reuse-dump /tmp/mn_legal_backups/mn_legal_db_<TS>.dump` ашиглана.)*

2. Загварын жингүүдийг урьдчилан татаж `./offline-models/` дотор хийнэ:
   - **Embedding загвар (`BAAI/bge-m3`):**
     ```bash
     huggingface-cli download BAAI/bge-m3 --local-dir /tmp/mn_legal_offline_bundle/offline-models/bge-m3
     ```
   - **On-Prem LLM загвар (`Ollama`):**
     ```bash
     ollama pull qwen2.5:32b-instruct
     # эсвэл vLLM ашиглавал Qwen/Qwen2.5-32B-Instruct-ийг HuggingFace кэш хавтаст татна
     ```

3. Багцын бүрэн бүтэн байдлыг шалгана:
   ```bash
   ./scripts/offline_bundle.sh verify /tmp/mn_legal_offline_bundle
   ```

---

## 2. Зөөвөрлөх ба Air-Gapped серверт байршуулах (`import`)

1. `/tmp/mn_legal_offline_bundle` болон Ollama/vLLM загварын хавтсыг зөөврийн диск / шифрлэгдсэн сүлжээгээр дотоод сервер рүү хуулна (жишээ нь `/opt/mn-legal-bundle`).
2. Зорилтот сервер дээр `.env` файл бэлдэнэ:
   ```bash
   cd /opt/mn-legal-bundle
   cp .env.offline.example .env
   # POSTGRES_PASSWORD, JWT_SECRET_KEY (python3 -c "import secrets; print(secrets.token_hex(32))"),
   # ALLOWED_ORIGINS утгуудыг бодитоор бөглөнө.
   ```
3. Багцыг сэргээн асаана:
   ```bash
   ./scripts/offline_bundle.sh import /opt/mn-legal-bundle --profile onprem
   # (Хэрэв GPU дээр vLLM ашиглавал: --profile onprem-vllm)
   ```

---

## 3. Админ хэрэглэгч үүсгэх ба Zero-Egress баталгаажуулалт

1. Анхны админ болон хуульчийн эрхийг үүсгэнэ:
   ```bash
   docker compose -f docker-compose.prod.yml -f docker-compose.offline.yml \
     exec api python -m security.cli create-admin --username admin --password '<STRONG_PASSWORD>'
   ```
2. `docker-compose.offline.yml` нь:
   - `AI_MODE=onprem`, `EMBEDDING_PROVIDER=local`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` горимыг албадана;
   - `OPENROUTER_API_KEY`, `DAN_SSO_ENABLED`, `SENTRY_DSN`-ийг идэвхгүй болгоно;
   - `backend` сүлжээг `internal: true` болгосноор `api`, `worker`, `db`, `redis`, `ollama`/`vllm` гадаад интернэт рүү ямар ч хүсэлт гаргах боломжгүй (`zero-egress`) болно.
3. Шалгах:
   ```bash
   curl -fsS http://127.0.0.1/health
   ```
