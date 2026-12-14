# PostgreSQL + pgvector Backup & Restore Runbook

This runbook covers automated backups, offsite archival (S3 / Google Drive), and disaster recovery verification for `mn_legal_db` (PostgreSQL 16 + `pgvector` + `pg_trgm`).

## 1. Manual Backup & Restore

Ensure `DATABASE_URL` points to the target PostgreSQL instance (default: `postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db`). If `pg_dump`/`pg_restore` are not installed on the host, `db/backup_restore.sh` automatically delegates to the running `mn_legal_pgvector` Docker container.

```bash
# Create compressed custom-format dump + SHA-256 checksum
./db/backup_restore.sh backup ./backups

# Restore (verifies .sha256 if present, drops & recreates objects cleanly)
./db/backup_restore.sh restore ./backups/mn_legal_db_20261214T090000Z.dump
```

## 2. Daily Automated Cron Setup

Run daily at 02:30 UTC (10:30 ULAT) and prune local dumps older than 14 days:

```cron
30 2 * * * cd /opt/mn-legal-overlap-detector && DATABASE_URL="postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db" ./db/backup_restore.sh backup /var/backups/mn_legal >> /var/log/mn_legal_backup.log 2>&1 && find /var/backups/mn_legal -name "mn_legal_db_*.dump*" -mtime +14 -delete
```

## 3. Offsite Archival (S3 / Google Drive)

### AWS S3 / S3-Compatible Object Storage (with Server-Side Encryption)
```bash
LATEST_DUMP=$(ls -t /var/backups/mn_legal/mn_legal_db_*.dump | head -n 1)
aws s3 cp "$LATEST_DUMP" "s3://mn-legal-backups/prod/$(basename "$LATEST_DUMP")" --sse AES256
aws s3 cp "${LATEST_DUMP}.sha256" "s3://mn-legal-backups/prod/$(basename "$LATEST_DUMP").sha256" --sse AES256
```

### Google Drive (via `rclone`)
```bash
rclone copy /var/backups/mn_legal gdrive:mn-legal-backups/prod --include "mn_legal_db_*.dump*" --max-age 48h
```

## 4. Disaster Recovery Verification Drill

Execute quarterly (or after every schema migration) against a disposable verification database:

1. Start an isolated PostgreSQL 16 + `pgvector` container:
   ```bash
   docker run -d --name mn_legal_dr_check \
     -e POSTGRES_USER=mn_legal -e POSTGRES_PASSWORD=mn_legal_password -e POSTGRES_DB=mn_legal_db \
     -p 5439:5432 pgvector/pgvector:pg16
   ```
2. Restore the latest offsite dump into the DR container:
   ```bash
   DATABASE_URL="postgresql://mn_legal:mn_legal_password@127.0.0.1:5439/mn_legal_db" \
     PG_DOCKER_CONTAINER=mn_legal_dr_check \
     ./db/backup_restore.sh restore /var/backups/mn_legal/mn_legal_db_<STAMP>.dump
   ```
3. Verify schema version, row counts, and HNSW index usability:
   ```bash
   DATABASE_URL="postgresql://mn_legal:mn_legal_password@127.0.0.1:5439/mn_legal_db" \
     .venv/bin/alembic current
   docker exec mn_legal_dr_check psql -U mn_legal -d mn_legal_db -c \
     "SELECT COUNT(*) AS acts FROM legal_acts; SELECT COUNT(*) AS provs FROM legal_provisions; SELECT indexname FROM pg_indexes WHERE tablename = 'legal_provisions';"
   ```
4. Tear down the verification container:
   ```bash
   docker rm -f mn_legal_dr_check
   ```
