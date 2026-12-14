#!/usr/bin/env bash
set -euo pipefail

# Idempotent cron installer for MN Legislative Overlap Detector.
# Schedules:
#   1. Daily PostgreSQL + pgvector backup via db/backup_restore.sh backup (02:30 UTC)
#   2. Daily expired audit_runs cleanup via scripts/purge_expired_audits.py (03:00 UTC)
#   3. Weekly incremental Legalinfo.mn sync via scripts/corpus_sync.py --cron --category-id 27 (Sunday 04:00 UTC)
#
# Usage:
#   ./deploy/install_crons.sh [--dry-run] [--remove]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/mn_legal}"
LOG_DIR="${LOG_DIR:-/var/log/mn_legal}"
PG_DOCKER_CONTAINER="${PG_DOCKER_CONTAINER:-mn_legal_pgvector_prod}"
MARKER_BEGIN="# BEGIN mn-legal-overlap-detector"
MARKER_END="# END mn-legal-overlap-detector"

DRY_RUN=false
REMOVE_ONLY=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --remove)
      REMOVE_ONLY=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [--remove]"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

build_cron_block() {
  local python_cmd
  if [[ -x "${APP_DIR}/.venv/bin/python" ]]; then
    python_cmd="${APP_DIR}/.venv/bin/python"
  else
    python_cmd="python3"
  fi

  local purge_cmd
  local sync_cmd
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "mn_legal_api_prod"; then
    purge_cmd="docker compose -f ${APP_DIR}/docker-compose.prod.yml exec -T api python scripts/purge_expired_audits.py --json"
    sync_cmd="docker compose -f ${APP_DIR}/docker-compose.prod.yml exec -T api python scripts/corpus_sync.py --cron --category-id 27 --json"
  else
    purge_cmd="${python_cmd} ${APP_DIR}/scripts/purge_expired_audits.py --json"
    sync_cmd="${python_cmd} ${APP_DIR}/scripts/corpus_sync.py --cron --category-id 27 --json"
  fi

  cat <<EOF
${MARKER_BEGIN}
# mn-legal-overlap-detector automated maintenance jobs (UTC schedules)
30 2 * * * cd ${APP_DIR} && set -a && [ -f .env ] && . ./.env && set +a && PG_DOCKER_CONTAINER=${PG_DOCKER_CONTAINER} ${APP_DIR}/db/backup_restore.sh backup ${BACKUP_DIR} >> ${LOG_DIR}/backup.log 2>&1 && find ${BACKUP_DIR} -name "mn_legal_db_*.dump*" -mtime +14 -delete
0 3 * * * cd ${APP_DIR} && set -a && [ -f .env ] && . ./.env && set +a && ${purge_cmd} >> ${LOG_DIR}/purge_audits.log 2>&1
0 4 * * 0 cd ${APP_DIR} && set -a && [ -f .env ] && . ./.env && set +a && ${sync_cmd} >> ${LOG_DIR}/corpus_sync.log 2>&1
${MARKER_END}
EOF
}

strip_existing_block() {
  awk -v b="$MARKER_BEGIN" -v e="$MARKER_END" '
    $0 == b { skip=1; next }
    $0 == e { skip=0; next }
    !skip { print }
  '
}

main() {
  local existing_cron
  existing_cron="$(crontab -l 2>/dev/null || true)"
  local cleaned_cron
  cleaned_cron="$(printf '%s\n' "$existing_cron" | strip_existing_block | sed -e '/./,$!d')"

  local new_cron
  if [[ "$REMOVE_ONLY" == "true" ]]; then
    new_cron="$cleaned_cron"
  else
    local block
    block="$(build_cron_block)"
    if [[ -n "$cleaned_cron" ]]; then
      new_cron="${cleaned_cron}"$'\n\n'"${block}"
    else
      new_cron="${block}"
    fi
  fi

  if [[ "$DRY_RUN" == "true" ]]; then
    printf '%s\n' "$new_cron"
    exit 0
  fi

  command -v crontab >/dev/null 2>&1 || {
    echo "ERROR: crontab command not found." >&2
    exit 1
  }

  mkdir -p "$BACKUP_DIR" "$LOG_DIR"
  if [[ -n "$new_cron" ]]; then
    printf '%s\n' "$new_cron" | crontab -
  else
    crontab -r 2>/dev/null || true
  fi

  echo "Updated crontab (marker: ${MARKER_BEGIN}):"
  crontab -l | sed -n "/${MARKER_BEGIN}/,/${MARKER_END}/p"
}

main "$@"
