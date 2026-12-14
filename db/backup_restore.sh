#!/usr/bin/env bash
set -euo pipefail

# PostgreSQL 16 + pgvector backup & restore utility for mn-legal-overlap-detector.
# Usage:
#   ./db/backup_restore.sh backup <output_dir>
#   ./db/backup_restore.sh restore <dump_file>

DATABASE_URL="${DATABASE_URL:-postgresql://mn_legal:mn_legal_password@127.0.0.1:5432/mn_legal_db}"
DOCKER_CONTAINER="${PG_DOCKER_CONTAINER:-mn_legal_pgvector}"

usage() {
  echo "Usage:"
  echo "  $0 backup <output_dir>"
  echo "  $0 restore <dump_file>"
  exit 1
}

compute_sha256() {
  local target="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$target"
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$target"
  else
    openssl dgst -sha256 "$target"
  fi
}

verify_sha256() {
  local dump_file="$1"
  local checksum_file="${dump_file}.sha256"
  if [[ ! -f "$checksum_file" ]]; then
    echo "Warning: checksum file $checksum_file not found; skipping SHA-256 verification." >&2
    return 0
  fi
  local expected
  expected="$(awk '{print $1}' "$checksum_file")"
  local actual
  actual="$(compute_sha256 "$dump_file" | awk '{print $1}')"
  if [[ "$expected" != "$actual" ]]; then
    echo "ERROR: SHA-256 mismatch for $dump_file (expected $expected, got $actual)" >&2
    exit 2
  fi
  echo "Verified SHA-256 checksum: $actual"
}

run_pg_dump() {
  local out_file="$1"
  if command -v pg_dump >/dev/null 2>&1; then
    pg_dump --dbname="$DATABASE_URL" --format=custom --compress=9 --no-owner --no-privileges --file="$out_file"
  elif command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "$DOCKER_CONTAINER"; then
    docker exec -e PG_TARGET_URL="$DATABASE_URL" "$DOCKER_CONTAINER" sh -c 'pg_dump --dbname="$PG_TARGET_URL" --format=custom --compress=9 --no-owner --no-privileges' > "$out_file"
  else
    echo "ERROR: Neither local pg_dump nor running Docker container '$DOCKER_CONTAINER' is available." >&2
    exit 3
  fi
}

run_pg_restore() {
  local dump_file="$1"
  local stderr_log
  stderr_log="$(mktemp)"
  local rc=0

  if command -v pg_restore >/dev/null 2>&1; then
    set +e
    pg_restore --dbname="$DATABASE_URL" --clean --if-exists --no-owner --no-privileges --no-comments "$dump_file" 2>"$stderr_log"
    rc=$?
    set -e
  elif command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "$DOCKER_CONTAINER"; then
    set +e
    docker exec -i -e PG_TARGET_URL="$DATABASE_URL" "$DOCKER_CONTAINER" sh -c 'pg_restore --dbname="$PG_TARGET_URL" --clean --if-exists --no-owner --no-privileges --no-comments' < "$dump_file" 2>"$stderr_log"
    rc=$?
    set -e
  else
    rm -f "$stderr_log"
    echo "ERROR: Neither local pg_restore nor running Docker container '$DOCKER_CONTAINER' is available." >&2
    exit 3
  fi

  if [[ -s "$stderr_log" ]]; then
    cat "$stderr_log" >&2
  fi

  if [[ $rc -ne 0 ]]; then
    # Allow strictly benign extension ownership/comment warnings when no real SQL errors occurred.
    local non_benign_errors
    non_benign_errors="$(grep -E 'ERROR:' "$stderr_log" | grep -Ev 'must be owner of extension|COMMENT ON EXTENSION|extension "[^"]+" already exists' || true)"
    if [[ $rc -eq 1 && -z "$non_benign_errors" ]] && grep -qE 'ERROR:' "$stderr_log"; then
      echo "Warning: pg_restore completed with non-fatal extension warnings." >&2
      rm -f "$stderr_log"
      return 0
    fi
    rm -f "$stderr_log"
    return "$rc"
  fi

  rm -f "$stderr_log"
  return 0
}

[[ $# -ge 2 ]] || usage
CMD="$1"
TARGET="$2"

case "$CMD" in
  backup)
    mkdir -p "$TARGET"
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    DUMP_PATH="${TARGET%/}/mn_legal_db_${STAMP}.dump"
    run_pg_dump "$DUMP_PATH"
    compute_sha256 "$DUMP_PATH" > "${DUMP_PATH}.sha256"
    echo "Backup created: $DUMP_PATH"
    echo "Checksum file:  ${DUMP_PATH}.sha256"
    ;;
  restore)
    [[ -f "$TARGET" ]] || { echo "ERROR: Dump file not found: $TARGET" >&2; exit 1; }
    verify_sha256 "$TARGET"
    run_pg_restore "$TARGET"
    echo "Restore completed from: $TARGET"
    ;;
  *)
    usage
    ;;
esac
