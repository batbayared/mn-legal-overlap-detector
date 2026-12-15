#!/usr/bin/env bash
set -euo pipefail

# Air-gapped offline migration bundle helper for MN Legislative Overlap Detector v2.0.0.
# Subcommands:
#   export <dest_dir> [--reuse-dump <dump_path>] [--include-images]
#   verify <bundle_dir>
#   import <bundle_dir> [--profile onprem|onprem-vllm]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

sha256_file() {
  local target="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$target"
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$target"
  else
    echo "Error: neither sha256sum nor shasum is available." >&2
    exit 1
  fi
}

verify_sha256() {
  local dir="$1"
  local checksum_file="$2"
  (
    cd "$dir"
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c "$checksum_file"
    elif command -v shasum >/dev/null 2>&1; then
      shasum -a 256 -c "$checksum_file"
    else
      echo "Error: neither sha256sum nor shasum is available." >&2
      exit 1
    fi
  )
}

usage() {
  cat <<'EOF'
Usage:
  scripts/offline_bundle.sh export <dest_dir> [--reuse-dump <dump_path>] [--include-images]
  scripts/offline_bundle.sh verify <bundle_dir>
  scripts/offline_bundle.sh import <bundle_dir> [--profile onprem|onprem-vllm]
EOF
}

cmd_export() {
  local dest_dir="${1:-}"
  if [[ -z "$dest_dir" ]]; then
    usage
    exit 1
  fi
  shift || true

  local reuse_dump=""
  local include_images="false"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --reuse-dump)
        reuse_dump="${2:-}"
        shift 2
        ;;
      --include-images)
        include_images="true"
        shift
        ;;
      *)
        echo "Unknown option: $1" >&2
        usage
        exit 1
        ;;
    esac
  done

  mkdir -p "${dest_dir}/deploy" "${dest_dir}/db" "${dest_dir}/docs" "${dest_dir}/scripts" "${dest_dir}/offline-models"
  if [[ -d "${PROJECT_ROOT}/static" ]]; then
    mkdir -p "${dest_dir}/static"
    cp -R "${PROJECT_ROOT}/static/." "${dest_dir}/static/"
  fi

  cp "${PROJECT_ROOT}/docker-compose.prod.yml" "${dest_dir}/docker-compose.prod.yml"
  cp "${PROJECT_ROOT}/docker-compose.offline.yml" "${dest_dir}/docker-compose.offline.yml"
  cp "${PROJECT_ROOT}/.env.offline.example" "${dest_dir}/.env.offline.example"
  cp "${PROJECT_ROOT}/deploy/nginx.conf" "${dest_dir}/deploy/nginx.conf"
  cp "${PROJECT_ROOT}/db/backup_restore.sh" "${dest_dir}/db/backup_restore.sh"
  chmod +x "${dest_dir}/db/backup_restore.sh"
  cp "${PROJECT_ROOT}/scripts/offline_bundle.sh" "${dest_dir}/scripts/offline_bundle.sh"
  chmod +x "${dest_dir}/scripts/offline_bundle.sh"
  if [[ -f "${PROJECT_ROOT}/docs/OFFLINE_MIGRATION_GUIDE_MN.md" ]]; then
    cp "${PROJECT_ROOT}/docs/OFFLINE_MIGRATION_GUIDE_MN.md" "${dest_dir}/docs/OFFLINE_MIGRATION_GUIDE_MN.md"
  fi

  local dump_dest="${dest_dir}/mn_legal_db.dump"
  if [[ -n "$reuse_dump" ]]; then
    if [[ ! -f "$reuse_dump" ]]; then
      echo "Error: dump file not found: $reuse_dump" >&2
      exit 1
    fi
    if [[ -f "${reuse_dump}.sha256" ]]; then
      echo "Verifying existing dump checksum: ${reuse_dump}.sha256"
      local expected_hash actual_hash
      expected_hash="$(awk '{print $1}' "${reuse_dump}.sha256")"
      actual_hash="$(sha256_file "$reuse_dump" | awk '{print $1}')"
      if [[ "$expected_hash" != "$actual_hash" ]]; then
        echo "Error: checksum mismatch on $reuse_dump" >&2
        exit 1
      fi
    fi
    ln -f "$reuse_dump" "$dump_dest" 2>/dev/null || cp "$reuse_dump" "$dump_dest"
  else
    local tmp_backup_dir="${dest_dir}/_tmp_dump"
    mkdir -p "$tmp_backup_dir"
    local generated_dump
    generated_dump="$("${PROJECT_ROOT}/db/backup_restore.sh" backup "$tmp_backup_dir" | tail -n 1)"
    if [[ ! -f "$generated_dump" ]]; then
      generated_dump="$(ls -1t "${tmp_backup_dir}"/*.dump | head -n 1)"
    fi
    mv "$generated_dump" "$dump_dest"
    rm -rf "$tmp_backup_dir"
  fi

  (
    cd "$dest_dir"
    sha256_file "mn_legal_db.dump" > "mn_legal_db.dump.sha256"
  )
  local dump_sha256
  dump_sha256="$(awk '{print $1}' "${dest_dir}/mn_legal_db.dump.sha256")"

  if [[ "$include_images" == "true" ]]; then
    echo "Saving Docker images to ${dest_dir}/images.tar.gz ..."
    local images_to_save=(
      "pgvector/pgvector:pg16"
      "redis:7-alpine"
      "nginx:1.27-alpine"
    )
    for optional_img in "mn-legal-overlap-detector-api" "mn-legal-overlap-detector-worker" "ollama/ollama:latest" "vllm/vllm-openai:latest"; do
      if docker image inspect "$optional_img" >/dev/null 2>&1; then
        images_to_save+=("$optional_img")
      fi
    done
    docker save "${images_to_save[@]}" | gzip -1 > "${dest_dir}/images.tar.gz"
    (
      cd "$dest_dir"
      sha256_file "images.tar.gz" > "images.tar.gz.sha256"
    )
  fi

  local active_laws="0"
  local total_provisions="0"
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx 'mn_legal_pgvector'; then
    active_laws="$(docker exec mn_legal_pgvector psql -U mn_legal -d mn_legal_db -t -A -c "SELECT count(*) FROM legal_acts WHERE is_draft=FALSE AND status='active';" 2>/dev/null || echo "0")"
    total_provisions="$(docker exec mn_legal_pgvector psql -U mn_legal -d mn_legal_db -t -A -c "SELECT count(*) FROM legal_provisions;" 2>/dev/null || echo "0")"
  fi

  local git_commit created_at
  git_commit="$(git -C "$PROJECT_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
  created_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  cat > "${dest_dir}/MANIFEST.json" <<EOF
{
  "bundle_version": "2.0.0",
  "created_at": "${created_at}",
  "git_commit": "${git_commit}",
  "active_laws": ${active_laws:-0},
  "total_provisions": ${total_provisions:-0},
  "dump_file": "mn_legal_db.dump",
  "dump_sha256": "${dump_sha256}",
  "images_included": ${include_images}
}
EOF

  echo "Offline migration bundle exported to: ${dest_dir}"
  echo "MANIFEST.json written (active_laws=${active_laws:-0}, total_provisions=${total_provisions:-0}, dump_sha256=${dump_sha256})"
}

cmd_verify() {
  local bundle_dir="${1:-}"
  if [[ -z "$bundle_dir" || ! -d "$bundle_dir" ]]; then
    echo "Error: valid bundle directory is required." >&2
    exit 1
  fi

  for req in "MANIFEST.json" "mn_legal_db.dump" "mn_legal_db.dump.sha256" "docker-compose.prod.yml" "docker-compose.offline.yml" ".env.offline.example"; do
    if [[ ! -f "${bundle_dir}/${req}" ]]; then
      echo "Error: missing required bundle file: ${bundle_dir}/${req}" >&2
      exit 1
    fi
  done

  python3 -c "import json, sys; d=json.load(open(sys.argv[1])); assert 'dump_sha256' in d and 'bundle_version' in d" "${bundle_dir}/MANIFEST.json"
  verify_sha256 "$bundle_dir" "mn_legal_db.dump.sha256"

  if [[ -f "${bundle_dir}/images.tar.gz" ]]; then
    if [[ ! -f "${bundle_dir}/images.tar.gz.sha256" ]]; then
      echo "Error: images.tar.gz found without images.tar.gz.sha256" >&2
      exit 1
    fi
    verify_sha256 "$bundle_dir" "images.tar.gz.sha256"
  fi

  local env_file="${bundle_dir}/.env"
  local created_temp_env="false"
  if [[ ! -f "$env_file" ]]; then
    cp "${bundle_dir}/.env.offline.example" "${bundle_dir}/.env"
    env_file="${bundle_dir}/.env"
    created_temp_env="true"
  fi
  local compose_rc=0
  docker compose \
    --env-file "$env_file" \
    -f "${bundle_dir}/docker-compose.prod.yml" \
    -f "${bundle_dir}/docker-compose.offline.yml" \
    config --quiet || compose_rc=$?
  if [[ "$created_temp_env" == "true" ]]; then
    rm -f "${bundle_dir}/.env"
  fi
  if [[ "$compose_rc" -ne 0 ]]; then
    exit "$compose_rc"
  fi

  echo "Bundle verification PASSED: ${bundle_dir}"
}

cmd_import() {
  local bundle_dir="${1:-}"
  if [[ -z "$bundle_dir" ]]; then
    usage
    exit 1
  fi
  shift || true

  local profile="onprem"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --profile)
        profile="${2:-onprem}"
        shift 2
        ;;
      *)
        echo "Unknown option: $1" >&2
        usage
        exit 1
        ;;
    esac
  done

  if [[ "$profile" != "onprem" && "$profile" != "onprem-vllm" ]]; then
    echo "Error: --profile must be 'onprem' or 'onprem-vllm'" >&2
    exit 1
  fi

  if [[ ! -f "${bundle_dir}/.env" ]]; then
    echo "Error: ${bundle_dir}/.env not found." >&2
    echo "Copy ${bundle_dir}/.env.offline.example to ${bundle_dir}/.env and set strong POSTGRES_PASSWORD / JWT_SECRET_KEY / ALLOWED_ORIGINS first." >&2
    exit 1
  fi

  cmd_verify "$bundle_dir"

  if [[ -f "${bundle_dir}/images.tar.gz" ]]; then
    echo "Loading offline Docker images from ${bundle_dir}/images.tar.gz ..."
    gzip -dc "${bundle_dir}/images.tar.gz" | docker load
  fi

  local compose_args=(
    "--env-file" "${bundle_dir}/.env"
    "-f" "${bundle_dir}/docker-compose.prod.yml"
    "-f" "${bundle_dir}/docker-compose.offline.yml"
    "--profile" "$profile"
  )

  docker compose "${compose_args[@]}" up -d db redis

  echo "Waiting for PostgreSQL readiness..."
  local pg_user pg_db
  pg_user="$(grep -E '^POSTGRES_USER=' "${bundle_dir}/.env" | tail -n 1 | cut -d= -f2- || true)"
  pg_db="$(grep -E '^POSTGRES_DB=' "${bundle_dir}/.env" | tail -n 1 | cut -d= -f2- || true)"
  pg_user="${pg_user:-mn_legal}"
  pg_db="${pg_db:-mn_legal_db}"

  for _ in $(seq 1 30); do
    if docker compose "${compose_args[@]}" exec -T db pg_isready -U "$pg_user" -d "$pg_db" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  echo "Restoring corpus dump into PostgreSQL..."
  "${bundle_dir}/db/backup_restore.sh" restore "${bundle_dir}/mn_legal_db.dump"

  echo "Applying Alembic migrations..."
  docker compose "${compose_args[@]}" run --rm --no-deps api alembic upgrade head

  echo "Starting air-gapped stack (profile=${profile})..."
  docker compose "${compose_args[@]}" up -d

  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1/health >/dev/null 2>&1; then
      echo "Air-gapped stack is UP and healthy at http://127.0.0.1/health"
      return 0
    fi
    sleep 2
  done

  echo "Warning: stack started, check container logs if /health is not ready yet." >&2
}

SUBCMD="${1:-}"
if [[ -z "$SUBCMD" ]]; then
  usage
  exit 1
fi
shift || true

case "$SUBCMD" in
  export) cmd_export "$@" ;;
  verify) cmd_verify "$@" ;;
  import) cmd_import "$@" ;;
  -h|--help|help) usage ;;
  *)
    echo "Unknown subcommand: $SUBCMD" >&2
    usage
    exit 1
    ;;
esac
