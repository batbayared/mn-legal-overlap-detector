#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 22.04 / 24.04 VPS provisioning & bootstrap script for
# MN Legislative Overlap Detector (v2.0.0).
#
# Usage:
#   sudo ./deploy/vps_setup.sh [--skip-install] [--admin-user admin] [--admin-email admin@example.mn]
#
# Optional env overrides:
#   APP_DIR=/opt/mn-legal-overlap-detector
#   DOMAIN=legal-audit.example.mn
#   ADMIN_USER=admin
#   ADMIN_EMAIL=admin@parliament.mn
#   ADMIN_PASSWORD=<strong-password>   # Prompted interactively if unset

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
COMPOSE_FILE="${APP_DIR}/docker-compose.prod.yml"
SKIP_INSTALL=false
ADMIN_USER="${ADMIN_USER:-admin}"
ADMIN_EMAIL="${ADMIN_EMAIL:-}"
DOMAIN="${DOMAIN:-legal-audit.REPLACE_WITH_DOMAIN.mn}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-install)
      SKIP_INSTALL=true
      shift
      ;;
    --admin-user)
      ADMIN_USER="$2"
      shift 2
      ;;
    --admin-email)
      ADMIN_EMAIL="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--skip-install] [--admin-user USERNAME] [--admin-email EMAIL]"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

log() {
  printf '[vps_setup] %s\n' "$*"
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: Required command '$1' is not installed." >&2
    exit 1
  }
}

install_ubuntu_prerequisites() {
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "ERROR: Prerequisite installation targets Ubuntu 22.04/24.04 Linux. Use --skip-install elsewhere." >&2
    exit 1
  fi
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    echo "ERROR: Run with sudo/root to install Docker, Nginx/Certbot, and system packages (or pass --skip-install)." >&2
    exit 1
  fi

  log "Installing base packages, Nginx/Certbot prerequisites, and PostgreSQL 16 client..."
  apt-get update
  apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    openssl \
    cron \
    ufw \
    nginx \
    certbot \
    python3-certbot-nginx \
    postgresql-client

  # Docker Compose runs containerized nginx on 80/443; disable host nginx service to prevent port collision.
  if systemctl is-active --quiet nginx 2>/dev/null; then
    log "Stopping host nginx so Dockerized nginx (docker-compose.prod.yml) can bind ports 80/443..."
    systemctl stop nginx
  fi
  systemctl disable nginx 2>/dev/null || true

  if ! command -v docker >/dev/null 2>&1; then
    log "Installing Docker Engine + Docker Compose plugin from Docker apt repository..."
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    chmod a+r /etc/apt/keyrings/docker.asc
    # shellcheck disable=SC1091
    . /etc/os-release
    echo \
      "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
      > /etc/apt/sources.list.d/docker.list
    apt-get update
    apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    systemctl enable --now docker
  else
    log "Docker already installed: $(docker --version)"
    if ! docker compose version >/dev/null 2>&1; then
      apt-get install -y docker-compose-plugin
    fi
  fi

  log "Docker Compose version: $(docker compose version)"
  systemctl enable --now cron || true
}

check_env_file() {
  local env_file="${APP_DIR}/.env"
  local example_file="${APP_DIR}/.env.example"

  if [[ ! -f "$example_file" ]]; then
    echo "ERROR: Missing template $example_file" >&2
    exit 1
  fi

  if [[ ! -f "$env_file" ]]; then
    cp "$example_file" "$env_file"
    chmod 600 "$env_file"
    local generated_jwt
    generated_jwt="$(openssl rand -hex 32)"
    if sed --version >/dev/null 2>&1; then
      sed -i "s|JWT_SECRET_KEY=REPLACE_WITH_RANDOM_HEX_SECRET|JWT_SECRET_KEY=${generated_jwt}|" "$env_file"
    else
      sed -i '' "s|JWT_SECRET_KEY=REPLACE_WITH_RANDOM_HEX_SECRET|JWT_SECRET_KEY=${generated_jwt}|" "$env_file"
    fi
    log "Created ${env_file} from .env.example with a fresh random JWT_SECRET_KEY."
    log "ACTION REQUIRED: Edit ${env_file} to replace remaining REPLACE_WITH_* placeholders, then re-run this script."
    exit 2
  fi

  local placeholders
  placeholders="$(grep -n 'REPLACE_WITH_' "$env_file" || true)"
  if [[ -n "$placeholders" ]]; then
    echo "ERROR: ${env_file} still contains unconfigured REPLACE_WITH_* placeholders:" >&2
    echo "$placeholders" >&2
    echo "Update ${env_file} (POSTGRES_PASSWORD, OPENROUTER_API_KEY/onprem settings, ALLOWED_ORIGINS, DAN_* if enabled) and re-run." >&2
    exit 2
  fi

  if grep -q '^DEV_SEED_USERS=true' "$env_file"; then
    echo "ERROR: DEV_SEED_USERS=true is forbidden in production (${env_file}). Set DEV_SEED_USERS=false." >&2
    exit 2
  fi

  log "Verified ${env_file} has no unresolved placeholders."
}

print_tls_checklist() {
  local certs_dir="${APP_DIR}/deploy/certs"
  if [[ -f "${certs_dir}/fullchain.pem" && -f "${certs_dir}/privkey.pem" ]]; then
    log "TLS certificates detected at ${certs_dir}/fullchain.pem and privkey.pem."
    log "Ensure the 443 server block in deploy/nginx.conf and ./deploy/certs volume in docker-compose.prod.yml are uncommented."
  else
    cat <<EOF
[vps_setup] TLS CERTIFICATE SETUP REMINDER:
  1. Point DNS A record for ${DOMAIN} to this VPS public IP.
  2. Obtain Let's Encrypt certificate (stop nginx container temporarily if using --standalone, or use webroot):
       sudo certbot certonly --standalone -d ${DOMAIN}
  3. Link/copy certs into ${certs_dir}:
       mkdir -p ${certs_dir}
       cp /etc/letsencrypt/live/${DOMAIN}/fullchain.pem ${certs_dir}/fullchain.pem
       cp /etc/letsencrypt/live/${DOMAIN}/privkey.pem ${certs_dir}/privkey.pem
  4. Replace 'legal-audit.REPLACE_WITH_DOMAIN.mn' in deploy/nginx.conf, uncomment the 443 server block
     and HTTP->HTTPS redirect, and uncomment './deploy/certs:/etc/nginx/certs:ro' in docker-compose.prod.yml.
  5. Reload nginx: docker compose -f docker-compose.prod.yml restart nginx
EOF
  fi
}

deploy_stack() {
  require_cmd docker
  mkdir -p /var/backups/mn_legal /var/log/mn_legal

  log "Building and starting production containers via docker-compose.prod.yml..."
  (
    cd "$APP_DIR"
    docker compose -f "$COMPOSE_FILE" up -d --build
  )

  log "Waiting for PostgreSQL container health..."
  local retries=30
  until [[ "$(docker inspect -f '{{.State.Health.Status}}' mn_legal_pgvector_prod 2>/dev/null || echo starting)" == "healthy" ]]; do
    retries=$((retries - 1))
    if [[ $retries -le 0 ]]; then
      echo "ERROR: mn_legal_pgvector_prod did not become healthy in time." >&2
      exit 1
    fi
    sleep 2
  done

  log "Running Alembic database migrations (alembic upgrade head)..."
  (
    cd "$APP_DIR"
    docker compose -f "$COMPOSE_FILE" exec -T api alembic upgrade head
  )

  log "Creating or updating initial admin account (${ADMIN_USER})..."
  local pw="${ADMIN_PASSWORD:-}"
  if [[ -z "$pw" ]]; then
    if [[ -t 0 ]]; then
      read -r -s -p "Enter password for admin user '${ADMIN_USER}': " pw
      echo
    else
      echo "ADMIN_PASSWORD is unset in non-interactive shell. Run manually:" >&2
      echo "  docker compose -f ${COMPOSE_FILE} exec api python -m security.cli create-admin --username ${ADMIN_USER} --password '<STRONG_PASSWORD>'" >&2
      return 0
    fi
  fi

  local cli_args=(python -m security.cli create-admin --username "$ADMIN_USER" --password "$pw")
  if [[ -n "$ADMIN_EMAIL" ]]; then
    cli_args+=(--email "$ADMIN_EMAIL")
  fi
  (
    cd "$APP_DIR"
    docker compose -f "$COMPOSE_FILE" exec -T api "${cli_args[@]}"
  )
}

main() {
  if [[ "$SKIP_INSTALL" == "false" ]]; then
    install_ubuntu_prerequisites
  else
    log "Skipping OS package installation (--skip-install)."
  fi

  check_env_file
  print_tls_checklist
  deploy_stack

  log "Setup complete. Next steps:"
  log "  1. Install automated crons: sudo ${APP_DIR}/deploy/install_crons.sh"
  log "  2. Verify health: curl -fsS http://127.0.0.1/health"
  log "  3. Run UAT/smoke verification against your domain."
}

main "$@"
