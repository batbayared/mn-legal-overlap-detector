#!/usr/bin/env bash
set -euo pipefail

# Idempotent worktree bootstrap for Orca (links .venv, .env, and data/ from main checkout).
WORKTREE_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
MAIN_ROOT="$(
  git worktree list --porcelain 2>/dev/null \
    | awk '/^worktree /{print substr($0, 10); exit}'
)"
if [ -z "${MAIN_ROOT}" ]; then
  MAIN_ROOT="${WORKTREE_ROOT}"
fi

cd "${WORKTREE_ROOT}"

if [ "${WORKTREE_ROOT}" != "${MAIN_ROOT}" ]; then
  for item in .venv .env data; do
    if [ ! -e "${WORKTREE_ROOT}/${item}" ] && [ -e "${MAIN_ROOT}/${item}" ]; then
      ln -s "${MAIN_ROOT}/${item}" "${WORKTREE_ROOT}/${item}"
      echo "Linked ${item} -> ${MAIN_ROOT}/${item}"
    fi
  done
fi

if [ ! -x "${WORKTREE_ROOT}/.venv/bin/python" ]; then
  echo "Creating local Python virtualenv (.venv)..."
  python3 -m venv "${WORKTREE_ROOT}/.venv"
  "${WORKTREE_ROOT}/.venv/bin/python" -m pip install --upgrade pip
  if [ -f "${WORKTREE_ROOT}/requirements.txt" ]; then
    "${WORKTREE_ROOT}/.venv/bin/pip" install -r "${WORKTREE_ROOT}/requirements.txt"
  fi
fi

PY_VER="$("${WORKTREE_ROOT}/.venv/bin/python" --version 2>&1)"
PYTEST_VER="$("${WORKTREE_ROOT}/.venv/bin/pytest" --version 2>&1 | head -n 1 || echo 'not installed')"
ENV_STATUS="missing"
if [ -e "${WORKTREE_ROOT}/.env" ]; then
  ENV_STATUS="present"
fi

echo "Orca worktree ready: ${WORKTREE_ROOT} | ${PY_VER} | ${PYTEST_VER} | .env=${ENV_STATUS}"
