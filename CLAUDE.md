# CLAUDE.md

Read [AGENTS.md](./AGENTS.md) before making changes.

## Quick Commands

```bash
./scripts/orca_worktree_setup.sh
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/mypy .
```

## Critical Guardrails

- Never run `docker compose down -v` (protects the live 720-law / 130,022-provision `pgvector` corpus).
- Never run bulk paid OpenRouter LLM/embedding jobs without explicit human approval.
- Never print or commit `.env` or API secrets.
- Rebuild API & Celery worker after backend/UI edits (from main repo root): `docker compose up -d --build api worker`.
