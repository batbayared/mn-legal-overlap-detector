"""Cost-free unit tests for Sprint 4 on-premise zero-egress AI runtime and observability telemetry."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.runtime_provider import (
    AIRuntimeConfig,
    ZeroEgressViolationError,
    assert_zero_egress_url,
    is_private_or_local_url,
    resolve_ai_runtime,
)
from monitoring import QuotaExceededError, TelemetryManager


class TestZeroEgressRuntimeProvider:
    @pytest.mark.parametrize(
        "url",
        [
            "http://vllm:8000/v1",
            "http://ollama:11434/v1",
            "http://llm-server:8000/v1",
            "http://embed-server:8080/v1",
            "http://localhost:8000/v1",
            "http://127.0.0.1:8000/v1",
            "http://[::1]:8000/v1",
            "http://10.0.1.25:11434/v1",
            "http://172.16.0.5:8000/v1",
            "http://172.31.255.10:8000/v1",
            "http://192.168.1.42:11434/v1",
            "http://vllm.local:8000/v1",
            "https://ollama.internal/v1",
        ],
    )
    def test_is_private_or_local_url_accepts_internal_targets(self, url: str) -> None:
        assert is_private_or_local_url(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "https://openrouter.ai/api/v1",
            "https://api.openai.com/v1",
            "http://172.32.0.1:8000/v1",
            "http://8.8.8.8:8000/v1",
            "http://0.0.0.0:8000/v1",
            "http://localhost@openrouter.ai/api/v1",
            "",
            "not-a-url",
        ],
    )
    def test_is_private_or_local_url_rejects_public_or_invalid_targets(self, url: str) -> None:
        assert is_private_or_local_url(url) is False

    def test_onprem_blocks_openrouter_url_and_openrouter_embedding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AI_MODE", "onprem")
        with pytest.raises(ZeroEgressViolationError):
            resolve_ai_runtime(llm_base_url="https://openrouter.ai/api/v1")

        with pytest.raises(ZeroEgressViolationError):
            resolve_ai_runtime(embedding_provider="openrouter", llm_base_url="http://vllm:8000/v1")

        with pytest.raises(ZeroEgressViolationError):
            resolve_ai_runtime(embedding_provider="api", llm_base_url="http://vllm:8000/v1")

        with pytest.raises(ZeroEgressViolationError):
            assert_zero_egress_url("https://openrouter.ai/api/v1", "onprem")

    @pytest.mark.parametrize(
        ("base_url", "expected_provider"),
        [
            ("http://vllm:8000/v1", "vllm"),
            ("http://ollama:11434/v1", "ollama"),
            ("http://127.0.0.1:8000/v1", "vllm"),
            ("http://10.0.1.25:11434/v1", "ollama"),
        ],
    )
    def test_onprem_succeeds_with_local_and_private_urls(
        self,
        monkeypatch: pytest.MonkeyPatch,
        base_url: str,
        expected_provider: str,
    ) -> None:
        monkeypatch.setenv("AI_MODE", "onprem")
        monkeypatch.delenv("ONPREM_LLM_PROVIDER", raising=False)
        monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")

        cfg = resolve_ai_runtime(llm_base_url=base_url)
        assert isinstance(cfg, AIRuntimeConfig)
        assert cfg.ai_mode == "onprem"
        assert cfg.zero_egress_enforced is True
        assert cfg.embedding_provider == "local"
        assert cfg.embedding_model == "BAAI/bge-m3"
        assert cfg.llm_provider == expected_provider
        assert cfg.llm_base_url == base_url
        assert cfg.llm_model == "Qwen/Qwen2.5-72B-Instruct"

    def test_onprem_allows_mock_embeddings_and_custom_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AI_MODE", "onprem")
        monkeypatch.setenv("ONPREM_LLM_BASE_URL", "http://ollama:11434/v1")
        monkeypatch.setenv("ONPREM_LLM_MODEL", "llama3.3:70b")

        cfg = resolve_ai_runtime(embedding_provider="mock")
        assert cfg.embedding_provider == "mock"
        assert cfg.embedding_model == "mock"
        assert cfg.llm_model == "llama3.3:70b"
        assert cfg.llm_provider == "ollama"
        assert cfg.zero_egress_enforced is True

    def test_cloud_mode_resolves_openrouter_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AI_MODE", "cloud")
        monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)

        cfg = resolve_ai_runtime()
        assert cfg.ai_mode == "cloud"
        assert cfg.zero_egress_enforced is False
        assert cfg.embedding_provider == "openrouter"
        assert cfg.embedding_model == "baai/bge-m3"
        assert cfg.llm_provider == "openrouter"
        assert cfg.llm_base_url == "https://openrouter.ai/api/v1"
        assert cfg.llm_model == "qwen/qwen-2.5-72b-instruct"
        assert cfg.fallback_model == "openai/gpt-4o-mini"


class TestTelemetryManager:
    def test_init_sentry_empty_dsn_returns_false_cleanly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SENTRY_DSN", raising=False)
        tm = TelemetryManager()

        assert tm.init_sentry("") is False
        assert tm.init_sentry(None) is False
        assert tm.snapshot()["sentry_enabled"] is False

    def test_init_sentry_with_dsn_initializes_fastapi_integration(self) -> None:
        tm = TelemetryManager()
        with patch("sentry_sdk.init") as mock_init:
            initialized = tm.init_sentry("https://public@example.ingest.sentry.io/123", environment="staging")

        assert initialized is True
        mock_init.assert_called_once()
        kwargs = mock_init.call_args.kwargs
        assert kwargs["dsn"] == "https://public@example.ingest.sentry.io/123"
        assert kwargs["environment"] == "staging"
        assert len(kwargs["integrations"]) == 1
        assert tm.snapshot()["sentry_enabled"] is True

    def test_estimate_openrouter_cost_usd_cloud_vs_onprem(self) -> None:
        qwen_cost = TelemetryManager.estimate_openrouter_cost_usd("qwen/qwen-2.5-72b-instruct", 1_000_000, 500_000)
        assert qwen_cost == pytest.approx(0.55)

        gpt_cost = TelemetryManager.estimate_openrouter_cost_usd("openai/gpt-4o-mini", 2_000_000, 1_000_000)
        assert gpt_cost == pytest.approx(0.90)

        bge_cloud_cost = TelemetryManager.estimate_openrouter_cost_usd("baai/bge-m3", 1_000_000, 0)
        assert bge_cloud_cost == pytest.approx(0.01)

        embed_small_cost = TelemetryManager.estimate_openrouter_cost_usd("openai/text-embedding-3-small", 500_000, 0)
        assert embed_small_cost == pytest.approx(0.01)

        assert TelemetryManager.estimate_openrouter_cost_usd("BAAI/bge-m3", 1_000_000, 0) == 0.0
        assert TelemetryManager.estimate_openrouter_cost_usd("Qwen/Qwen2.5-72B-Instruct", 1_000_000, 500_000) == 0.0
        assert TelemetryManager.estimate_openrouter_cost_usd("llama3.3:70b", 100_000, 50_000) == 0.0

    def test_record_request_latency_percentiles_and_5xx_counters(self) -> None:
        tm = TelemetryManager()
        latencies = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        for idx, lat in enumerate(latencies):
            status = 500 if idx in (2, 9) else (404 if idx == 4 else 200)
            endpoint = "/api/v1/audit" if idx % 2 == 0 else "/api/v1/search"
            tm.record_request(endpoint=endpoint, status_code=status, latency_ms=lat)

        snap = tm.snapshot()
        assert snap["total_requests"] == 10
        assert snap["error_5xx_count"] == 2
        assert snap["error_4xx_count"] == 1
        assert snap["p50_latency_ms"] == pytest.approx(55.0)
        assert snap["p95_latency_ms"] == pytest.approx(95.5)
        assert snap["endpoints"]["/api/v1/audit"]["count"] == 5
        assert snap["endpoints"]["/api/v1/audit"]["error_5xx_count"] == 1
        assert snap["endpoints"]["/api/v1/search"]["error_5xx_count"] == 1

    def test_record_llm_usage_delegates_to_postgres_store_and_aggregates(self) -> None:
        tm = TelemetryManager()
        mock_store = MagicMock()
        mock_store.record_api_usage.return_value = "metric-uuid-1"

        event = tm.record_llm_usage(
            user_id="user-123",
            endpoint="/api/v1/audit",
            model="qwen/qwen-2.5-72b-instruct",
            prompt_tokens=1000,
            completion_tokens=500,
            latency_ms=245.5,
            status_code=200,
            store=mock_store,
        )

        assert event["metric_id"] == "metric-uuid-1"
        assert event["estimated_cost_usd"] == pytest.approx(0.00055)
        mock_store.record_api_usage.assert_called_once_with(
            endpoint="/api/v1/audit",
            model="qwen/qwen-2.5-72b-instruct",
            prompt_tokens=1000,
            completion_tokens=500,
            estimated_cost_usd=pytest.approx(0.00055),
            latency_ms=245.5,
            status_code=200,
            user_id="user-123",
        )

        snap = tm.snapshot()
        assert snap["llm_calls"] == 1
        assert snap["total_prompt_tokens"] == 1000
        assert snap["total_completion_tokens"] == 500
        assert snap["total_tokens"] == 1500
        assert snap["total_cost_usd"] == pytest.approx(0.00055)

    def test_check_and_consume_quota_enforces_daily_limit(self) -> None:
        tm = TelemetryManager()

        assert tm.check_and_consume_quota("user-a", daily_limit=2) is True
        assert tm.check_and_consume_quota("user-a", daily_limit=2) is True
        assert tm.get_user_quota_usage("user-a") == 2

        with pytest.raises(QuotaExceededError):
            tm.check_and_consume_quota("user-a", daily_limit=2)

        assert tm.check_and_consume_quota("user-a", daily_limit=2, raise_on_exceed=False) is False
        assert tm.check_and_consume_quota("user-b", daily_limit=2) is True
        assert tm.snapshot()["quota_usage"] == {"user-a": 2, "user-b": 1}


class TestOfflineMigrationKit:
    ROOT = Path(__file__).resolve().parent.parent

    def test_offline_compose_enforces_zero_egress_and_offline_env(self) -> None:
        compose_offline = yaml.safe_load((self.ROOT / "docker-compose.offline.yml").read_text(encoding="utf-8"))
        for svc_name in ("api", "worker"):
            svc = compose_offline["services"][svc_name]
            assert svc["build"]["args"]["INSTALL_LOCAL_EMBEDDINGS"] == "true"
            env = svc["environment"]
            assert env["AI_MODE"] == "onprem"
            assert env["EMBEDDING_PROVIDER"] == "local"
            assert env["HF_HUB_OFFLINE"] == "1"
            assert env["TRANSFORMERS_OFFLINE"] == "1"
            assert env["OPENROUTER_API_KEY"] == ""
            assert env["DAN_SSO_ENABLED"] == "false"
            assert "./offline-models:/models:ro" in svc["volumes"]

        assert compose_offline["networks"]["backend"]["internal"] is True

    def test_dev_compose_worker_uses_workers_celery_app(self) -> None:
        compose_dev = yaml.safe_load((self.ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        worker = compose_dev["services"]["worker"]
        assert worker["build"]["dockerfile"] == "Dockerfile.worker"
        assert "workers.celery_app" in worker["command"]
        assert "tasks.celery_app" not in worker["command"]

    def test_offline_bundle_script_passes_bash_syntax_check(self) -> None:
        script_path = self.ROOT / "scripts" / "offline_bundle.sh"
        assert script_path.is_file()
        proc = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr

    def test_dockerfiles_set_pythonpath_and_celery_imports_from_non_root_cwd(self) -> None:
        for df_name in ("Dockerfile", "Dockerfile.worker"):
            content = (self.ROOT / df_name).read_text(encoding="utf-8")
            assert "PYTHONPATH=/app" in content, f"{df_name} missing PYTHONPATH=/app"

        # Verify importing workers.celery_app / workers.tasks succeeds even if CWD != repo root
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.ROOT)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os; os.chdir('/tmp'); import workers.celery_app; import workers.tasks; import db.postgres_store; print('OK')",
            ],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "OK" in proc.stdout
