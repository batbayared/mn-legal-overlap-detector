"""AI runtime configuration and zero-egress enforcement for Cloud vs. On-Premise modes."""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass
from typing import Literal, Optional, cast
from urllib.parse import urlparse

AIMode = Literal["cloud", "onprem"]

DEFAULT_CLOUD_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CLOUD_EMBEDDING_MODEL = "baai/bge-m3"
DEFAULT_CLOUD_LLM_MODEL = "qwen/qwen-2.5-72b-instruct"
DEFAULT_CLOUD_FALLBACK_MODEL = "openai/gpt-4o-mini"

DEFAULT_ONPREM_LLM_BASE_URL = "http://vllm:8000/v1"
DEFAULT_ONPREM_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_ONPREM_LLM_MODEL = "Qwen/Qwen2.5-72B-Instruct"

_RFC1918_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_IPV6_ULA_NETWORK = ipaddress.ip_network("fc00::/7")
_SINGLE_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_DISALLOWED_ONPREM_EMBEDDING_PROVIDERS = {"openrouter", "api", "openai", "cloud"}
_ALLOWED_ONPREM_EMBEDDING_PROVIDERS = {"local", "mock"}


class ZeroEgressViolationError(RuntimeError):
    """Raised when an operation attempts external cloud egress while AI_MODE=onprem."""


@dataclass(frozen=True)
class AIRuntimeConfig:
    """Resolved AI runtime parameters for embedding and LLM inference."""

    ai_mode: AIMode
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_base_url: str
    llm_model: str
    fallback_model: str
    zero_egress_enforced: bool


def is_private_or_local_url(url: str) -> bool:
    """Return True if ``url`` targets loopback, RFC1918 private IPs, or internal Docker/K8s hosts."""
    raw = (url or "").strip()
    if not raw:
        return False

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False

    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        return False

    if host == "localhost" or host.endswith(".localhost"):
        return True

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if ip.is_unspecified:
            return False
        if ip.is_loopback:
            return True
        if isinstance(ip, ipaddress.IPv4Address):
            return any(ip in net for net in _RFC1918_NETWORKS)
        return ip in _IPV6_ULA_NETWORK

    if host.endswith(".local") or host.endswith(".internal"):
        return True

    # Single-label internal Docker Compose / Kubernetes service hostnames (e.g. vllm, ollama).
    if "." not in host and not host.isdigit() and _SINGLE_LABEL_RE.match(host):
        return True

    return False


def assert_zero_egress_url(url: str, ai_mode: AIMode) -> None:
    """Block external/public URLs when ``ai_mode`` is ``'onprem'``."""
    mode = str(ai_mode).strip().lower()
    if mode == "onprem" and not is_private_or_local_url(url):
        raise ZeroEgressViolationError(
            f"Zero-egress policy violation in AI_MODE=onprem: external URL '{url}' is blocked. "
            "Use localhost, RFC1918 private IP, or an internal Docker/K8s hostname (*.local, *.internal, vllm, ollama)."
        )


def _normalize_ai_mode(ai_mode: Optional[str]) -> AIMode:
    raw = (ai_mode if ai_mode is not None else os.getenv("AI_MODE", "cloud")).strip().lower()
    if raw not in {"cloud", "onprem"}:
        raise ValueError(f"Unsupported AI_MODE '{raw}'. Expected 'cloud' or 'onprem'.")
    return cast(AIMode, raw)


def _infer_onprem_llm_provider(llm_base_url: str) -> str:
    explicit = (os.getenv("ONPREM_LLM_PROVIDER") or "").strip().lower()
    if explicit:
        return explicit
    lower_url = llm_base_url.lower()
    if "ollama" in lower_url or ":11434" in lower_url:
        return "ollama"
    return "vllm"


def resolve_ai_runtime(
    ai_mode: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> AIRuntimeConfig:
    """Resolve active AI runtime settings and enforce zero-egress guarantees in on-premise mode."""
    resolved_mode = _normalize_ai_mode(ai_mode)

    if resolved_mode == "onprem":
        requested_embed = (
            embedding_provider if embedding_provider is not None else (os.getenv("EMBEDDING_PROVIDER") or "")
        ).strip().lower()

        if requested_embed in _DISALLOWED_ONPREM_EMBEDDING_PROVIDERS:
            raise ZeroEgressViolationError(
                f"Zero-egress policy violation in AI_MODE=onprem: embedding_provider='{requested_embed}' "
                "is forbidden. Only 'local' or 'mock' are permitted."
            )
        if requested_embed in {"", "auto"}:
            resolved_embed_provider = "local"
        elif requested_embed in _ALLOWED_ONPREM_EMBEDDING_PROVIDERS:
            resolved_embed_provider = requested_embed
        else:
            raise ZeroEgressViolationError(
                f"Zero-egress policy violation in AI_MODE=onprem: unsupported embedding_provider='{requested_embed}'. "
                "Only 'local' or 'mock' are permitted."
            )

        resolved_embed_model = (
            "mock"
            if resolved_embed_provider == "mock"
            else (os.getenv("ONPREM_EMBEDDING_MODEL") or DEFAULT_ONPREM_EMBEDDING_MODEL).strip()
        )
        resolved_base_url = (
            llm_base_url if llm_base_url is not None else (os.getenv("ONPREM_LLM_BASE_URL") or DEFAULT_ONPREM_LLM_BASE_URL)
        ).strip().rstrip("/")
        assert_zero_egress_url(resolved_base_url, "onprem")

        resolved_llm_model = (
            llm_model if llm_model is not None else (os.getenv("ONPREM_LLM_MODEL") or DEFAULT_ONPREM_LLM_MODEL)
        ).strip()
        resolved_fallback = (os.getenv("ONPREM_LLM_FALLBACK_MODEL") or "").strip()

        return AIRuntimeConfig(
            ai_mode="onprem",
            embedding_provider=resolved_embed_provider,
            embedding_model=resolved_embed_model,
            llm_provider=_infer_onprem_llm_provider(resolved_base_url),
            llm_base_url=resolved_base_url,
            llm_model=resolved_llm_model,
            fallback_model=resolved_fallback,
            zero_egress_enforced=True,
        )

    # Cloud mode (OpenRouter)
    raw_embed = (
        embedding_provider if embedding_provider is not None else (os.getenv("EMBEDDING_PROVIDER") or "")
    ).strip().lower()
    resolved_embed_provider = "openrouter" if raw_embed in {"", "auto"} else raw_embed
    resolved_embed_model = (os.getenv("EMBEDDING_MODEL") or DEFAULT_CLOUD_EMBEDDING_MODEL).strip()
    resolved_base_url = (
        llm_base_url if llm_base_url is not None else (os.getenv("OPENROUTER_BASE_URL") or DEFAULT_CLOUD_LLM_BASE_URL)
    ).strip().rstrip("/")
    resolved_llm_model = (
        llm_model if llm_model is not None else (os.getenv("LLM_MODEL") or DEFAULT_CLOUD_LLM_MODEL)
    ).strip()
    resolved_fallback = (os.getenv("LLM_FALLBACK_MODEL") or DEFAULT_CLOUD_FALLBACK_MODEL).strip()

    return AIRuntimeConfig(
        ai_mode="cloud",
        embedding_provider=resolved_embed_provider,
        embedding_model=resolved_embed_model,
        llm_provider="openrouter",
        llm_base_url=resolved_base_url,
        llm_model=resolved_llm_model,
        fallback_model=resolved_fallback,
        zero_egress_enforced=False,
    )
