"""
NOPREPP — Module D: API Adapter Layer

Unified interface for dispatching prompts to any supported LLM provider.
Supports three integration modes:
  1. API mode — Direct HTTP calls to provider APIs (Anthropic, OpenAI, Google, DeepSeek, Mistral, MiniMax, xAI, Groq)
  2. CLI mode — Subprocess dispatch via CLI tools (Claude Code, Gemini CLI)
  3. Local mode — OpenAI-compatible local endpoints (Ollama, llama.cpp, vLLM)

Phase 1: Foundation. All providers share the same dispatch/response interface.
Actual HTTP calls require API keys (wired in later). This module provides
the abstraction layer and provider-specific adapters.

Research-informed design decisions:
- Unified gateway pattern (from Multi-Agent Coordination Research — Portkey/LiteLLM model)
- Token tracking built into every response (from Cost Tracking Research)
- Timeout + retry at adapter level (from Failure Handling Research — 4-layer defense)
"""

import asyncio
import json
import os
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Data Classes ──

class ProviderType(str, Enum):
    """Supported LLM providers."""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"
    DEEPSEEK = "deepseek"
    MISTRAL = "mistral"
    MINIMAX = "minimax"
    XAI = "xai"        # Grok models (OpenAI-compatible at api.x.ai)
    GROQ = "groq"      # Llama, Qwen on Groq hardware (OpenAI-compatible at api.groq.com)
    LOCAL = "local"     # Ollama, llama.cpp, vLLM, LM Studio


class IntegrationMode(str, Enum):
    """How we connect to the provider."""
    API = "api"        # Direct HTTP API calls
    CLI = "cli"        # Subprocess CLI tools
    LOCAL = "local"    # OpenAI-compatible local endpoints


@dataclass
class AdapterRequest:
    """Unified request format for all providers."""
    prompt: str
    model_id: str
    provider: str
    system_prompt: str = ""
    max_tokens: int = 4096
    temperature: float = 0.7
    timeout_seconds: int = 120
    metadata: dict = field(default_factory=dict)  # task_id, project_id, etc.


@dataclass
class AdapterResponse:
    """Unified response format from all providers."""
    success: bool
    content: str = ""
    error: str = ""
    provider: str = ""
    model_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    raw_response: Optional[dict] = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return not self.success


# ── Provider Registry ──

# Maps provider names from agent_registry.json to their adapter configuration
PROVIDER_CONFIG = {
    "anthropic": {
        "api_base": "https://api.anthropic.com",
        "api_version": "2023-06-01",
        "env_key": "ANTHROPIC_API_KEY",
        "mode": IntegrationMode.API,
    },
    "openai": {
        "api_base": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "mode": IntegrationMode.API,
    },
    "google": {
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "env_key": "GOOGLE_API_KEY",
        "mode": IntegrationMode.API,
    },
    "deepseek": {
        "api_base": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "mode": IntegrationMode.API,
    },
    "mistral": {
        "api_base": "https://api.mistral.ai/v1",
        "env_key": "MISTRAL_API_KEY",
        "mode": IntegrationMode.API,
    },
    "minimax": {
        "api_base": "https://api.minimax.chat/v1",
        "env_key": "MINIMAX_API_KEY",
        "mode": IntegrationMode.API,
    },
    "xai": {
        "api_base": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
        "mode": IntegrationMode.API,
    },
    "groq": {
        "api_base": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "mode": IntegrationMode.API,
    },
    "local": {
        "api_base": "http://localhost:11434",  # Ollama default
        "env_key": None,
        "mode": IntegrationMode.LOCAL,
    },
}


# ── Base Adapter (Abstract) ──

class BaseAdapter(ABC):
    """
    Abstract base class for all provider adapters.

    Every adapter must implement dispatch() which takes a unified request
    and returns a unified response. The adapter handles provider-specific
    API formatting, authentication, and response parsing.
    """

    def __init__(self, provider: str, api_key: Optional[str] = None,
                 api_base: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.api_base = api_base or PROVIDER_CONFIG.get(provider, {}).get("api_base", "")
        self._config = PROVIDER_CONFIG.get(provider, {})

    @abstractmethod
    def dispatch(self, request: AdapterRequest) -> AdapterResponse:
        """
        Send a prompt to the provider and return the response.

        Must be implemented by each provider adapter.
        All adapters must:
        1. Format the request for their specific API
        2. Track token usage (input + output)
        3. Measure latency
        4. Handle errors gracefully (return AdapterResponse with success=False)
        5. Never raise exceptions — all errors captured in AdapterResponse
        """
        pass

    def is_available(self) -> bool:
        """Check if this adapter has valid credentials configured."""
        if self._config.get("mode") == IntegrationMode.LOCAL:
            return True  # Local endpoints don't need keys
        env_key = self._config.get("env_key")
        if env_key and os.environ.get(env_key):
            return True
        if self.api_key:
            return True
        return False

    def _calculate_cost(self, input_tokens: int, output_tokens: int,
                        pricing: Optional[dict] = None) -> float:
        """Calculate cost in USD from token counts and pricing."""
        if not pricing:
            return 0.0
        input_cost = (input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
        output_cost = (output_tokens / 1_000_000) * pricing.get("output_per_million", 0)
        return round(input_cost + output_cost, 6)


# ── Anthropic Adapter ──

class AnthropicAdapter(BaseAdapter):
    """Adapter for Anthropic's Messages API (Claude models)."""

    def __init__(self, api_key: Optional[str] = None, api_base: Optional[str] = None):
        super().__init__("anthropic", api_key, api_base)

    def dispatch(self, request: AdapterRequest) -> AdapterResponse:
        """
        Dispatch to Anthropic Messages API.

        API format:
        POST /v1/messages
        Headers: x-api-key, anthropic-version
        Body: { model, max_tokens, system, messages: [{role, content}] }
        """
        start_time = time.time()

        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return AdapterResponse(
                success=False,
                error="ANTHROPIC_API_KEY not configured. Add your API key in Settings.",
                provider=self.provider,
                model_id=request.model_id,
            )

        try:
            import httpx
        except ImportError:
            return AdapterResponse(
                success=False,
                error="httpx library not installed. Run: pip install httpx",
                provider=self.provider,
                model_id=request.model_id,
            )

        url = f"{self.api_base}/v1/messages"
        headers = {
            "x-api-key": key,
            "anthropic-version": self._config.get("api_version", "2023-06-01"),
            "content-type": "application/json",
        }
        body = {
            "model": request.model_id,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system_prompt:
            body["system"] = request.system_prompt
        if request.temperature is not None:
            body["temperature"] = request.temperature

        try:
            with httpx.Client(timeout=request.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=body)

            latency_ms = int((time.time() - start_time) * 1000)

            if resp.status_code != 200:
                return AdapterResponse(
                    success=False,
                    error=f"Anthropic API error {resp.status_code}: {resp.text[:500]}",
                    provider=self.provider,
                    model_id=request.model_id,
                    latency_ms=latency_ms,
                    raw_response={"status_code": resp.status_code, "body": resp.text[:1000]},
                )

            data = resp.json()
            content = ""
            if data.get("content"):
                content = "".join(
                    block.get("text", "") for block in data["content"]
                    if block.get("type") == "text"
                )

            usage = data.get("usage", {})
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)

            return AdapterResponse(
                success=True,
                content=content,
                provider=self.provider,
                model_id=request.model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                latency_ms=latency_ms,
                raw_response=data,
            )

        except httpx.TimeoutException:
            latency_ms = int((time.time() - start_time) * 1000)
            return AdapterResponse(
                success=False,
                error=f"Request timed out after {request.timeout_seconds}s",
                provider=self.provider,
                model_id=request.model_id,
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return AdapterResponse(
                success=False,
                error=f"Unexpected error: {str(e)}",
                provider=self.provider,
                model_id=request.model_id,
                latency_ms=latency_ms,
            )


# ── OpenAI Adapter ──

class OpenAIAdapter(BaseAdapter):
    """
    Adapter for OpenAI Chat Completions API (GPT models).

    Also works with any OpenAI-compatible endpoint (Ollama, llama.cpp, vLLM)
    by changing api_base.
    """

    def __init__(self, api_key: Optional[str] = None, api_base: Optional[str] = None):
        super().__init__("openai", api_key, api_base)

    def dispatch(self, request: AdapterRequest) -> AdapterResponse:
        """
        Dispatch to OpenAI Chat Completions API.

        API format:
        POST /chat/completions
        Headers: Authorization: Bearer <key>
        Body: { model, messages: [{role, content}], max_tokens, temperature }
        """
        start_time = time.time()

        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key and self._config.get("mode") != IntegrationMode.LOCAL:
            return AdapterResponse(
                success=False,
                error="OPENAI_API_KEY not configured. Add your API key in Settings.",
                provider=self.provider,
                model_id=request.model_id,
            )

        try:
            import httpx
        except ImportError:
            return AdapterResponse(
                success=False,
                error="httpx library not installed. Run: pip install httpx",
                provider=self.provider,
                model_id=request.model_id,
            )

        base = self.api_base or "https://api.openai.com/v1"
        url = f"{base}/chat/completions"
        headers = {"content-type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        body = {
            "model": request.model_id,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }

        try:
            with httpx.Client(timeout=request.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=body)

            latency_ms = int((time.time() - start_time) * 1000)

            if resp.status_code != 200:
                return AdapterResponse(
                    success=False,
                    error=f"OpenAI API error {resp.status_code}: {resp.text[:500]}",
                    provider=self.provider,
                    model_id=request.model_id,
                    latency_ms=latency_ms,
                    raw_response={"status_code": resp.status_code, "body": resp.text[:1000]},
                )

            data = resp.json()
            content = ""
            choices = data.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")

            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)

            return AdapterResponse(
                success=True,
                content=content,
                provider=self.provider,
                model_id=request.model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                latency_ms=latency_ms,
                raw_response=data,
            )

        except httpx.TimeoutException:
            latency_ms = int((time.time() - start_time) * 1000)
            return AdapterResponse(
                success=False,
                error=f"Request timed out after {request.timeout_seconds}s",
                provider=self.provider,
                model_id=request.model_id,
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return AdapterResponse(
                success=False,
                error=f"Unexpected error: {str(e)}",
                provider=self.provider,
                model_id=request.model_id,
                latency_ms=latency_ms,
            )


# ── Google Adapter ──

class GoogleAdapter(BaseAdapter):
    """Adapter for Google Generative AI API (Gemini models)."""

    def __init__(self, api_key: Optional[str] = None, api_base: Optional[str] = None):
        super().__init__("google", api_key, api_base)

    def dispatch(self, request: AdapterRequest) -> AdapterResponse:
        """
        Dispatch to Google Generative AI API.

        API format:
        POST /models/{model}:generateContent?key={key}
        Body: { contents: [{parts: [{text}]}], generationConfig: {...} }
        """
        start_time = time.time()

        key = self.api_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            return AdapterResponse(
                success=False,
                error="GOOGLE_API_KEY not configured. Add your API key in Settings.",
                provider=self.provider,
                model_id=request.model_id,
            )

        try:
            import httpx
        except ImportError:
            return AdapterResponse(
                success=False,
                error="httpx library not installed. Run: pip install httpx",
                provider=self.provider,
                model_id=request.model_id,
            )

        base = self.api_base or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{request.model_id}:generateContent"

        contents = []
        if request.system_prompt:
            contents.append({
                "role": "user",
                "parts": [{"text": request.system_prompt + "\n\n" + request.prompt}]
            })
        else:
            contents.append({
                "role": "user",
                "parts": [{"text": request.prompt}]
            })

        body = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": request.max_tokens,
                "temperature": request.temperature,
            },
        }

        try:
            with httpx.Client(timeout=request.timeout_seconds) as client:
                resp = client.post(
                    url,
                    json=body,
                    headers={
                        "content-type": "application/json",
                        "x-goog-api-key": key,
                    },
                )

            latency_ms = int((time.time() - start_time) * 1000)

            if resp.status_code != 200:
                return AdapterResponse(
                    success=False,
                    error=f"Google API error {resp.status_code}: {resp.text[:500]}",
                    provider=self.provider,
                    model_id=request.model_id,
                    latency_ms=latency_ms,
                    raw_response={"status_code": resp.status_code, "body": resp.text[:1000]},
                )

            data = resp.json()
            content = ""
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                content = "".join(p.get("text", "") for p in parts)

            usage = data.get("usageMetadata", {})
            input_tokens = usage.get("promptTokenCount", 0)
            output_tokens = usage.get("candidatesTokenCount", 0)

            return AdapterResponse(
                success=True,
                content=content,
                provider=self.provider,
                model_id=request.model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                latency_ms=latency_ms,
                raw_response=data,
            )

        except httpx.TimeoutException:
            latency_ms = int((time.time() - start_time) * 1000)
            return AdapterResponse(
                success=False,
                error=f"Request timed out after {request.timeout_seconds}s",
                provider=self.provider,
                model_id=request.model_id,
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return AdapterResponse(
                success=False,
                error=f"Unexpected error: {str(e)}",
                provider=self.provider,
                model_id=request.model_id,
                latency_ms=latency_ms,
            )


# ── Local Adapter (OpenAI-compatible) ──

class LocalAdapter(OpenAIAdapter):
    """
    Adapter for local OpenAI-compatible endpoints.

    Works with: Ollama, llama.cpp server, vLLM, LM Studio.
    Inherits from OpenAIAdapter since they all use the same API format.
    """

    def __init__(self, api_base: str = "http://localhost:11434/v1"):
        # Local endpoints don't need API keys
        super().__init__(api_key="not-needed", api_base=api_base)
        self.provider = "local"
        self._config = PROVIDER_CONFIG.get("local", {})
        self._config["mode"] = IntegrationMode.LOCAL


# ── Adapter Factory ──

def get_adapter(provider: str, api_key: Optional[str] = None,
                api_base: Optional[str] = None) -> BaseAdapter:
    """
    Factory function to get the right adapter for a provider.

    Args:
        provider: Provider name from agent_registry.json (e.g., "anthropic", "openai")
        api_key: Optional API key (overrides environment variable)
        api_base: Optional base URL (overrides default)

    Returns:
        Configured adapter instance

    Raises:
        ValueError: If provider is not supported
    """
    adapters = {
        "anthropic": AnthropicAdapter,
        "openai": OpenAIAdapter,
        "google": GoogleAdapter,
        "local": LocalAdapter,
    }

    # DeepSeek, Mistral, MiniMax, xAI, and Groq use OpenAI-compatible APIs
    openai_compatible = {"deepseek", "mistral", "minimax", "xai", "groq"}

    if provider in adapters:
        if provider == "local":
            return LocalAdapter(api_base=api_base or "http://localhost:11434/v1")
        return adapters[provider](api_key=api_key, api_base=api_base)
    elif provider in openai_compatible:
        config = PROVIDER_CONFIG.get(provider, {})
        key = api_key or os.environ.get(config.get("env_key", ""), "")
        base = api_base or config.get("api_base", "")
        adapter = OpenAIAdapter(api_key=key, api_base=base)
        adapter.provider = provider  # Override provider name for tracking
        return adapter
    else:
        raise ValueError(
            f"Unsupported provider: '{provider}'. "
            f"Supported: {list(adapters.keys()) + list(openai_compatible)}"
        )


def get_adapter_for_agent(agent_config: dict, api_key: Optional[str] = None) -> BaseAdapter:
    """
    Get an adapter configured for a specific agent from the registry.

    Args:
        agent_config: Agent dict from agent_registry.json
        api_key: Optional API key override

    Returns:
        Configured adapter instance
    """
    provider = agent_config.get("provider", "")
    return get_adapter(provider, api_key=api_key)


def list_available_providers() -> list[dict]:
    """
    List all providers and their availability status.

    Returns list of dicts with provider name, mode, and whether credentials
    are configured.
    """
    results = []
    for provider, config in PROVIDER_CONFIG.items():
        env_key = config.get("env_key")
        has_key = bool(os.environ.get(env_key, "")) if env_key else True
        results.append({
            "provider": provider,
            "mode": config.get("mode", IntegrationMode.API).value,
            "api_base": config.get("api_base", ""),
            "has_credentials": has_key,
            "env_key": env_key,
        })
    return results
