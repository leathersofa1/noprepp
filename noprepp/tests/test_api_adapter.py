"""
NOPREPP — API Adapter Tests

Tests: adapter factory, provider config, request/response data classes,
adapter availability, OpenAI-compatible provider routing.
Does NOT test actual API calls (those require keys + network).
"""

import os
import sys
import pytest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.api_adapter import (
    AdapterRequest,
    AdapterResponse,
    ProviderType,
    IntegrationMode,
    PROVIDER_CONFIG,
    BaseAdapter,
    AnthropicAdapter,
    OpenAIAdapter,
    GoogleAdapter,
    LocalAdapter,
    get_adapter,
    get_adapter_for_agent,
    list_available_providers,
)


class TestAdapterDataClasses:
    """Test request/response data classes."""

    def test_adapter_request_defaults(self):
        req = AdapterRequest(
            prompt="Hello",
            model_id="claude-sonnet-4-5-20250929",
            provider="anthropic",
        )
        assert req.prompt == "Hello"
        assert req.max_tokens == 4096
        assert req.temperature == 0.7
        assert req.timeout_seconds == 120
        assert req.metadata == {}

    def test_adapter_response_success(self):
        resp = AdapterResponse(
            success=True,
            content="Hello world",
            provider="anthropic",
            model_id="claude-sonnet-4-5",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        )
        assert resp.success is True
        assert resp.is_error is False
        assert resp.total_tokens == 15

    def test_adapter_response_failure(self):
        resp = AdapterResponse(
            success=False,
            error="API key missing",
            provider="openai",
        )
        assert resp.success is False
        assert resp.is_error is True
        assert "API key" in resp.error

    def test_adapter_response_defaults(self):
        resp = AdapterResponse(success=True)
        assert resp.content == ""
        assert resp.input_tokens == 0
        assert resp.cost_usd == 0.0
        assert resp.raw_response is None


class TestProviderConfig:
    """Test provider configuration registry."""

    def test_all_big_three_configured(self):
        assert "anthropic" in PROVIDER_CONFIG
        assert "openai" in PROVIDER_CONFIG
        assert "google" in PROVIDER_CONFIG

    def test_anthropic_config(self):
        config = PROVIDER_CONFIG["anthropic"]
        assert "api.anthropic.com" in config["api_base"]
        assert config["env_key"] == "ANTHROPIC_API_KEY"
        assert config["mode"] == IntegrationMode.API

    def test_openai_config(self):
        config = PROVIDER_CONFIG["openai"]
        assert "api.openai.com" in config["api_base"]
        assert config["env_key"] == "OPENAI_API_KEY"

    def test_google_config(self):
        config = PROVIDER_CONFIG["google"]
        assert "generativelanguage" in config["api_base"]
        assert config["env_key"] == "GOOGLE_API_KEY"

    def test_local_config_no_key_needed(self):
        config = PROVIDER_CONFIG["local"]
        assert config["env_key"] is None
        assert config["mode"] == IntegrationMode.LOCAL
        assert "localhost" in config["api_base"]

    def test_openai_compatible_providers(self):
        for provider in ["deepseek", "mistral", "minimax", "xai", "groq"]:
            assert provider in PROVIDER_CONFIG
            assert PROVIDER_CONFIG[provider]["env_key"] is not None

    def test_xai_config(self):
        config = PROVIDER_CONFIG["xai"]
        assert "api.x.ai" in config["api_base"]
        assert config["env_key"] == "XAI_API_KEY"
        assert config["mode"] == IntegrationMode.API

    def test_groq_config(self):
        config = PROVIDER_CONFIG["groq"]
        assert "api.groq.com" in config["api_base"]
        assert config["env_key"] == "GROQ_API_KEY"
        assert config["mode"] == IntegrationMode.API


class TestAdapterFactory:
    """Test get_adapter factory function."""

    def test_get_anthropic_adapter(self):
        adapter = get_adapter("anthropic")
        assert isinstance(adapter, AnthropicAdapter)
        assert adapter.provider == "anthropic"

    def test_get_openai_adapter(self):
        adapter = get_adapter("openai")
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "openai"

    def test_get_google_adapter(self):
        adapter = get_adapter("google")
        assert isinstance(adapter, GoogleAdapter)
        assert adapter.provider == "google"

    def test_get_local_adapter(self):
        adapter = get_adapter("local")
        assert isinstance(adapter, LocalAdapter)
        assert adapter.provider == "local"
        assert "localhost" in adapter.api_base

    def test_get_deepseek_returns_openai_adapter(self):
        """DeepSeek uses OpenAI-compatible API."""
        adapter = get_adapter("deepseek")
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "deepseek"

    def test_get_mistral_returns_openai_adapter(self):
        adapter = get_adapter("mistral")
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "mistral"

    def test_get_minimax_returns_openai_adapter(self):
        adapter = get_adapter("minimax")
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "minimax"

    def test_get_xai_returns_openai_adapter(self):
        """xAI Grok uses OpenAI-compatible API at api.x.ai."""
        adapter = get_adapter("xai")
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "xai"
        assert "api.x.ai" in adapter.api_base

    def test_get_groq_returns_openai_adapter(self):
        """Groq uses OpenAI-compatible API at api.groq.com."""
        adapter = get_adapter("groq")
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "groq"
        assert "api.groq.com" in adapter.api_base

    def test_unsupported_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            get_adapter("nonexistent")

    def test_custom_api_key(self):
        adapter = get_adapter("anthropic", api_key="test-key-123")
        assert adapter.api_key == "test-key-123"

    def test_custom_api_base(self):
        adapter = get_adapter("openai", api_base="http://custom:8080/v1")
        assert adapter.api_base == "http://custom:8080/v1"

    def test_local_adapter_custom_base(self):
        adapter = get_adapter("local", api_base="http://gpu-box:11434/v1")
        assert "gpu-box" in adapter.api_base


class TestAdapterForAgent:
    """Test get_adapter_for_agent with registry configs."""

    def test_anthropic_agent(self):
        config = {"provider": "anthropic", "model_id": "claude-sonnet-4-5-20250929"}
        adapter = get_adapter_for_agent(config)
        assert isinstance(adapter, AnthropicAdapter)

    def test_openai_agent(self):
        config = {"provider": "openai", "model_id": "gpt-5.2"}
        adapter = get_adapter_for_agent(config)
        assert isinstance(adapter, OpenAIAdapter)

    def test_deepseek_agent(self):
        config = {"provider": "deepseek", "model_id": "deepseek-chat-v3.1"}
        adapter = get_adapter_for_agent(config)
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "deepseek"

    def test_xai_agent(self):
        config = {"provider": "xai", "model_id": "grok-4-1-fast-non-reasoning"}
        adapter = get_adapter_for_agent(config)
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "xai"

    def test_groq_agent(self):
        config = {"provider": "groq", "model_id": "meta-llama/llama-4-scout-17b-16e-instruct"}
        adapter = get_adapter_for_agent(config)
        assert isinstance(adapter, OpenAIAdapter)
        assert adapter.provider == "groq"


class TestAdapterAvailability:
    """Test is_available() credential checking."""

    def test_local_always_available(self):
        adapter = get_adapter("local")
        assert adapter.is_available() is True

    def test_api_unavailable_without_key(self):
        # Ensure env var is not set
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            adapter = get_adapter("anthropic")
            assert adapter.is_available() is False
        finally:
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old

    def test_api_available_with_explicit_key(self):
        adapter = get_adapter("anthropic", api_key="sk-test")
        assert adapter.is_available() is True

    def test_api_available_with_env_key(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-test-env"
        try:
            adapter = get_adapter("anthropic")
            assert adapter.is_available() is True
        finally:
            del os.environ["ANTHROPIC_API_KEY"]


class TestProviderDispatchFormatting:
    def test_google_adapter_uses_header_not_query_param_for_api_key(self):
        adapter = GoogleAdapter(api_key="google-secret-key")
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        }

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.post.return_value = fake_response
            adapter.dispatch(AdapterRequest(
                prompt="Hello",
                model_id="gemini-2.5-flash",
                provider="google",
            ))

        post_args = mock_client.return_value.__enter__.return_value.post.call_args
        called_url = post_args.args[0]
        called_headers = post_args.kwargs["headers"]

        assert "key=google-secret-key" not in called_url
        assert called_headers["x-goog-api-key"] == "google-secret-key"


class TestAdapterDispatchWithoutKey:
    """Test that dispatch gracefully fails without API keys."""

    def test_anthropic_no_key(self):
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            adapter = AnthropicAdapter()
            req = AdapterRequest(prompt="test", model_id="test", provider="anthropic")
            resp = adapter.dispatch(req)
            assert resp.success is False
            assert "not configured" in resp.error
        finally:
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old

    def test_openai_no_key(self):
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            adapter = OpenAIAdapter()
            req = AdapterRequest(prompt="test", model_id="test", provider="openai")
            resp = adapter.dispatch(req)
            assert resp.success is False
            assert "not configured" in resp.error
        finally:
            if old:
                os.environ["OPENAI_API_KEY"] = old

    def test_google_no_key(self):
        old = os.environ.pop("GOOGLE_API_KEY", None)
        try:
            adapter = GoogleAdapter()
            req = AdapterRequest(prompt="test", model_id="test", provider="google")
            resp = adapter.dispatch(req)
            assert resp.success is False
            assert "not configured" in resp.error
        finally:
            if old:
                os.environ["GOOGLE_API_KEY"] = old


class TestListProviders:
    """Test list_available_providers."""

    def test_returns_all_providers(self):
        providers = list_available_providers()
        names = [p["provider"] for p in providers]
        assert "anthropic" in names
        assert "openai" in names
        assert "google" in names
        assert "local" in names
        assert "xai" in names
        assert "groq" in names

    def test_local_has_credentials(self):
        providers = list_available_providers()
        local = [p for p in providers if p["provider"] == "local"][0]
        assert local["has_credentials"] is True

    def test_provider_fields(self):
        providers = list_available_providers()
        for p in providers:
            assert "provider" in p
            assert "mode" in p
            assert "has_credentials" in p
            assert "api_base" in p


class TestCostCalculation:
    """Test the base adapter cost calculation."""

    def test_calculate_cost(self):
        adapter = get_adapter("anthropic", api_key="test")
        pricing = {"input_per_million": 3.0, "output_per_million": 15.0}
        cost = adapter._calculate_cost(1000, 500, pricing)
        expected = (1000 / 1_000_000 * 3.0) + (500 / 1_000_000 * 15.0)
        assert cost == round(expected, 6)

    def test_calculate_cost_no_pricing(self):
        adapter = get_adapter("anthropic", api_key="test")
        assert adapter._calculate_cost(1000, 500, None) == 0.0

    def test_calculate_cost_zero_tokens(self):
        adapter = get_adapter("anthropic", api_key="test")
        pricing = {"input_per_million": 3.0, "output_per_million": 15.0}
        assert adapter._calculate_cost(0, 0, pricing) == 0.0


class TestDotenvIntegration:
    """Test that .env files are loaded and keys propagate to adapters."""

    def test_dotenv_loads_keys_to_environ(self, tmp_path):
        """Verify load_dotenv reads a .env file into os.environ."""
        from dotenv import load_dotenv

        env_file = tmp_path / ".env"
        env_file.write_text("ANTHROPIC_API_KEY=sk-ant-test-dotenv-12345\n")

        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            load_dotenv(env_file, override=True)
            assert os.environ.get("ANTHROPIC_API_KEY") == "sk-ant-test-dotenv-12345"

            # Adapter should see the key
            adapter = get_adapter("anthropic")
            assert adapter.is_available() is True
        finally:
            os.environ.pop("ANTHROPIC_API_KEY", None)
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old

    def test_dotenv_all_providers(self, tmp_path):
        """Verify all 8 provider keys load from .env and register as available."""
        from dotenv import load_dotenv

        providers = {
            "ANTHROPIC_API_KEY": ("anthropic", "sk-ant-test"),
            "OPENAI_API_KEY": ("openai", "sk-test"),
            "GOOGLE_API_KEY": ("google", "AIza-test"),
            "DEEPSEEK_API_KEY": ("deepseek", "sk-ds-test"),
            "MISTRAL_API_KEY": ("mistral", "sk-mis-test"),
            "MINIMAX_API_KEY": ("minimax", "sk-mm-test"),
            "XAI_API_KEY": ("xai", "xai-test-key"),
            "GROQ_API_KEY": ("groq", "gsk-test-key"),
        }

        env_file = tmp_path / ".env"
        env_file.write_text(
            "\n".join(f"{k}={v[1]}" for k, v in providers.items()) + "\n"
        )

        # Save originals
        originals = {k: os.environ.pop(k, None) for k in providers}
        try:
            load_dotenv(env_file, override=True)

            for env_key, (provider, expected_val) in providers.items():
                assert os.environ.get(env_key) == expected_val, (
                    f"{env_key} not loaded"
                )
                adapter = get_adapter(provider)
                assert adapter.is_available() is True, (
                    f"{provider} adapter not available after loading {env_key}"
                )
        finally:
            for k in providers:
                os.environ.pop(k, None)
            for k, v in originals.items():
                if v is not None:
                    os.environ[k] = v

    def test_get_key_for_dispatch_reads_env(self, tmp_path):
        """Verify get_key_for_dispatch returns env-loaded key when no vault."""
        from dotenv import load_dotenv
        from src.backend.modules.key_manager import get_key_for_dispatch

        env_file = tmp_path / ".env"
        env_file.write_text("OPENAI_API_KEY=sk-dispatch-test-99\n")

        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            load_dotenv(env_file, override=True)
            key = get_key_for_dispatch(user_id="test-user", provider="openai")
            assert key == "sk-dispatch-test-99"
        finally:
            os.environ.pop("OPENAI_API_KEY", None)
            if old:
                os.environ["OPENAI_API_KEY"] = old
