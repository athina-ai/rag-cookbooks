"""Unit tests for utils/llm_provider.py."""

import os
import sys
from unittest.mock import patch, MagicMock

import pytest

# Ensure the repo root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.llm_provider import (
    get_llm,
    get_embeddings,
    list_providers,
    list_models,
    _clamp_temperature,
    _detect_provider,
    PROVIDER_DEFAULTS,
    MINIMAX_MODELS,
)


# ---------------------------------------------------------------------------
# _clamp_temperature
# ---------------------------------------------------------------------------


class TestClampTemperature:
    def test_minimax_clamp_high(self):
        assert _clamp_temperature(1.5, "minimax") == 1.0

    def test_minimax_clamp_low(self):
        assert _clamp_temperature(-0.5, "minimax") == 0.0

    def test_minimax_within_range(self):
        assert _clamp_temperature(0.7, "minimax") == 0.7

    def test_minimax_zero(self):
        assert _clamp_temperature(0.0, "minimax") == 0.0

    def test_minimax_one(self):
        assert _clamp_temperature(1.0, "minimax") == 1.0

    def test_openai_no_clamp(self):
        assert _clamp_temperature(2.0, "openai") == 2.0

    def test_deepseek_no_clamp(self):
        assert _clamp_temperature(1.5, "deepseek") == 1.5


# ---------------------------------------------------------------------------
# _detect_provider
# ---------------------------------------------------------------------------


class TestDetectProvider:
    def test_detect_openai(self):
        env = {"OPENAI_API_KEY": "sk-test"}
        with patch.dict(os.environ, env, clear=True):
            assert _detect_provider() == "openai"

    def test_detect_minimax(self):
        env = {"MINIMAX_API_KEY": "mm-test"}
        with patch.dict(os.environ, env, clear=True):
            assert _detect_provider() == "minimax"

    def test_detect_deepseek(self):
        env = {"DEEPSEEK_API_KEY": "ds-test"}
        with patch.dict(os.environ, env, clear=True):
            assert _detect_provider() == "deepseek"

    def test_detect_fallback_openai(self):
        with patch.dict(os.environ, {}, clear=True):
            assert _detect_provider() == "openai"

    def test_detect_priority_openai_first(self):
        env = {"OPENAI_API_KEY": "sk-test", "MINIMAX_API_KEY": "mm-test"}
        with patch.dict(os.environ, env, clear=True):
            assert _detect_provider() == "openai"


# ---------------------------------------------------------------------------
# list_providers / list_models
# ---------------------------------------------------------------------------


class TestListFunctions:
    def test_list_providers(self):
        providers = list_providers()
        assert "openai" in providers
        assert "minimax" in providers
        assert "deepseek" in providers

    def test_list_models_minimax(self):
        models = list_models("minimax")
        assert "MiniMax-M2.7" in models
        assert "MiniMax-M2.5" in models
        assert "MiniMax-M2.5-highspeed" in models

    def test_list_models_openai(self):
        models = list_models("openai")
        assert "gpt-4o" in models

    def test_list_models_case_insensitive(self):
        models = list_models("MiniMax")
        assert "MiniMax-M2.7" in models


# ---------------------------------------------------------------------------
# PROVIDER_DEFAULTS
# ---------------------------------------------------------------------------


class TestProviderDefaults:
    def test_minimax_defaults(self):
        cfg = PROVIDER_DEFAULTS["minimax"]
        assert cfg["model"] == "MiniMax-M2.7"
        assert cfg["base_url"] == "https://api.minimax.io/v1"
        assert cfg["api_key_env"] == "MINIMAX_API_KEY"

    def test_openai_defaults(self):
        cfg = PROVIDER_DEFAULTS["openai"]
        assert cfg["model"] == "gpt-4o"
        assert cfg["base_url"] is None
        assert cfg["api_key_env"] == "OPENAI_API_KEY"

    def test_deepseek_defaults(self):
        cfg = PROVIDER_DEFAULTS["deepseek"]
        assert cfg["model"] == "deepseek-chat"
        assert cfg["base_url"] == "https://api.deepseek.com"
        assert cfg["api_key_env"] == "DEEPSEEK_API_KEY"

    def test_minimax_models_list(self):
        assert len(MINIMAX_MODELS) == 3
        assert all(m.startswith("MiniMax-") for m in MINIMAX_MODELS)


# ---------------------------------------------------------------------------
# get_llm
# ---------------------------------------------------------------------------


class TestGetLlm:
    @patch("utils.llm_provider.ChatOpenAI")
    def test_minimax_provider(self, mock_chat):
        env = {"MINIMAX_API_KEY": "mm-test-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="minimax")
        mock_chat.assert_called_once()
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "MiniMax-M2.7"
        assert kwargs["base_url"] == "https://api.minimax.io/v1"
        assert kwargs["api_key"] == "mm-test-key"
        assert kwargs["temperature"] == 0.0

    @patch("utils.llm_provider.ChatOpenAI")
    def test_openai_provider(self, mock_chat):
        env = {"OPENAI_API_KEY": "sk-test-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="openai")
        mock_chat.assert_called_once()
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "gpt-4o"
        assert "base_url" not in kwargs
        assert kwargs["api_key"] == "sk-test-key"

    @patch("utils.llm_provider.ChatOpenAI")
    def test_custom_model(self, mock_chat):
        env = {"MINIMAX_API_KEY": "mm-test-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="minimax", model="MiniMax-M2.5-highspeed")
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "MiniMax-M2.5-highspeed"

    @patch("utils.llm_provider.ChatOpenAI")
    def test_temperature_clamping(self, mock_chat):
        env = {"MINIMAX_API_KEY": "mm-test-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="minimax", temperature=2.0)
        kwargs = mock_chat.call_args[1]
        assert kwargs["temperature"] == 1.0

    @patch("utils.llm_provider.ChatOpenAI")
    def test_extra_kwargs_passed(self, mock_chat):
        env = {"MINIMAX_API_KEY": "mm-test-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="minimax", max_tokens=1024)
        kwargs = mock_chat.call_args[1]
        assert kwargs["max_tokens"] == 1024

    def test_invalid_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            get_llm(provider="invalid_provider")

    @patch("utils.llm_provider.ChatOpenAI")
    def test_auto_detect_minimax(self, mock_chat):
        env = {"MINIMAX_API_KEY": "mm-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm()
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "MiniMax-M2.7"

    @patch("utils.llm_provider.ChatOpenAI")
    def test_case_insensitive_provider(self, mock_chat):
        env = {"MINIMAX_API_KEY": "mm-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="MiniMax")
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "MiniMax-M2.7"

    @patch("utils.llm_provider.ChatOpenAI")
    def test_deepseek_provider(self, mock_chat):
        env = {"DEEPSEEK_API_KEY": "ds-key"}
        with patch.dict(os.environ, env, clear=True):
            get_llm(provider="deepseek")
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "deepseek-chat"
        assert kwargs["base_url"] == "https://api.deepseek.com"


# ---------------------------------------------------------------------------
# get_embeddings
# ---------------------------------------------------------------------------


class TestGetEmbeddings:
    @patch("utils.llm_provider.OpenAIEmbeddings")
    def test_minimax_embeddings(self, mock_emb):
        env = {"MINIMAX_API_KEY": "mm-key"}
        with patch.dict(os.environ, env, clear=True):
            get_embeddings(provider="minimax")
        mock_emb.assert_called_once()
        kwargs = mock_emb.call_args[1]
        assert kwargs["model"] == "embo-01"
        assert kwargs["openai_api_base"] == "https://api.minimax.io/v1"
        assert kwargs["openai_api_key"] == "mm-key"

    @patch("utils.llm_provider.OpenAIEmbeddings")
    def test_openai_embeddings(self, mock_emb):
        env = {"OPENAI_API_KEY": "sk-key"}
        with patch.dict(os.environ, env, clear=True):
            get_embeddings(provider="openai")
        mock_emb.assert_called_once()
        kwargs = mock_emb.call_args[1]
        assert kwargs["model"] == "text-embedding-3-small"

    @patch("utils.llm_provider.OpenAIEmbeddings")
    def test_custom_embedding_model(self, mock_emb):
        env = {"MINIMAX_API_KEY": "mm-key"}
        with patch.dict(os.environ, env, clear=True):
            get_embeddings(provider="minimax", model="custom-emb")
        kwargs = mock_emb.call_args[1]
        assert kwargs["model"] == "custom-emb"

    def test_invalid_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            get_embeddings(provider="invalid_provider")

    @patch("utils.llm_provider.OpenAIEmbeddings")
    def test_auto_detect_embeddings(self, mock_emb):
        env = {"MINIMAX_API_KEY": "mm-key"}
        with patch.dict(os.environ, env, clear=True):
            get_embeddings()
        kwargs = mock_emb.call_args[1]
        assert kwargs["model"] == "embo-01"
