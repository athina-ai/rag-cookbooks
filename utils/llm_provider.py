"""
Multi-provider LLM utility for RAG cookbooks.

Supports OpenAI, MiniMax, and DeepSeek as LLM providers.
MiniMax models (M2.7, M2.5, M2.5-highspeed) are accessed via the
OpenAI-compatible API at https://api.minimax.io/v1.

Usage:
    from utils.llm_provider import get_llm, get_embeddings

    llm = get_llm(provider="minimax", model="MiniMax-M2.7", temperature=0.7)
    embeddings = get_embeddings(provider="minimax")
"""

import os
from typing import Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


# ---------------------------------------------------------------------------
# Provider presets
# ---------------------------------------------------------------------------

PROVIDER_DEFAULTS = {
    "openai": {
        "model": "gpt-4o",
        "base_url": None,
        "api_key_env": "OPENAI_API_KEY",
    },
    "minimax": {
        "model": "MiniMax-M2.7",
        "base_url": "https://api.minimax.io/v1",
        "api_key_env": "MINIMAX_API_KEY",
    },
    "deepseek": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
}

MINIMAX_MODELS = [
    "MiniMax-M2.7",
    "MiniMax-M2.5",
    "MiniMax-M2.5-highspeed",
]


def _clamp_temperature(temperature: float, provider: str) -> float:
    """Clamp temperature to the valid range for the provider."""
    if provider == "minimax":
        return max(0.0, min(temperature, 1.0))
    return temperature


def _detect_provider() -> str:
    """Auto-detect provider from available API keys."""
    for provider, cfg in PROVIDER_DEFAULTS.items():
        if os.environ.get(cfg["api_key_env"]):
            return provider
    return "openai"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    **kwargs,
) -> ChatOpenAI:
    """Return a LangChain ChatOpenAI-compatible LLM for the given provider.

    Args:
        provider: One of "openai", "minimax", "deepseek".
                  If None, auto-detects from environment variables.
        model:    Model name. Defaults to the provider's default model.
        temperature: Sampling temperature. Clamped to [0, 1] for MiniMax.
        **kwargs: Additional keyword arguments passed to ChatOpenAI.

    Returns:
        A ChatOpenAI instance configured for the chosen provider.
    """
    if provider is None:
        provider = _detect_provider()

    provider = provider.lower()
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(
            f"Unsupported provider: {provider!r}. "
            f"Choose from: {list(PROVIDER_DEFAULTS)}"
        )

    cfg = PROVIDER_DEFAULTS[provider]
    model = model or cfg["model"]
    temperature = _clamp_temperature(temperature, provider)
    api_key = os.environ.get(cfg["api_key_env"], "")

    llm_kwargs = {
        "model": model,
        "temperature": temperature,
        "api_key": api_key,
        **kwargs,
    }
    if cfg["base_url"]:
        llm_kwargs["base_url"] = cfg["base_url"]

    return ChatOpenAI(**llm_kwargs)


def get_embeddings(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs,
) -> OpenAIEmbeddings:
    """Return a LangChain OpenAIEmbeddings instance for the given provider.

    MiniMax embeddings use the embo-01 model (1536 dimensions), accessed
    through the OpenAI-compatible endpoint.

    Args:
        provider: One of "openai", "minimax", "deepseek".
                  If None, auto-detects from environment variables.
        model:    Embedding model name. Defaults per provider.
        **kwargs: Additional keyword arguments passed to OpenAIEmbeddings.

    Returns:
        An OpenAIEmbeddings instance.
    """
    if provider is None:
        provider = _detect_provider()

    provider = provider.lower()
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(
            f"Unsupported provider: {provider!r}. "
            f"Choose from: {list(PROVIDER_DEFAULTS)}"
        )

    cfg = PROVIDER_DEFAULTS[provider]
    api_key = os.environ.get(cfg["api_key_env"], "")

    if provider == "minimax":
        return OpenAIEmbeddings(
            model=model or "embo-01",
            openai_api_key=api_key,
            openai_api_base="https://api.minimax.io/v1",
            **kwargs,
        )

    return OpenAIEmbeddings(
        model=model or "text-embedding-3-small",
        openai_api_key=api_key,
        **kwargs,
    )


def list_providers():
    """Return a list of supported provider names."""
    return list(PROVIDER_DEFAULTS.keys())


def list_models(provider: str = "minimax"):
    """Return the list of known models for a provider."""
    provider = provider.lower()
    if provider == "minimax":
        return list(MINIMAX_MODELS)
    return [PROVIDER_DEFAULTS.get(provider, {}).get("model", "unknown")]
