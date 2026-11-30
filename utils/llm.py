"""Single place that decides which LLM the project talks to.

Model spec strings:
    "ollama:qwen3:14b"      local, free, data never leaves the machine (default)
    "claude-sonnet-4-6"     Anthropic (needs ANTHROPIC_API_KEY)

Override the default with the LLM_MODEL env var, or pass a spec explicitly (bot, evals, insights).
"""
from __future__ import annotations

import os

DEFAULT_MODEL = os.getenv("LLM_MODEL", "ollama:qwen3:14b")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Ollama defaults to a 4k context, which silently truncates our ~4k-token system prompt + tool results.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))

# USD per token (input, output, cache read, cache write). Local models are free.
_PRICES = {
    "anthropic": (3.0e-6, 15.0e-6, 0.30e-6, 3.75e-6),
}


def provider_of(spec: str) -> str:
    return "ollama" if spec.startswith("ollama:") else "anthropic"


def model_id(spec: str) -> str:
    return spec.split(":", 1)[1] if spec.startswith("ollama:") else spec


def is_free(spec: str) -> bool:
    return provider_of(spec) == "ollama"


def price_table(spec: str) -> tuple[float, float, float, float]:
    return _PRICES.get(provider_of(spec), (0.0, 0.0, 0.0, 0.0))


def build_chat_model(spec: str = DEFAULT_MODEL, *, max_tokens: int = 4096, think: bool = False):
    """Return a LangChain chat model for `spec`.

    `think` only applies to reasoning-capable local models (Qwen3): thinking improves multi-step tool use
    but is several times slower, so it is off by default.
    """
    if provider_of(spec) == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_id(spec),
            base_url=OLLAMA_URL,
            temperature=0,
            num_ctx=OLLAMA_NUM_CTX,
            num_predict=max_tokens,
            reasoning=think,
            keep_alive="30m",
        )
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model_id(spec), temperature=0, max_tokens=max_tokens)
