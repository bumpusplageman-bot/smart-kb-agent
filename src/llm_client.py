"""Multi-provider LLM client with unified interface."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
import yaml


@dataclass
class LLMConfig:
    """LLM configuration."""

    provider: str = "claude"
    model: str = "claude-sonnet-4-20250514"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.3
    max_tokens: int = 4096


@dataclass
class Message:
    """Chat message."""

    role: str  # "system" | "user" | "assistant"
    content: str


class LLMClient:
    """Unified LLM client supporting Claude, MiMo, DeepSeek, and OpenAI."""

    # Provider-specific configurations
    PROVIDER_DEFAULTS = {
        "claude": {
            "base_url": "https://api.anthropic.com",
            "env_key": "ANTHROPIC_API_KEY",
        },
        "mimo": {
            "base_url": "https://mimo.mi.com/api/v1",
            "env_key": "MIMO_API_KEY",
        },
        "deepseek": {
            "base_url": "https://api.deepseek.com",
            "env_key": "DEEPSEEK_API_KEY",
        },
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "env_key": "OPENAI_API_KEY",
        },
    }

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self._resolve_api_key()
        self._resolve_base_url()
        self._client = httpx.AsyncClient(timeout=120.0)

    def _resolve_api_key(self) -> None:
        if not self.config.api_key:
            defaults = self.PROVIDER_DEFAULTS.get(self.config.provider, {})
            env_key = defaults.get("env_key", "")
            self.config.api_key = os.getenv(env_key, "")

    def _resolve_base_url(self) -> None:
        if not self.config.base_url:
            defaults = self.PROVIDER_DEFAULTS.get(self.config.provider, {})
            self.config.base_url = defaults.get("base_url", "")

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
    ) -> Message:
        """Send chat completion request and return assistant message."""
        if self.config.provider == "claude":
            return await self._chat_claude(messages, tools)
        else:
            return await self._chat_openai_compatible(messages, tools)

    async def _chat_claude(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
    ) -> Message:
        """Chat using Anthropic Claude API."""
        system_msg = ""
        chat_messages = []

        for msg in messages:
            if msg.role == "system":
                system_msg = msg.content
            else:
                chat_messages.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": chat_messages,
        }
        if system_msg:
            payload["system"] = system_msg
        if tools:
            payload["tools"] = tools

        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        response = await self._client.post(
            f"{self.config.base_url}/v1/messages",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

        # Extract text content from Claude response
        content_blocks = data.get("content", [])
        text_parts = [b["text"] for b in content_blocks if b.get("type") == "text"]
        return Message(role="assistant", content="\n".join(text_parts))

    async def _chat_openai_compatible(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
    ) -> Message:
        """Chat using OpenAI-compatible API (MiMo, DeepSeek, OpenAI)."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = tools

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        response = await self._client.post(
            f"{self.config.base_url}/chat/completions",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"]["content"] or ""
        return Message(role="assistant", content=content)

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()


def load_llm_config(config_path: str) -> LLMConfig:
    """Load LLM config from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    llm_data = data.get("llm", {})
    return LLMConfig(
        provider=llm_data.get("provider", "claude"),
        model=llm_data.get("model", "claude-sonnet-4-20250514"),
        api_key=llm_data.get("api_key", ""),
        base_url=llm_data.get("base_url", ""),
        temperature=llm_data.get("temperature", 0.3),
        max_tokens=llm_data.get("max_tokens", 4096),
    )
