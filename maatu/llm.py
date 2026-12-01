"""Streaming chat client for any OpenAI-compatible server (nanoserve, vLLM, llama.cpp, a hosted
API). Cancelling the consuming task closes the HTTP stream, which nanoserve treats as an abort
and frees the request's KV blocks at once: that is how barge-in stops generation."""
from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

LANG_NAMES = {"kn": "Kannada (ಕನ್ನಡ)", "hi": "Hindi (हिन्दी)", "en": "English"}

SYSTEM_PROMPT = (
    "You are maatu, a friendly voice assistant for people in Bengaluru. Your words are spoken "
    "aloud, so reply in one or two short, simple sentences with no lists, markdown, emoji or "
    "URLs. Users often mix English words into Kannada or Hindi; that is normal. The user is "
    "speaking {lang}; reply in {lang}, in its own script, keeping common English words as "
    "they are."
)


@dataclass
class LLMConfig:
    base_url: str = field(default_factory=lambda: os.environ.get("MAATU_LLM_URL", "http://127.0.0.1:8000/v1"))
    model: str = field(default_factory=lambda: os.environ.get("MAATU_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    api_key: str | None = field(default_factory=lambda: os.environ.get("MAATU_LLM_API_KEY"))
    max_tokens: int = 80
    temperature: float = 0.3
    top_p: float = 0.9
    history_turns: int = 3
    system_prompt: str = SYSTEM_PROMPT
    extra_body: dict = field(default_factory=dict)


def build_messages(cfg: LLMConfig, history: list[dict], user_text: str, lang: str) -> list[dict]:
    sys = cfg.system_prompt.format(lang=LANG_NAMES.get(lang, lang))
    hist = history[-2 * cfg.history_turns:] if cfg.history_turns else []
    return [{"role": "system", "content": sys}, *hist, {"role": "user", "content": user_text}]


class ChatLLM:
    def __init__(self, cfg: LLMConfig | None = None, client: httpx.AsyncClient | None = None):
        self.cfg = cfg or LLMConfig()
        headers = {"Authorization": f"Bearer {self.cfg.api_key}"} if self.cfg.api_key else {}
        self.client = client or httpx.AsyncClient(
            base_url=self.cfg.base_url, headers=headers,
            timeout=httpx.Timeout(30.0, connect=5.0), limits=httpx.Limits(max_keepalive_connections=4))

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield content deltas as they arrive."""
        body = {"model": self.cfg.model, "messages": messages, "stream": True,
                "max_tokens": self.cfg.max_tokens, "temperature": self.cfg.temperature,
                "top_p": self.cfg.top_p, **self.cfg.extra_body}
        async with self.client.stream("POST", "/chat/completions", json=body) as resp:
            if resp.status_code != 200:
                detail = (await resp.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"LLM server returned {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = json.loads(data)["choices"][0]
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    yield delta

    async def warmup(self) -> None:
        async for _ in self.stream([{"role": "user", "content": "hi"}]):
            break

    async def aclose(self) -> None:
        await self.client.aclose()
