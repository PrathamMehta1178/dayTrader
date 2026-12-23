"""Minimal Ollama client: one non-streaming /api/chat call with a timeout."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx2 as httpx


class OllamaError(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    latency_ms: int
    model: str


class OllamaClient:
    def __init__(
        self,
        url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        timeout: float = 120.0,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport  # tests pass httpx.MockTransport

    @classmethod
    def from_settings(cls, settings: Any = None) -> OllamaClient:
        if settings is None:
            from ..config import get_settings

            settings = get_settings()
        return cls(settings.ollama_url, settings.ollama_model, settings.explain_timeout_s)

    def _client(self, timeout: float) -> httpx.Client:
        # connecting to a local daemon is instant or refused: fail fast when it is down
        return httpx.Client(base_url=self.url, timeout=httpx.Timeout(timeout, connect=3.0), transport=self.transport)

    def chat(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 200) -> Reply:
        body = {
            "model": self.model,
            "stream": False,
            "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        t0 = time.perf_counter()
        try:
            with self._client(self.timeout) as c:
                r = c.post("/api/chat", json=body)
                r.raise_for_status()
                data = r.json()
            text = data["message"]["content"]
        except httpx.HTTPStatusError as e:
            raise OllamaError(f"ollama HTTP {e.response.status_code}: {e.response.text[:200]}") from e
        except httpx.HTTPError as e:
            raise OllamaError(f"ollama call to {self.url} failed: {type(e).__name__}: {e}") from e
        except (KeyError, TypeError, ValueError) as e:
            raise OllamaError(f"unexpected ollama response: {e}") from e
        return Reply(str(text).strip(), int((time.perf_counter() - t0) * 1000), str(data.get("model", self.model)))

    def available(self) -> bool:
        try:
            with self._client(3.0) as c:
                return c.get("/api/tags").status_code == 200
        except httpx.HTTPError:
            return False
