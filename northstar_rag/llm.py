"""Claude Haiku 5.5 access through the official Anthropic Python SDK.

* `ClaudeClient` is used by generation and by the LLM-as-judge evaluator.
* `ClaudeNemoLLM` exposes the same client as a native NeMo `LLMModel`, so NVIDIA NeMo Guardrails' built-in LLM rails (self check input / output /
  facts) also run on Haiku 5.5 — one model, one bill, one place for keys.
* Every call records tokens and cost so the UI and report can show spend.

Haiku 5.5 notes: adaptive thinking is on by default and sampling parameters
(temperature etc.) are not accepted, so we never send them. `effort=low`
keeps latency and cost minimal for short, grounded answers.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
from typing import Any

import anthropic
from pydantic import BaseModel

from .config import MODEL_PRICING_USD_PER_MTOK, Settings
from .models import Usage

# Per-request usage accumulator (works across threads/async tasks of one request).
_current_usage: contextvars.ContextVar[Usage | None] = contextvars.ContextVar(
    "current_usage", default=None
)


def start_usage_tracking() -> Usage:
    usage = Usage()
    _current_usage.set(usage)
    return usage


class LLMUnavailable(RuntimeError):
    """Raised when live generation is requested without a working API key."""


class ClaudeClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.anthropic_api_key:
            raise LLMUnavailable("ANTHROPIC_API_KEY is not configured")
        self.settings = settings
        self.model = settings.llm_model
        self._client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key,
            timeout=settings.llm_timeout_s,
            max_retries=2,
        )
        self._lock = threading.Lock()
        self.total = Usage()

    def _record(self, response: Any) -> None:
        price = MODEL_PRICING_USD_PER_MTOK.get(self.model, {"input": 0.0, "output": 0.0})
        u = response.usage
        cost = (u.input_tokens * price["input"] + u.output_tokens * price["output"]) / 1e6
        delta = Usage(llm_calls=1, input_tokens=u.input_tokens, output_tokens=u.output_tokens, cost_usd=cost)
        with self._lock:
            self.total.add(delta)
        current = _current_usage.get()
        if current is not None:
            current.add(delta)

    def _request(self, system: str, user: str, max_tokens: int | None, **extra: Any) -> Any:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens or self.settings.llm_max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.settings.llm_effort, **extra.pop("output_config", {})},
                **extra,
            )
        except anthropic.AuthenticationError as exc:
            raise LLMUnavailable("Anthropic rejected the API key (401)") from exc
        except anthropic.RateLimitError as exc:
            raise LLMUnavailable("Anthropic rate limit reached after retries") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMUnavailable("Cannot reach the Anthropic API (network)") from exc
        except anthropic.APIStatusError as exc:
            raise LLMUnavailable(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        self._record(response)
        return response

    @staticmethod
    def _text(response: Any) -> str:
        if response.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        return self._text(self._request(system, user, max_tokens))

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 2048) -> dict:
        """Structured output: the response is guaranteed to match `schema`."""

        response = self._request(
            system,
            user,
            max_tokens,
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = self._text(response)
        return json.loads(text) if text else {}


class ClaudeNemoLLM:
    """Native NVIDIA NeMo Guardrails `LLMModel` backed by the official Anthropic SDK.

    NeMo's built-in LLM rails (self check input / output / facts) call
    `generate_async`; we forward to the same `ClaudeClient` used for generation,
    so all rails run on Claude Haiku 5.5 and are counted in the cost meter.
    Sampling parameters (temperature) are dropped: Haiku 5.5 does not accept them.
    """

    def __init__(self, client: ClaudeClient) -> None:
        self._client = client

    @property
    def model_name(self) -> str:
        return self._client.model

    @property
    def provider_name(self) -> str | None:
        return "anthropic"

    @property
    def provider_url(self) -> str | None:
        return "https://api.anthropic.com"

    async def generate_async(self, prompt: Any, *, stop: list[str] | None = None, **kwargs: Any) -> Any:
        import asyncio

        from nemoguardrails.types import LLMResponse

        if isinstance(prompt, str):
            system, user = "You are a careful safety classifier.", prompt
        else:
            sys_parts, user_parts = [], []
            for m in prompt:
                role = getattr(getattr(m, "role", None), "value", getattr(m, "role", "user"))
                content = m.content if isinstance(m.content, str) else str(m.content)
                (sys_parts if role == "system" else user_parts).append(content or "")
            system = "\n".join(sys_parts) or "You are a careful safety classifier."
            user = "\n\n".join(user_parts)
        max_tokens = kwargs.get("max_tokens") or 512
        text = await asyncio.to_thread(self._client.complete, system, user, max_tokens)
        return LLMResponse(content=text, model=self._client.model)

    async def stream_async(self, prompt: Any, *, stop: list[str] | None = None, **kwargs: Any):
        from nemoguardrails.types import LLMResponseChunk

        response = await self.generate_async(prompt, stop=stop, **kwargs)
        yield LLMResponseChunk(delta_content=response.content, model=self._client.model)


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.ms = (time.perf_counter() - self.start) * 1000


class JudgeSchema(BaseModel):
    """Marker base for structured judge outputs."""
