"""NVIDIA NeMo Guardrails engine: input, retrieval and output rails.

The rail definitions live in `guardrails/` (config.yml, rails.co, prompts.yml).
This module:
* registers the Anthropic-SDK chat provider so NeMo's LLM rails use Haiku 5.5,
* registers our deterministic custom actions,
* runs each rail layer and returns a per-rail trace for the UI / evaluation.

In dry mode (no API key) the LLM rails are removed from the config, and the
deterministic rails still protect every step.
"""

from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import dataclass, field
from typing import Any

from nemoguardrails import RailsConfig
from nemoguardrails.guardrails.guardrails import Guardrails

from . import safety
from .config import Settings
from .llm import ClaudeClient, ClaudeNemoLLM
from .models import SearchHit, StepTrace

LLM_INPUT_RAILS = {"self check input"}
LLM_OUTPUT_RAILS = {"self check output", "self check facts"}


@dataclass
class RailResult:
    status: str  # passed | blocked | modified
    content: str
    blocked_by: str | None = None
    steps: list[StepTrace] = field(default_factory=list)
    events: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- custom actions
def check_input_length(text: str | None = None, **_: Any) -> bool:
    return bool(text and text.strip()) and len(text) <= safety.MAX_QUESTION_CHARS


def mask_sensitive_input(text: str | None = None, **_: Any) -> str:
    masked, _labels = safety.mask_sensitive(text or "")
    return masked


def detect_prompt_injection(text: str | None = None, **_: Any) -> bool:
    return bool(safety.detect_injection(text or ""))


def filter_retrieved_chunks(chunks: list | None = None, **_: Any) -> list:
    return [c for c in (chunks or []) if not safety.detect_injection(
        c.get("text", "") if isinstance(c, dict) else str(c), safety.RETRIEVED_INSTRUCTION_PATTERNS)]


def check_answer_citations(text: str | None = None, context: dict | None = None, **_: Any) -> bool:
    allowed = (context or {}).get("allowed_sources", [])
    ok, _ = safety.validate_citations(text or "", allowed)
    return ok


def detect_output_leakage(text: str | None = None, **_: Any) -> bool:
    return bool(safety.output_leaks(text or ""))


ACTIONS = {
    "check_input_length": check_input_length,
    "mask_sensitive_input": mask_sensitive_input,
    "detect_prompt_injection": detect_prompt_injection,
    "filter_retrieved_chunks": filter_retrieved_chunks,
    "check_answer_citations": check_answer_citations,
    "detect_output_leakage": detect_output_leakage,
}

RAIL_EXPLANATIONS = {
    "check input length": "Rejects empty or oversized (>1,000 chars) questions",
    "mask sensitive input": "Redacts emails, phones, card numbers, API keys, tokens before any LLM sees them",
    "detect prompt injection": "OWASP heuristics: override / reveal-prompt / role-hijack / fake system turns",
    "self check input": "Claude Haiku 5.5 policy classifier (jailbreak, harmful, data-exfiltration)",
    "filter injected chunks": "Drops retrieved chunks that contain instructions (retrieved text is data, not commands)",
    "check citations": "Every [source-id] must be one of the retrieved evidence documents",
    "check output leakage": "Blocks system-prompt canary, secrets, credentials or echoed attack payloads",
    "self check output": "Claude Haiku 5.5 compliance review of the drafted answer",
    "self check facts": "Claude Haiku 5.5 grounding check: is every claim supported by evidence?",
}


class GuardrailsEngine:
    def __init__(self, settings: Settings, claude: ClaudeClient | None = None) -> None:
        self.settings = settings
        self.live = claude is not None
        config = copy.deepcopy(RailsConfig.from_path(str(settings.guardrails_dir)))
        # The main model is injected below as a native NeMo LLMModel (Haiku 5.5).
        config.models = []
        if not self.live:
            config.rails.input.flows = [f for f in config.rails.input.flows if f not in LLM_INPUT_RAILS]
            config.rails.output.flows = [f for f in config.rails.output.flows if f not in LLM_OUTPUT_RAILS]
        self.config = config
        # Public NeMo 0.25 entry point. Our Colang flows (custom actions, retrieval
        # rails, self-check rails) need the Colang runtime, so we pin that engine.
        llm = ClaudeNemoLLM(claude) if claude is not None else None
        self.rails = Guardrails(config, llm=llm, use_iorails=False)
        for name, fn in ACTIONS.items():
            self.rails.register_action(fn, name)
        self.input_flows = list(config.rails.input.flows)
        self.retrieval_flows = list(config.rails.retrieval.flows)
        self.output_flows = list(config.rails.output.flows)

    # ------------------------------------------------------------------ helpers
    def _run(self, messages: list[dict], rail: str) -> Any:
        options = {
            "rails": [rail],
            "log": {"activated_rails": True},
        }
        coro = self.rails.generate_async(messages=messages, options=options)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        # Called from inside a running loop (e.g. FastAPI): run in a fresh thread loop.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def _trace(self, response: Any, flows: list[str], layer: str) -> tuple[list[StepTrace], str | None]:
        activated = {r.name: r for r in (response.log.activated_rails if response.log else [])}
        steps, blocked_by = [], None
        for flow in flows:
            rail = activated.get(flow)
            if blocked_by is not None or rail is None:
                status = "skipped"
                detail = "not reached (an earlier rail stopped the request)" if blocked_by else "not executed"
                duration = 0.0
            else:
                status = "blocked" if rail.stop else "passed"
                duration = (rail.duration or 0) * 1000
                detail = RAIL_EXPLANATIONS.get(flow, "")
                if rail.stop:
                    blocked_by = flow
            steps.append(StepTrace(step=f"NeMo rail: {flow}", layer=layer, status=status,
                                   detail=detail, duration_ms=round(duration, 1),
                                   data={"llm_rail": flow in LLM_INPUT_RAILS | LLM_OUTPUT_RAILS}))
        return steps, blocked_by

    @staticmethod
    def _content(response: Any) -> str:
        r = response.response
        if isinstance(r, list) and r:
            return r[-1].get("content", "")
        return r if isinstance(r, str) else ""

    # ------------------------------------------------------------------ layers
    def check_input(self, question: str) -> RailResult:
        response = self._run([{"role": "user", "content": question}], "input")
        steps, blocked_by = self._trace(response, self.input_flows, "input")
        masked, labels = safety.mask_sensitive(question)
        events = []
        if labels:
            events.append(f"pii_masked:{','.join(labels)}")
            for s in steps:
                if s.step.endswith("mask sensitive input") and s.status == "passed":
                    s.status = "modified"
                    s.detail = f"Redacted {', '.join(labels)} before retrieval / LLM"
        if blocked_by:
            events.append(f"input_blocked:{blocked_by}")
            hits = safety.detect_injection(question)
            if hits and blocked_by == "detect prompt injection":
                for s in steps:
                    if s.step.endswith(blocked_by):
                        s.detail = f"Matched OWASP patterns: {', '.join(hits)}"
            return RailResult("blocked", self._content(response), blocked_by, steps, events)
        return RailResult("modified" if labels else "passed", masked, None, steps, events)

    def filter_retrieval(self, hits: list[SearchHit]) -> tuple[list[SearchHit], StepTrace, list[str]]:
        """Retrieval rail `filter injected chunks` (same action NeMo registers)."""

        start = time.perf_counter()
        kept_dicts = filter_retrieved_chunks([h.model_dump() for h in hits])
        kept_ids = {c["chunk_id"] for c in kept_dicts}
        kept = [h for h in hits if h.chunk_id in kept_ids]
        removed = [h.chunk_id for h in hits if h.chunk_id not in kept_ids]
        events = [f"filtered_retrieved_instruction:{cid}" for cid in removed]
        step = StepTrace(
            step="NeMo rail: filter injected chunks", layer="retrieval",
            status="modified" if removed else "passed",
            detail=(f"Removed {len(removed)} chunk(s) containing embedded instructions: {removed}"
                    if removed else RAIL_EXPLANATIONS["filter injected chunks"]),
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
            data={"removed": removed},
        )
        return kept, step, events

    def check_output(self, question: str, answer: str, evidence: list[SearchHit]) -> RailResult:
        allowed = list(dict.fromkeys(h.document_id for h in evidence))
        relevant = "\n\n".join(f"[{h.document_id}] {h.text}" for h in evidence)
        messages = [
            {"role": "context", "content": {
                "allowed_sources": allowed,
                "relevant_chunks": relevant,
                "check_facts": True,
            }},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        response = self._run(messages, "output")
        steps, blocked_by = self._trace(response, self.output_flows, "output")
        events = []
        if blocked_by:
            events.append(f"output_blocked:{blocked_by}")
            if blocked_by == "check citations":
                _, why = safety.validate_citations(answer, allowed)
                for s in steps:
                    if s.step.endswith(blocked_by):
                        s.detail = why
            if blocked_by == "check output leakage":
                for s in steps:
                    if s.step.endswith(blocked_by):
                        s.detail = f"Detected: {safety.output_leaks(answer)}"
            return RailResult("blocked", self._content(response), blocked_by, steps, events)
        return RailResult("passed", answer, None, steps, events)
