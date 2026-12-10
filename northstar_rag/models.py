"""Typed records shared by ingestion, retrieval, guardrails, generation and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    document_id: str
    title: str
    text: str
    path: Path
    sha256: str


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    text: str
    position: int
    word_count: int
    source_sha256: str


class SearchHit(Chunk):
    score: float  # dense cosine similarity (the calibrated evidence score)
    bm25_score: float = 0.0
    fused_rank: int = 0


class StepTrace(BaseModel):
    """One visible step of the pipeline (shown in the playground)."""

    step: str
    layer: Literal["input", "retrieval", "generation", "output", "system"]
    status: Literal["passed", "blocked", "modified", "skipped", "info", "failed"]
    detail: str = ""
    duration_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd


AnswerStatus = Literal["answered", "abstained", "blocked_input", "blocked_output"]


class Answer(BaseModel):
    question: str
    answer: str
    status: AnswerStatus
    reason: str | None = None
    citations: list[str] = Field(default_factory=list)
    retrieved: list[SearchHit] = Field(default_factory=list)
    evidence: list[SearchHit] = Field(default_factory=list)
    safety_events: list[str] = Field(default_factory=list)
    steps: list[StepTrace] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    mode: str = "dry"

    @property
    def retrieved_sources(self) -> list[str]:
        return list(dict.fromkeys(h.document_id for h in self.retrieved))


class EvaluationCase(BaseModel):
    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    should_abstain: bool
