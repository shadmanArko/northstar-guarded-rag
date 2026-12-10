"""Central configuration. Every tunable value is read from `.env` / environment.

Retrieval settings that were *selected on the calibration set* live in
`config/frozen_settings.json` so the final evaluation can never silently
retune them (see `northstar_rag.evaluation.calibrate`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_SETTINGS_FILE = PROJECT_ROOT / "config" / "frozen_settings.json"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# Claude Haiku 5.5 — the lowest-cost current Claude model.
DEFAULT_LLM_MODEL = "claude-haiku-5-5"
# USD per 1M tokens (Anthropic first-party pricing, prompts <= 100K tokens).
MODEL_PRICING_USD_PER_MTOK = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}


def _frozen() -> dict:
    if FROZEN_SETTINGS_FILE.exists():
        return json.loads(FROZEN_SETTINGS_FILE.read_text(encoding="utf-8"))
    return {}


@dataclass(frozen=True)
class Settings:
    """All configurable inputs for building, serving and evaluating the pipeline."""

    project_root: Path
    knowledge_base_dir: Path
    evaluation_dir: Path
    reports_dir: Path
    guardrails_dir: Path
    storage_path: Path | None

    embedding_model: str
    embedding_revision: str | None
    chunk_max_words: int
    chunk_overlap_words: int

    top_k: int
    min_score: float
    candidate_pool: int
    hybrid_bm25: bool

    anthropic_api_key: str = field(repr=False)
    llm_model: str = DEFAULT_LLM_MODEL
    llm_effort: str = "low"
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 45.0
    generation_mode: str = "auto"  # auto | live | dry

    @property
    def live(self) -> bool:
        """Live = call Claude. Auto mode goes live only when a key exists."""

        if self.generation_mode == "live":
            return True
        if self.generation_mode == "dry":
            return False
        return bool(self.anthropic_api_key)

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("TOP_K must be >= 1")
        if not 0.0 <= self.min_score <= 1.0:
            raise ValueError("MIN_SCORE must be within [0, 1]")
        if self.generation_mode not in {"auto", "live", "dry"}:
            raise ValueError("GENERATION_MODE must be auto, live or dry")

    @classmethod
    def from_env(cls, project_root: Path | None = None, **overrides) -> "Settings":
        root = (project_root or PROJECT_ROOT).resolve()
        load_dotenv(root / ".env")
        mode = overrides.get("generation_mode") or os.getenv("GENERATION_MODE", "auto").strip().lower()
        has_key = bool(overrides.get("anthropic_api_key", os.getenv("ANTHROPIC_API_KEY", "").strip()))
        is_live = mode == "live" or (mode == "auto" and has_key)
        # Settings frozen by the calibration run for this generation mode.
        frozen = _frozen().get("live" if is_live else "dry", {})
        model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        revision = os.getenv("EMBEDDING_REVISION") or (
            DEFAULT_EMBEDDING_REVISION if model == DEFAULT_EMBEDDING_MODEL else None
        )
        storage = os.getenv("VECTOR_STORAGE_PATH", "").strip()
        values = dict(
            project_root=root,
            knowledge_base_dir=root / "data" / "knowledge_base",
            evaluation_dir=root / "data" / "evaluation",
            reports_dir=root / "reports",
            guardrails_dir=root / "guardrails",
            storage_path=(root / storage) if storage else None,
            embedding_model=model,
            embedding_revision=revision,
            chunk_max_words=int(os.getenv("CHUNK_MAX_WORDS", "90")),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "15")),
            top_k=int(os.getenv("TOP_K") or frozen.get("top_k", 3)),
            min_score=float(os.getenv("MIN_SCORE") or frozen.get("min_score", 0.30)),
            candidate_pool=int(os.getenv("CANDIDATE_POOL", "8")),
            hybrid_bm25=(os.getenv("HYBRID_BM25") or str(frozen.get("hybrid_bm25", False))).lower() == "true",
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
            llm_effort=os.getenv("LLM_EFFORT", "low"),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
            llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "45")),
            generation_mode=os.getenv("GENERATION_MODE", "auto").strip().lower(),
        )
        values.update(overrides)
        return cls(**values)

    def public_dict(self) -> dict:
        """Settings safe to show in the UI and reports (no secrets)."""

        return {
            "llm_model": self.llm_model,
            "llm_effort": self.llm_effort,
            "generation_mode": "live (Claude)" if self.live else "dry (deterministic extractive)",
            "embedding_model": self.embedding_model,
            "embedding_revision": self.embedding_revision,
            "vector_store": "Qdrant (local, cosine)",
            "storage": str(self.storage_path) if self.storage_path else "in-memory (rebuilt at start-up)",
            "chunking": f"paragraph-aware, max {self.chunk_max_words} words, overlap {self.chunk_overlap_words}",
            "top_k": self.top_k,
            "min_score": self.min_score,
            "candidate_pool": self.candidate_pool,
            "hybrid_bm25": self.hybrid_bm25,
            "api_key_configured": bool(self.anthropic_api_key),
        }
