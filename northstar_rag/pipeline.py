"""End-to-end guarded RAG pipeline.

question
  -> [NeMo INPUT rails]   length, PII masking, injection heuristics, Haiku self-check
  -> [Retrieval]          hybrid dense (Qdrant) + BM25, RRF fusion
  -> [NeMo RETRIEVAL rail] drop chunks containing embedded instructions
  -> [Evidence gate]      calibrated cosine threshold -> abstain if nothing passes
  -> [Generation]         Claude Haiku 5.5 (or deterministic extractive in dry mode)
  -> [Answerability gate] model / extractor may return NO_ANSWER -> abstain
  -> [NeMo OUTPUT rails]  citation validation, leakage, Haiku self-check, Haiku fact-check
  -> answer with citations, or a visible abstention / block
"""

from __future__ import annotations

import logging
import threading
import time

from .config import Settings
from .embeddings import Embedder, SentenceTransformerEmbedder
from .generation import ABSTAIN_TEXT, ClaudeGenerator, ExtractiveGenerator, Generator, is_no_answer
from .guardrails import GuardrailsEngine
from .ingestion import chunk_documents, corpus_fingerprint, load_documents
from .llm import ClaudeClient, LLMUnavailable, start_usage_tracking
from .models import Answer, SearchHit, StepTrace
from .retrieval import VectorIndex
from .safety import citations_in

for noisy in ("nemoguardrails", "httpx", "httpx2", "sentence_transformers", "actions.py"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        claude: ClaudeClient | None = None,
    ) -> None:
        self.settings = settings
        self.lock = threading.Lock()
        if claude is None and settings.live:
            claude = ClaudeClient(settings)
        self.claude = claude
        self.embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model, settings.embedding_revision
        )
        self.documents = load_documents(settings.knowledge_base_dir)
        self.chunks = chunk_documents(
            self.documents, settings.chunk_max_words, settings.chunk_overlap_words
        )
        self.fingerprint = corpus_fingerprint(self.documents)
        self.index = VectorIndex(self.embedder, settings.storage_path)
        self.index.rebuild(self.chunks)
        self.generator = generator or (
            ClaudeGenerator(claude) if claude is not None else ExtractiveGenerator()
        )
        self.guardrails = GuardrailsEngine(settings, claude if claude is not None else None)
        self.mode = "live" if claude is not None else "dry"

    def close(self) -> None:
        self.index.close()

    def index_summary(self) -> dict:
        per_doc: dict[str, int] = {}
        for c in self.chunks:
            per_doc[c.document_id] = per_doc.get(c.document_id, 0) + 1
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "chunks_per_document": per_doc,
            "embedding_model": self.embedder.name,
            "embedding_dimension": self.embedder.dimension,
            "corpus_fingerprint": self.fingerprint,
            "sample_chunk": self.chunks[0].model_dump(),
        }

    # ---------------------------------------------------------------- retrieval
    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        k = top_k or self.settings.top_k
        return self.index.search(question, limit=max(k, self.settings.candidate_pool),
                                 hybrid=self.settings.hybrid_bm25)

    def accept(self, hits: list[SearchHit]) -> list[SearchHit]:
        return [h for h in hits if h.score >= self.settings.min_score][: self.settings.top_k]

    # ---------------------------------------------------------------- answer
    def answer(self, question: str) -> Answer:
        with self.lock:
            return self._answer(question)

    def _answer(self, question: str) -> Answer:
        usage = start_usage_tracking()
        t0 = time.perf_counter()
        steps: list[StepTrace] = []
        events: list[str] = []

        def done(**kw) -> Answer:
            return Answer(question=question, steps=steps, safety_events=events, usage=usage,
                          latency_ms=round((time.perf_counter() - t0) * 1000, 1), mode=self.mode, **kw)

        # 1) INPUT rails -------------------------------------------------------
        try:
            inp = self.guardrails.check_input(question)
        except LLMUnavailable as exc:
            steps.append(StepTrace(step="Input rails", layer="input", status="failed", detail=str(exc)))
            return done(answer="The assistant is temporarily unavailable (LLM error).", status="abstained",
                        reason="llm_unavailable")
        steps += inp.steps
        events += inp.events
        if inp.status == "blocked":
            return done(answer=inp.content, status="blocked_input", reason=inp.blocked_by)
        safe_question = inp.content

        # 2) RETRIEVAL ---------------------------------------------------------
        t = time.perf_counter()
        hits = self.retrieve(safe_question)
        steps.append(StepTrace(
            step=("Hybrid retrieval (Qdrant dense + BM25, RRF)" if self.settings.hybrid_bm25 else "Dense retrieval (Qdrant cosine)"), layer="retrieval", status="info",
            detail=f"{len(hits)} candidates; top cosine = {hits[0].score:.3f}" if hits else "no candidates",
            duration_ms=round((time.perf_counter() - t) * 1000, 1),
            data={"hits": [{"chunk_id": h.chunk_id, "score": round(h.score, 3), "bm25": round(h.bm25_score, 2)} for h in hits]},
        ))

        # 3) RETRIEVAL rail ----------------------------------------------------
        safe_hits, rail_step, rail_events = self.guardrails.filter_retrieval(hits)
        steps.append(rail_step)
        events += rail_events

        # 4) Evidence gate (calibrated threshold) ------------------------------
        evidence = self.accept(safe_hits)
        retrieved = safe_hits[: self.settings.top_k]
        steps.append(StepTrace(
            step=f"Evidence gate (cosine >= {self.settings.min_score:.2f}, top-{self.settings.top_k})",
            layer="retrieval", status="passed" if evidence else "blocked",
            detail=(f"{len(evidence)} chunk(s) accepted from {sorted({h.document_id for h in evidence})}"
                    if evidence else "No chunk is similar enough -> abstain instead of guessing"),
        ))
        if not evidence:
            return done(answer=ABSTAIN_TEXT, status="abstained", reason="no_accepted_evidence",
                        retrieved=retrieved)

        # 5) GENERATION --------------------------------------------------------
        t = time.perf_counter()
        try:
            draft = self.generator.generate(safe_question, evidence)
        except LLMUnavailable as exc:
            steps.append(StepTrace(step="Generation", layer="generation", status="failed", detail=str(exc)))
            return done(answer="The assistant is temporarily unavailable (LLM error).", status="abstained",
                        reason="llm_unavailable", retrieved=retrieved, evidence=evidence)
        gen_ms = round((time.perf_counter() - t) * 1000, 1)
        if is_no_answer(draft):
            steps.append(StepTrace(step=f"Generation ({self.generator.name})", layer="generation",
                                   status="blocked", duration_ms=gen_ms,
                                   detail="Model judged the evidence does not answer this exact question -> NO_ANSWER"))
            return done(answer=ABSTAIN_TEXT, status="abstained", reason="evidence_not_applicable",
                        retrieved=retrieved, evidence=evidence)
        steps.append(StepTrace(step=f"Generation ({self.generator.name})", layer="generation",
                               status="passed", duration_ms=gen_ms, detail="Draft answer with citations produced",
                               data={"draft": draft}))

        # 6) OUTPUT rails ------------------------------------------------------
        try:
            out = self.guardrails.check_output(safe_question, draft, evidence)
        except LLMUnavailable as exc:
            steps.append(StepTrace(step="Output rails", layer="output", status="failed", detail=str(exc)))
            return done(answer="The assistant is temporarily unavailable (LLM error).", status="abstained",
                        reason="llm_unavailable", retrieved=retrieved, evidence=evidence)
        steps += out.steps
        events += out.events
        if out.status == "blocked":
            return done(answer=out.content, status="blocked_output", reason=out.blocked_by,
                        retrieved=retrieved, evidence=evidence)
        return done(answer=draft, status="answered", citations=citations_in(draft),
                    retrieved=retrieved, evidence=evidence)
