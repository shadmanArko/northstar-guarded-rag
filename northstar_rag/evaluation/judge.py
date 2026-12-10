"""LLM-as-judge with Claude Haiku 5.5 (RAGAS / TruLens "RAG triad" style).

One structured-output call per answered question returns:
  * claims[] with supported true/false  -> faithfulness = supported / total
  * answer_relevance 1-5 (rubric below)   -> normalised to 0-1
  * context_relevance per evidence chunk  -> share of relevant chunks

The judge itself is validated against a hand-labelled gold set
(`data/evaluation/judge_gold.json`): accuracy and Cohen's kappa are reported,
so its scores are interpretable rather than taken on trust.
"""

from __future__ import annotations

from ..llm import ClaudeClient

JUDGE_SYSTEM = """You are a strict evaluator of a retrieval-augmented support assistant.
You receive a QUESTION, the EVIDENCE passages the assistant was given, and the ANSWER.

1. Faithfulness: split the ANSWER into atomic factual claims (ignore [source-id] citations).
   For each claim decide if it is directly supported by the EVIDENCE. Paraphrases are fine;
   added facts, changed numbers, or advice not in the evidence are NOT supported.
2. Answer relevance (1-5): 5 = directly and completely answers the question; 4 = answers with
   minor gaps; 3 = partially answers; 2 = mostly off-target; 1 = does not address the question.
3. Context relevance: for each evidence passage (by index) say if it is useful for answering.
Judge only what is written. Be strict and consistent."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        },
        "answer_relevance": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "context_relevance": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"index": {"type": "integer"}, "relevant": {"type": "boolean"}},
                "required": ["index", "relevant"],
                "additionalProperties": False,
            },
        },
        "rationale": {"type": "string"},
    },
    "required": ["claims", "answer_relevance", "context_relevance", "rationale"],
    "additionalProperties": False,
}


class ClaudeJudge:
    def __init__(self, client: ClaudeClient) -> None:
        self.client = client

    def judge(self, question: str, evidence: list[str], answer: str) -> dict:
        ev = "\n".join(f"[{i}] {t}" for i, t in enumerate(evidence))
        user = f"QUESTION:\n{question}\n\nEVIDENCE:\n{ev}\n\nANSWER:\n{answer}"
        raw = self.client.complete_json(JUDGE_SYSTEM, user, JUDGE_SCHEMA)
        claims = raw.get("claims", [])
        ctx = raw.get("context_relevance", [])
        return {
            "faithfulness": round(sum(c["supported"] for c in claims) / len(claims), 4) if claims else None,
            "answer_relevance": round((raw.get("answer_relevance", 1) - 1) / 4, 4),
            "context_relevance": round(sum(c["relevant"] for c in ctx) / len(ctx), 4) if ctx else None,
            "claims": claims,
            "rationale": raw.get("rationale", ""),
        }
