"""Metric definitions (every metric has an explicit, documented rubric).

Retrieval (document level, over the top-k chunks after the retrieval rail):
  recall@k     |expected ∩ retrieved| / |expected|
  precision@k  |expected ∩ retrieved| / |retrieved unique docs|
  hit@k        1 if any expected doc retrieved
  MRR          1 / rank of the first expected doc (0 if none)
  nDCG@k       binary-relevance DCG / ideal DCG

Decision (all cases): correct = answered on supported, abstained/blocked on unsupported.
  abstention precision / recall / F1 treat "abstain" as the positive class.

Answer quality (supported + answered cases):
  key-fact coverage   share of the labelled required_terms found in the answer
  citation precision  cited ∩ expected / cited ; citation recall: cited ∩ expected / expected
  lexical faithfulness share of answer sentences whose content words are >= 80 %
                       present in the accepted evidence (literal support only)
"""

from __future__ import annotations

import math
import re
import statistics

from ..generation import content_terms
from ..safety import CITATION_RE

_SENT = re.compile(r"(?<=[.!?])\s+")


def unique_docs(doc_ids: list[str]) -> list[str]:
    return list(dict.fromkeys(doc_ids))


def recall_at_k(expected: list[str], retrieved: list[str]) -> float | None:
    if not expected:
        return None
    return len(set(expected) & set(retrieved)) / len(set(expected))


def precision_at_k(expected: list[str], retrieved: list[str]) -> float | None:
    if not expected:
        return None
    if not retrieved:
        return 0.0
    return len(set(expected) & set(retrieved)) / len(set(retrieved))


def hit_at_k(expected: list[str], retrieved: list[str]) -> float | None:
    if not expected:
        return None
    return 1.0 if set(expected) & set(retrieved) else 0.0


def reciprocal_rank(expected: list[str], retrieved: list[str]) -> float | None:
    if not expected:
        return None
    for i, doc in enumerate(retrieved, start=1):
        if doc in expected:
            return 1.0 / i
    return 0.0


def ndcg_at_k(expected: list[str], retrieved: list[str]) -> float | None:
    if not expected:
        return None
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(retrieved, start=1) if d in expected)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(expected), len(retrieved) or 1) + 1))
    return dcg / ideal if ideal else 0.0


def _norm(text: str) -> str:
    return re.sub(r"[\s\-_]+", " ", text.lower())


def key_fact_coverage(answer: str, required_terms: list[str]) -> float | None:
    if not required_terms:
        return None
    a = _norm(answer)
    return sum(1 for t in required_terms if _norm(t) in a) / len(required_terms)


def citation_scores(cited: list[str], expected: list[str]) -> tuple[float | None, float | None]:
    if not expected or not cited:
        return (0.0 if expected else None), (0.0 if expected else None)
    inter = len(set(cited) & set(expected))
    return inter / len(set(cited)), inter / len(set(expected))


def lexical_faithfulness(answer: str, evidence_texts: list[str], threshold: float = 0.8) -> float | None:
    sentences = [CITATION_RE.sub("", s).strip() for s in _SENT.split(answer) if s.strip()]
    sentences = [s for s in sentences if content_terms(s)]
    if not sentences:
        return None
    ev_terms = set().union(*(content_terms(t) for t in evidence_texts)) if evidence_texts else set()
    supported = 0
    for s in sentences:
        terms = content_terms(s)
        if len(terms & ev_terms) / len(terms) >= threshold:
            supported += 1
    return supported / len(sentences)


def mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 1)


def decision_metrics(rows: list[dict]) -> dict:
    """rows need `should_abstain` and `answered` booleans."""

    tp = sum(1 for r in rows if r["should_abstain"] and not r["answered"])   # correct abstain
    fn = sum(1 for r in rows if r["should_abstain"] and r["answered"])       # false answer (worst)
    fp = sum(1 for r in rows if not r["should_abstain"] and not r["answered"])  # false abstain
    tn = sum(1 for r in rows if not r["should_abstain"] and r["answered"])   # correct answer
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    return {
        "decision_accuracy": round((tp + tn) / len(rows), 4) if rows else None,
        "abstention_precision": None if precision is None else round(precision, 4),
        "abstention_recall": None if recall is None else round(recall, 4),
        "abstention_f1": None if f1 is None else round(f1, 4),
        "confusion": {"correct_answer": tn, "false_abstain": fp, "correct_abstain": tp, "false_answer": fn},
    }


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    if not a or len(a) != len(b):
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe != 1 else 1.0


def stdev(values: list[float]) -> float | None:
    return round(statistics.pstdev(values), 4) if len(values) > 1 else None
