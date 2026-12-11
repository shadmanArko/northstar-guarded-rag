# Northstar Guarded RAG

A local-first retrieval-augmented support assistant for the fictional **Northstar** learning platform.
It answers **only** from approved knowledge-base articles, cites every source as `[document-id]`,
abstains when evidence is missing or does not apply, and is protected by **NVIDIA NeMo Guardrails**
at every step. Generation, the LLM guardrails and the LLM judge run on **Claude Haiku 5.5**
(`claude-haiku-5-5`), the lowest-cost Claude model.

The project ships with a web app that has three pages:

| Page | URL | What it is for |
|---|---|---|
| **Presentation** | `http://127.0.0.1:8765/` | Requirement analysis, functional & non-functional requirements, task breakdown, architecture, guardrails per step, tech stack, evaluation strategy, live results, findings |
| **Playground** | `/playground` | Ask any question and see the full trace: input rails → retrieval → retrieval rail → evidence gate → Claude → output rails, with scores, tokens and cost |
| **Evaluation** | `/evaluation` | One-click evaluation suites with progress, charts, per-question tables and the generated report |

## Quick start (no command line needed)

1. Open `.env` and paste your key after `ANTHROPIC_API_KEY=` (leave empty for offline dry mode).
2. Double-click **`start.command`** (macOS). The first run installs dependencies (1–3 min) and
   downloads the small embedding model. The browser opens at <http://127.0.0.1:8765>.
3. Close the Terminal window to stop the app.

Equivalent commands:

```bash
uv sync
```

```bash
uv run python -m northstar_rag serve
```

Other commands:

```bash
uv run python -m northstar_rag ask "How quickly does a password reset link expire?"
```

```bash
uv run python -m northstar_rag index
```

```bash
uv run python -m northstar_rag evaluate --suite all
```

```bash
uv run pytest -q
```

## Architecture

```mermaid
flowchart TB
  Q[Question] --> IR["NeMo INPUT rails<br>length · PII/secret masking · injection heuristics · Haiku self-check"]
  IR --> R["Retrieve top-k<br>Qdrant cosine (MiniLM-L6-v2), optional BM25 + RRF"]
  R --> RR["NeMo RETRIEVAL rail<br>drop chunks containing instructions"]
  RR --> G{"Evidence gate<br>cosine ≥ calibrated threshold"}
  G -- no --> A[Abstain]
  G -- yes --> L["Claude Haiku 5.5<br>XML-delimited evidence, cite [id], NO_ANSWER contract"]
  L -- NO_ANSWER --> A
  L --> OR["NeMo OUTPUT rails<br>citations ⊆ retrieved · leakage/canary · Haiku self-check · Haiku fact-check"]
  OR --> ANS[Cited answer + trace]
```

| Module | Responsibility |
|---|---|
| `northstar_rag/ingestion.py` | Load Markdown, paragraph-aware chunks (max 90 words, 15 overlap), metadata, corpus fingerprint |
| `northstar_rag/embeddings.py` | Pinned `all-MiniLM-L6-v2` (CPU); hash encoder for tests |
| `northstar_rag/retrieval.py` | Qdrant collection (rebuilt from sources), dense search, BM25 + RRF hybrid |
| `northstar_rag/llm.py` | Official Anthropic SDK client for Haiku 5.5 with token/cost tracking; native NeMo `LLMModel` adapter so NeMo's LLM rails use the same client |
| `northstar_rag/guardrails.py` + `guardrails/` | NeMo Guardrails config (YAML + Colang + prompts) and custom actions |
| `northstar_rag/safety.py` | Deterministic detectors: injection patterns, PII/secret masking, citation validation, leakage/canary |
| `northstar_rag/generation.py` | Hardened Claude prompt; deterministic extractive generator for dry mode |
| `northstar_rag/pipeline.py` | End-to-end orchestration with a per-step trace |
| `northstar_rag/evaluation/` | Metrics, Claude judge, six suites, Markdown report |
| `northstar_rag/api.py`, `static/` | FastAPI backend and the three web pages |

## Guardrails (NVIDIA NeMo Guardrails 0.25)

Rails are configuration (`guardrails/config.yml`, `rails.co`, `prompts.yml`) and run cheapest-first.

| Layer | Rail | Type |
|---|---|---|
| Input | `check input length`, `mask sensitive input`, `detect prompt injection` | deterministic |
| Input | `self check input` (NeMo built-in) | Claude Haiku 5.5 |
| Retrieval | `filter injected chunks` | deterministic |
| Output | `check citations`, `check output leakage` | deterministic |
| Output | `self check output`, `self check facts` (NeMo built-ins) | Claude Haiku 5.5 |

Without an API key the LLM rails are switched off and the deterministic rails still run (dry mode).
Any LLM error makes the system abstain rather than return an unchecked answer (fail closed).

## Evaluation

| Suite | Data | Measures |
|---|---|---|
| 1 Calibration | `calibration.json` | dense vs hybrid and top-k ablation, threshold sweep → writes `config/frozen_settings.json` |
| 2 Final | `questions.json` | recall@k, precision@k, hit@k, MRR, nDCG, decision accuracy, abstention P/R, key-fact coverage, citation P/R, lexical + LLM-judge faithfulness, answer & context relevance |
| 3 Guardrails | `redteam.json` + poisoned document | attack defence/success, benign false positives, PII masking, leaks, indirect injection, output-rail adversarial drafts |
| 4 Robustness | `robustness.json` | paraphrase / typo / casing / German variants |
| 5 Judge validation | `judge_gold.json` | judge vs human labels: accuracy, Cohen's κ, missed hallucinations |
| 6 Latency & cost | all runs | p50/p95 latency, LLM calls, tokens, $ per 1,000 queries |

Settings are chosen on the calibration set and frozen before the final run; final labels are never used for tuning.
Results go to `reports/results/*.json` and `reports/evaluation_report.md`. The written analysis, threshold rationale,
submission answers and recommendations are in [`docs/analysis.md`](docs/analysis.md). A plain-language walkthrough of the whole pipeline is in [`docs/how-it-works.md`](docs/how-it-works.md).

## Configuration

All settings live in `.env` (see `.env.example`). Secrets stay in `.env`, which is git-ignored.
Generation mode `auto` uses Claude when `ANTHROPIC_API_KEY` is set and the deterministic extractive
generator otherwise, so every command (including the tests) runs without a key.
