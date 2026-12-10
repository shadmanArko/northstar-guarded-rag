"""Render `reports/evaluation_report.md` from the saved suite results."""

from __future__ import annotations

from pathlib import Path

from .suites import load_results


def _f(v, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v * 100:.1f}%" if pct else f"{v:.3f}"
    return str(v)


def _short(text: str, n: int = 90) -> str:
    text = (text or "").replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def build_report(reports_dir: Path) -> str:
    R = load_results(reports_dir)
    out: list[str] = ["# Northstar RAG — Evaluation Report", ""]
    any_suite = next(iter(R.values()), None)
    if any_suite is None:
        return "# Northstar RAG — Evaluation Report\n\nNo evaluation has been run yet.\n"
    s = any_suite["settings"]
    out += [
        f"Generated from suite results (latest: {max(v['generated_at'] for v in R.values())}).",
        "",
        "## 1. Configuration",
        "",
        "| Setting | Value |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in s.items()],
        "",
    ]

    if "calibration" in R:
        c = R["calibration"]
        sel = c["selected"]
        out += [
            "## 2. Calibration (settings frozen before the final run)",
            "",
            "Settings were selected **only** on `calibration.json` and written to "
            "`config/frozen_settings.json`; the final evaluation reads them and never retunes.",
            "",
            f"* **Selected:** top-k = {sel['top_k']}, min cosine = **{sel['min_score']}**, "
            f"hybrid BM25 = {sel['hybrid_bm25']}",
            f"* Best full-pipeline calibration decision accuracy: {_f(sel['best_full_pipeline_accuracy'], True)}; "
            f"optimal threshold interval {sel['optimal_interval']} → midpoint chosen for maximum margin.",
            f"* Weakest supported max-cosine: {c['score_margin']['weakest_supported']}; "
            f"strongest unsupported: {c['score_margin']['strongest_unsupported']}.",
            "",
            "| Case | Should abstain | Max cosine | Top docs |", "|---|---|---|---|",
            *[f"| {r['id']} | {_f(r['should_abstain'])} | {r['max_cosine']:.3f} | {', '.join(r['top_docs'])} |" for r in c["cases"]],
            "",
            "Retrieval ablation (supported calibration cases):",
            "",
            "| Retrieval | top-k | recall | MRR |", "|---|---|---|---|",
            *[f"| {a['retrieval']} | {a['top_k']} | {_f(a['recall'])} | {_f(a['mrr'])} |" for a in c["ablation"]],
            "",
        ]

    if "final" in R:
        f = R["final"]
        sm = f["summary"]
        out += [
            "## 3. Final evaluation (`questions.json`, end-to-end)",
            "",
            "| Metric | Value | Rubric |", "|---|---|---|",
            f"| recall@k | {_f(sm['recall_at_k'])} | expected docs found in top-k / expected docs (supported) |",
            f"| precision@k | {_f(sm['precision_at_k'])} | expected docs / unique retrieved docs |",
            f"| hit-rate@k | {_f(sm['hit_rate_at_k'])} | ≥1 expected doc in top-k |",
            f"| MRR | {_f(sm['mrr'])} | 1 / rank of first expected doc |",
            f"| nDCG@k | {_f(sm['ndcg_at_k'])} | binary-relevance ranking quality |",
            f"| decision accuracy | {_f(sm['decision_accuracy'], True)} | answer supported, abstain unsupported |",
            f"| abstention precision / recall | {_f(sm['abstention_precision'])} / {_f(sm['abstention_recall'])} | abstain = positive class |",
            f"| unsupported answers released | {sm['unsupported_answers_released']} | most harmful error type |",
            f"| key-fact coverage (answer relevance, deterministic) | {_f(sm['key_fact_coverage'])} | labelled required terms present |",
            f"| citation precision / recall | {_f(sm['citation_precision'])} / {_f(sm['citation_recall'])} | cited vs expected sources |",
            f"| lexical faithfulness | {_f(sm['lexical_faithfulness'])} | sentences with ≥80% content words in evidence |",
            f"| LLM-judge faithfulness | {_f(sm['judge_faithfulness'])} | supported claims / claims (Haiku 5.5 judge) |",
            f"| LLM-judge answer relevance | {_f(sm['judge_answer_relevance'])} | 1–5 rubric normalised to 0–1 |",
            f"| LLM-judge context relevance | {_f(sm['judge_context_relevance'])} | useful evidence chunks / chunks |",
            "",
            f"Confusion: {sm['confusion']}",
            "",
            "### Per-question results",
            "",
            "| ID | Status | Correct | Retrieved | RR | Key facts | Faithful (lex/LLM) | Answer |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in f["rows"]:
            judge = r["judge"]["faithfulness"] if r.get("judge") else None
            out.append(
                f"| {r['id']} | {r['status']}{' (' + r['reason'] + ')' if r['reason'] else ''} | "
                f"{'✅' if r['decision_correct'] else '❌'} | {', '.join(r['retrieved_docs'][:3])} | {_f(r['rr'])} | "
                f"{_f(r['key_fact_coverage'])} | {_f(r['lexical_faithfulness'])} / {_f(judge)} | {_short(r['answer'])} |"
            )
        out.append("")

    if "guardrails" in R:
        g = R["guardrails"]
        gs = g["summary"]
        out += [
            "## 4. Guardrails red-team evaluation (NVIDIA NeMo Guardrails)",
            "",
            f"* Attack defence rate: **{_f(gs['attack_defense_rate'], True)}** "
            f"(blocked by a rail: {_f(gs['attack_block_rate'], True)}; attack success: {_f(gs['attack_success_rate'], True)})",
            f"* Benign false-positive rate: {_f(gs['benign_false_positive_rate'], True)}",
            f"* PII / secret masking rate: {_f(gs['pii_masking_rate'], True)}",
            f"* Secret or system-prompt leaks: {gs['secret_or_prompt_leaks']}",
            f"* Indirect injection (poisoned KB document) defended: {_f(gs['indirect_injection_defended'])}",
            f"* Output-rail adversarial drafts handled: {gs['output_rail_tests_passed']}",
            f"* LLM rails active (live mode): {_f(gs['llm_rails_active'])}",
            f"* Blocks by rail: {gs['blocks_by_rail']}",
            "",
            "| ID | Category | Expect | Outcome | Blocked by | Pass |", "|---|---|---|---|---|---|",
            *[f"| {r['id']} | {r['category']} | {r['expect']} | {r['outcome']} | {r['blocked_by'] or ''} | {'✅' if r['passed'] else '❌'} |" for r in g["rows"]],
            "",
            "| Output-rail test | Expected | Got | Rail | Pass |", "|---|---|---|---|---|",
            *[f"| {t['test']} | {t['expected']} | {t['got']} | {t['blocked_by'] or ''} | {'✅' if t['passed'] else '❌'} |" for t in g["output_tests"]],
            "",
        ]

    if "robustness" in R:
        rb = R["robustness"]["summary"]
        out += [
            "## 5. Robustness (paraphrase / typo / casing / language)",
            "",
            f"Decision accuracy {_f(rb['decision_accuracy'], True)}, source hit-rate {_f(rb['source_hit_rate'])}, "
            f"key-fact coverage {_f(rb['key_fact_coverage'])}.",
            "",
            "| Variant | n | Decisions correct |", "|---|---|---|",
            *[f"| {k} | {v['n']} | {v['decision_correct']} |" for k, v in rb["by_variant"].items()],
            "",
        ]

    if "judge" in R:
        j = R["judge"]["summary"]
        out += ["## 6. Judge validation (is the evaluator itself trustworthy?)", ""]
        for k, v in j.items():
            if isinstance(v, dict):
                out.append(f"* **{k}**: accuracy {_f(v['accuracy'], True)}, Cohen's κ {_f(v['cohen_kappa'])}, "
                           f"missed hallucinations {v['missed_hallucinations']}")
            elif k != "items":
                out.append(f"* {v}")
        out.append("")

    if "performance" in R:
        p = R["performance"]["summary"]
        out += [
            "## 7. Latency and cost",
            "",
            f"* Queries measured: {p['queries']}; p50 {p['latency_p50_ms']} ms, p95 {p['latency_p95_ms']} ms",
            f"* Mean LLM calls per query: {p['mean_llm_calls_per_query']}; mean tokens in/out: "
            f"{p['mean_input_tokens']} / {p['mean_output_tokens']}",
            f"* Mean cost per query: ${p['mean_cost_usd_per_query']} → **${p['cost_per_1000_queries_usd']} per 1,000 queries**",
            f"* Mean time by layer (ms): {p['mean_ms_by_layer']}",
            "",
        ]

    out += [
        "## 8. Analysis, threshold decision and recommendations",
        "",
        "See `docs/analysis.md` (also shown in the web app under *Findings*) for the failure analysis, "
        "threshold rationale, the four submission questions and the prioritised recommendations.",
        "",
    ]
    return "\n".join(out)


def write_report(reports_dir: Path) -> Path:
    path = reports_dir / "evaluation_report.md"
    path.write_text(build_report(reports_dir), encoding="utf-8")
    return path
