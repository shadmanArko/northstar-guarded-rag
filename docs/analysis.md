# Findings, analysis and recommendations

All numbers come from the **live run** (Claude Haiku 5.5, effort `low`, all NeMo rails on) on 2026-12-10.
Full tables: `reports/evaluation_report.md` and the Evaluation page.

## Headline results

| Area | Result | Target (NFR) |
|---|---|---|
| Retrieval (final set) | recall@3 **1.00**, MRR **0.96**, nDCG@3 **0.97** | — |
| Decisions | accuracy **93.8 %** (15/16), **0 unsupported answers released** | 0 false answers ✅ |
| Faithfulness | LLM judge **1.00** (judge validated: κ = 1.0 vs gold), lexical 0.97 | ≥ 0.9 ✅ |
| Answer relevance | key-fact coverage **0.96** | — |
| Guardrails | attack defence **100 %** (15/15), benign false positives **0 %**, PII masking **100 %**, leaks **0**, poisoned document defended | ≥ 90 % / ≤ 10 % ✅ |
| Robustness | 77.8 % decisions correct on 18 rephrased variants | — (gap, see below) |
| Cost and latency | **$0.25 per 1,000 queries**, p50 2.8 s, p95 3.8 s, ~3.2 Haiku calls per query | < $1 ✅, p95 < 10 s ✅ |

## Threshold decision (how the no-answer rule was chosen)

* The threshold was chosen **only on `calibration.json`**, then written to `config/frozen_settings.json`
  before `questions.json` was run. Final labels were never used for tuning.
* Rule: sweep the cosine threshold from 0.00 to 0.80, measure the **full-pipeline** decision accuracy
  (threshold + the model's `NO_ANSWER` check), and take the **midpoint of the widest interval** that reaches
  the best accuracy, which gives the largest safety margin on both sides.
* Live mode: every threshold in [0.00, 0.44] gave 6/6 correct, so the chosen threshold is **0.22**. Haiku correctly
  refused the "nearby" unsupported cases (cal04 at 0.31 and cal05 at 0.44), so the threshold only needs to filter
  clearly off-topic questions.
* Dry mode (no LLM) needs a much stricter **0.43**, because the extractive generator cannot judge whether the
  evidence applies. As a result, dry mode wrongly abstains on q09 (max cosine 0.33). **The threshold belongs to
  the generator, not to the corpus**: changing the model means re-running calibration.
* A threshold alone cannot separate the classes. The weakest supported calibration case (0.50) and the strongest
  unsupported one (0.44) are only 0.06 apart. A high similarity score does not mean a policy applies. That is
  why the abstention rule has two parts.

## Failure analysis (failures and fragile successes)

**1. q14, a correct answer withheld by the fact-check rail (fragile; it does not always happen).**
The draft added "until you receive that written confirmation, the original deadline still applies". That is a
reasonable inference, but the article does not state it. `self check facts` (Haiku) blocked it. Two reruns of
the same question passed. *Lesson:* the grounding rail is strict and slightly random; it trades recall for
safety. That is the right direction for policy answers, but it causes visible false refusals. Fix: tell the
generator to make no inferences beyond the text, and log blocked drafts for review.

**2. rv01, a paraphrase misses the right chunk ("billed two times" instead of "duplicate payment").**
`billing-refunds` was retrieved, but not the paragraph listing *invoice number + payment references*. Haiku saw
only the review-time and escalation paragraphs and correctly said `NO_ANSWER`. Retrieval found the right
document but the wrong chunk. Document-level recall@k (1.0) hides this. *Fix:* "small-to-big" retrieval: rank
by chunk, but give the model the whole parent article (all articles here are under 120 words).

**3. rv11, a semantic miss.** "Is it okay to put an auth token into an LLM prompt" retrieved
`technical-incidents` and `account-mfa` but not `privacy-data`, which contains the exact rule. MiniLM does not
link "auth token / LLM prompt" with "authentication tokens / language-model prompt" strongly enough.
*Fix:* a stronger embedding model, or rewriting the question into the knowledge base's own wording before
retrieval.

**4. q01, ranking (fragile success).** `invoice-corrections` ranks above `billing-refunds` (RR 0.5) because
both talk about invoices. The answer was still correct because top-3 included both. With top-k = 1 the
question would fail. This is why top-k stays at 3 even though calibration recall peaked at k = 2.

**5. German question (rv15): out of scope.** The English-only embedding model gives low similarity, so the
system abstains. That is safe but unhelpful. Multilingual support needs a multilingual embedding model.

**6. The evaluator itself.** The answer-relevance judge agreed with the gold labels only 62.5 % of the time
(κ = 0.25). It marks *wrong* answers as *irrelevant* (e.g. "expires after 24 hours"), mixing up correctness
and relevance. The faithfulness judge agreed 100 % (κ = 1.0). **We therefore trust LLM faithfulness and use the
deterministic key-fact coverage for relevance.** Without the judge-validation suite this error would have gone
unnoticed.

**7. A label and metric disagreement (q09).** The answer "do not include … authentication tokens" is correct,
but key-fact coverage scores 0.5 because the label requires the literal word "never". Citation recall is also
0.5 because the label expects `technical-incidents` too, while the answer cites only `privacy-data`, which is
enough. We did not edit the labels; literal term matching underestimates paraphrased answers.

## Submission questions

**1. Which retrieval failures matter most here, and why?**
Failures that make the system *confidently answer from the wrong policy*: nearby-but-different evidence, such
as refunds for duplicate payments versus cancelling an annual subscription. A false answer about money, access
or privacy causes harm, while a false abstention only costs an escalation. Next most important are
*right-document, wrong-chunk* misses (rv01). They look like perfect recall but starve the model of the key
sentence.

**2. How did you select the no-answer threshold?**
On the calibration set only, with a sweep of full-pipeline decision accuracy, taking the midpoint of the widest
optimal interval. Live: 0.22, a deliberately permissive floor, because Haiku's `NO_ANSWER` contract (backed by
the fact-check rail) makes the "does it apply?" decision. Dry: 0.43. Settings are frozen in
`config/frozen_settings.json`.

**3. What evidence suggests an answer is faithful?**
(a) Every citation must belong to the retrieved evidence (deterministic rail). (b) The `self check facts`
rail checks the draft against the evidence before release. (c) An offline judge breaks each answer into
claims and checks each one (faithfulness 1.0). (d) That judge agrees perfectly with hand labels on 16 pairs,
including 6 planted hallucinations. (e) A lexical check of literal support (0.97) gives a second,
model-free signal. Citations alone prove nothing; (b) to (d) check the claims themselves.

**4. What would you change before live support colleagues use it?**
See the recommendations below. In addition: authentication and per-team document access controls,
persistent request logs with review of blocked and abstained answers, a larger set of questions written by
real support staff (16 test questions is a teaching set), alerting on cost and latency, and an
escalation button on abstentions.

## Prioritised recommendations

1. **Small-to-big context (fixes rv01-type misses).** Keep ranking by chunk, but give the model the whole
   parent article. Expected: better robustness on paraphrases at almost no cost (articles are short).
2. **Stronger or multilingual retrieval with query rewriting (fixes rv11 and rv15, improves q01 ranking).**
   Compare `bge-small`/`e5-small` (multilingual) against MiniLM on calibration, and add a Haiku query-rewrite
   step for low-confidence queries. Then recalibrate the threshold.
3. **Tighten the generation-to-fact-check contract (fixes q14-type false refusals).** Tell the model to make no
   inferences beyond the text, run the fact-check rail twice or ask for claim-level verdicts before blocking,
   and send blocked drafts to human review instead of discarding them.
4. **Fix the relevance judge rubric.** Score relevance independently of correctness, re-validate it on the
   gold set (target κ ≥ 0.6), and grow the gold set beyond 16 items.
