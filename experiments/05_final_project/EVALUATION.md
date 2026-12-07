# Evaluation: quality, latency and cost under model failure

## Method

- **Questions:** the 14 fixed questions from experiment 03 (`experiments/03_agent/questions.json`),
  each with the figures or words a correct answer must contain, written and checked against the
  PDFs before any run. 2 lookups, 2 rankings, 1 count, 4 calculations, 2 that need the reports, 1
  that needs both, and 2 the corpus cannot answer (a correct answer declines).
- **Scoring:** automatic and unchanged from experiment 03. **Correct** means every required figure
  or word is present, nothing forbidden is, and the answer does not open by declining.
- **Arms:** six configurations of the same agent (below). Faults are injected between the agent
  and Ollama by `agent_harness/faults.py`, seeded, so every run sees the same faults. The models,
  tools, guards and checker are all real.
- **Settings:** temperature 0, seed 42, 8,192-token context, one run per arm, on one laptop (RTX
  4070 Laptop GPU, 8 GB). Llama runs on the GPU; the Qwen fallback runs on the CPU.
- **Measures per arm:** correct answers; how many answers the checker verified and how many of
  those were correct; failed runs; median and 95th-percentile seconds per question; input and
  output tokens; a hosted-equivalent cost; injected faults; and every retry, open circuit and
  fallback.
- **Cost:** local inference costs nothing per token. To compare, the measured tokens are priced at
  **$0.18 per million** (input and output), the rate listed for Together AI's Llama 3.1 8B Instruct
  Turbo by third-party price aggregators in 2026. That rate was not confirmed on Together's own
  page and should be treated as approximate.

| Arm | Main model | Fallback | Retries | Faults injected |
|---|---|---|---|---|
| healthy | llama3.1:8b | qwen2.5:3b | 2 | none |
| finetuned | llama3.1-bls-ft (experiment 02) | qwen2.5:3b | 2 | none |
| flaky | llama3.1:8b | qwen2.5:3b | 2 | 30% of calls time out once (seed 1) |
| flaky-unprotected | llama3.1:8b | none | 0 | the same 30% |
| main-down | llama3.1:8b | qwen2.5:3b | 2 | Llama refuses every call |
| main-down-unprotected | llama3.1:8b | none | 2 | Llama refuses every call |

Run it with `python -m bls_rag.agent.reliability_bench run`; every answer, trace, timing and event
is in [artifacts/bench_runs.jsonl](artifacts/bench_runs.jsonl), and the table below is
[artifacts/bench_results.md](artifacts/bench_results.md).

## Results

| Arm | Correct | Verified: correct / total | Failed | Median s | p95 s | Tokens in / out per question | Hosted $ per 1,000 questions | Faults | Retries (recovered) | Circuit opened | Calls answered by |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **healthy** | **11 / 14** | 7 / 7 | 0 | 10.6 | 42.2 | 7,129 / 275 | 1.33 | none | 0 | 0 | Llama 83 |
| finetuned | 10 / 14 | 4 / 4 | 0 | 14.1 | 28.1 | 6,866 / 258 | 1.28 | none | 0 | 0 | fine-tuned 77 |
| **flaky** | **11 / 14** | 8 / 8 | **0** | 15.1 | 66.6 | 7,158 / 283 | 1.34 | 29 timeouts | 28 (20) | 1 | Llama 81, Qwen 2 |
| flaky-unprotected | 0 / 14 | 0 / 0 | **14** | 2.8 | 28.8 | 1,499 / 109 | 0.29 | 14 timeouts | 0 | 1 | Llama 19 |
| **main-down** | **4 / 14** | **2 / 4** | 0 | 19.5 | 52.9 | 5,152 / 167 | 0.96 | 11 refusals | 2 (0) | 9 | Qwen 60 |
| main-down-unprotected | 0 / 14 | 0 / 0 | **14** | 0.0 | 3.0 | 0 / 0 | 0 | 3 refusals | 2 (0) | 1 | none |

## What the numbers say

**Transient failures: the layer absorbs them completely.** With 30% of model calls timing out, the
protected agent got the same 11 of 14 right as the healthy one, with no failed questions: 29
injected timeouts, 28 retries, 20 calls recovered on a retry, and once, when Llama failed three
times in a row, the circuit opened and Qwen answered two calls (question A04, still verified and
correct). The cost was time: the median question took 15.1 s instead of 10.6 s (+4.5 s), and the
slowest 66.6 s, the question where Qwen stepped in on the CPU. Without the layer, the same faults
lost **every** question. A question makes about six model calls, so with 30% of calls failing,
at least one fails almost every time (1 − 0.7⁶ ≈ 88%, more for longer questions).

**The main model down: the agent keeps answering, at the fallback's quality.** With Llama refusing
every call and no fallback, every question failed, but quickly: the first spent 3 s on retries,
then the circuit was open and the other 13 failed in milliseconds instead of hanging. With the
fallback, Qwen answered every call and the agent got **4 of 14** right, the same score Qwen 2.5
3B got as the agent's main model in experiment 03 (4/14). The circuit breaker opened 9 times
(once, then again after each failed half-open trial every 30 s); 11 calls reached the dead model
in total, instead of three per model call. So the fallback restores *availability*, not
*quality*: most of Qwen's answers declined (9 of 14), the safe failure.

**Two wrong answers were marked verified, both from the fallback.** This is the most important
result. Qwen answered A04 with "the census division with the highest unemployment rate in 2024
was Nevada, with a rate of [Q1][area]", and A11 by guessing that "p" means a page number. Neither
contains a figure to check, and the checker verifies figures, not meaning, so both passed. The healthy,
flaky and fine-tuned arms had no wrong verified answers (19 of 19 verified answers were correct).
The checker's limit was documented in experiment 03; the fallback is where it starts to matter,
because a weaker model writes more answers without figures. The checker was then made
stricter; see [the stricter checker](#the-stricter-checker).

**The fine-tuned model is not a better agent.** As the main model it got 10 of 14, one fewer than
the base model, and the checker verified only 4 of its answers (all correct) against 7 for the
base model. Two of its habits from experiment 02 show up: it appended the refusal sentence after
a correct answer (A02, scored partial because the answer then "declines"), and it writes Sources
lines and notes the checker does not expect. It was trained to answer from retrieved pages, not
to call tools, so this is the expected outcome; its 16/18 in experiment 02 was in that setting.

**Cost.** Locally, every arm costs $0 per token; the laptop's power and the time are the cost. At a
hosted Llama 3.1 8B rate, the healthy agent's ~7,100 input and ~275 output tokens per question
come to about **$1.33 per 1,000 questions**. The agent is input-heavy: each model call resends the
schema, the rules and the evidence so far, about six times per question. Retries add little (the
flaky arm cost 1% more), because a failed call returns before any tokens are counted. Compared
with plain RAG (one call per question, experiment 01), the agent uses roughly six times the
calls and two to three times the time per question for 11/14 instead of 5/14 correct.

**Latency.** The healthy agent's median is 10.6 s; the slowest questions (about 42 s) search the
reports, where long pages go into the context. Retries add seconds; a fallback to the CPU adds
tens of seconds per call.

## The stricter checker

After the bench, three rules were added to the checker (`agent_harness/review.py`), all generic
and configurable in `ReviewRules`. An answer is not verified when:

1. the question asks for a figure ("how many", "what was it", "what was the rate") and the answer
   gives none;
2. it cites something that is not an evidence id, such as `[area]`;
3. it says it is guessing or going beyond its evidence ("likely refers", "based on common
   practice", "without seeing").

**On every saved answer.** `scripts/recheck_answers.py` re-runs the checker on saved answers
without calling a model. Of the 137 answers the old checker verified (this bench, experiment 03's
bench and its earlier runs), the new rules flag **4, and all 4 were scored wrong or partial**:
this bench's A04 and A11 from the fallback, and two earlier Qwen answers (A02 with `[area]` and
`[unemployment_rate_2024]` as citations, A11 with "likely refers"). **No answer scored correct
lost its verification.**

**Live, re-running two arms** with the same configuration (`healthy-strict`, `main-down-strict`):

| Arm | Correct | Verified: correct / total | Median s | p95 s | Hosted $ per 1,000 |
|---|---|---|---|---|---|
| healthy | 11 / 14 | 7 / 7 | 10.6 | 42.2 | 1.33 |
| healthy-strict | 11 / 14 | 7 / 7 | 14.4 | 44.9 | 1.29 |
| main-down | 4 / 14 | 2 / 4 | 19.5 | 52.9 | 0.96 |
| **main-down-strict** | **4 / 14** | **2 / 2** | 20.1 | 95.4 | 1.04 |

With the main model down, Qwen again wrote the same two wrong answers. This time the checker
sent both back for revision, Qwen could not fix them, and both were shown **NOT VERIFIED** with the
problems listed. The revision cost time (A11 took 95 s instead of 53 s). With the healthy model,
nothing changed: the same 11 correct and the same 7 verified answers, all correct. The healthy
median moved from 10.6 s to 14.4 s with no new issues raised, which is run-to-run variation in
how long the model researches, not the checker.

## Limits of this evaluation

- **One run per arm, 14 questions.** A difference of one question is within run-to-run noise
  (experiment 03 saw single questions change between repeats). The large effects (0/14 vs 11/14
  under faults; 4/14 on the fallback) are far outside it; small ones (healthy 11 vs fine-tuned 10)
  are not.
- **Injected faults are cleaner than real ones.** An injected timeout fails instantly; a real one
  waits for the 180 s timeout first, so real retries would cost far more time than measured here.
- **The cost rate is approximate** and from aggregators; hosted prices change often.
- The test questions were used to tune the agent in experiment 03, so the absolute scores are not
  held-out. The comparisons between arms are fair, because every arm uses the same agent.
