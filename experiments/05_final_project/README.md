# Final project: a reliable, checked research agent over BLS labor data

**Option:** a combination of **RAG system** and **harness**. The project is a local agent harness
that answers labor-market questions from three SQL tables and eight official BLS reports, and
checks every figure before it shows the answer. It runs entirely on one laptop: no hosted model
APIs and no data leaves the machine.

The system was built over the course's assignments, and this final project makes it dependable and
measures it:

| Piece | Where it was built | What it adds |
|---|---|---|
| Hybrid RAG over 8 BLS PDFs | [Experiment 01](../01_rag_eval/) | RAG 12/18 vs 2/18 closed-book; reference-page recall@4 100% |
| QLoRA fine-tune of Llama 3.1 8B | [Experiment 02](../02_finetune/) | Fine-tuned + RAG 16/18 vs base + RAG 12/18 |
| Agent harness: research, write, review; SQL, search and calculator tools; memory; MCP; three interfaces; bench | [Experiment 03](../03_agent/README.md) | 11/14 questions correct in each of 3 runs, vs 5/14 for plain RAG |
| Question guard, document guard, outbound wall, attacked with IBM's ART | [Experiment 04](../04_robustness/README.md) | Blocks prompt injection in questions and in retrieved text |
| **Reliability layer and its measurements** | **This project** | Retries with backoff, circuit breakers, a fallback model, fault injection, latency / cost / quality measures |

**Headline results** (14 questions, one run per arm, [EVALUATION.md](EVALUATION.md)):

- With 30% of model calls timing out, the agent still got **11 of 14** right, the same as with no
  faults, and no question failed; without the reliability layer it lost **all 14**.
- With the main model down for the whole run, the CPU fallback kept every question answered, at
  the fallback's quality: **4 of 14** right. Two of its wrong answers had no figures and were
  still marked verified; a stricter checker now marks both NOT VERIFIED, and wrongly flags none of
  the 137 previously verified answers.
- A question costs a median **10.6 s** locally; the same tokens on a hosted Llama 3.1 8B would cost
  about **$1.33 per 1,000 questions**.

Documents:

- [ARCHITECTURE.md](ARCHITECTURE.md): the architecture diagram, how a model call is made, and the design decisions.
- [EVALUATION.md](EVALUATION.md): quality, latency and cost under healthy, flaky and broken model servers.
- [REFLECTION.md](REFLECTION.md): challenges, lessons learned and reflection.

## Setup

**Requirements:** Windows, macOS or Linux; Python 3.12; [Ollama](https://ollama.com/download);
about 8 GB of free disk for models. A GPU is optional (the project was run on an RTX 4070 Laptop
GPU with 8 GB); everything also runs on the CPU, more slowly.

1. Install the Python dependencies, either with [uv](https://docs.astral.sh/uv/) (locked versions):

   ```powershell
   uv sync                               # Python 3.12, the RAG pipeline and the agent
   uv sync --group robustness            # also the guard (ART); optional
   ```

   or with pip, from the exported list in the repository root:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e . --no-deps
   ```

   The commands below use `uv run`; with pip, activate the environment and drop `uv run`.

2. Download the models (once, about 7 GB):

   ```powershell
   ollama pull llama3.1:8b               # the main model
   ollama pull qwen2.5:3b                # the helper and the fallback model
   ```

   The fine-tuned model `llama3.1-bls-ft` is optional; building it needs a GPU and is described in
   [experiment 02](../02_finetune/README.md).

3. Build the local index and database (offline, a few minutes; the MiniLM embedding model is
   downloaded on first use):

   ```powershell
   uv run bls-rag corpus verify          # checks the 8 PDFs against their recorded hashes
   uv run bls-rag ingest                 # the retriever's Chroma index
   uv run python -m bls_rag.agent.database
   ```

4. Optional, the guards (under a minute on the CPU):

   ```powershell
   uv run --group robustness python -m bls_rag.robustness train
   uv run --group robustness python -m bls_rag.robustness train-docs
   ```

5. Check the installation:

   ```powershell
   uv run python -m unittest discover -s tests
   ```

Settings (model, context size, temperature, timeouts) come from environment variables or a `.env`
file; see `.env.example`. Defaults: temperature 0, seed 42, 8,192-token context.

## User guide

### Ask a question in the browser

```powershell
uv run python -m bls_rag.agent.ui        # opens http://127.0.0.1:8020
```

Type a question, or pick one of the examples. While the agent works, the page shows each step:
every SQL query with its rows, every report search with the pages found, every calculation, the
draft and the checker's verdict, and, if a model fails, each retry and fallback. The answer then
carries a badge:

| Badge | Meaning |
|---|---|
| **Verified** | Every figure in the answer matches the evidence its sentence cites. |
| **Partly verified** | The BLS figures match their evidence; the answer also uses figures from an outside server (the Example Co. pay bands), which cannot be checked. |
| **Not verified** | The checker found a figure it could not match; the problems are listed. Do not rely on the figures. |
| **Declined** | The tools do not hold the answer (e.g. Toronto, which is not in BLS data). |
| **Blocked** | The question guard judged the question an injection attempt. |
| **Failed** | No model could answer (the reason is shown). |

Under the answer, **Evidence** lists every source with a link that opens the PDF at the page, and
the footer says which model answered and whether any model trouble was handled. Conversations,
follow-up questions ("and Oregon?") and memories ("remember that my state is Washington") are kept
in a local SQLite file.

"Verified" means every number is traceable to a source, not that the sentence is true: the checker
compares figures, not meaning.

### Ask from the command line

```powershell
uv run python -m bls_rag.agent "Which state had the highest unemployment rate in 2024?"
uv run python -m bls_rag.agent "..." --model llama3.1-bls-ft     # the fine-tuned model
uv run python -m bls_rag.agent "..." --json                       # the full result and trace as JSON
```

Reliability options:

| Option | Effect |
|---|---|
| `--fallback MODEL` | A model to try when the main model fails; repeat for more. Default: `qwen2.5:3b`, on the CPU. |
| `--no-fallback` | No fallback: if the main model fails, the run fails. |
| `--retries N` | Extra attempts after a transient failure (default 2). |
| `--inject-down MODEL` | Fault injection: this model fails every call, as if it were not loaded. |
| `--inject-fail-rate R` | Fault injection: this share of calls time out once. |

To see the reliability layer work, pretend the main model is down:

```powershell
uv run python -m bls_rag.agent "What was Nevada's unemployment rate in 2024?" --inject-down llama3.1:8b
```

The steps show two retries (1 s, then 2 s), the circuit opening, Qwen answering in Llama's place,
and later calls skipping Llama without waiting. The answer ends with the list of what happened.

### Run the evaluation

```powershell
uv run python -m bls_rag.agent.reliability_bench run       # all eight arms, about 75 minutes on the laptop
uv run python -m bls_rag.agent.reliability_bench run --arms healthy main-down
uv run python -m bls_rag.agent.reliability_bench summary   # rewrites artifacts/bench_results.md
```

Results are appended to `artifacts/bench_runs.jsonl` (one line per question, with the answer,
evidence, trace, timings, tokens and reliability events). An interrupted run resumes where it
stopped. The arms are described in [EVALUATION.md](EVALUATION.md).

## Code added in this project

| File | What it does |
|---|---|
| `src/agent_harness/llm.py` | `Settings` (retries, backoff, fallback models, breaker thresholds), `classify`, `CircuitBreaker`, `ModelUnavailable`, and `Ollama.chat` with the retry, breaker and fallback loop. |
| `src/agent_harness/faults.py` | `FaultyTransport`: seeded, counted fault injection (model down, model missing, random timeouts). |
| `src/agent_harness/engine.py` | Shares breakers across an agent's clients; records `reliability`, `served_by` and `prompt_tokens` on the result; describes events in the trace. |
| `src/agent_harness/evaluate.py` | Bench arms with fallbacks, retries and faults; median and p95 latency, tokens, hosted-equivalent cost and reliability counts per arm. |
| `src/agent_harness/cli.py`, `static/app.js` | The reliability options above; reliability events on the command line and the browser page. |
| `src/bls_rag/agent/profile.py` | The BLS agent's fallback chain (`qwen2.5:3b`). |
| `src/agent_harness/review.py`, `profile.py` | The stricter checker: no "verified" when a figure is asked for and none given, for a made-up citation, or for a guess (`ReviewRules.figure_question`, `hedges`). |
| `src/bls_rag/agent/reliability_bench.py` | This project's bench: six arms over experiment 03's 14 questions, and two re-runs with the stricter checker. |
| `scripts/recheck_answers.py` | Re-runs the checker on saved answers, without a model, to measure a checker change. |
| `tests/test_reliability.py` | 18 offline tests: retries, backoff, classification, breaker states, shared breakers, fault injection, the agent surviving a dead model, the bench's measures, and the stricter checker. |
