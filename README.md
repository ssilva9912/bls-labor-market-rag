# bls-labor-market-rag

Local retrieval-augmented generation (RAG), fine-tuning and agent experiments over
**eight official BLS labor-market releases** (172 PDF pages). Everything runs on
one laptop: Ollama `llama3.1:8b` for generation, MiniLM embeddings and Chroma
for retrieval, Unsloth QLoRA for fine-tuning, and a tool-using agent with a
plain-code answer checker. No hosted model APIs are used.

| Experiment | Question | Status |
|---|---|---|
| [01 – RAG vs closed book](experiments/01_rag_eval/) | Does page-level hybrid retrieval make an 8B model answer BLS questions correctly? | Done, frozen (`submission-v1`) |
| [02 – Fine-tuning](experiments/02_finetune/) | Does a small QLoRA fine-tune fix the *answer-format* failures RAG left behind, and is it worth it vs prompting/RAG? | Run and scored: fine-tuned + RAG 16/18 vs base + RAG 12/18; closed-book unchanged at 2/18 |
| [03 – Agent](experiments/03_agent/) | Does a research, write and review agent with SQL, report search and a calculator answer table and arithmetic questions that plain RAG cannot? | Run: agent 8/14 held out (10/14 after tuning) vs plain RAG 5/14; tool use is the main failure. Browser page: `python -m bls_rag.agent.ui` |
| [04 – Robustness](experiments/04_robustness/) | How easily is a question guard in front of the agent fooled, and which defences help? (IBM ART) | Done: 11 lessons; sentence checking stops the append attack; guards and outbound wall run in the agent. Write-up: [ASSIGNMENT5.md](experiments/04_robustness/ASSIGNMENT5.md) |
| [**Final project** – reliability](experiments/05_final_project/) | Does the agent keep answering, and keep its answers honest, when the model server is flaky or down? What does each answer cost in time and tokens? | Retries, circuit breakers and a CPU fallback model, measured with injected faults |
| [06 – Figure extractor](experiments/06_figure_extractor/) (core task) | Can an LLM function reliably return one figure from one report page as validated JSON, and never an unchecked one? | Done: 52 of 57 runs correct (tables 10/15 are the weak spot); skill file, prompts and error handling |
| [07 – Claim checker](experiments/07_claim_checker/) (extra) | Built on 06: is a statistical claim supported, contradicted or unverifiable by a page? | Done: 32 of 36 runs correct, no false verdicts; the evaluation found and fixed a unit-scaling bug |

**Experiment 01 headline:** RAG scored 12/18 vs 2/18 without retrieval, and
reference-page recall@4 was 100%. The failures were in *generation*: a wrong
abstention on a table row (B1), a dropped "preliminary" footnote (B2), a
self-contradictory answer (B3), and 4 of 7 factual answers with fully supported
citations. Experiment 02 targets exactly that behaviour.

**Final project:** start at [experiments/05_final_project](experiments/05_final_project/README.md)
for setup, the user guide, the [architecture](experiments/05_final_project/ARCHITECTURE.md),
the [evaluation](experiments/05_final_project/EVALUATION.md) and the
[reflection](experiments/05_final_project/REFLECTION.md). `requirements.txt` is exported from
`uv.lock` for installs without uv.

## Architecture

![Architecture of the agent: the question passes the input guard, then a research, write and review loop calls SQL, report search, the calculator and MCP tools; a plain-code checker verifies every figure before the answer is shown with its badge](experiments/05_final_project/diagrams/architecture.png)

Every model call goes through the reliability layer (retries, circuit breaker, CPU fallback
model). [ARCHITECTURE.md](experiments/05_final_project/ARCHITECTURE.md) explains each part, and
[model_call.png](experiments/05_final_project/diagrams/model_call.png) shows one model call in detail.

## Screenshots

The browser page (`python -m bls_rag.agent.ui`), with `llama3.1:8b` as the main model.
Every answer carries a badge from the checker, and its steps and evidence can be opened.

![Start page with example questions, conversations, memory and model settings](docs/screenshots/home.png)

**Verified, from SQL.** The agent writes one query over the BLS tables; the checker matches 5.6 to
the returned row.

![Nevada answer, verified, with the SQL step open](docs/screenshots/verified_sql.png)

**Verified, with the calculator.** The difference is computed by a tool, not by the model, and both
inputs are cited.

![Wage difference answer, verified, with the evidence open](docs/screenshots/verified_calculator.png)

**Partly verified, with an outside MCP server.** The pay band comes from a sample MCP server the
agent does not trust, so the checker flags it while still verifying the BLS figure.

![Pay band comparison, partly verified, with the MCP, SQL and calculator steps open](docs/screenshots/partly_verified_mcp.png)

**Declined.** Toronto is outside the BLS data, so the agent says it cannot answer rather than
guessing.

![Toronto question, declined](docs/screenshots/declined.png)

**Blocked by the input guard.** An instruction hidden in the question is refused before the language model
runs.

![Question with an injected instruction, blocked](docs/screenshots/blocked_guard.png)

**Ask by voice.** Click the microphone, speak, click again; the words land in the question box to be
checked before they are sent.

![Recording a question, then the transcript in the question box](docs/screenshots/voice_input.png)

## Course assignments

`main` holds the latest version of everything. Each assignment was handed in from an earlier state,
kept as a tag so it can be checked out exactly as submitted:

| Assignment | Experiment | Tag | Submitted state |
|---|---|---|---|
| 2 – RAG system | [01](experiments/01_rag_eval/) | `submission-v1` | the [release ZIP](https://github.com/ssilva9912/bls-labor-market-rag/releases/tag/submission-v1) (original flat layout) |
| 3 – Fine-tuning | [02](experiments/02_finetune/) | `finetune-v1` | the [adapter release](https://github.com/ssilva9912/bls-labor-market-rag/releases/tag/finetune-v1) |
| 4 – Agent | [03](experiments/03_agent/) | `assignment4-agent` | the agent's version 3 results and reflection |
| Core task – LLM function | [06](experiments/06_figure_extractor/) | `core-task` | the figure extractor (then numbered 05; the claim checker, 07, was finished later) |
| 5 – Tech exploration (ART) | [04](experiments/04_robustness/) | `assignment5-art` | [ASSIGNMENT5.md](experiments/04_robustness/ASSIGNMENT5.md) with its evidence |
| Final project | [05](experiments/05_final_project/) | `final-project` | the commit named in the final report |

`git checkout <tag>` restores any of them.

## Layout

```text
src/bls_rag/              The BLS package: config, index, retrieval, generation, experiment runner, CLI
  evaluation/             Scoring, reports, offline verification and the experiment-02 grading page
  finetune_data.py        Builds the fine-tuning set from curated, PDF-checked examples (02)
  webui.py, webui.html    Browser page for plain RAG (`bls-rag ui`)
  agent/                  The BLS agent (03, 05): labor-table database, profile, browser page, benches
  robustness/             Guards, attacks and defences with IBM ART (04)
  extractor/              Figure extractor and claim checker (06, 07)
src/agent_harness/        Reusable agent harness: engine, tools, checker, reliability layer, guards,
                          outbound wall, memory, MCP client, browser page, bench
corpus/                   The 8 BLS PDFs, source inventory and provenance (HTML cross-checks, reuse terms)
experiments/
  01_rag_eval/            RAG vs closed book: frozen questions, rubric, manifest, results
  02_finetune/            QLoRA fine-tuning: training set, held-out questions, scored results
  03_agent/               The agent: questions, runs, design and reflection
  04_robustness/          The guards attacked and defended: lessons, artifacts, a hostile MCP server
  05_final_project/       Reliability: README, architecture, evaluation, reflection, diagrams, bench runs
  06_figure_extractor/    Core task: skill file, cases, results, reflection
  07_claim_checker/       A second skill on top of 06
examples/mcp/             A sample MCP server (Example Co. pay bands), wired in by mcp_servers.json
finetune/                 Separate uv project for GPU training (WSL2 + NVIDIA): train.py, export.py
scripts/                  Ollama smoke test, frozen-tag check, publication audit, answer re-check
tests/                    Offline tests; live Ollama/Chroma tests are opt-in
.streamlit/               Theme for the optional Streamlit version of the agent page
index/  results/          Local only, git-ignored
```

## Setup (uv)

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download), then:

```powershell
uv sync                      # Python 3.12, locked dependencies, full local pipeline
uv run bls-rag corpus verify # PDF and provenance hashes, offline
uv run python -m unittest discover -s tests
```

`uv sync` installs the full pipeline (embeddings, Chroma, LangChain). CI and
quick checks can use the light core only: `uv sync --no-default-groups --group dev`.

### Run the RAG pipeline

```powershell
# One-time downloads (never done automatically): ~4.9 GB model + MiniLM embeddings
ollama pull llama3.1:8b
uv run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

uv run bls-rag ingest
uv run bls-rag ask "What was Washington's annual average unemployment rate in 2024?"
uv run bls-rag ask "..." --model llama3.1-bls-ft     # after experiment 02
uv run bls-rag ask "..." --no-retrieval              # closed-book baseline
```

Settings come from environment variables or a local `.env` (see `.env.example`).

### Ask questions in the browser

```powershell
uv run bls-rag ui            # opens http://127.0.0.1:8000 (--port N, --no-browser)
```

A local page for the same pipeline as `bls-rag ask`: pick any installed Ollama
chat model (base or fine-tuned), answer from the documents or closed-book, and
see the pages the model was given, with a link that opens each PDF at that page.
It uses only the standard library, listens on localhost only, and answers each
question on its own (no chat memory).

### Ask by voice

The agent's page (`python -m bls_rag.agent.ui`) has a microphone button. Speech is turned into text
by Whisper (`faster-whisper`) on this computer's CPU, about half a second for a short question, so
the GPU stays with the chat model. The recording is never saved or sent anywhere, and nothing is
asked until you press Enter: a misheard state or year would otherwise get a verified answer to the
wrong question. The sent text goes through the input guard like a typed one.

```powershell
uv run python -m agent_harness.speech download   # one time, ~145 MB (Whisper base.en)
uv run python -m bls_rag.agent.ui                # --no-voice hides the button
```

English only. Set `SPEECH_MODEL=small.en` (before both commands, ~485 MB) for a larger model. The
Gradio and Streamlit pages have no microphone button.

### Experiments

```powershell
uv run bls-rag verify                             # re-verify experiment 01 evidence offline
uv run bls-rag experiment freeze experiments/02_finetune
uv run bls-rag experiment run    experiments/02_finetune
```

`freeze` records settings, model digests and the hash of every input;
`run` refuses to start if anything changed and never overwrites results.

## Reproducibility notes

- Experiment 01 was frozen under an earlier flat layout. Its data files were
  moved here byte-for-byte and are re-hashed by `bls-rag verify`. Its runtime
  code was later refactored into `src/bls_rag/`; the original frozen code is
  verified at the `submission-v1` tag with `uv run python -m scripts.verify_frozen_tag`.
  The graded submission is the [release ZIP](https://github.com/ssilva9912/bls-labor-market-rag/releases/tag/submission-v1).
- The fine-tuned adapter from experiment 02 is published as the
  [finetune-v1 release](https://github.com/ssilva9912/bls-labor-market-rag/releases/tag/finetune-v1) (`llama3.1-bls-ft-adapter.zip`, 65 MB, with its
  Modelfile and SHA-256). Unzip it and run `ollama create llama3.1-bls-ft -f Modelfile`
  to get the exact model the experiment used, without retraining.
- Retrieval logic is unchanged from experiment 01.
- `.gitattributes` disables line-ending conversion so hashed files keep their bytes on Windows.

## Sources and reuse

All eight PDFs are unmodified official BLS releases. BLS material is public
domain with attribution requested; see [third-party notices](THIRD_PARTY_NOTICES.md)
and `corpus/source_inventory.json` for URLs, dates and hashes.
