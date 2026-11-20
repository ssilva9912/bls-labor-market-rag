# Experiment 03: an agent that researches, writes and checks its answer

## Purpose

Experiments 01 and 02 answered a question from four retrieved PDF pages in a
single model call. That cannot rank fifty states, count rows, or do arithmetic
reliably. This experiment builds the next step: an **analytics assistant** that
answers questions over a database and a document collection the way an analyst
would, and checks its own figures before handing them over. The same pattern is
what a software business would deploy over a client's database and documents;
here it runs on the BLS corpus, entirely on one laptop.

## The process being automated

A labor-market analyst answering "how does Washington compare?" or "what should
we expect to pay a software developer?" does the same steps each time:

1. find the right table or report,
2. pull the figures,
3. work out differences, ratios or rankings,
4. write a short, sourced answer,
5. check every number against the source before sending it.

The agent automates steps 1 to 4 and makes step 5 a hard, code-enforced gate.

## Design

```mermaid
flowchart LR
    Q[Question] --> R[Research<br/>model chooses tools]
    R -->|run_sql| DB[(Labor tables<br/>SQLite)]
    R -->|search_reports| PDF[8 BLS reports<br/>hybrid retriever]
    R -->|calculate| C[Calculator]
    R --> W[Write<br/>evidence only, cite ids]
    W --> V{Review<br/>code, not a model}
    V -->|pass| A[Answer: verified]
    V -->|fail, first time| R
    V -->|fail again| U[Answer: NOT VERIFIED<br/>with the problems listed]
    W -->|evidence does not answer| X[Abstain]
```

| Step | Who does it | What it does |
|---|---|---|
| Research | Model with tools | Calls tools until it replies DONE: at most 6 turns and 10 tool calls. Every tool result gets an id: `Q1` (query), `D1` (report page), `C1` (calculation). |
| Write | Model, no tools | Sees only the question and the numbered evidence. Must cite an id after every figure, copy figures exactly, use a calculator result for any difference, and say when December 2024 figures are preliminary. |
| Review | Python | Each figure in a sentence must match a figure in the evidence that sentence cites (at the precision written; table values in thousands may be written in full). Cited ids must exist. Answers built on December 2024 monthly data must say "preliminary". |
| Revise | Model | On failure, the problems go back to research (2 more turns, e.g. to run a missing calculation) and the answer is rewritten once. If it still fails, it is returned marked **NOT VERIFIED** with the problems, never silently. |

The review is deliberately code, not a second model call: it is deterministic,
free, and cannot be talked out of a mismatch. Its limit is that it checks
figures, not meaning (see the evaluation).

### Tools

| Tool | Assignment role | What it does | Guardrails |
|---|---|---|---|
| `run_sql` | Database / file reading | One SELECT on the labor database; returns up to 40 rows. | Read-only connection, single statement, row cap, step budget against runaway queries; empty results suggest `LIKE`. |
| `search_reports` | Document search | The project's hybrid retriever (dense + BM25) over the 8 PDFs; returns the top 3 pages. | Pages truncated to 1,500 characters to fit the context window. |
| `calculate` | Calculator | Exact arithmetic: numbers, `+ - * / ** %`, parentheses, `round/abs/min/max`. | Parsed as an expression tree; names, calls and large exponents are refused. |

### The database

Built from three tables in the corpus PDFs by `bls_rag.agent.database`, offline,
from the same page text the retriever uses. Every row keeps its `source_file`
and `source_page`, so every SQL answer can be traced to a PDF page.

| Table | Rows | Source | Units and traps |
|---|---|---|---|
| `state_unemployment_annual` | 66 | Regional and State Unemployment 2024, Table 1 (p. 9) | Annual averages, counts in thousands. Rows include the US, 4 regions, 9 divisions, 50 states, DC and Puerto Rico (`area_type`). |
| `state_unemployment_monthly` | 59 | State Employment and Unemployment Dec 2024, Table 1 (p. 11) | Seasonally adjusted, counts in persons. December 2024 is preliminary. Includes 7 city or metro rows under their state. |
| `occupation_wages` | 1,113 | Occupational Employment and Wages May 2024, Table 1 (pp. 8-23) | National. Some wages are not published (NULL). Long names wrapped across lines are rejoined. |

Name columns compare case-insensitively. The tests check the parsed values
against the PDFs (`tests/test_agent.py`).

## Run it

```powershell
uv run python -m bls_rag.agent.database                 # build index/labor_tables.db (once, offline)
uv run python -m bls_rag.agent "Which state had the highest unemployment rate in 2024?"
uv run python -m bls_rag.agent "..." --model qwen2.5:3b --json   # another model; full trace as JSON
uv run python -m bls_rag.agent.evaluate run             # the evaluation below
uv run python -m bls_rag.agent.evaluate summary
uv run python -m bls_rag.agent.ui                       # the browser page, http://127.0.0.1:8020
uv run --group ui python -m bls_rag.agent.ui_gradio     # the same in Gradio, http://127.0.0.1:8030
uv run --group ui streamlit run src/bls_rag/agent/streamlit_app.py --server.port 8040   # in Streamlit
```

The three interfaces are compared, with measurements, in [ui_comparison.md](ui_comparison.md).

The browser page shows each step as it happens: every query with its result
table, every search with the pages found, every calculation, the draft and the
checker's verdict. The answer then appears with a **Verified**, **Not
verified**, **Declined** or **Failed** badge, the checker's problems if any,
and the evidence it cites, each with a link that opens the PDF at the source
page. Citation chips in the answer jump to their evidence. It runs on
localhost only and answers one question at a time.

Requires Ollama with `llama3.1:8b` and, for `search_reports`, the index from
`uv run bls-rag ingest`. Generation settings are the project's: temperature 0,
seed 42, 8,192-token context.

## Development

Two questions were used while building it, and are not in the evaluation set:
"Which state had the highest annual average unemployment rate in 2024, and by
how many percentage points did it exceed Washington's?" and "What was the mean
annual wage for data scientists, and how does it compare with database
architects?" They exposed five general problems, each fixed in a general way:

| Seen in development | Change |
|---|---|
| A query for "the highest state" did not exclude Puerto Rico and the regions | The schema description and research rules say to filter `area_type = 'state'` |
| "Database Architects" matched nothing (titles are lower case) | Name columns compare case-insensitively; empty results suggest `LIKE` |
| SQL arithmetic returned `-1.0999999999999996` | Floats in results are shown rounded |
| The reviewer accepted a number found anywhere in three retrieved pages | Each figure must match the evidence its own sentence cites |
| A failed review could only reword, not fetch a missing calculation | A failed review returns to research before the rewrite |

The evaluation questions were then fixed and run once per arm, with no further
changes to prompts or tools.

## Evaluation

Fourteen fixed questions (`questions.json`), each with the figures or words a
correct answer must contain, written and checked against the PDFs before any
run: 2 lookups, 2 rankings, 1 count, 4 calculations, 2 that need the reports
rather than the tables, 1 that needs both, and 2 the corpus cannot answer.
Scoring is automatic (`evaluate.py`): **correct** means every required figure
is present; **partial** means some are, or the answer opens by declining and
then gives a figure anyway; a declined answerable question is **wrong**. One
run per arm, temperature 0, seed 42.

| Arm | Correct | Partial | Wrong | Verified | Not verified | Abstained | Mean seconds |
|---|---|---|---|---|---|---|---|
| Plain RAG, Llama 3.1 8B (experiments 01 and 02) | 5/14 | 0 | 9 | n/a | n/a | n/a | 4.8 |
| **Agent, Llama 3.1 8B** | **8/14** | 4 | 2 | 4 | 7 | 3 | 11.8 |
| Agent, Qwen 2.5 3B | 4/14 | 0 | 10 | 1 | 2 | 11 | 3.6 |
| Agent version 2, Llama 3.1 8B (tuned on these questions) | 8/14 | 3 | 3 | 3 | 5 | 6 | 11.2 |
| Agent version 2, Qwen 2.5 3B (tuned on these questions) | 4/14 | 0 | 10 | 0 | 3 | 11 | 3.8 |
| **Agent version 3, Llama 3.1 8B (tuned on these questions)** | **10/14** | 1 | 3 | 5 | 4 | 5 | 13.2 |
| Agent version 3, Qwen 2.5 3B (tuned on these questions) | 4/14 | 1 | 9 | 3 | 2 | 9 | 3.4 |

Per-question results are in [artifacts/results.md](artifacts/results.md) and
every answer, tool call and review issue in `artifacts/runs.jsonl`.

### Where the agent helps

- **Questions over a whole table.** Which state was highest, how many states
  were above the national rate, which division led: the agent answered these
  with one SQL query. Plain RAG sees four page excerpts and cannot rank 50
  states; it even declined Washington's 4.5 percent rate (A01), the same
  failure experiment 01 recorded.
- **Honest abstention.** Both questions the corpus cannot answer were declined
  in every arm.
- **Catching its own errors.** The reviewer flagged every invented citation and
  every miscalculated figure in the first run: 7 answers came back marked NOT
  VERIFIED instead of being presented as checked. Of the 4 marked verified, 3
  were correct.

### Where it fails

- **Arithmetic through the calculator.** Llama filled the calculator with
  field names or invented arguments (`{"a": ..., "b": ..., "op": "subtract"}`)
  instead of an expression: 6 of its 8 calculator calls failed in the first run
  and 5 of 9 in version 2. It then did the arithmetic itself and got it wrong
  (12,247 for 3,247 in A05; population instead of labor force in A07).
- **Inventing evidence.** The writer cited calculator results that were never
  run (`[C1]` with no calculation behind it) 7 times in the first run.
- **Loops.** One question repeated a query with a misspelled column six times
  without changing it.
- **Losing context between steps.** Given a single row from `ORDER BY ... LIMIT
  1`, the writer sometimes could not tell that it was the highest value and
  declined (A02 in version 2).
- **The small model.** Qwen 2.5 3B made tool calls but then declined 11 of 14
  questions, including ones where its own evidence held the answer.
- **The reviewer checks figures, not meaning.** It is strict: correct answers
  with an uncomputed difference were marked NOT VERIFIED (A01, A03, A09). And
  in the first run it passed one answer whose calculation used an invented
  number (A08), which version 2 closes.

### Version 2: fixing what the first run exposed

The first run's traces showed five defects in the tools and reviewer, each
fixed in a general way and tested: whole-number rates were displayed as `4`
instead of `4.0` (the likely cause of A06's wrong refusal), a misspelled column
returned no hint, identical calls were re-run, the writer was not told never to
invent ids, and calculator inputs were not checked. Version 2 is tuned on the
same 14 questions, so it is an optimistic result, not a held-out one.

It fixed A06, A07 and A09 and removed every case of an answer marked verified
but wrong (3 of 3 verified answers correct). It also lost A02, A10 and A11,
where a slightly different path led the writer to decline, so the total did not
move. At this sample size a change of two or three questions is within
run-to-run variation; one run per arm cannot separate the fixes from noise.

### Version 3: what trying it by hand exposed

Asking "Which state had the highest unemployment rate in 2024?" by hand gave a
wrong refusal: the query returned the right single row (Nevada, 5.6) but the
writer declined. Two changes, both tested:

- **Evidence before the question.** With the question first, Llama 3.1 8B
  declined; with the same evidence first and the question last, it answered.
  Each SQL result also carries a plain note on how its rows were chosen
  ("rows sorted by unemployment_rate_2024, highest first; this is the single
  top row").
- **The calculator accepts the model's habit.** Llama kept calling it as
  `{"op": "subtract", "a": ..., "b": ...}` and ignored the error each time, so
  that shape is now accepted for the four basic operations, with plain numbers
  only.

Version 3 answered 10 of 14 and every answer it marked verified (5 of 5) was
correct. It is tuned on the same questions, so treat it as the best case. Two
failures remain characteristic: the writer copied a correct calculator result
of 3,247 as "32,947" (caught by the reviewer), and it still sometimes declines
with the answer in its evidence (A06). The run is also not fully reproducible:
an earlier run of the same code, interrupted after nine questions, had A05
right and verified, so temperature 0 and a fixed seed do not make Ollama's
tool-calling runs identical.

The reviewer's limit shows most clearly with the small model: Qwen 2.5 3B had
two answers marked verified that were wrong, including one saying the "p" in
"Dec. 2024p" probably means a page number. An answer with no figures has
nothing for the checker to check.

### Cost

About 6 model calls and 4 tool calls per question, 11 to 13 seconds on average
(43 to 82 seconds for the slowest, which searched the reports), against one
call and 5 seconds for plain RAG. Everything runs locally; the database build
takes seconds and needs no network.

## Limits

- Fourteen questions, one run per arm, scored automatically against figures
  written in advance. Versions 2 and 3 were tuned on the same questions, and
  repeated runs of the same code can differ. The scorer checks that the right
  figures appear, not that the surrounding sentence is right.
- The checker verifies figures, not meaning. An answer without figures, or a
  wrong word around a right figure, passes it.
- The agent's tool calling depends heavily on the model. A larger or
  tool-tuned model would likely remove the calculator failures that dominate
  these results; the 8B and 3B models here were chosen to keep everything local.
- The database covers three tables. Questions about other tables fall back to
  report search, which shares RAG's excerpt limits.

## The harness: memory, small models, MCP and a new interface

After the evaluation above, the agent was rebuilt as a reusable harness
(`src/agent_harness`, documented in its own README). The engine, tools, checker,
memory, interface and bench are generic; this experiment's data, prompt lines,
caveats and examples are one profile (`bls_rag/agent/profile.py`).

| Added | What it does |
|---|---|
| Conversations | Saved in `index/agent_memory.db`. A follow-up ("And Oregon's?") is rewritten into a standalone question using the last three turns, and the interface shows it as "Interpreted as". |
| Long-term memory | "Remember that ...", "forget ..." and "what do you remember about me?". Facts apply to every conversation, are shown in a Memory panel and can be deleted. Nothing is remembered unless the user asks. |
| Small-model helper | Qwen 2.5 3B can rewrite follow-ups and, optionally, document-search queries. It runs on the CPU (see below), so only the main model uses the GPU. |
| MCP servers | Servers listed in `mcp_servers.json` are connected at start; their tools appear as `server__tool` and their results are `M` evidence for the checker. `examples/mcp/pay_bands_server.py` serves **sample** pay bands for a fictional company, so the agent can compare "our" pay with BLS wages. |
| Interface | `uv run python -m bls_rag.agent.ui`, styled after the Chatbot-P3 playground: conversations, memory, models, tools and MCP servers on the left; answers with status badges, citation chips, steps and evidence on the right. |
| Evaluation bench | `uv run python -m bls_rag.agent.evaluate questions|conversations|summary`: repeated runs, multi-turn cases with memories, resumable after an interruption. |

### Bench results

Single questions (the same 14), three runs per configuration:

| Configuration | Correct in each run | Verified answers that were correct | Mean seconds |
|---|---|---|---|
| Harness, Llama 3.1 8B | 11, 11, 11 | 24 of 30 | 9.6 |
| Plus small-model search-query rewriting (helper on the GPU) | 9, 10, 10 | 20 of 27 | 15.1 |

Conversations (`conversations.json`: four follow-up conversations and two that
depend on a remembered fact; 13 turns, 7 of them follow-ups):

| Configuration | Correct turns per run | Follow-ups correct | Verified answers that were correct |
|---|---|---|---|
| No rewriting | 5, 4 of 13 | 1 of 14 | 9 of 14 |
| Llama rewrites its own follow-ups | 10, 10 of 13 | 12 of 14 | 18 of 18 |
| Qwen 2.5 3B rewrites, on the CPU (one incomplete run) | 10 of 11 | 6 of 6 | 9 of 9 |

What the bench shows:

- **Run-to-run variation is low for the main path.** The harness gave 11 of 14
  in all three runs; earlier one-off runs of the agent moved by two or three
  questions, partly because the code changed between them.
- **Follow-up rewriting is essential.** Without it, almost every follow-up
  failed; with it, 12 of 14 were right and every verified answer was correct.
- **Small models help with narrow jobs, not open ones.** Qwen 2.5 3B rewrote
  follow-ups as well as Llama did in the run that finished, with fewer main-model
  calls. Shortening search queries made results worse: the shorter queries lost
  the pages that answered A10 and A12. As a full agent, the same model declined
  most questions.
- **The checker's limits remain.** Verified answers that were not correct
  were incomplete (A08: half the question unanswered) or missed a caveat that
  reached the answer through a calculation (A05: the right 3,247, but not called
  preliminary, because a calculator result does not carry the caveat of its inputs).
- **Memory was half-wired.** In both memory conversations the research step used
  the remembered fact (it looked up database administrators for "the occupation I
  benchmark"), but the writer was not shown the memories and declined. The writer
  now receives them too; this fix is tested but **not re-measured**, because the
  bench could not be finished (below).

### Hardware note

The development laptop (RTX 4070 Laptop GPU, NVIDIA driver 617.42) crashed with a
blue screen (bug check 0x116, VIDEO_TDR_FAILURE) three times during these runs,
and Windows logged seven unexpected reboots in four days. The first two crashes
happened while the main and helper models alternated on the GPU, so the helper
was moved to the CPU (`helper_num_gpu=0`); the third happened with only Llama on
the GPU, five minutes into a run. The cause is the GPU driver or hardware under
sustained load, not the agent, but it means the helper-rewrite configuration has
one incomplete run and the memory fix has not been measured. The bench resumes
where it stopped (`uv run python -m bls_rag.agent.evaluate conversations --arms
helper-rewrite --repeats 2`) once the machine is stable.

## Reflection

A one-page reflection is in [artifacts/reflection.md](artifacts/reflection.md).
