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
```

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
