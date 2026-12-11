# Architecture and design decisions

## The whole system

The same diagram as an image, coloured by the assignment that built each part:
[diagrams/architecture.png](diagrams/architecture.png) ([SVG](diagrams/architecture.svg)).

```mermaid
flowchart TB
    U[User: command line, browser page, Gradio or Streamlit] --> G1

    subgraph Guard["Guard layer (experiment 04)"]
        G1{Question guard<br/>MiniLM + small network}
        G2{Document guard<br/>checks every tool result}
        OUT{Outbound wall<br/>MCP arguments}
    end

    G1 -->|injection| B[Refused, with the reason]
    G1 -->|clean| RW[Follow-up rewrite<br/>helper model]
    RW --> R

    subgraph Agent["Agent harness (experiment 03)"]
        R[Research<br/>model chooses tools] --> W[Write<br/>evidence only, cite ids]
        W --> V{Review<br/>plain code}
        V -->|fail, first time| R
    end

    R -->|run_sql| DB[(Labor tables<br/>SQLite, 1,238 rows)]
    R -->|search_reports| RAG[Hybrid retriever<br/>Chroma + BM25, 8 PDFs<br/>experiment 01]
    R -->|calculate| C[Calculator]
    R -->|MCP tools| OUT --> MCP[External MCP servers]
    DB --> G2
    RAG --> G2
    MCP --> G2
    G2 -->|clean| R
    G2 -->|withheld| R

    V -->|pass| A1[Verified answer<br/>with evidence links]
    V -->|fail again| A2[NOT VERIFIED<br/>problems listed]

    subgraph LLM["Reliability layer (this project): agent_harness/llm.py"]
        direction LR
        RT[Retry with backoff] --> CB[Circuit breaker<br/>per model] --> FB[Fallback chain]
    end

    R -.every model call.-> LLM
    W -.-> LLM
    RW -.-> LLM
    LLM --> O1[Ollama: llama3.1:8b on the GPU<br/>or llama3.1-bls-ft, experiment 02]
    LLM --> O2[Ollama: qwen2.5:3b on the CPU<br/>fallback]
```

Every box above the reliability layer was built in an earlier experiment; this project adds the
reliability layer, the fault injection used to test it, and the measurements.

| Part | Built in | Code |
|---|---|---|
| Hybrid retriever over 8 BLS PDFs (172 pages) | Experiment 01 | `src/bls_rag/retrieval.py`, `index.py` |
| Fine-tuned Llama 3.1 8B (QLoRA, served by Ollama) | Experiment 02 | `finetune/`, `experiments/02_finetune/` |
| Agent harness: research, write, review; tools; memory; MCP; three interfaces; bench | Experiment 03 | `src/agent_harness/`, `src/bls_rag/agent/` |
| Question guard, document guard, outbound wall | Experiment 04 | `src/bls_rag/robustness/`, `agent_harness/guard.py`, `outbound.py` |
| Retries, circuit breakers, fallback, fault injection, latency and cost measures | This project | `agent_harness/llm.py`, `faults.py`, `evaluate.py`, `bls_rag/agent/reliability_bench.py` |

## How one model call is made

Every model call in the agent (research turns, the draft, the revision and the helper's rewrites)
goes through `Ollama.chat` in `agent_harness/llm.py` (as an image:
[diagrams/model_call.png](diagrams/model_call.png), [SVG](diagrams/model_call.svg)):

```mermaid
flowchart TB
    S[chat: chain = main model, then fallbacks] --> N{Next model in the chain}
    N -->|none left| X[raise ModelUnavailable<br/>the run ends as failed, with no answer]
    N --> BR{Its circuit}
    BR -->|open, cooling down| SK[skip it: event skipped] --> N
    BR -->|closed or half-open| T[Call Ollama]
    T -->|answer| OK[record success, close circuit<br/>events: recovered / fallback]
    T -->|failure| CL{Classify}
    CL -->|not a model failure, e.g. a bug| RAISE[re-raise: never hidden]
    CL -->|retryable: timeout, connection, 429, 5xx, bad reply| CNT[record failure<br/>3 in a row opens the circuit]
    CL -->|not retryable: 404 model missing, other 4xx| CNT
    CNT -->|retryable and attempts left| WAIT[wait 1 s, 2 s, 4 s ... capped at 8 s<br/>event: retry] --> T
    CNT -->|otherwise, event: gave_up| N
```

The circuit breaker has the usual three states:

| State | Meaning | Goes to |
|---|---|---|
| closed | The model is called normally. | open, after 3 failures in a row |
| open | The model is skipped without a call. | half-open, after a 30 s cooldown |
| half-open | One trial call is let through. | closed if it answers, open again if it fails |

Breakers are shared by every client of one `Agent`, so when the main model is down, the second
and later calls of a question, and later questions, skip it at once instead of waiting through
the retries again.

Every retry, open circuit, skip and fallback becomes an event on the result (`Result.reliability`,
`Result.served_by`), in the step trace, on the command line, and live on the browser page. A
fallback answer is never silent.

## Design decisions

| Decision | Alternatives considered | Why this one |
|---|---|---|
| **Reliability in the model client**, below the agent loop | Retrying whole questions in the agent; a proxy in front of Ollama | Every call (research, writing, revising, helper) is covered by one piece of code, and a failed call does not throw away the research done so far. A proxy would be another process to run and could not report events onto the answer. |
| **Classify failures before retrying** | Retry everything | A missing model (404) will not appear on a retry, so it goes straight to the fallback. A Python bug (`TypeError`) is re-raised, so the layer never hides programming errors as "model trouble". |
| **Exponential backoff, capped** (1, 2, 4, 8 s; 2 retries by default) | Fixed waits; no waiting | A model that is loading or busy needs a few seconds; a fixed short wait hammers it and a long one wastes time when it is truly down. The cap and the circuit breaker bound the worst case. |
| **Circuit breaker per model, shared per agent** | Retries alone | With retries alone, a dead model costs every call its full retry time. Measured live: the first call paid about 3 s of retries, later calls skipped the dead model immediately. |
| **Fallback to Qwen 2.5 3B on the CPU** | A second GPU model; no fallback | The laptop GPU has 8 GB and Llama 3.1 8B already fills most of it; loading a second model there would evict the first or fail for lack of memory, which is one of the failures the fallback exists for. On the CPU it is slower but always loadable. |
| **The fallback's answers go through the same checker** | Trusting the fallback, or refusing to fall back | Qwen 3B is a weaker agent (experiment 03: 4/14). The figure checker is plain code and does not care which model wrote the answer, so a wrong figure from a weak fallback is marked NOT VERIFIED. The bench showed its limit: two of the fallback's wrong answers had no figures and passed. The checker now also refuses "verified" when a figure is asked for and none is given, for a made-up citation, and for an answer that says it is guessing ([EVALUATION.md](EVALUATION.md#the-stricter-checker)). |
| **Fail clearly when nothing answers** (`ModelUnavailable`, status `failed`) | Returning a partial or cached answer | An answer about labor statistics with no model behind it would be invented. The user sees "the run failed" and why. |
| **Fault injection at the transport** (`faults.py`), seeded | Stopping Ollama by hand; mocking in tests only | The same seeded faults on every run, so arms can be compared and repeated; the rest of the stack (Ollama, models, tools, checker) is real. Stopping Ollama could not produce a 30% flaky rate. |
| **Cost as a hosted-equivalent estimate** | Electricity per question; no cost | Running locally costs nothing per token, which is a real advantage but not a comparison. Counting the tokens and pricing them at a hosted Llama 3.1 8B rate says what the same work would cost in the cloud. |
| **Everything local** (Ollama, Chroma, SQLite, MiniLM) | Hosted model APIs | Kept from experiment 01: no data leaves the laptop, no API keys, and results are reproducible with fixed seeds. The price is speed and the 8 GB GPU limit. |

Earlier design decisions are documented where they were made: the retriever in
[experiment 01](../01_rag_eval/), the fine-tune in [experiment 02](../02_finetune/), the agent and
its checker in [experiment 03](../03_agent/README.md#design), and the guards in
[experiment 04](../04_robustness/README.md).
