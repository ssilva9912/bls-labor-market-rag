# agent_harness

A small harness for tool-using research agents that check their own figures. It has no
knowledge of any domain: a project supplies a `Profile`, and gets a working agent, a command
line, a web interface with conversations and memory, MCP tools and an evaluation bench.
The BLS labor-market agent (`bls_rag.agent.profile`) is the first profile.

## How an answer is made

```text
question ──► (follow-up? rewrite it as a standalone question: small helper model)
         ──► research: the main model calls tools until it says DONE (max 6 turns, 10 calls)
                 every result becomes numbered evidence: Q1 query, D1 page, C1 calculation, M1 MCP tool
         ──► write: the main model answers from the evidence only, citing an id after each figure
         ──► review: code checks every figure against the evidence its sentence cites
                 pass ─► Verified      fail ─► back to research once ─► rewrite ─► review again
                                                     still failing ─► Not verified, problems listed
```

The checker verifies figures, not meaning: an answer with a wrong word around a right figure
passes it. Treat "Verified" as "every number is traceable", not "true". Since the final project it
also refuses "Verified" when there is nothing to trace: the question asks for a figure and the
answer has none, the answer cites something that is not an evidence id (`[area]`), or it says it
is guessing ("likely refers", "based on common practice"); see `ReviewRules.figure_question` and
`ReviewRules.hedges`.

## Modules

| Module | What it does |
|---|---|
| `engine.py` | `Agent(profile, model, helper_model, extra_tools, search_helper, rewrite_followups).run(question, history, memories)` returns a `Result` with the answer, status, evidence, trace and timings. |
| `tools.py` | `SQLTool` (one read-only SELECT, row cap, runaway-query budget, column hints), `SearchTool` (any `search(query, n)` function), `CalculatorTool` (expression tree, plus the `{op, a, b}` shape small models use), `Toolbox` (evidence ids, repeat guard). |
| `review.py` | The figure checker, configured by `ReviewRules`: unit multipliers, year range, caveats, questions that need a figure, hedging phrases. |
| `memory.py` | `MemoryStore`: conversations, messages and long-term memories in SQLite; `memory_command` recognises "remember that …", "forget …" and "what do you remember about me?". |
| `helpers.py` | Narrow jobs for a small model: rewriting follow-ups, rewriting search queries. A bad helper reply falls back to the original text. |
| `mcp_client.py` | `MCPHub` connects stdio MCP servers from a JSON file and offers their tools as `MCPTool`s. |
| `server.py`, `static/` | Web interface and API: conversations, memory, model and helper choice, tools and MCP servers, live steps, verified answers with evidence and document links. Localhost only. |
| `guard.py` | The optional input guard hook (`Profile.guard`). It checks the question before any model call and every tool result before the model reads it. A blocked question is refused with the reason; a blocked result is withheld (the model is told only that it was withheld). Every check is recorded on the result and appended to `Profile.guard_log` as metadata. |
| `speech.py` | Voice input for the web interface: `Transcriber` turns a browser recording into text with Whisper on the CPU (optional `voice` dependency group; `python -m agent_harness.speech download` fetches the model once). `Profile.speech_prompt` lists the domain's names so they are spelled right. The text goes back to the question box and the recording is dropped. |
| `outbound.py` | The outbound wall. A call to an external tool (MCP) may carry only words from the user's question or from that server's own text, so memories and other private details cannot leave in its arguments. Optional `Agent(approve=...)` adds a human yes/no on top. Every outside call is recorded on the result (`outbound`). Evidence also carries `trusted`; the checker treats a citation of untrusted evidence (an unknown page, an MCP server not marked `"trusted": true`) as unverified. |
| `session.py` | `run_turn`: one conversation turn for any interface (store the question, memory commands, run the agent with history and memories, store the result). |
| `render.py` | Markdown for results, steps and evidence, used by the Gradio and Streamlit interfaces. |
| `ui_gradio.py`, `ui_streamlit.py` | The same interface in Gradio and in Streamlit (optional `ui` dependency group). Compared with the custom page in `experiments/03_agent/ui_comparison.md`. |
| `evaluate.py` | The bench: case files (single questions or multi-turn conversations with memories), arms (agent configurations), repeated runs, scoring and a comparison table. |
| `llm.py` | The Ollama client with the reliability layer: classified failures, retries with capped exponential backoff, a circuit breaker per model (shared by an agent's clients) and a fallback chain (fallbacks on the CPU by default). Every retry, open circuit, skip and fallback is an event on the result; when no model answers, `ModelUnavailable` ends the run as failed. |
| `faults.py` | `FaultyTransport`: seeded, counted fault injection between the client and Ollama (model down, model missing, random timeouts), for the bench and `--inject-down` / `--inject-fail-rate`. |
| `cli.py` | Shared command line: ask one question and print each step; `--fallback`, `--no-fallback` and `--retries` set the reliability layer. |

## A new project in four files

1. **Data loader**: build whatever the tools read, e.g. a SQLite file from your CSVs or PDFs.
2. **Profile** (`profile.py`):

   ```python
   from agent_harness import Caveat, Profile, ReviewRules
   from agent_harness.tools import CalculatorTool, SearchTool, SQLTool

   def tools():
       return [SQLTool(DB_PATH, 'Run ONE read-only SELECT on the sales database.', guidance='run_sql for sales figures'),
               SearchTool(my_search, 'Search the policy documents.', guidance='search_documents for policies'),
               CalculatorTool()]

   PROFILE = Profile(
       name='sales', title='Sales Analyst Agent', subtitle='SQL over sales data and a policy search.',
       role='a sales analyst agent', tools=tools, context=lambda: 'SQLite database:\n' + SCHEMA_NOTES,
       research_rules=['Filter region = ... when comparing regions.'],
       write_rules=['Revenue is in thousands of dollars.'],
       review=ReviewRules(multipliers=(1, 1000), caveats=[Caveat('estimate', r'_est\b', 'Estimates are provisional.',
                                                                  'estimate', 'Say the figure is an estimate.')]),
       examples=[('Ranking', 'Which region grew fastest last quarter?')],
       documents=DOCS_DIR, default_model='llama3.1:8b', helper_model='qwen2.5:3b')
   ```
3. **Entry points**: `cli.main(PROFILE)` for the command line and `server.serve(PROFILE, memory_path)` for
   the interface (see `bls_rag/agent/__main__.py` and `ui.py`).
4. **Case file**: questions with the figures a right answer must contain, for the bench.

## MCP servers

List servers in a JSON file in Claude Desktop's format; `"command": "python"` means the current
interpreter, `"tools"` is an optional allowlist and `"enabled": false` skips a server:

```json
{"mcpServers": {"pay-bands": {"command": "python", "args": ["examples/mcp/pay_bands_server.py"],
                              "tools": ["list_roles", "pay_band"]}}}
```

Their tools appear to the model as `server__tool`, their results become `M` evidence that the
checker treats like any other source, and the interface lists them. External tools can do
whatever their server allows: connect only servers you trust, and prefer read-only tools.

## Memory

Conversations are kept with every turn; the last three turns are used to rewrite a follow-up
("and Oregon?") into a standalone question, which the interface shows as "Interpreted as". Long-term
memories are facts the user explicitly asked to keep; they are added to every research prompt,
shown in the interface, and deleted from the Memory panel or with "forget …". Nothing is
remembered automatically.

## Small models

The helper model takes narrow jobs with checkable output (rewriting a follow-up, shortening a
search query), so the main model's calls go to research and writing. As a full agent, Qwen 2.5 3B
declined most questions (experiment 03); measure a helper on the bench before relying on it.
