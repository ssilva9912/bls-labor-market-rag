# Three interfaces for the same agent: custom page, Gradio, Streamlit

The harness already had a custom interface: standard-library server plus HTML/CSS/JS. Gradio and
Streamlit versions were built to see what a framework buys and costs. All three use the same
engine, memory store and MCP tools. They also share one function for a conversation turn,
`agent_harness/session.py: run_turn`, which stores the question, handles memory commands, runs
the agent and stores the result. The two framework versions also share the Markdown rendering
(`agent_harness/render.py`). The interfaces differ only in how they show the turn.

```powershell
uv run python -m bls_rag.agent.ui                                                    # custom, http://127.0.0.1:8020
uv run --group ui python -m bls_rag.agent.ui_gradio                                  # Gradio, http://127.0.0.1:8030
uv run --group ui streamlit run src/bls_rag/agent/streamlit_app.py --server.port 8040 # Streamlit (from the repo root)
```

Gradio and Streamlit are in the optional `ui` dependency group, so the default install is
unchanged. Streamlit reads `.streamlit/config.toml` from the folder it is started in. That file
uses the custom page's palette and binds Streamlit to localhost.

## Measured

Measured on the same machine on 20 November 2026 with Gradio 6.32.0, Streamlit 1.67.0 and
Python 3.12. Every version answered the same question: "Which state had the highest unemployment
rate in 2024?" Each gave the same verified answer, Nevada at 5.6 percent [Q1], in 5.8 to 6.2 s.
That time is the agent's; the interface adds nothing noticeable.

| | Custom | Gradio | Streamlit |
|---|---|---|---|
| Code for the interface | 1,130 lines (258 server, 837 HTML/CSS/JS, 35 project script) | 207 lines | 176 lines (incl. 15 of config) |
| Extra packages | none (standard library, plain JavaScript) | 35 packages, 201 MB | 20 packages, 279 MB |
| Start until the page answers (median of 3) | 2.1 s | 4.7 s | 1.6 s* |
| Server memory after one question | 66 MB | 182 MB | 104 MB |
| Automated tests | HTTP API tests (`test_harness.py`) | the answer stream, called directly | the whole page, through Streamlit's `AppTest` |

\* Streamlit runs the app script on the first page visit, not at start. Its 1.6 s therefore leaves out
loading the profile and MCP servers, which the first visit pays. Memory is the Python
server process alone. Ollama and the MCP server processes are the same for all three.

Gradio and Streamlit together add 47 packages and 383 MB. Neither is needed to run the agent.

## Features

| | Custom | Gradio | Streamlit |
|---|---|---|---|
| Conversations | list, rename, delete | list (radio buttons), no rename or delete | list, delete |
| Long-term memory panel | add, delete | add, forget | add, forget |
| Model and helper choice, MCP toggle | yes | yes | yes |
| Live progress | every step, the draft and the checker's verdict | steps in a collapsible message, then the answer | steps in a status box, then the answer |
| Evidence | tables, citation chips that jump to their evidence | tables in a collapsible message | tables in an expander |
| Source PDF at the cited page | link opens the page | link opens the page (Gradio serves only the documents folder; other files get 403) | download of the whole PDF; Streamlit cannot link to a local file at a page |
| One question at a time (one GPU) | second question refused | queued; the browser shows its place in line | second question refused (shared lock) |
| Look | full control: palette, light and dark, layout | theme object plus CSS; the layout is Gradio's | `config.toml` theme; the layout is Streamlit's |
| Localhost only | yes, and the Host header is checked | yes (`server_name='127.0.0.1'`) | only via `config.toml`; Streamlit listens on every interface by default |
| Sharing a demo | none built in | temporary public link (`share=True`) or Hugging Face Spaces | Streamlit Community Cloud |

## Findings

- **Code.** The frameworks need about a fifth of the code. Most of the custom page's 1,130 lines
  are front-end work the frameworks already do: the chat layout, polling, collapsible panels and
  markdown tables.
- **Gradio** was the quickest to build, matched every feature that mattered, and kept the
  page-level PDF links. Its chat component takes collapsible "thinking" messages, so the live
  steps fit naturally. It is the heaviest to start and in memory, and it pulls in pandas, numpy and
  huggingface-hub.
- **Streamlit** starts fastest and has the simplest model: a script that reruns on every click.
  That model is also why its live steps must be written from the same thread, and why the new
  conversation only appeared in the sidebar after a forced rerun. Both were fixed during the
  comparison. It cannot open a local PDF at a page, and its default network setting had to be
  tightened.
- **Custom** is the only one with no dependencies and full control: citation chips, light and dark
  themes, renaming conversations, and the draft and verdict shown live. Every one of those is
  code to maintain.

## Recommendation

Keep the custom page as the harness's main interface, because it has no dependencies and the
most features. Use the Gradio version when a demo has to be shared quickly, for example on
Hugging Face Spaces. Keep Streamlit as the option for a small data app around the same agent.
All three stay in the repository because the shared `run_turn` keeps the extra cost to about
200 lines each.
