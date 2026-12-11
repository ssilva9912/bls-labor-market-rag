"""The same agent in Gradio: conversations, memory, live steps as collapsible messages, evidence.

Needs the optional ``ui`` dependency group (``uv run --group ui ...``).
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from urllib.parse import quote

from agent_harness import render
from agent_harness.engine import Agent
from agent_harness.llm import installed_models
from agent_harness.memory import MemoryStore
from agent_harness.profile import Profile
from agent_harness.session import run_turn

NONE = '(none: main model)'


def to_messages(conversation: dict | None, link=None) -> list[dict]:
    """Stored turns as Gradio chat messages: steps and evidence become collapsible messages."""
    messages = []
    for m in (conversation or {}).get('messages', []):
        if m['role'] == 'user':
            messages.append({'role': 'user', 'content': m['content']})
            continue
        result = m['result'] or {'answer': m['content'], 'status': 'verified'}
        messages.extend(result_messages(result, link))
    return messages


def result_messages(result: dict, link=None, steps: list[dict] | None = None) -> list[dict]:
    out = []
    tool_steps = steps if steps is not None else [s for s in result.get('trace') or [] if s.get('step') == 'tool']
    if tool_steps:
        body = '\n\n'.join(f'**{title}**\n\n{text}' for title, text in map(render.step_markdown, tool_steps))
        out.append({'role': 'assistant', 'content': body,
                    'metadata': {'title': f'🔧 Steps ({len(tool_steps)} tool calls)', 'status': 'done'}})
    out.append({'role': 'assistant', 'content': render.answer_markdown(result)})
    evidence = render.evidence_markdown(result, link)
    if evidence:
        out.append({'role': 'assistant', 'content': evidence,
                    'metadata': {'title': f'📄 Evidence ({len(result["evidence"])})', 'status': 'done'}})
    return out


def build(profile: Profile, store: MemoryStore, hub=None):
    import gradio as gr

    try:
        models = installed_models(profile.llm_settings)
    except OSError:
        models = [profile.default_model]
    default = next((m for m in models if m.startswith(profile.default_model)), models[0] if models else None)
    helper_default = next((m for m in models if profile.helper_model and m.startswith(profile.helper_model)), NONE)
    docs = Path(profile.documents) if profile.documents else None

    def link(name: str, page: int) -> str:
        return f'/gradio_api/file={quote(str(docs / name).replace(chr(92), "/"))}#page={page}'
    link_fn = link if docs else None

    def conversation_choices():
        return [(f'{c["title"]}  ·  {c["turns"]} q', c['id']) for c in store.conversations()]

    def memory_text():
        memories = store.memories()
        return '\n'.join(f'- {m["text"]}' for m in memories) or '*Nothing remembered yet.*'

    def memory_choices():
        return [(m['text'], m['id']) for m in store.memories()]

    def tools_text():
        lines = [f'- **{render.kind_of(t.name)}** · {t.guidance}' for t in profile.tools()]
        for s in hub.status() if hub else []:
            state = f'{len(s["tools"])} tools' if s['connected'] else f'not connected ({s["error"]})'
            lines.append(f'- **MCP · {s["name"]}**: {state}')
            lines += [f'  - `{t["name"]}`: {t["description"][:90]}' for t in s['tools']]
        return '\n'.join(lines)

    with gr.Blocks(title=profile.title, fill_height=True) as demo:
        conversation = gr.State(None)
        gr.Markdown(f'## {profile.title}\n{profile.subtitle}')
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=290):
                new = gr.Button('+ New conversation', variant='primary')
                chooser = gr.Radio(choices=conversation_choices(), label='Conversations', value=None)
                with gr.Accordion('Memory', open=True):
                    memory_md = gr.Markdown(memory_text())
                    with gr.Row():
                        fact = gr.Textbox(placeholder='e.g. I benchmark wages for Seattle', show_label=False, scale=3)
                        add = gr.Button('Add', scale=1)
                    with gr.Row():
                        forget_choice = gr.Dropdown(choices=memory_choices(), label='Forget', scale=3)
                        forget = gr.Button('Forget', scale=1)
                with gr.Accordion('Models', open=False):
                    model = gr.Dropdown(models, value=default, label='Main model')
                    helper = gr.Dropdown([NONE] + models, value=helper_default, label='Helper model (runs on the CPU)')
                    search_helper = gr.Checkbox(False, label='Helper rewrites document searches')
                    use_mcp = gr.Checkbox(bool(hub), label='Use MCP tools', visible=bool(hub))
                with gr.Accordion('Tools', open=False):
                    gr.Markdown(tools_text())
            with gr.Column(scale=3):
                chat = gr.Chatbot(label='Conversation', height=640, render_markdown=True, sanitize_html=True,
                                  avatar_images=(None, None))
                question = gr.Textbox(placeholder='Ask a question… (Enter to send)', show_label=False, submit_btn=True)
                gr.Examples([q for _, q in profile.examples], inputs=question, label='Examples')

        def respond(text, conv_id, model_name, helper_name, search, mcp):
            text = (text or '').strip()
            if not text:
                yield gr.update(), conv_id, gr.update(), gr.update(), gr.update(), gr.update()
                return
            if not conv_id:
                conv_id = store.create_conversation()['id']
            history = to_messages(store.conversation(conv_id), link_fn)
            history.append({'role': 'user', 'content': text})
            options = {'model': model_name, 'helper_model': None if helper_name in (None, NONE) else helper_name,
                       'search_helper': bool(search), 'extra_tools': hub.tools() if hub and mcp else None}
            events, box = queue.Queue(), {}

            def work():
                try:
                    box['result'] = run_turn(store, conv_id, text, lambda: Agent(profile, **options), events.put)
                except Exception as exc:  # shown as a failed answer
                    box['result'] = {'answer': '', 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
                events.put(None)
            threading.Thread(target=work, daemon=True).start()
            steps, phase = [], 'Researching'
            while True:
                event = events.get()
                if event is None:
                    break
                if event['kind'] == 'tool':
                    steps.append(event)
                elif event['kind'] == 'phase':
                    phase = {'research': 'Researching', 'write': 'Writing', 'revise': 'Revising'}.get(event['phase'], phase)
                body = '\n\n'.join(f'**{t}**\n\n{b}' for t, b in map(render.step_markdown, steps)) or '…'
                live = [{'role': 'assistant', 'content': body,
                         'metadata': {'title': f'⏳ {phase} · {len(steps)} tool calls', 'status': 'pending'}}]
                yield history + live, conv_id, gr.update(), gr.update(), gr.update(), ''
            final = history + result_messages(box['result'], link_fn, steps if steps else None)
            yield (final, conv_id, gr.update(choices=conversation_choices(), value=conv_id), memory_text(),
                   gr.update(choices=memory_choices(), value=None), '')

        outputs = [chat, conversation, chooser, memory_md, forget_choice, question]
        question.submit(respond, [question, conversation, model, helper, search_helper, use_mcp], outputs)

        def open_conversation(conv_id):
            return to_messages(store.conversation(conv_id), link_fn) if conv_id else [], conv_id
        chooser.change(open_conversation, chooser, [chat, conversation])
        new.click(lambda: ([], None, gr.update(choices=conversation_choices(), value=None)), None,
                  [chat, conversation, chooser])

        def add_fact(text):
            if text and text.strip():
                store.remember(text.strip())
            return memory_text(), gr.update(choices=memory_choices(), value=None), ''
        add.click(add_fact, fact, [memory_md, forget_choice, fact])

        def forget_fact(memory_id):
            if memory_id is not None:
                store.forget(int(memory_id))
            return memory_text(), gr.update(choices=memory_choices(), value=None)
        forget.click(forget_fact, forget_choice, [memory_md, forget_choice])
    return demo


def launch(profile: Profile, memory_path: Path, port: int = 8030, open_browser: bool = True, hub=None) -> None:
    import gradio as gr
    demo = build(profile, MemoryStore(memory_path), hub)
    theme = gr.themes.Soft(primary_hue='emerald', font=[gr.themes.GoogleFont('JetBrains Mono'), 'monospace'])
    demo.queue(default_concurrency_limit=1).launch(  # one question at a time: one GPU
        server_name='127.0.0.1', server_port=port, inbrowser=open_browser, theme=theme,
        allowed_paths=[str(profile.documents)] if profile.documents else None)
