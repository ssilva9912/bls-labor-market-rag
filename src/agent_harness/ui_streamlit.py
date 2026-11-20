"""The same agent in Streamlit: conversations, memory, live steps in a status box, evidence.

Streamlit runs a script top to bottom on every interaction, so this module exposes ``app()``,
called from a small project script (see ``bls_rag/agent/streamlit_app.py``) that
``streamlit run`` executes. Needs the optional ``ui`` dependency group.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from agent_harness import render
from agent_harness.engine import Agent
from agent_harness.llm import installed_models
from agent_harness.memory import MemoryStore
from agent_harness.profile import Profile
from agent_harness.session import run_turn

NONE = '(none: main model)'


def app(make_profile: Callable[[], Profile], memory_path: Path, start_hub: Callable[[], object] | None = None) -> None:
    import streamlit as st

    @st.cache_resource
    def resources():  # shared by every browser session; the lock keeps it to one question at a time (one GPU)
        return make_profile(), MemoryStore(memory_path), start_hub() if start_hub else None, threading.Lock()

    profile, store, hub, busy = resources()
    st.set_page_config(page_title=profile.title, page_icon='📊', layout='wide')
    state = st.session_state
    state.setdefault('conversation', None)

    @st.cache_data(ttl=30)
    def models():
        try:
            return installed_models(profile.llm_settings)
        except OSError:
            return [profile.default_model]

    def pdf_button(source: str, key: str) -> None:
        """Streamlit cannot link to a local file at a page, so offer the PDF as a download instead."""
        name = source.split(' p', 1)[0]
        path = Path(profile.documents or '.') / name
        if profile.documents and path.is_file():
            st.download_button(f'⬇ {source}', path.read_bytes(), file_name=name, mime='application/pdf', key=key)
        else:
            st.caption(source)

    def show_result(result: dict, key: str) -> None:
        st.markdown(render.answer_markdown(result), unsafe_allow_html=True)
        steps = [s for s in result.get('trace') or [] if s.get('step') == 'tool']
        if steps:
            with st.expander(f'🔧 Steps ({len(steps)} tool calls)'):
                for title, body in map(render.step_markdown, steps):
                    st.markdown(f'**{title}**\n\n{body}')
        if result.get('evidence'):
            with st.expander(f'📄 Evidence ({len(result["evidence"])})'):
                st.markdown(render.evidence_markdown(result))
                for n, source in enumerate(sorted({s for e in result['evidence'] for s in e.get('sources') or []
                                                   if '.pdf' in s})):
                    pdf_button(source, f'{key}-pdf-{n}')

    # ---- sidebar: conversations, memory, models, tools ----
    with st.sidebar:
        st.markdown(f'### {profile.title}')
        if st.button('+ New conversation', type='primary', width='stretch'):
            state.conversation = None
        st.caption('Conversations')
        for c in store.conversations():
            cols = st.columns([5, 1])
            label = ('▶ ' if c['id'] == state.conversation else '') + c['title']
            if cols[0].button(label, key=f'open-{c["id"]}', width='stretch'):
                state.conversation = c['id']
            if cols[1].button('✕', key=f'delete-{c["id"]}', help='Delete conversation'):
                store.delete_conversation(c['id'])
                if state.conversation == c['id']:
                    state.conversation = None
                st.rerun()
        st.divider()
        st.caption('Memory: facts kept for every conversation')
        for m in store.memories():
            cols = st.columns([5, 1])
            cols[0].markdown(f'- {m["text"]}')
            if cols[1].button('✕', key=f'forget-{m["id"]}', help='Forget'):
                store.forget(m['id'])
                st.rerun()
        with st.form('remember', clear_on_submit=True, border=False):
            fact = st.text_input('Remember', placeholder='e.g. I benchmark wages for Seattle', label_visibility='collapsed')
            if st.form_submit_button('Add to memory') and fact.strip():
                store.remember(fact.strip())
                st.rerun()
        st.divider()
        available = models()
        model = st.selectbox('Main model', available,
                             index=next((i for i, m in enumerate(available) if m.startswith(profile.default_model)), 0))
        helper_options = [NONE] + available
        helper = st.selectbox('Helper model (runs on the CPU)', helper_options, index=next(
            (i for i, m in enumerate(helper_options) if profile.helper_model and m.startswith(profile.helper_model)), 0))
        search_helper = st.checkbox('Helper rewrites document searches')
        use_mcp = st.checkbox('Use MCP tools', value=True) if hub else False
        with st.expander('Tools'):
            for t in profile.tools():
                st.markdown(f'- **{render.kind_of(t.name)}** · {t.guidance}')
            for s in hub.status() if hub else []:
                st.markdown(f'- **MCP · {s["name"]}**: ' + (f'{len(s["tools"])} tools' if s['connected']
                                                            else f'not connected ({s["error"]})'))

    # ---- main: the conversation ----
    st.title(profile.title)
    st.caption(profile.subtitle)
    conversation = store.conversation(state.conversation) if state.conversation else None
    if not conversation or not conversation['messages']:
        st.markdown('**Try:** ' + ' · '.join(f'*{q}*' for _, q in profile.examples[:4]))
    for n, m in enumerate((conversation or {}).get('messages', [])):
        with st.chat_message(m['role']):
            if m['role'] == 'user':
                st.markdown(m['content'])
            else:
                show_result(m['result'] or {'answer': m['content'], 'status': 'verified'}, f'm{m["id"]}')

    def ask(question: str) -> None:
        if not state.conversation:
            state.conversation = store.create_conversation()['id']
        with st.chat_message('user'):
            st.markdown(question)
        with st.chat_message('assistant'):
            status = st.status('Researching…', expanded=True)
            steps = []

            def on_event(event):  # called in this thread, so it can write to the page
                if event['kind'] == 'tool':
                    steps.append(event)
                    title, body = render.step_markdown(event)
                    status.markdown(f'**{title}**\n\n{body}')
                    status.update(label=f'Researching… {len(steps)} tool calls')
                elif event['kind'] == 'phase' and event['phase'] != 'research':
                    status.update(label={'write': 'Writing…', 'revise': 'Revising after review…'}[event['phase']])
                elif event['kind'] == 'rewrite':
                    status.markdown(f'*Interpreted as: {event["text"]}*')
            options = {'model': model, 'helper_model': None if helper == NONE else helper,
                       'search_helper': search_helper, 'extra_tools': hub.tools() if hub and use_mcp else None}
            result = run_turn(store, state.conversation, question, lambda: Agent(profile, **options), on_event)
            status.update(label=f'Done · {len(steps)} tool calls · {result.get("seconds", 0)} s', state='complete',
                          expanded=False)

    question = st.chat_input('Ask a question…')
    if question and not busy.acquire(blocking=False):
        st.warning('The agent is still answering another question. Try again when it finishes.')
    elif question:
        try:
            ask(question)
        finally:
            busy.release()
        st.rerun()  # redraw from the store, so the sidebar lists the new conversation and its title
