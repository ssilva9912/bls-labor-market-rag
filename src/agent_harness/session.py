"""One conversation turn, shared by every interface (custom page, Gradio, Streamlit).

It stores the question, handles memory commands ("remember that ...", "forget ...",
"what do you remember about me?"), runs the agent with the conversation's history and the
user's memories, stores the answer with its full result, and names a new conversation after
its first question.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Callable

from agent_harness.guard import log_checks
from agent_harness.memory import MemoryStore, memory_command


def memory_reply(store: MemoryStore, command: tuple[str, str], conversation_id: str | None) -> dict:
    kind, fact = command
    if kind == 'remember':
        store.remember(fact, conversation_id)
        answer = f'I will remember that: "{fact}". It applies to every conversation; delete it in the Memory panel.'
    elif kind == 'forget':
        removed = store.forget_matching(fact)
        answer = (f'Forgotten: {"; ".join(m["text"] for m in removed)}.' if removed
                  else f'I had nothing remembered that matches "{fact}".')
    else:
        memories = store.memories()
        answer = ('You asked me to remember:\n' + '\n'.join(f'- {m["text"]}' for m in memories) if memories
                  else 'You have not asked me to remember anything yet. Say "remember that ..." to add a fact.')
    return {'question': '', 'answer': answer, 'status': 'memory', 'issues': [], 'evidence': [], 'trace': [],
            'seconds': 0, 'model_calls': 0, 'tool_calls': 0, 'memories': [m['text'] for m in store.memories()]}


def run_turn(store: MemoryStore, conversation_id: str, question: str, make_agent: Callable[[], object],
             on_event=None) -> dict:
    """Answer one question in a conversation and store both sides; returns the result as a dict."""
    conversation = store.conversation(conversation_id)
    if conversation is None:
        raise KeyError(conversation_id)
    first = not any(m['role'] == 'user' for m in conversation['messages'])
    history = store.history(conversation_id)
    store.add_message(conversation_id, 'user', question)
    if first and conversation['title'] == 'New conversation':
        store.rename(conversation_id, question[:60])
    command = memory_command(question)
    if command:
        result = memory_reply(store, command, conversation_id)
    else:
        memories = [m['text'] for m in store.memories()]
        agent = make_agent()
        result = asdict(agent.run(question, history, memories, on_event=on_event))
        log = getattr(agent, 'guard_log', None)
        if log and result.get('guard'):
            log_checks(log, result['guard'], conversation_id, result.get('guard_version', ''))
    store.add_message(conversation_id, 'assistant', result['answer'] or result.get('error') or '', result)
    return result
