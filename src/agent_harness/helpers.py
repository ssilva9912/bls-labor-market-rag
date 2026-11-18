"""Narrow jobs for a small model, so the main model's calls are spent on research and writing.

Each helper is a single, short prompt with a checkable output. If a helper returns something
unusable, the caller falls back to the original text, so a weak helper can make results worse
but never breaks a run. The evaluation bench measures whether each one helps.
"""
from __future__ import annotations

import re

FOLLOWUP_PROMPT = """Rewrite the user's latest question so it can be understood without the conversation. Replace \
words such as "it", "they", "that state", "the same" or "what about X?" with what they refer to, and keep every \
name, place, year and measure the question depends on. If the question already stands alone, return it unchanged. \
Reply with the rewritten question only."""

SEARCH_PROMPT = """Turn the request into a short search query for a collection of official statistical reports: \
3 to 8 words with the key terms only (measure, place, period), no punctuation, no explanation. Reply with the \
query only."""


def _clean(reply: str) -> str:
    text = (reply or '').strip().splitlines()[0] if (reply or '').strip() else ''
    text = re.sub(r'^(rewritten question|question|query|search query)\s*:\s*', '', text, flags=re.I)
    return text.strip().strip('"\'`').strip()


def rewrite_followup(client, history: list[dict], question: str) -> str:
    """A follow-up rewritten as a standalone question, using the last few turns."""
    if not history:
        return question
    conversation = '\n'.join(f'User: {t["question"]}\nAssistant: {t["answer"]}' for t in history[-3:])
    reply = client.chat([{'role': 'system', 'content': FOLLOWUP_PROMPT},
                         {'role': 'user', 'content': f'Conversation:\n{conversation}\n\nLatest question: {question}'}])
    rewritten = _clean(reply.get('content', ''))
    if not rewritten or len(rewritten) > 4 * len(question) + 200:
        return question
    return rewritten


def search_query(client, request: str) -> str:
    """A short keyword query for document search."""
    rewritten = _clean(client.chat([{'role': 'system', 'content': SEARCH_PROMPT},
                                    {'role': 'user', 'content': request}]).get('content', ''))
    return rewritten if 0 < len(rewritten.split()) <= 12 else request
