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
    asked = periods(question)
    added = periods(rewritten) - asked
    names_year, adds_month = any(p.isdigit() for p in asked), any(not p.isdigit() for p in added)
    if asked and added and (names_year or adds_month):
        return question  # the question names its own period; a rewrite may only add the year to a month
    return rewritten


# A year, a month or a quarter. Months compare by their first three letters, so "Dec" and "December" match.
PERIOD = re.compile(r'\b(?:(?:19|20)\d{2}|q[1-4]|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)\b', re.I)
MONTHS = ('january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
          'november', 'december', 'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'sept', 'oct', 'nov', 'dec')


def periods(text: str) -> set[str]:
    """The years, months and quarters a text names, e.g. {'2024', 'dec'} for "December 2024".

    The follow-up helper (Qwen 2.5 3B) rewrote a standalone "highest unemployment rate in 2024?" as
    "in December 2024", carrying the month over from the turn before, so the agent answered from the
    monthly table instead of the annual one. A question that names its own period keeps it.
    """
    found = set()
    for token in (t.lower() for t in PERIOD.findall(text)):
        if token[0].isdigit() or token[0] == 'q':
            found.add(token)
        elif token in MONTHS:
            found.add(token[:3])
    return found


def search_query(client, request: str) -> str:
    """A short keyword query for document search."""
    rewritten = _clean(client.chat([{'role': 'system', 'content': SEARCH_PROMPT},
                                    {'role': 'user', 'content': request}]).get('content', ''))
    return rewritten if 0 < len(rewritten.split()) <= 12 else request
