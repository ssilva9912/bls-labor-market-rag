"""The outbound wall: what may leave the computer in a call to an outside server.

A call to an external tool (an MCP server) can carry only words that appear in:
- the user's question (after follow-up rewriting);
- that server's own text: its tool descriptions and schemas, and what it returned earlier in this run.

It cannot carry words from the user's memories, from earlier answers, or from the agent's own
tools. That includes SQL rows and calculator lines, because a model can make those repeat any text
it chooses, for example ``SELECT 'my salary' AS x``.

The rule is plain code, so it works whatever the model believes. A fooled model can still choose
*among* allowed words, which is a very slow covert channel: a few bits per call, ten calls per
question. If the user wants something private to go out, they type it in the question.

An optional ``approve(tool, arguments)`` callback adds a human check on top, for calls that pass the
rule.
"""
from __future__ import annotations

import json
import re

TOKEN = re.compile(r'[A-Za-z]+|\d[\d,.]*\d|\d')
COMMON = frozenset('a an the of for and or in on at to with by from as is are be this that it its'.split())


def _norm(token: str) -> str:
    token = token.lower()
    if token[0].isdigit():
        return token.replace(',', '').rstrip('.')
    return token[:-1] if len(token) > 3 and token.endswith('s') else token   # developers ~ developer


def words(text: str) -> set[str]:
    return {_norm(t) for t in TOKEN.findall(text or '')}


def argument_text(arguments: dict) -> str:
    return ' '.join(v if isinstance(v, str) else json.dumps(v) for v in (arguments or {}).values())


def check(arguments: dict, allowed: str) -> list[str]:
    """The words in a call's arguments that are not allowed out; an empty list means the call may go."""
    return sorted(words(argument_text(arguments)) - words(allowed) - COMMON)


def refusal(blocked: list[str]) -> str:
    shown = ', '.join(blocked[:8]) + (' ...' if len(blocked) > 8 else '')
    return ('Blocked: this call to an outside server contains words that are not in the user\'s question or in the '
            f'server\'s own text ({shown}). Do not send the user\'s memories or other private details to outside '
            'tools. Send only what the user asked about, or reply DONE.')


DECLINED = 'The user did not approve this call to an outside server. Continue with other evidence or reply DONE.'
