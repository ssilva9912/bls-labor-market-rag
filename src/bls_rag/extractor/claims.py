"""BLS claim checker: is a statistical claim supported by a report page?

It builds on the figure extractor:
1. The model turns the claim into the question it answers and the figure it states. Code checks that
   the figure really appears in the claim.
2. The figure extractor reads the page's figure for that question, with all its checks.
3. Code compares the two numbers at the precision the claim was written, and decides the verdict.

The model never decides the verdict. Verdicts:
- `supported`: the page's figure equals the claim's;
- `contradicted`: the page gives a different figure;
- `unverifiable`: the page does not contain it, or no figure could be checked.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable
from urllib.error import URLError

from bls_rag.extractor import core

PARSE_PROMPT = """You turn a claim about a statistic into the question it answers and the figure it states.

Rules:
- "question" asks for the figure the claim states, naming the place, the measure and the period exactly as the claim does. Do not include the claimed number in the question.
- "claimed_value" is the claim's figure exactly as written in the claim, with its unit words, e.g. "4.6%", "$55,000", "8.1 million", "256,000".
- If the claim states more than one figure, use the first.
- Reply with JSON only."""

PARSE_TEMPLATE = 'Claim: {claim}'

PARSE_RETRY = """Your previous reply could not be accepted:
{problems}
Read the claim again and reply with corrected JSON."""

PARSE_SCHEMA = {
    'type': 'object',
    'properties': {'question': {'type': 'string'}, 'claimed_value': {'type': 'string'}},
    'required': ['question', 'claimed_value'],
}

SCALE = {'thousand': 1e3, 'million': 1e6, 'billion': 1e9}
YEAR = re.compile(r'^(?:19|20)\d{2}$')


@dataclass
class ClaimCheck:
    status: str                         # ok | invalid_input | error
    verdict: str | None = None          # supported | contradicted | unverifiable (status ok only)
    claim: str = ''
    question: str | None = None         # what the model asked the page
    claimed_value: str | None = None    # verified to appear in the claim
    page_value: str | None = None       # the figure the page gives, as written there
    quote: str | None = None            # the page line it comes from, verified by the extractor
    explanation: str | None = None      # written by code, not the model
    source: str | None = None
    error: str | None = None
    attempts: int = 0                   # model calls, the extractor's included
    seconds: float = 0.0
    problems: list[str] = field(default_factory=list)
    extraction: dict | None = None      # the extractor's full result

    def to_dict(self) -> dict:
        return asdict(self)


def figures(text: str) -> list[str]:
    """The numbers a text states, leaving out bare four-digit years."""
    return [n for n in core.NUMERAL.findall(text or '') if not YEAR.match(n.replace(',', ''))]


def magnitude(value: str, unit: str | None = None, page: str = '') -> tuple[float, int, float] | None:
    """(numeral, decimals written, scale) for "7.6 million" -> (7.6, 1, 1e6); None without a number.

    The scale comes from the value's own words, which the extractor keeps as written ("7.6 million").
    A separate unit counts only if the page says so, as a table header does ("in thousands"): the
    model once labelled the sentence figure "256,000" with the unit "thousands", and scaling it again
    turned a supported claim into a contradicted one.
    """
    match = core.NUMERAL.search(value or '')
    if not match:
        return None
    written = match.group(0).replace(',', '')
    decimals = len(written.split('.')[1]) if '.' in written else 0
    scale = next((s for word, s in SCALE.items() if word in (value or '').lower()), None)
    if scale is None and unit:
        scale = next((s for word, s in SCALE.items() if word in unit.lower()
                      and re.search(rf'\bin {word}s?\b', page or '', re.I)), None)
    return float(written), decimals, scale or 1.0


def compare(claimed: str, page_value: str, page_unit: str | None, page: str = '') -> bool:
    """Equal at the precision the claim was written: "7.6 million" matches 7.6 million and 7,612,000."""
    c, p = magnitude(claimed), magnitude(page_value, page_unit, page)
    if c is None or p is None:
        return False
    number, decimals, scale = c
    page_absolute = p[0] * p[2]
    return round(page_absolute / scale, decimals) == round(number, decimals)


def parse_problems(reply: dict, claim: str) -> list[str]:
    problems = []
    question, claimed = reply.get('question'), reply.get('claimed_value')
    if not isinstance(question, str) or not question.strip():
        problems.append('"question" is empty')
    elif len(question) > core.MAX_QUESTION_CHARS:
        problems.append('"question" is too long')
    if not isinstance(claimed, str) or not figures(claimed):
        problems.append('"claimed_value" contains no figure')
    elif core.numeral(figures(claimed)[0]) not in [core.numeral(n) for n in figures(claim)]:
        problems.append(f'"claimed_value" ({claimed}) is not a figure the claim states')
    return problems


def check_claim(claim: str, page_text: str, source: str = '', chat: Callable[[list[dict]], str] | None = None
                ) -> ClaimCheck:
    """Check one statistical claim against one report page. Never raises; status and error say what happened."""
    started = time.monotonic()
    claim, source = (claim or '').strip(), (source or '').strip()

    def done(result: ClaimCheck) -> ClaimCheck:
        result.claim, result.source, result.seconds = claim, source or None, round(time.monotonic() - started, 2)
        return result

    if not claim:
        return done(ClaimCheck('invalid_input', error='The claim is empty.'))
    if len(claim) > core.MAX_QUESTION_CHARS:
        return done(ClaimCheck('invalid_input', error=f'The claim is longer than {core.MAX_QUESTION_CHARS} characters.'))
    if not figures(claim):
        return done(ClaimCheck('invalid_input', error='The claim states no figure to check.'))
    if not core.clean_page(page_text or ''):
        return done(ClaimCheck('invalid_input', error='The page text is empty.'))

    def parse(messages: list[dict]) -> str:
        return chat(messages) if chat else core.ollama_chat(messages, schema=PARSE_SCHEMA)

    messages = [{'role': 'system', 'content': PARSE_PROMPT}, {'role': 'user', 'content': PARSE_TEMPLATE.format(claim=claim)}]
    problems: list[str] = []
    reply = None
    for attempt in range(1, core.ATTEMPTS + 1):
        try:
            text = parse(messages)
        except (URLError, ConnectionError, TimeoutError, OSError) as exc:
            return done(ClaimCheck('error', error=f'The model server could not be reached: {exc}', attempts=attempt,
                                   problems=problems))
        try:
            reply = json.loads(text)
            issues = parse_problems(reply, claim) if isinstance(reply, dict) else ['the reply is not a JSON object']
        except ValueError:
            issues = ['the reply is not a JSON object']
        if not issues:
            break
        problems.append(f'reading the claim, attempt {attempt}: ' + '; '.join(issues))
        messages += [{'role': 'assistant', 'content': text},
                     {'role': 'user', 'content': PARSE_RETRY.format(problems='\n'.join(f'- {i}' for i in issues))}]
        reply = None
    if reply is None:
        return done(ClaimCheck('error', error='The model could not turn the claim into a checkable question.',
                               attempts=core.ATTEMPTS, problems=problems))
    parse_calls = len(problems) + 1

    question, claimed = reply['question'].strip(), reply['claimed_value'].strip()
    extraction = core.extract_figure(question, page_text, source, chat=chat)
    result = ClaimCheck('ok', claim=claim, question=question, claimed_value=claimed, extraction=extraction.to_dict(),
                        attempts=parse_calls + extraction.attempts, problems=problems + extraction.problems)
    if extraction.status == 'invalid_input':
        result.status, result.error = 'error', f'The question made from the claim was rejected: {extraction.error}'
        return done(result)
    if extraction.status == 'error':
        result.verdict = 'unverifiable'
        result.explanation = f'No figure from the page could be checked ({extraction.error})'
        return done(result)
    if extraction.status == 'not_found':
        result.verdict = 'unverifiable'
        result.explanation = 'The page does not contain this figure.'
        return done(result)
    result.page_value, result.quote = extraction.value, extraction.quote
    if compare(claimed, extraction.value, extraction.unit, page_text):
        result.verdict = 'supported'
        result.explanation = f'The page gives {extraction.value}, matching the claim\'s {claimed}.'
    else:
        result.verdict = 'contradicted'
        result.explanation = f'The page gives {extraction.value}; the claim says {claimed}.'
    return done(result)
