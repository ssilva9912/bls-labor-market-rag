"""BLS figure extractor: one statistic from one report page, as validated JSON, or a clear "not found".

The model reads the page and proposes an answer. Plain code then checks it before anything is returned:
- the reply must be JSON in the agreed shape;
- the quoted line must appear word for word in the page text that was sent;
- the quote must contain words (a row label or a sentence), not just numbers;
- the value must appear inside that quote, and its number must parse;
- in a table row, the value must sit under the period the question asks for (periods.py).

A reply that fails is sent back once with the problems listed. If it fails again, the result is an
error with the reasons. An unchecked figure is never returned.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable
from urllib.error import URLError
from urllib.request import Request, urlopen

from bls_rag.extractor.periods import column_problem

MODEL = os.environ.get('EXTRACTOR_MODEL', 'llama3.1:8b')
OLLAMA_URL = os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
MAX_QUESTION_CHARS = 500
MAX_PAGE_CHARS = 12_000
ATTEMPTS = 2          # the first answer, and one retry with the problems listed

SYSTEM_PROMPT = """You extract one statistic from one page of a U.S. Bureau of Labor Statistics (BLS) report.

Rules:
- Use ONLY the page text you are given. Never use outside knowledge, and never estimate.
- Answer with exactly one figure: the one the question asks for.
- "value" is the figure exactly as written on the page, with its unit words, e.g. "4.5", "$50,090", "7.8 million", "256,000".
- "quote" is the shortest complete line or sentence from the page that contains the value, copied character for character.
- Tables: find the row for the place or category asked, then the column for the measure and period asked. Column headings can be several lines above the row. In "evidence", name the row and the column you used.
- If the page does not contain the figure asked for, set "found" to false and "value", "number", "unit", "quote" and "evidence" to null. Do not guess.
- Reply with JSON only."""

USER_TEMPLATE = """Question: {question}
Source: {source}

Page text:
<<<
{page_text}
>>>"""

RETRY_TEMPLATE = """Your previous reply could not be accepted:
{problems}
Read the page again and reply with corrected JSON. If the page does not contain the figure, set "found" to false."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'found': {'type': 'boolean'},
        'value': {'type': ['string', 'null']},
        'number': {'type': ['number', 'null']},
        'unit': {'type': ['string', 'null']},
        'quote': {'type': ['string', 'null']},
        'evidence': {'type': ['string', 'null']},
    },
    'required': ['found', 'value', 'number', 'unit', 'quote', 'evidence'],
}

NUMERAL = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
LEADERS = re.compile(r'(?:\s?\.){3,}')   # the dot leaders in BLS tables: "Washington ........ 4.5"
SPLIT_THOUSANDS = re.compile(r'(?<=\d), (?=\d{3}\b)')   # PDF text often reads "6, 296" for "6,296"
DROP_CAP = re.compile(r'(^|\n)([A-Z])\n(?=[a-z])')       # a large first letter extracted on its own line: "T\nhe"
SPACE = re.compile(r'\s+')


@dataclass
class Extraction:
    status: str                       # ok | not_found | invalid_input | error
    found: bool = False
    value: str | None = None          # as written on the page, e.g. "7.8 million"
    number: float | None = None       # the numeral in value, e.g. 7.8
    unit: str | None = None
    quote: str | None = None          # verbatim from the page; checked by code
    evidence: str | None = None       # the row and column used, in the model's words; not checked
    source: str | None = None
    error: str | None = None
    attempts: int = 0
    seconds: float = 0.0
    problems: list[str] = field(default_factory=list)   # what failed validation on each rejected attempt

    def to_dict(self) -> dict:
        return asdict(self)


def clean_page(text: str) -> str:
    """Undo PDF text-extraction artefacts: table dot leaders, runs of spaces, numbers split after their comma
    ("6, 296" -> "6,296") and a decorative first letter on its own line ("T" / "he number" -> "The number").

    Words and figures are otherwise unchanged. The model reads this text, and quotes are checked against it.
    """
    lines = (SPLIT_THOUSANDS.sub(',', SPACE.sub(' ', LEADERS.sub(' … ', line))).strip() for line in text.splitlines())
    return DROP_CAP.sub(r'\1\2', '\n'.join(lines)).strip()


def _flat(text: str) -> str:
    return SPACE.sub(' ', text).strip().lower()


def numeral(value: str) -> float | None:
    match = NUMERAL.search(value or '')
    return float(match.group(0).replace(',', '')) if match else None


def validate(reply: dict, page_text: str, question: str = '') -> list[str]:
    """Problems with a reply; an empty list means it can be returned.

    With the question, a value from a table row is also checked against the period of its column.
    """
    problems = [f'"{k}" is missing' for k in SCHEMA['required'] if k not in reply]
    if problems:
        return problems
    if not isinstance(reply['found'], bool):
        return ['"found" must be true or false']
    if not reply['found']:
        return []
    value, quote = reply.get('value'), reply.get('quote')
    if not isinstance(value, str) or not value.strip():
        problems.append('"found" is true but "value" is empty')
    if not isinstance(quote, str) or not quote.strip():
        problems.append('"found" is true but "quote" is empty')
    if problems:
        return problems
    if _flat(quote) not in _flat(page_text):
        problems.append('the quote is not copied exactly from the page')
    if not re.search(r'[A-Za-z]{3,}', quote):
        problems.append('the quote is only numbers: include the row label or the words of the sentence')
    written = numeral(value)
    if written is None:
        problems.append(f'the value "{value}" contains no number')
    else:
        in_quote = [float(n.replace(',', '')) for n in NUMERAL.findall(quote)]
        if written not in in_quote:
            problems.append(f'the value "{value}" does not appear in the quote')
        if reply.get('number') is not None and float(reply['number']) != written:
            problems.append(f'"number" ({reply["number"]}) does not match the value "{value}"')
        if question and not problems:
            wrong_column = column_problem(question, written, quote, page_text)
            if wrong_column:
                problems.append(wrong_column)
    return problems


def ollama_chat(messages: list[dict], model: str = MODEL, url: str = OLLAMA_URL, timeout: float = 180,
                schema: dict | None = None) -> str:
    """One chat call to a local Ollama server with the reply constrained to a JSON schema (SCHEMA by default)."""
    body = {'model': model, 'messages': messages, 'stream': False, 'format': schema or SCHEMA,
            'options': {'temperature': 0, 'seed': 42, 'num_ctx': 8192, 'num_predict': 400}}
    if os.environ.get('EXTRACTOR_NUM_GPU'):   # 0 keeps the model on the CPU (slower, no GPU load)
        body['options']['num_gpu'] = int(os.environ['EXTRACTOR_NUM_GPU'])
    request = Request(url.rstrip('/') + '/api/chat', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)['message']['content']


def extract_figure(question: str, page_text: str, source: str = '', chat: Callable[[list[dict]], str] | None = None
                   ) -> Extraction:
    """Extract the figure the question asks for from one report page.

    chat(messages) -> reply text; the default calls the local Ollama model. Never raises for bad input,
    an unreachable model or a bad reply: the status and error say what happened.
    """
    started = time.monotonic()
    chat = chat or ollama_chat
    question, page_text, source = (question or '').strip(), page_text or '', (source or '').strip()

    def done(result: Extraction) -> Extraction:
        result.source, result.seconds = source or None, round(time.monotonic() - started, 2)
        return result

    if not question:
        return done(Extraction('invalid_input', error='The question is empty.'))
    if len(question) > MAX_QUESTION_CHARS:
        return done(Extraction('invalid_input', error=f'The question is longer than {MAX_QUESTION_CHARS} characters.'))
    page = clean_page(page_text)
    if not page:
        return done(Extraction('invalid_input', error='The page text is empty.'))
    if len(page) > MAX_PAGE_CHARS:
        return done(Extraction('invalid_input', error=f'The page text is longer than {MAX_PAGE_CHARS} characters: '
                                                      'pass one page, not a whole report.'))

    messages = [{'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': USER_TEMPLATE.format(question=question, source=source or 'not given',
                                                                 page_text=page)}]
    problems: list[str] = []
    for attempt in range(1, ATTEMPTS + 1):
        try:
            text = chat(messages)
        except (URLError, ConnectionError, TimeoutError, OSError) as exc:
            return done(Extraction('error', error=f'The model server could not be reached: {exc}', attempts=attempt,
                                   problems=problems))
        try:
            reply = json.loads(text)
            if not isinstance(reply, dict):
                raise ValueError('not a JSON object')
            issues = validate(reply, page, question)
        except ValueError:
            reply, issues = None, ['the reply is not a JSON object']
        if not issues:
            if not reply['found']:
                return done(Extraction('not_found', attempts=attempt, problems=problems))
            value = reply['value'].strip()
            return done(Extraction('ok', True, value, numeral(value), (reply.get('unit') or None),
                                   SPACE.sub(' ', reply['quote']).strip(), reply.get('evidence') or None,
                                   attempts=attempt, problems=problems))
        problems.append(f'attempt {attempt}: ' + '; '.join(issues))
        messages += [{'role': 'assistant', 'content': text},
                     {'role': 'user', 'content': RETRY_TEMPLATE.format(problems='\n'.join(f'- {i}' for i in issues))}]
    return done(Extraction('error', error='The model did not give an answer that passes the checks.',
                           attempts=ATTEMPTS, problems=problems))
