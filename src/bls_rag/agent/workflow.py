"""The agent: research (tool calls) -> write (cited draft) -> review (number check) -> one revision.

Research is the only step where the model chooses actions. Writing sees only the
evidence the tools returned. Review is deterministic code: every figure in the
draft must match a figure in the evidence, every cited id must exist, and
preliminary figures must be called preliminary. A draft that fails gets one
revision with the problems listed; if it still fails it is returned marked
unverified, with the problems attached, rather than silently.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from urllib.request import Request, urlopen

from bls_rag.agent import database
from bls_rag.agent.tools import DEFINITIONS, Evidence, Toolbox
from bls_rag.config import config
from bls_rag.generation import ABSTENTION

MAX_TURNS = 6        # research turns (each may contain several tool calls)
MAX_TOOL_CALLS = 10


def schema_text(path=None) -> str:
    db = sqlite3.connect(f'file:{(path or database.ensure()).as_posix()}?mode=ro', uri=True)
    try:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]
        lines = [f'{t}({", ".join(c[1] for c in db.execute(f"PRAGMA table_info({t})"))})' for t in tables]
    finally:
        db.close()
    return '\n'.join(lines) + '\n\n' + database.DESCRIPTION


RESEARCH_PROMPT = """You are the research step of a labor-market analyst agent. Gather the evidence needed to answer \
the user's question by calling tools. You do not write the final answer.

SQLite database:
{schema}

Rules:
- Every figure must come from a tool result. Never state numbers from memory.
- run_sql for figures in the tables; search_reports for definitions, footnotes and anything not in the tables; \
calculate for every difference, ratio, percentage or count you would otherwise work out yourself.
- When comparing states, filter area_type = 'state' so regions, the national row, DC and Puerto Rico are excluded.
- Select the figures themselves along with the names (e.g. area and unemployment_rate_2024), not names alone.
- Names may not match exactly: if a query returns no rows, search with LIKE '%keyword%'. Do not filter on source_file or source_page.
- When you have everything needed, stop calling tools and reply with the single word DONE.
- If the tables and reports cannot answer the question, reply DONE without guessing."""

WRITE_PROMPT = f"""You are the writing step of a labor-market analyst agent. Answer the question using ONLY the \
evidence provided. Rules:
- Answer in one to four sentences.
- Cite the evidence id after each sentence that states a figure, e.g. [Q1] or [Q1][C2].
- Copy figures exactly as they appear in the evidence. Annual table counts are in thousands: write "182 thousand", \
not a converted number. Use a calculator result [C#] for any difference, ratio or percentage.
- State a difference as a positive amount and say which is higher or lower.
- If a figure is preliminary, say so.
- Each SQL result answers the query shown with it, and its note says how the rows were chosen: a query sorted \
highest first with LIMIT 1 returns the single highest row. If any evidence item holds the figures asked for, answer.
- Only if no evidence item answers the question, reply exactly: "{ABSTENTION}"
- Cite only ids that appear in the evidence. Never invent an id such as [C1] for arithmetic you did yourself.
- Do not add a sources list; it is added for you."""


# ---- model client -------------------------------------------------------------

class Ollama:
    def __init__(self, model: str | None = None, settings: dict | None = None):
        self.settings = settings or config(**({'chat_model': model} if model else {}))
        self.model = self.settings['chat_model']
        self.calls, self.eval_tokens, self.seconds = 0, 0, 0.0

    def chat(self, messages: list[dict], tools: list | None = None) -> dict:
        body = {'model': self.model, 'messages': messages, 'stream': False, 'keep_alive': self.settings['keep_alive'],
                'options': {'temperature': self.settings['temperature'], 'seed': self.settings['seed'],
                            'num_ctx': self.settings['num_ctx'], 'num_predict': self.settings['max_output_tokens']}}
        if tools:
            body['tools'] = tools
        request = Request(self.settings['ollama_base_url'] + '/api/chat', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        started = time.monotonic()
        with urlopen(request, timeout=self.settings['request_timeout_seconds']) as response:
            data = json.load(response)
        self.calls += 1
        self.seconds += time.monotonic() - started
        self.eval_tokens += data.get('eval_count') or 0
        return data['message']


def text_tool_calls(content: str) -> list[dict]:
    """Llama 3.1 sometimes writes a tool call as JSON text instead of a structured call; recover it."""
    calls = []
    for match in re.finditer(r'\{[^{}]*"name"\s*:\s*"(\w+)"[^{}]*"(?:parameters|arguments)"\s*:\s*(\{[^{}]*\})[^{}]*\}',
                             content or ''):
        try:
            calls.append({'function': {'name': match.group(1), 'arguments': json.loads(match.group(2))}})
        except ValueError:
            continue
    return calls


# ---- review ----------------------------------------------------------------------------

FIGURE = re.compile(r'(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(million|thousand|billion))?', re.I)
SCALE = {'thousand': 1e3, 'million': 1e6, 'billion': 1e9}
CITATION = re.compile(r'\[((?:[QDC]\d+\s*,?\s*)+)\]')


def figures(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) for each number in text, skipping citation ids and years."""
    text = CITATION.sub(' ', text)
    found = []
    for match in FIGURE.finditer(text):
        whole, decimals, unit = match.group(1).replace(',', ''), match.group(2) or '', (match.group(3) or '').lower()
        value = float(f'{whole}.{decimals}' if decimals else whole) * SCALE.get(unit, 1)
        if not decimals and not unit and 1990 <= value <= 2035:
            continue  # a year
        found.append((match.group(0).strip(), value, len(decimals)))
    return found


def supported(value: float, decimals: int, written: str, pool: list[float]) -> bool:
    """True if some evidence figure equals this one at the precision it was written (or in thousands)."""
    unit = next((u for u in SCALE if u in written.lower()), None)
    for candidate in pool:
        for scaled in (candidate, candidate * 1000):  # annual table counts are in thousands
            if unit:  # "7.6 million" or "182 thousand": compare at the written precision in that unit
                if round(scaled / SCALE[unit], decimals) == round(value / SCALE[unit], decimals):
                    return True
            elif round(scaled, decimals) == round(value, decimals):
                return True
    return False


def review(answer: str, evidence: list[Evidence], question: str) -> list[str]:
    if ABSTENTION in answer:
        return []
    if not evidence:
        return ['No evidence was gathered, so no figure can be checked.']
    known = {e.id: e for e in evidence}
    issues = []
    cited = {i.strip() for group in CITATION.findall(answer) for i in group.replace(',', ' ').split()}
    for missing in sorted(cited - set(known)):
        issues.append(f'Cites [{missing}], which is not in the evidence.')
    asked = [value for _, value, _ in figures(question)]
    for sentence in re.split(r'(?<=[.!?])\s+', answer):
        numbers = [f for f in figures(sentence) if f[1] >= 10 or f[2] > 0]  # ignore 1-9 used as counts/ordinals
        ids = {i.strip() for group in CITATION.findall(sentence) for i in group.replace(',', ' ').split()}
        if numbers and not ids:
            issues.append(f'This sentence states a figure without citing evidence: "{sentence.strip()[:120]}"')
        # A figure must appear in the evidence this sentence cites (or in the question itself).
        pool = asked + [value for i in ids if i in known for _, value, _ in figures(known[i].text)]
        for written, value, decimals in numbers:
            if ids and not supported(value, decimals, written, pool):
                issues.append(f'"{written}" is not in the evidence this sentence cites ({", ".join(sorted(ids))}); '
                              'if it is a difference or ratio, it needs a calculator result.')
    sourced = asked + [value for e in evidence if e.tool != 'calculate' for _, value, _ in figures(e.text)]
    sourced += [value for e in evidence if e.tool == 'calculate'  # a result may feed the next calculation
                for _, value, _ in figures(e.text.rsplit('=', 1)[-1])]
    for e in evidence:
        if e.tool == 'calculate' and e.id in cited:
            for written, value, decimals in figures(e.request):
                if (value >= 10 or decimals) and value != 100 and not supported(value, decimals, written, sourced):
                    issues.append(f'[{e.id}] uses {written}, which is not a figure from the tables or reports.')
    cited_items = [known[i] for i in cited if i in known] or evidence
    if any('preliminary' in e.caveats for e in cited_items) and 'preliminar' not in answer.lower():
        issues.append('The answer uses December 2024 monthly figures but does not say they are preliminary.')
    return issues


# ---- the workflow --------------------------------------------------------------------------

@dataclass
class Result:
    question: str
    answer: str
    status: str                      # verified | unverified | abstained | failed
    issues: list[str]
    evidence: list[dict]
    trace: list[dict]
    model: str
    seconds: float
    model_calls: int
    tool_calls: int
    output_tokens: int
    draft: str = ''
    revised: bool = False
    error: str | None = None
    sources: list[str] = field(default_factory=list)


def describe_sql(statement: str) -> str:
    """A plain-language note on how a query chose its rows, so the writer can read a one-row result."""
    notes = []
    order = re.search(r'(?is)\border\s+by\s+([\w.]+)(\s+desc|\s+asc)?', statement)
    limit = re.search(r'(?is)\blimit\s+(\d+)', statement)
    if order:
        direction = 'highest' if (order.group(2) or '').strip().lower() == 'desc' else 'lowest'
        notes.append(f'rows sorted by {order.group(1)}, {direction} first')
    if limit:
        n = int(limit.group(1))
        notes.append('this is the single top row' if n == 1 and order else f'only the first {n} rows')
    if re.search(r'(?is)^\s*select\s+count\s*\(', statement):
        notes.append('this is a count of matching rows')
    return f' ({"; ".join(notes)})' if notes else ''


def evidence_block(evidence: list[Evidence]) -> str:
    parts = []
    for e in evidence:
        label = {'run_sql': f'SQL: {e.request}{describe_sql(e.request)}', 'calculate': 'Calculator',
                 'search_reports': ', '.join(e.sources)}[e.tool]
        parts.append(f'[{e.id}] {label}\n{e.text}' + ('\n(December 2024 values are preliminary.)' if e.caveats else ''))
    return '\n\n'.join(parts) or '(no evidence was found)'


def run(question: str, model: str | None = None, client: Ollama | None = None, toolbox: Toolbox | None = None,
        on_step=None, on_event=None) -> Result:
    """Answer one question. on_step(kind, text) prints progress; on_event(dict) streams structured steps."""
    client = client or Ollama(model)
    toolbox = toolbox or Toolbox()
    note = on_step or (lambda kind, detail: None)
    emit = on_event or (lambda event: None)
    started, trace, error = time.monotonic(), [], None
    tool_calls = 0

    messages = [{'role': 'system', 'content': RESEARCH_PROMPT.format(schema=schema_text(toolbox.db_path))},
                {'role': 'user', 'content': question}]

    def research(turns: int) -> None:
        """The model calls tools until it says DONE or runs out of turns."""
        nonlocal tool_calls
        emit({'kind': 'phase', 'phase': 'research'})
        for _ in range(turns):
            reply = client.chat(messages, DEFINITIONS)
            calls = reply.get('tool_calls') or text_tool_calls(reply.get('content', ''))
            if not calls:
                trace.append({'step': 'research', 'say': (reply.get('content') or '').strip()[:300]})
                messages.append({'role': 'assistant', 'content': reply.get('content') or 'DONE'})
                return
            messages.append({'role': 'assistant', 'content': reply.get('content', ''), 'tool_calls': calls})
            for call in calls:
                name, arguments = call['function']['name'], call['function'].get('arguments') or {}
                if isinstance(arguments, str):
                    arguments = json.loads(arguments or '{}')
                tool_calls += 1
                output = (toolbox.call(name, arguments) if tool_calls <= MAX_TOOL_CALLS
                          else 'Tool budget used up. Reply DONE.')
                trace.append({'step': 'tool', 'tool': name, 'arguments': arguments, 'output': output[:600]})
                emit({'kind': 'tool', 'tool': name, 'arguments': arguments, 'output': output[:1500]})
                note('tool', f'{name} {json.dumps(arguments)[:160]}\n    -> {output[:200].replace(chr(10), " / ")}')
                messages.append({'role': 'tool', 'content': output, 'tool_name': name})

    def write(feedback: str = '') -> str:
        """A cited answer written from the evidence only."""
        # Evidence first and the question last: with the question first, Llama 3.1 8B declined questions
        # its evidence answered (a one-row "highest state" result).
        prompt = f'Evidence:\n{evidence_block(toolbox.evidence)}'
        if feedback:
            prompt += f'\n\nA checker rejected the previous answer:\n{feedback}'
        prompt += f'\n\nQuestion: {question}\nAnswer the question from the evidence above.'
        emit({'kind': 'phase', 'phase': 'revise' if feedback else 'write'})
        return (client.chat([{'role': 'system', 'content': WRITE_PROMPT},
                             {'role': 'user', 'content': prompt}]).get('content') or '').strip()

    try:
        research(MAX_TURNS)                                   # 1. research
        draft = answer = write()                              # 2. write
        note('draft', draft)
        emit({'kind': 'draft', 'text': draft})
        issues = review(answer, toolbox.evidence, question)   # 3. review
        emit({'kind': 'review', 'issues': issues})
        revised = False
        if issues:  # back to research for anything missing (e.g. a calculation), then rewrite once
            note('review', '; '.join(issues))
            feedback = f'Draft answer: {draft}\nProblems:\n- ' + '\n- '.join(issues)
            messages.append({'role': 'user', 'content': feedback + '\nCall tools for any missing figure or '
                             'calculation, then reply DONE.'})
            research(2)
            answer, revised = write(feedback), True
            emit({'kind': 'draft', 'text': answer, 'revision': True})
            issues = review(answer, toolbox.evidence, question)
            emit({'kind': 'review', 'issues': issues, 'final': True})
            note('revision', answer)
        status = 'abstained' if ABSTENTION in answer else 'unverified' if issues else 'verified'
    except Exception as exc:  # report the failure as a result, never as a fabricated answer
        error, answer, draft, issues, revised, status = f'{type(exc).__name__}: {exc}', '', '', [], False, 'failed'

    cited = {i.strip() for group in CITATION.findall(answer) for i in group.replace(',', ' ').split()}
    sources = sorted({s for e in toolbox.evidence if e.id in cited for s in e.sources})
    return Result(question, answer, status, issues, [asdict(e) for e in toolbox.evidence], trace, client.model,
                  round(time.monotonic() - started, 1), client.calls, tool_calls, client.eval_tokens, draft, revised,
                  error, sources)


def render(result: Result) -> str:
    lines = [result.answer or f'(no answer: {result.error})', '']
    labels = {'verified': 'Checked: every figure matches the evidence.',
              'unverified': 'NOT VERIFIED: ' + ' '.join(result.issues),
              'abstained': 'The agent could not answer from the tables and reports.',
              'failed': f'The run failed: {result.error}'}
    lines.append(labels[result.status])
    if result.evidence:
        lines.append('\nEvidence:')
        for e in result.evidence:
            where = f' ({"; ".join(e["sources"])})' if e['sources'] else ''
            lines.append(f'  [{e["id"]}] {e["tool"]}: {e["request"][:140]}{where}')
    return '\n'.join(lines)
