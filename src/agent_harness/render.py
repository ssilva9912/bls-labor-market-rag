"""Markdown rendering of agent results, shared by the Gradio and Streamlit interfaces."""
from __future__ import annotations

import re
from typing import Callable

STATUS = {
    'verified': ('✅ Verified', 'Every figure matches the evidence it cites.'),
    'unverified': ('⚠️ Not verified', 'The checker found problems; treat the figures with care.'),
    'abstained': ('ℹ️ Declined', 'The tools do not answer this question.'),
    'memory': ('🧠 Memory', ''),
    'blocked': ('⛔ Blocked', 'The input guard refused this question; nothing was run.'),
    'failed': ('❌ Failed', 'The run did not finish.'),
}
KIND = {'run_sql': 'SQL', 'calculate': 'Calculator'}


def kind_of(tool: str) -> str:
    return 'MCP' if '__' in tool else KIND.get(tool, 'Search' if 'search' in tool else 'Tool')


def table(text: str) -> str:
    """A 'col | col' SQL result as a Markdown table (notes kept as text)."""
    lines = [line for line in text.splitlines() if line.strip()]
    rows = [line for line in lines if not line.startswith('(') and not line.startswith('The query')]
    notes = [line for line in lines if line not in rows]
    if not rows:
        return '\n'.join(notes)
    cells = [[c.replace('|', '/') for c in r.split(' | ')] for r in rows]
    out = ['| ' + ' | '.join(cells[0]) + ' |', '|' + '---|' * len(cells[0])]
    out += ['| ' + ' | '.join(row) + ' |' for row in cells[1:]]
    return '\n'.join(out + ([''] + notes if notes else []))


def page_link(source: str, link: Callable[[str, int], str] | None) -> str:
    match = re.match(r'^(.+\.pdf) pp?\. (\d+)', source)
    if not match or link is None:
        return source
    return f'[{match.group(1)} p. {match.group(2)}]({link(match.group(1), int(match.group(2)))})'


def answer_markdown(result: dict) -> str:
    label, note = STATUS.get(result.get('status'), (result.get('status', ''), ''))
    parts = [f'**{label}**' + (f' · {note}' if note else '')]
    if result.get('standalone_question'):
        parts.append(f'*Interpreted as: {result["standalone_question"]}*')
    parts.append(result.get('answer') or result.get('error') or '(no answer)')
    if result.get('status') == 'unverified' and result.get('issues'):
        parts.append('**Checker:**\n' + '\n'.join(f'- {i}' for i in result['issues']))
    withheld = [c for c in result.get('guard') or [] if c['blocked'] and c['source'] != 'question']
    if withheld:
        parts.append('**Withheld by the input guard** (read like instructions, not data):\n'
                     + '\n'.join(f'- {c["where"] or c["source"]}: “{c["sentence"][:160]}”' for c in withheld))
    if result.get('memories') and result.get('status') != 'memory':
        parts.append('Memory used: ' + '; '.join(result['memories']))
    if result.get('status') != 'memory':
        meta = [f'{result.get("seconds", 0)} s', f'{result.get("tool_calls", 0)} tool calls',
                f'{result.get("model_calls", 0)} model calls']
        if result.get('model'):
            meta.append(result['model'] + (f' + {result["helper_model"]}' if result.get('helper_model') else ''))
        if result.get('revised'):
            meta.append('revised once after review')
        parts.append(f'<sub>{" · ".join(meta)}</sub>')
    return '\n\n'.join(parts)


def evidence_markdown(result: dict, link: Callable[[str, int], str] | None = None) -> str:
    blocks = []
    for e in result.get('evidence') or []:
        sources = ', '.join(page_link(s, link) for s in e.get('sources') or [])
        head = f'**[{e["id"]}] {kind_of(e["tool"])}**: `{e["request"][:200]}`' + (f' — {sources}' if sources else '')
        body = table(e['text']) if e['tool'] == 'run_sql' else '```\n' + e['text'][:1200] + '\n```'
        blocks.append(f'{head}\n\n{body}')
    return '\n\n'.join(blocks)


def step_markdown(step: dict) -> tuple[str, str]:
    """(title, body) for one tool call from a trace or a live event."""
    arguments, output = step.get('arguments') or {}, step.get('output') or ''
    request = arguments.get('query') or arguments.get('expression') or str(arguments)
    kind = kind_of(step.get('tool', ''))
    if output.startswith('Error'):
        return f'{kind} · error', f'`{request[:300]}`\n\n{output}'
    if output.startswith('You already'):
        return f'{kind} · repeated', output
    if kind == 'SQL':
        body = output.split('\n', 1)[1] if output.startswith('[Q') else output
        body, _, note = body.partition(' Note: ')
        return 'SQL', f'```sql\n{request}\n```\n{table(body)}' + (f'\n\n*{note}*' if note else '')
    if kind == 'Calculator':
        return 'Calculator', f'`{output.split("] ", 1)[-1]}`'
    if kind == 'Search':
        pages = re.findall(r'^\[(D\d+)\] (.+?\.pdf), page (\d+):', output, re.M)
        return 'Search', f'“{request}”\n\n' + ', '.join(f'{d}: {f} p. {p}' for d, f, p in pages)
    return f'{kind} · {step.get("tool")}', f'`{request[:300]}`\n\n{output[:800]}'
