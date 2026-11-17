"""The agent's three tools: a read-only SQL query, a search of the report PDFs, and a calculator.

Each tool returns plain text for the model plus an ``Evidence`` record that the
writer cites by id (Q1, D1, C1) and the reviewer checks numbers against.
"""
from __future__ import annotations

import ast
import operator
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from bls_rag.agent import database

MAX_ROWS = 40
MAX_CELL_CHARS = 120
PAGE_CHARS = 1500  # per report page returned to the model; keeps several searches inside the context window
PRELIMINARY = re.compile(r'dec2024', re.I)


@dataclass
class Evidence:
    id: str
    tool: str
    request: str
    text: str
    sources: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)


class ToolError(Exception):
    """A problem the model can fix by changing its request; returned to it as text."""


# ---- SQL --------------------------------------------------------------------

def _readonly(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True, timeout=5)
    steps = [0]

    def budget():  # abort runaway queries (e.g. accidental cross joins)
        steps[0] += 1
        return 1 if steps[0] > 2000 else 0
    db.set_progress_handler(budget, 1000)
    return db


def run_sql(query: str, path: Path | None = None) -> tuple[str, list[str], list[str]]:
    """Run one SELECT; return (text table, sources, caveats)."""
    statement = query.strip().rstrip(';').strip()
    if not re.match(r'(?is)^(select|with)\b', statement) or ';' in statement:
        raise ToolError('Only a single SELECT (or WITH ... SELECT) statement is allowed.')
    db = _readonly(path or database.ensure())
    try:
        cursor = db.execute(statement)
        columns = [c[0] for c in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as exc:
        raise ToolError(f'SQL error: {exc}') from None
    finally:
        db.close()
    if not rows:
        return ('The query returned no rows. Names may be worded differently: try LIKE \'%keyword%\' on the '
                'area or occupation column, and do not filter on source_file.'), [], []
    more = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    def cell(value):
        if value is None:
            return 'NULL'
        if isinstance(value, float):  # hide float noise such as 0.30000000000000004
            return format_number(round(value, 6))
        return str(value)[:MAX_CELL_CHARS]
    lines = [' | '.join(columns)] + [' | '.join(cell(v) for v in row) for row in rows]
    if more:
        lines.append(f'(only the first {MAX_ROWS} rows are shown; add a WHERE clause or LIMIT)')
    sources = sorted({f'{row[columns.index("source_file")]} p. {row[columns.index("source_page")]}' for row in rows}
                     ) if {'source_file', 'source_page'} <= set(columns) else []
    caveats = ['preliminary'] if any(PRELIMINARY.search(c) for c in columns) or PRELIMINARY.search(statement) else []
    return '\n'.join(lines), sources, caveats


# ---- report search ------------------------------------------------------------

_store = None


def search_reports(query: str, pages: int = 3) -> list[dict]:
    """Top report pages for a query, using the project's hybrid retriever."""
    global _store
    from bls_rag import index, retrieval
    from bls_rag.config import config
    settings = config()
    if _store is None:
        _store = index.load_chroma()
    return retrieval.retrieve(query, _store, settings['retrieval_mode'], pages, settings['candidate_k'])


# ---- calculator ----------------------------------------------------------------

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}
_FUNCTIONS = {'round': round, 'abs': abs, 'min': min, 'max': max}


def calculate(expression: str) -> float:
    """Evaluate arithmetic only: numbers, + - * / ** %, parentheses, round/abs/min/max."""
    text = expression.replace(',', '').replace('$', '').strip()
    if len(text) > 300:
        raise ToolError('Expression too long.')
    try:
        tree = ast.parse(text, mode='eval')
    except SyntaxError:
        raise ToolError('Not an arithmetic expression. Use numbers and + - * / ( ).') from None

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ToolError('Exponent too large.')
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](evaluate(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
                and not node.keywords):
            return _FUNCTIONS[node.func.id](*(evaluate(a) for a in node.args))
        raise ToolError('Only numbers are allowed, not names: copy the values from the results, e.g. 5.6 - 4.5.')
    try:
        return evaluate(tree)
    except ZeroDivisionError:
        raise ToolError('Division by zero.') from None


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f'{value:.6g}' if abs(value) >= 1e-4 else f'{value:.6e}'


# ---- tool definitions shown to the model ------------------------------------------------

DEFINITIONS = [
    {'type': 'function', 'function': {
        'name': 'run_sql',
        'description': 'Run ONE read-only SQLite SELECT on the labor database and get the rows back. Use it for any '
                       'figure in the three tables: state or regional unemployment (annual or monthly) and national '
                       'occupation wages. Filter with WHERE; at most 40 rows are returned.',
        'parameters': {'type': 'object', 'required': ['query'],
                       'properties': {'query': {'type': 'string', 'description': 'A single SELECT statement'}}}}},
    {'type': 'function', 'function': {
        'name': 'search_reports',
        'description': 'Search the eight BLS report PDFs and get the most relevant pages. Use it for definitions, '
                       'footnotes, national headline figures, job openings, payrolls, projections, business '
                       'employment dynamics, or anything not in the tables.',
        'parameters': {'type': 'object', 'required': ['query'],
                       'properties': {'query': {'type': 'string', 'description': 'What to look for, in plain words'}}}}},
    {'type': 'function', 'function': {
        'name': 'calculate',
        'description': 'Evaluate an arithmetic expression exactly, e.g. "(181451 - 178204) / 178204 * 100". Use it '
                       'for every difference, ratio, percentage or sum instead of doing arithmetic yourself.',
        'parameters': {'type': 'object', 'required': ['expression'],
                       'properties': {'expression': {'type': 'string', 'description': 'Numbers and + - * / ( )'}}}}},
]


class Toolbox:
    """Runs tool calls and keeps the numbered evidence they produce."""

    def __init__(self, db_path: Path | None = None, search=search_reports):
        self.db_path, self.search = db_path, search
        self.evidence: list[Evidence] = []
        self.counts = {'Q': 0, 'D': 0, 'C': 0}

    def _next(self, prefix: str) -> str:
        self.counts[prefix] += 1
        return f'{prefix}{self.counts[prefix]}'

    def call(self, name: str, arguments: dict) -> str:
        """Run a tool; return the text the model sees (evidence ids included, or an error to fix)."""
        try:
            if name == 'run_sql':
                query = str(arguments.get('query', ''))
                text, sources, caveats = run_sql(query, self.db_path)
                item = Evidence(self._next('Q'), name, query, text, sources, caveats)
                self.evidence.append(item)
                note = ' Note: December 2024 values are preliminary.' if caveats else ''
                return f'[{item.id}] rows:\n{text}{note}'
            if name == 'search_reports':
                query = str(arguments.get('query', ''))
                parts = []
                for page in self.search(query):
                    item = Evidence(self._next('D'), name, query, page['content'][:PAGE_CHARS],
                                    [f'{page["source"]} p. {page["page"]}'])
                    self.evidence.append(item)
                    parts.append(f'[{item.id}] {page["source"]}, page {page["page"]}:\n{item.text}')
                return '\n\n'.join(parts) or 'No pages found.'
            if name == 'calculate':
                expression = str(arguments.get('expression', ''))
                if not expression:
                    raise ToolError('calculate takes one argument, "expression", as text, e.g. "142620 - 124590".')
                result = format_number(calculate(expression))
                item = Evidence(self._next('C'), name, expression, f'{expression} = {result}')
                self.evidence.append(item)
                return f'[{item.id}] {expression} = {result}'
            return f'Unknown tool {name!r}. Use run_sql, search_reports or calculate.'
        except ToolError as exc:
            return f'Error: {exc}'
