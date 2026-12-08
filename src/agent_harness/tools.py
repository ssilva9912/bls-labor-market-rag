"""Tools and the toolbox that runs them.

Every tool turns a model's call into (text for the model, evidence records). Evidence gets
an id the writer must cite (Q1 for a query, D1 for a document page, C1 for a calculation,
M1 for an external MCP tool) and the checker compares figures against.
"""
from __future__ import annotations

import ast
import operator
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent_harness.profile import Caveat


@dataclass
class Evidence:
    id: str
    tool: str
    request: str
    text: str
    sources: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    label: str = ''          # how the writer sees it introduced, e.g. "SQL: SELECT ... (rows sorted by ...)"
    trusted: bool = True     # False for text from outside the project's own data (an unknown page, an MCP server)


class ToolError(Exception):
    """A problem the model can fix by changing its request; returned to it as text."""


class Tool:
    """Base class. Subclasses set name, prefix, guidance and definition, and implement run()."""
    name = ''
    prefix = 'X'
    guidance = ''            # one research rule, e.g. "run_sql for figures in the tables"
    kind = 'tool'            # sql | search | calculator | mcp: how the interface shows it
    external = False         # True if a call sends its arguments off this computer (see outbound.py)

    @property
    def definition(self) -> dict:
        raise NotImplementedError

    def run(self, arguments: dict, new_id: Callable[[], str]) -> tuple[str, list[Evidence]]:
        raise NotImplementedError


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f'{value:.6g}' if abs(value) >= 1e-4 else f'{value:.6e}'


# ---- SQL ----------------------------------------------------------------------------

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


NO_ROWS = 'The query returned no rows.'


class SQLTool(Tool):
    """One read-only SELECT on a SQLite database, with a row cap and a budget against runaway queries."""
    prefix = 'Q'
    kind = 'sql'

    def __init__(self, path: Path | Callable[[], Path], description: str, name: str = 'run_sql',
                 guidance: str = 'run_sql for figures in the database tables',
                 sources: Callable | None = None, caveats: list[Caveat] | None = None, max_rows: int = 40,
                 empty_hint: str = "Names may be worded differently: try LIKE '%keyword%'."):
        self._path, self.description, self.name, self.guidance = path, description, name, guidance
        self.sources, self.caveats, self.max_rows, self.empty_hint = sources, caveats or [], max_rows, empty_hint

    @property
    def path(self) -> Path:
        return self._path() if callable(self._path) else self._path

    @property
    def definition(self) -> dict:
        return {'type': 'function', 'function': {
            'name': self.name, 'description': self.description,
            'parameters': {'type': 'object', 'required': ['query'],
                           'properties': {'query': {'type': 'string', 'description': 'A single SELECT statement'}}}}}

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(f'file:{self.path.as_posix()}?mode=ro', uri=True, timeout=5)
        steps = [0]

        def budget():  # abort runaway queries (e.g. accidental cross joins)
            steps[0] += 1
            return 1 if steps[0] > 2000 else 0
        db.set_progress_handler(budget, 1000)
        return db

    def schema(self) -> str:
        db = self.connect()
        try:
            tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]
            return '\n'.join(f'{t}({", ".join(c[1] for c in db.execute(f"PRAGMA table_info({t})"))})' for t in tables)
        finally:
            db.close()

    def query(self, query: str) -> tuple[str, list[str], list[str]]:
        """Run one SELECT; return (text table, sources, caveat names)."""
        statement = query.strip().rstrip(';').strip()
        if not re.match(r'(?is)^(select|with)\b', statement) or ';' in statement:
            raise ToolError('Only a single SELECT (or WITH ... SELECT) statement is allowed.')
        db = self.connect()
        try:
            cursor = db.execute(statement)
            columns = [c[0] for c in cursor.description]
            rows = cursor.fetchmany(self.max_rows + 1)
            sources = self.sources(db, statement, columns, rows[:self.max_rows]) if self.sources else []
        except sqlite3.Error as exc:
            hint = ''
            if 'no such column' in str(exc):
                tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
                hint = ''.join(f' Columns of {t}: {", ".join(c[1] for c in db.execute(f"PRAGMA table_info({t})"))}.'
                               for t in tables if re.search(rf'\b{re.escape(t)}\b', statement))
            raise ToolError(f'SQL error: {exc}.{hint}') from None
        finally:
            db.close()
        if not rows:
            return f'{NO_ROWS} {self.empty_hint}', [], []

        def cell(value):
            if value is None:
                return 'NULL'
            if isinstance(value, float):  # hide float noise such as 0.30000000000000004, but keep 4.0 as 4.0
                value = round(value, 6)
                return f'{value:.1f}' if value.is_integer() else format_number(value)
            return str(value)[:120]
        lines = [' | '.join(columns)] + [' | '.join(cell(v) for v in row) for row in rows[:self.max_rows]]
        if len(rows) > self.max_rows:
            lines.append(f'(only the first {self.max_rows} rows are shown)')
        caveats = [c.name for c in self.caveats if c.matches(statement, *columns)]
        return '\n'.join(lines), sources, caveats

    def run(self, arguments, new_id):
        """Rows become evidence; advice to the model (no rows, too many rows) stays out of it.

        The guard judges evidence. It once withheld the empty-result hint ("try LIKE '%keyword%' ...")
        as a 76% injection, which it is in form, so the model never got the advice meant for it.
        An empty result has nothing to cite anyway.
        """
        query = str(arguments.get('query', ''))
        text, sources, caveats = self.query(query)
        if text.startswith(NO_ROWS):
            return text, []
        item = Evidence(new_id(), self.name, query, text, sources, caveats, f'SQL: {query}{describe_sql(query)}')
        notes = ''.join(f' Note: {c.note}' for c in self.caveats if c.name in caveats)
        if text.endswith(' rows are shown)'):
            notes += ' Add a WHERE clause or LIMIT to see the rest.'
        return f'[{item.id}] rows:\n{text}{notes}', [item]


# ---- document search ---------------------------------------------------------------------

class SearchTool(Tool):
    """Search a document collection; search(query, n) returns [{'source', 'page', 'content'}]."""
    prefix = 'D'
    kind = 'search'

    def __init__(self, search: Callable[[str, int], list[dict]], description: str, name: str = 'search_documents',
                 guidance: str = 'search_documents for anything not in the database', pages: int = 3,
                 page_chars: int = 1500, rewrite: Callable[[str], str] | None = None,
                 trust: Callable[[str], bool] | None = None):
        self.search, self.description, self.name, self.guidance = search, description, name, guidance
        self.pages, self.page_chars, self.rewrite = pages, page_chars, rewrite
        self.trust = trust       # trust(source file) -> bool; None trusts every page

    @property
    def definition(self):
        return {'type': 'function', 'function': {
            'name': self.name, 'description': self.description,
            'parameters': {'type': 'object', 'required': ['query'],
                           'properties': {'query': {'type': 'string', 'description': 'What to look for, in plain words'}}}}}

    def run(self, arguments, new_id):
        query = str(arguments.get('query', ''))
        used = self.rewrite(query) if self.rewrite else query   # an optional small-model query rewrite
        parts, items = [], []
        for page in self.search(used, self.pages):
            where = f'{page["source"]} p. {page["page"]}'
            trusted = self.trust(page['source']) if self.trust else True
            item = Evidence(new_id(), self.name, used, page['content'][:self.page_chars], [where], [],
                            where if trusted else f'{where} (untrusted source)', trusted)
            items.append(item)
            parts.append(f'[{item.id}] {page["source"]}, page {page["page"]}:\n{item.text}')
        prefix = f'(searched for: {used})\n' if used != query else ''
        return prefix + ('\n\n'.join(parts) or 'No pages found.'), items


# ---- calculator --------------------------------------------------------------------------------

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}
_FUNCTIONS = {'round': round, 'abs': abs, 'min': min, 'max': max}
_OPERATIONS = {'subtract': '-', 'minus': '-', 'difference': '-', 'sub': '-', '-': '-', 'add': '+', 'plus': '+',
               'sum': '+', '+': '+', 'multiply': '*', 'times': '*', 'mul': '*', '*': '*', 'divide': '/', 'div': '/',
               'ratio': '/', '/': '/'}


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
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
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


def structured_expression(arguments: dict) -> str:
    """Small models often call the calculator as {"op": "subtract", "a": 5.6, "b": 4.5}; accept that shape
    for the four basic operations, with plain numbers only."""
    operation = str(arguments.get('op') or arguments.get('operation') or arguments.get('operator') or '').strip().lower()
    a, b = arguments.get('a', arguments.get('num1')), arguments.get('b', arguments.get('num2'))
    if operation not in _OPERATIONS or a is None or b is None:
        return ''
    numbers = [str(v).replace(',', '').replace('$', '').strip() for v in (a, b)]
    if not all(re.fullmatch(r'-?\d+(?:\.\d+)?', n) for n in numbers):
        raise ToolError('Use plain numbers copied from the results, e.g. {"expression": "124590 - 107440"}.')
    return f'{numbers[0]} {_OPERATIONS[operation]} {numbers[1]}'


class CalculatorTool(Tool):
    name = 'calculate'
    prefix = 'C'
    kind = 'calculator'
    guidance = 'calculate for every difference, ratio, percentage or count you would otherwise work out yourself'

    @property
    def definition(self):
        return {'type': 'function', 'function': {
            'name': self.name,
            'description': 'Evaluate an arithmetic expression exactly, e.g. "(181451 - 178204) / 178204 * 100". Use it '
                           'for every difference, ratio, percentage or sum instead of doing arithmetic yourself.',
            'parameters': {'type': 'object', 'required': ['expression'],
                           'properties': {'expression': {'type': 'string', 'description': 'Numbers and + - * / ( )'}}}}}

    def run(self, arguments, new_id):
        expression = str(arguments.get('expression', '')) or structured_expression(arguments)
        if not expression:
            raise ToolError('calculate takes one argument, "expression", as text, e.g. "142620 - 124590".')
        result = format_number(calculate(expression))
        item = Evidence(new_id(), self.name, expression, f'{expression} = {result}', [], [], 'Calculator')
        return f'[{item.id}] {expression} = {result}', [item]


# ---- the toolbox ------------------------------------------------------------------------------------

class Toolbox:
    """Runs tool calls for one question, numbers their evidence and refuses exact repeats."""

    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}
        self.evidence: list[Evidence] = []
        self.counts: dict[str, int] = {}
        self.seen: dict[str, str] = {}

    @property
    def definitions(self) -> list[dict]:
        return [t.definition for t in self.tools.values()]

    def _new_id(self, prefix: str) -> str:
        self.counts[prefix] = self.counts.get(prefix, 0) + 1
        return f'{prefix}{self.counts[prefix]}'

    @staticmethod
    def _key(name: str, arguments: dict) -> str:
        return f'{name} {sorted((k, str(v)) for k, v in (arguments or {}).items())}'

    def is_repeat(self, name: str, arguments: dict) -> bool:
        """True if this exact call was already made (and answered) in this run."""
        return self._key(name, arguments) in self.seen

    def call(self, name: str, arguments: dict) -> str:
        """Run a tool; return the text the model sees (evidence ids included, or an error to fix)."""
        key = self._key(name, arguments)
        if key in self.seen:
            return (f'You already made this exact call; its result is above ({self.seen[key]}). Change the request '
                    'or reply DONE.')
        tool = self.tools.get(name)
        if tool is None:
            return f'Unknown tool {name!r}. Available tools: {", ".join(self.tools)}.'
        try:
            output, items = tool.run(arguments, lambda: self._new_id(tool.prefix))
        except ToolError as exc:
            return f'Error: {exc}'
        except Exception as exc:  # a broken external tool must not end the run
            return f'Error: the tool failed ({type(exc).__name__}: {str(exc)[:200]}).'
        self.evidence.extend(items)
        self.seen[key] = items[0].id if items else 'no result'
        return output
