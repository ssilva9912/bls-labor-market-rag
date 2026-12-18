"""The BLS labor-market project as a harness profile: three tables, eight reports, a calculator."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from functools import lru_cache

from agent_harness import Caveat, Profile, ReviewRules
from agent_harness.llm import Settings
from agent_harness.tools import CalculatorTool, SearchTool, SQLTool
from bls_rag.agent import database
from bls_rag.config import config
from bls_rag.generation import ABSTENTION
from bls_rag.paths import INDEX_DIR, PDF_DIR, SOURCE_INVENTORY

PRELIMINARY = Caveat(
    name='preliminary', pattern=r'dec2024', note='December 2024 values are preliminary.', keyword='preliminar',
    message='The answer uses December 2024 monthly figures but does not say they are preliminary.')

EXAMPLES = [
    ('Ranking', 'Which state had the highest unemployment rate in 2024?'),
    ('Whole table', 'Which five states had the lowest unemployment rates in 2024?'),
    ('Counting', 'How many states in the South region had unemployment above 4 percent in 2024?'),
    ('Wage benchmark', 'What do software developers earn compared with software quality assurance analysts and testers?'),
    ('Calculator', 'What is the difference between the mean annual wage of data scientists and database administrators?'),
    ('Preliminary data', 'What was the seasonally adjusted unemployment rate in Seattle-Bellevue-Everett in December 2024?'),
    ('Report search', 'How many jobs did health care add in December 2024?'),
    ('Should decline', 'What was the unemployment rate in Toronto in 2024?'),
]


def sql_sources(db: sqlite3.Connection, statement: str, columns: list[str], rows: list) -> list[str]:
    """The PDF pages behind a result, even when the query did not select source columns."""
    if {'source_file', 'source_page'} <= set(columns):
        return sorted({f'{r[columns.index("source_file")]} p. {r[columns.index("source_page")]}' for r in rows})
    found = set()
    if re.search(r'\bstate_unemployment_annual\b', statement, re.I):
        found.add(f'{database.ANNUAL_FILE} p. 9')
    if re.search(r'\bstate_unemployment_monthly\b', statement, re.I):
        found.add(f'{database.MONTHLY_FILE} p. 11')
    if re.search(r'\boccupation_wages\b', statement, re.I):
        names = [r[columns.index('occupation')] for r in rows] if 'occupation' in columns else []
        pages = {p for (p,) in db.execute(
            f'SELECT DISTINCT source_page FROM occupation_wages WHERE occupation IN ({",".join("?" * len(names))})',
            names)} if names else set()
        found |= {f'{database.WAGES_FILE} p. {p}' for p in pages} or {f'{database.WAGES_FILE} pp. 8-23'}
    return sorted(found)


@lru_cache(maxsize=1)
def known_reports() -> frozenset[str]:
    """The report PDFs whose file still matches the hash recorded when it was downloaded from bls.gov."""
    inventory = json.loads(SOURCE_INVENTORY.read_text(encoding='utf-8'))
    known = set()
    for doc in inventory['documents']:
        path = PDF_DIR / doc['filename']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == doc['sha256']:
            known.add(doc['filename'])
    return frozenset(known)


def trusted_report(source: str) -> bool:
    """A page is trusted only if it comes from one of the eight known, unmodified reports."""
    return source in known_reports()


_store = None


def search_reports(query: str, pages: int = 3) -> list[dict]:
    """Top report pages for a query, using the project's hybrid retriever."""
    global _store
    from bls_rag import index, retrieval
    settings = config()
    if _store is None:
        _store = index.load_chroma()
    return retrieval.retrieve(query, _store, settings['retrieval_mode'], pages, settings['candidate_k'])


@lru_cache(maxsize=1)
def tools() -> tuple:
    sql = SQLTool(
        database.ensure, name='run_sql', guidance='run_sql for figures in the tables',
        description='Run ONE read-only SQLite SELECT on the labor database and get the rows back. Use it for any '
                    'figure in the three tables: state or regional unemployment (annual or monthly) and national '
                    'occupation wages. Filter with WHERE; at most 40 rows are returned.',
        sources=sql_sources, caveats=[PRELIMINARY],
        empty_hint="Names may be worded differently: try LIKE '%keyword%' on the area or occupation column, and do "
                   "not filter on source_file.")
    search = SearchTool(
        search_reports, name='search_reports',
        guidance='search_reports for definitions, footnotes and anything not in the tables',
        description='Search the eight BLS report PDFs and get the most relevant pages. Use it for definitions, '
                    'footnotes, national headline figures, job openings, payrolls, projections, business employment '
                    'dynamics, or anything not in the tables.', trust=trusted_report)
    return sql, search, CalculatorTool()


def context() -> str:
    return f'SQLite database:\n{tools()[0].schema()}\n\n{database.DESCRIPTION}'


def llm_settings() -> Settings:
    c = config()
    # If llama3.1:8b cannot answer (not loaded, out of GPU memory, timing out), Qwen 2.5 3B takes over on the CPU.
    # It is a weaker agent (experiment 03), but its answers pass through the same figure checker.
    return Settings(base_url=c['ollama_base_url'], temperature=c['temperature'], seed=c['seed'], num_ctx=c['num_ctx'],
                    num_predict=c['max_output_tokens'], keep_alive=c['keep_alive'], timeout=c['request_timeout_seconds'],
                    fallback_models=('qwen2.5:3b',))


def bls_profile() -> Profile:
    return Profile(
        name='bls', title='BLS Labor Market Agent',
        subtitle='SQL over three BLS tables, a search of eight reports and a calculator; every figure is checked '
                 'before it is shown. Runs on this computer.',
        role='a labor-market analyst agent', tools=tools, context=context,
        research_rules=[
            "When comparing states, filter area_type = 'state' so regions, the national row, DC and Puerto Rico are "
            "excluded.",
            'Select the figures themselves along with the names (e.g. area and unemployment_rate_2024), not names '
            'alone.',
            "Names may not match exactly: if a query returns no rows, search with LIKE '%keyword%'. Do not filter on "
            'source_file or source_page.'],
        write_rules=['Annual table counts are in thousands: write "182 thousand", not a converted number.',
                     'If a figure is preliminary, say so.'],
        review=ReviewRules(abstention=ABSTENTION, multipliers=(1, 1000), caveats=[PRELIMINARY]),
        examples=EXAMPLES, documents=PDF_DIR, default_model='llama3.1:8b', helper_model='qwen2.5:3b',
        llm_settings=llm_settings(), guard=input_guard, guard_log=INDEX_DIR / 'guard' / 'guard_log.jsonl',
        speech_prompt='A question about U.S. Bureau of Labor Statistics data: the seasonally adjusted unemployment rate, '
                      'mean annual wages by occupation, payroll employment, Nevada, Washington, '
                      'Seattle-Bellevue-Everett.')


def input_guard():
    """Experiment 04's question and document guards; None until `train` and `train-docs` have been run."""
    try:
        from bls_rag.robustness import runtime
    except ImportError:  # the embedding stack is not installed (the light CI install)
        return None
    return runtime.load()
