"""A small SQLite database built from three tables in the corpus PDFs.

``uv run python -m bls_rag.agent.database`` rebuilds it. The values are parsed
from the same page text the retriever uses, so every row can be traced to a
PDF page (``source_page``) and checked against it. No network access is used.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from bls_rag.paths import INDEX_DIR

DB_PATH = INDEX_DIR / 'labor_tables.db'

ANNUAL_FILE = '01_bls_state_unemployment_annual_2024.pdf'
MONTHLY_FILE = '02_bls_state_employment_unemployment_dec2024.pdf'
WAGES_FILE = '03_bls_occupational_employment_wages_may2024.pdf'

REGIONS = {'Northeast', 'Midwest', 'South', 'West'}
DIVISIONS = {'New England', 'Middle Atlantic', 'East North Central', 'West North Central', 'South Atlantic',
             'East South Central', 'West South Central', 'Mountain', 'Pacific'}

SCHEMA = """
CREATE TABLE state_unemployment_annual (
    area TEXT NOT NULL COLLATE NOCASE, area_type TEXT NOT NULL, region TEXT COLLATE NOCASE,
    division TEXT COLLATE NOCASE,
    population_2023_thousands INTEGER, population_2024_thousands INTEGER,
    labor_force_2023_thousands INTEGER, labor_force_2024_thousands INTEGER,
    employed_2023_thousands INTEGER, employed_2024_thousands INTEGER,
    unemployed_2023_thousands INTEGER, unemployed_2024_thousands INTEGER,
    unemployment_rate_2023 REAL, unemployment_rate_2024 REAL,
    rate_2024_error_low REAL, rate_2024_error_high REAL,
    source_file TEXT NOT NULL, source_page INTEGER NOT NULL);
CREATE TABLE state_unemployment_monthly (
    area TEXT NOT NULL COLLATE NOCASE, area_type TEXT NOT NULL, state TEXT COLLATE NOCASE,
    labor_force_dec2023 INTEGER, labor_force_oct2024 INTEGER, labor_force_nov2024 INTEGER, labor_force_dec2024 INTEGER,
    unemployed_dec2023 INTEGER, unemployed_oct2024 INTEGER, unemployed_nov2024 INTEGER, unemployed_dec2024 INTEGER,
    unemployment_rate_dec2023 REAL, unemployment_rate_oct2024 REAL, unemployment_rate_nov2024 REAL,
    unemployment_rate_dec2024 REAL,
    source_file TEXT NOT NULL, source_page INTEGER NOT NULL);
CREATE TABLE occupation_wages (
    occupation TEXT NOT NULL COLLATE NOCASE, employment INTEGER, mean_hourly_wage REAL, mean_annual_wage INTEGER,
    median_hourly_wage REAL, source_file TEXT NOT NULL, source_page INTEGER NOT NULL);
"""

# Shown to the agent: what each table holds and the traps in reading it.
DESCRIPTION = """\
state_unemployment_annual: 2023 and 2024 ANNUAL AVERAGES by area (BLS Regional and State Unemployment, 2024).
  Counts are in THOUSANDS of people. Rates are percent.
  area_type is one of: 'national' (United States), 'region', 'division', 'state' (the 50 states),
  'district' (District of Columbia), 'territory' (Puerto Rico). To compare states, filter area_type = 'state'.
  region and division name the state's census region and division. Puerto Rico has no error range (NULL).
state_unemployment_monthly: MONTHLY, SEASONALLY ADJUSTED values for Dec 2023, Oct 2024, Nov 2024 and Dec 2024
  (BLS State Employment and Unemployment, December 2024). Counts are in PERSONS (not thousands).
  December 2024 values are PRELIMINARY (marked p) and subject to revision.
  area_type is 'state', 'district', 'territory', or 'substate_area' (a city or metropolitan area; its state is in
  the state column).
occupation_wages: NATIONAL employment and wages by occupation, May 2024 (Occupational Employment and Wage Statistics).
  employment is a count of jobs; wages are in dollars. 'All occupations' is the national total. Broad groups end in
  'occupations' (e.g. 'Computer and mathematical occupations'). Some wages are NULL where BLS publishes none.
  Occupation names are BLS titles, e.g. 'Software developers', 'Data scientists'; search them with LIKE.
Every row has source_file and source_page: the PDF page the values come from."""

MONTHLY_COLUMNS = ['labor_force_dec2023', 'labor_force_oct2024', 'labor_force_nov2024', 'labor_force_dec2024',
                   'unemployed_dec2023', 'unemployed_oct2024', 'unemployed_nov2024', 'unemployed_dec2024',
                   'unemployment_rate_dec2023', 'unemployment_rate_oct2024', 'unemployment_rate_nov2024',
                   'unemployment_rate_dec2024']
NUMBER = re.compile(r'^\$?-?[\d,]*\.?\d+$')


def number(token: str):
    """'2,325,305' -> 2325305, '$32.66' -> 32.66, '(²)' or 'NA' -> None."""
    token = token.strip()
    if not NUMBER.match(token):
        return None
    value = token.replace('$', '').replace(',', '')
    return float(value) if '.' in value else int(value)


def split_row(line: str) -> tuple[str, list[str]]:
    """Name tokens, then the run of value tokens, from a '|'-separated layout line."""
    tokens = [t.strip() for t in line.split('|') if t.strip()]
    first = next((i for i, t in enumerate(tokens) if NUMBER.match(t) or t.startswith('(')), len(tokens))
    return ' '.join(tokens[:first]), tokens[first:]


def _page_text(source: str, page: int) -> str:
    from bls_rag.retrieval import page_record
    return page_record(source, page)['content']


def parse_annual(text: str, page: int) -> list[dict]:
    rows, region, division = [], None, None
    for line in text.splitlines():
        name, values = split_row(line)
        numbers = [number(v) for v in values]
        if not name or len(numbers) < 10 or any(n is None for n in numbers[:10]):
            continue
        if name == 'United States':
            area_type = 'national'
        elif name in REGIONS:
            area_type, region, division = 'region', name, None
        elif name in DIVISIONS:
            area_type, division = 'division', name
        elif name == 'District of Columbia':
            area_type = 'district'
        elif name == 'Puerto Rico':
            area_type = 'territory'
        else:
            area_type = 'state'
        low = high = None
        if len(values) >= 13 and values[11] in ('–', '-'):
            low, high = number(values[10]), number(values[12])
        in_region = area_type in ('state', 'district', 'division')
        rows.append({'area': name, 'area_type': area_type,
                     'region': region if in_region else None,
                     'division': division if area_type in ('state', 'district') else None,
                     **dict(zip(['population_2023_thousands', 'population_2024_thousands',
                                 'labor_force_2023_thousands', 'labor_force_2024_thousands',
                                 'employed_2023_thousands', 'employed_2024_thousands',
                                 'unemployed_2023_thousands', 'unemployed_2024_thousands',
                                 'unemployment_rate_2023', 'unemployment_rate_2024'], numbers[:10])),
                     'rate_2024_error_low': low, 'rate_2024_error_high': high,
                     'source_file': ANNUAL_FILE, 'source_page': page})
    return rows


def parse_monthly(text: str, page: int, states: set[str]) -> list[dict]:
    rows, state = [], None
    for line in text.splitlines():
        name, values = split_row(line)
        numbers = [number(v) for v in values]
        if not name or len(numbers) != 12 or any(n is None for n in numbers):
            continue
        name = re.sub(r'\d$', '', name).strip()  # footnote 1 or 2: metropolitan division or area
        if name in states:
            area_type, state = 'state', name
        elif name == 'District of Columbia':
            area_type, state = 'district', name
        elif name == 'Puerto Rico':
            area_type, state = 'territory', name
        else:
            area_type = 'substate_area'  # listed under the state above it
        rows.append({'area': name, 'area_type': area_type, 'state': state, **dict(zip(MONTHLY_COLUMNS, numbers)),
                     'source_file': MONTHLY_FILE, 'source_page': page})
    return rows


def parse_wages(text: str, page: int) -> list[dict]:
    rows, carried = [], ''
    for line in text.splitlines():
        name, values = split_row(line)
        if name and not values:  # possibly the first half of a long occupation name
            carried = name + ' '
            continue
        # The second half of a wrapped name starts in lower case ("handling supervisors | 605,510 | ...").
        name, carried = (carried + name if carried and name[:1].islower() else name), ''
        if not name or len(values) != 4 or name.startswith(('Occupation', 'Hourly', 'Mean')):
            continue
        employment, hourly, annual, median = (number(v) for v in values)
        if employment is None:
            continue
        rows.append({'occupation': name, 'employment': employment, 'mean_hourly_wage': hourly,
                     'mean_annual_wage': annual, 'median_hourly_wage': median,
                     'source_file': WAGES_FILE, 'source_page': page})
    return rows


def extract() -> dict[str, list[dict]]:
    annual = parse_annual(_page_text(ANNUAL_FILE, 9), 9)
    states = {row['area'] for row in annual if row['area_type'] == 'state'}
    return {'state_unemployment_annual': annual,
            'state_unemployment_monthly': parse_monthly(_page_text(MONTHLY_FILE, 11), 11, states),
            'occupation_wages': [row for page in range(8, 24) for row in parse_wages(_page_text(WAGES_FILE, page), page)]}


def build(path: Path = DB_PATH) -> dict[str, int]:
    tables = extract()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    try:
        db.executescript(SCHEMA)
        for table, rows in tables.items():
            columns = list(rows[0])
            db.executemany(f'INSERT INTO {table} ({", ".join(columns)}) VALUES ({", ".join("?" * len(columns))})',
                           [[row[c] for c in columns] for row in rows])
        db.commit()
    finally:
        db.close()  # Windows cannot replace a file that is still open
    temporary.replace(path)
    return {table: len(rows) for table, rows in tables.items()}


def ensure(path: Path = DB_PATH) -> Path:
    if not path.exists():
        build(path)
    return path


if __name__ == '__main__':
    print(build(), '->', DB_PATH)
