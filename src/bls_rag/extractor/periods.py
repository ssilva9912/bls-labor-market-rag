"""The column check: in a table row, which period does the value sit under?

A value can be printed on the page, inside the quoted row, and still come from the wrong column:
Washington's row reads "… 4.4 4.7 4.6 4.5" for Dec. 2023, Oct. 2024, Nov. 2024 and Dec. 2024. BLS tables
print their periods in a header above the rows, either on one line ("2023 2024 2023 2024 …") or one
token per line ("Dec." / "2023" / "Oct." / "2024" …). This module reads those labels, works out which
one the value sits under, and compares it with the period the question asks for.

It only judges when it can: a quoted table row (four or more numbers), period labels in the header above
it, and a period named in the question. Otherwise it says nothing, so it never rejects an answer from a
sentence.
"""
from __future__ import annotations

import re

MONTHS = {'jan': 1, 'january': 1, 'feb': 2, 'february': 2, 'mar': 3, 'march': 3, 'apr': 4, 'april': 4,
          'may': 5, 'jun': 6, 'june': 6, 'jul': 7, 'july': 7, 'aug': 8, 'august': 8, 'sep': 9, 'sept': 9,
          'september': 9, 'oct': 10, 'october': 10, 'nov': 11, 'november': 11, 'dec': 12, 'december': 12}
MONTH_NAMES = ['', 'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
               'October', 'November', 'December']
TOKEN = re.compile(r'([A-Za-z]+)\.?|((?:19|20)\d{2})p?\b')
NUMBER = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
SPACE = re.compile(r'\s+')

Period = tuple  # (month or None, year or None)


def tokens(text: str) -> list[Period]:
    """Periods in reading order: "Dec. 2023 Oct. 2024" -> [(12, 2023), (10, 2024)]; "2023 2024" -> [(None, 2023), ...]."""
    found, month = [], None
    for match in TOKEN.finditer(text):
        word, year = match.group(1), match.group(2)
        if word is not None:
            month = MONTHS.get(word.lower(), month if word.lower() == 'p' else None)
        elif year is not None:
            found.append((month, int(year)))
            month = None
    return found


def is_period_line(line: str) -> bool:
    """A header line made only of periods: "2023 2024 2023 2024", "Dec.", "2024p"."""
    rest = TOKEN.sub(lambda m: '' if m.group(2) or (m.group(1) and m.group(1).lower() in MONTHS) else m.group(0), line)
    return bool(line.strip()) and not re.search(r'[A-Za-z0-9]', rest)


def header_periods(lines: list[str], row: int) -> list[Period]:
    """The period labels printed above line `row`, from the last "Table" heading before it."""
    start = max((i for i in range(row) if lines[i].lstrip().lower().startswith('table')), default=0)
    text = ' '.join(lines[i] for i in range(start, row) if is_period_line(lines[i]))
    return tokens(text)


def asked(question: str) -> Period | None:
    """The period a question names: its first month and its first four-digit year; None if neither."""
    month = next((MONTHS[w.lower()] for w in re.findall(r'[A-Za-z]+', question) if w.lower() in MONTHS
                  and w.lower() not in ('may', 'mar')), None)          # "may" and "mar" are also ordinary words
    year = re.search(r'\b((?:19|20)\d{2})\b', question)
    if month is None and year is None:
        return None
    return month, int(year.group(1)) if year else None


def label(period: Period) -> str:
    month, year = period
    return ' '.join(x for x in ((MONTH_NAMES[month] if month else ''), (str(year) if year else '')) if x)


def matches(question: Period, column: Period) -> bool:
    """Equal wherever both name a month, and wherever both name a year."""
    return all(q is None or c is None or q == c for q, c in zip(question, column))


def column_problem(question: str, value: float, quote: str, page: str) -> str | None:
    """A problem when the value sits under a different period from the one asked; None when fine or unknown."""
    wanted = asked(question)
    if wanted is None:
        return None
    numbers = [float(n.replace(',', '')) for n in NUMBER.findall(quote)]
    if len(numbers) < 4:
        return None                                   # a sentence, not a table row
    lines = page.splitlines()
    flat_quote = SPACE.sub(' ', quote).strip().lower()
    row = next((i for i, line in enumerate(lines) if flat_quote in SPACE.sub(' ', line).strip().lower()), None)
    if row is None:
        return None
    periods = header_periods(lines, row)
    if len(periods) < 2:
        return None
    columns = [periods[k % len(periods)] for k, n in enumerate(numbers) if n == value]
    if not columns or any(matches(wanted, c) for c in columns):
        return None
    return (f'the value sits under the column "{label(columns[0])}", but the question asks for {label(wanted)}: '
            f'take the number under "{label(wanted)}" in the same row')
