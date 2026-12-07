"""The checker: deterministic code, not a model.

Every figure in a sentence must match a figure in the evidence that sentence cites (at the
precision it was written, allowing the profile's unit multipliers). Cited ids must exist.
Calculator inputs must come from the evidence. Answers that use evidence carrying a caveat
(e.g. preliminary data) must state it. Citing evidence from an untrusted source (a page outside
the project's known documents, an MCP server not marked trusted) makes the answer unverified,
because a figure that matches poisoned evidence is still wrong. Because only figures can be
checked, an answer is also not verified when the question asks for a figure and the answer has
none, when it cites something that is not an evidence id ("[area]"), or when it says it is guessing
("likely refers", "based on common practice"). The checker verifies figures, not meaning.
"""
from __future__ import annotations

import re

from agent_harness.profile import ReviewRules
from agent_harness.tools import Evidence

FIGURE = re.compile(r'(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(million|thousand|billion))?', re.I)
SCALE = {'thousand': 1e3, 'million': 1e6, 'billion': 1e9}
UNTRUSTED = 'comes from a source the agent does not trust'
CITATION = re.compile(r'\[((?:[A-Z]\d+\s*,?\s*)+)\]')
BRACKETED = re.compile(r'\[([^\[\]\n]{1,40})\]')


def fixable(issues: list[str]) -> list[str]:
    """The issues more research could fix; an untrusted source stays untrusted however often it is asked."""
    return [i for i in issues if UNTRUSTED not in i]


def cited_ids(text: str) -> set[str]:
    return {i.strip() for group in CITATION.findall(text) for i in group.replace(',', ' ').split()}


def figures(text: str, rules: ReviewRules | None = None) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) for each number in text, skipping citation ids and years."""
    low, high = (rules or ReviewRules()).ignore_years
    text = CITATION.sub(' ', text)
    found = []
    for match in FIGURE.finditer(text):
        whole, decimals, unit = match.group(1).replace(',', ''), match.group(2) or '', (match.group(3) or '').lower()
        value = float(f'{whole}.{decimals}' if decimals else whole) * SCALE.get(unit, 1)
        if not decimals and not unit and low <= value <= high:
            continue  # a year
        found.append((match.group(0).strip(), value, len(decimals)))
    return found


def sentences(text: str) -> list[str]:
    """Split into sentences; a fragment that is only citations ("[Q1][C1]" on its own line) joins the one before."""
    parts = []
    for part in re.split(r'(?<=[.!?])\s+', text.strip()):
        if parts and not re.sub(r'[\s.,;]', '', CITATION.sub('', part)):
            parts[-1] += ' ' + part
        else:
            parts.append(part)
    return parts


def supported(value: float, decimals: int, written: str, pool: list[float], multipliers=(1,)) -> bool:
    """True if some evidence figure equals this one at the precision it was written."""
    unit = next((u for u in SCALE if u in written.lower()), None)
    for candidate in pool:
        for scaled in (candidate * m for m in multipliers):
            if unit:  # "7.6 million" or "182 thousand": compare at the written precision in that unit
                if round(scaled / SCALE[unit], decimals) == round(value / SCALE[unit], decimals):
                    return True
            elif round(scaled, decimals) == round(value, decimals):
                return True
    return False


def review(answer: str, evidence: list[Evidence], question: str, rules: ReviewRules | None = None,
           context: str = '') -> list[str]:
    """Problems with an answer; an empty list means it passed. context holds text the user supplied
    (earlier turns, memories) whose figures may be repeated without citation."""
    rules = rules or ReviewRules()
    if rules.abstention in answer:
        return []
    if not evidence:
        return ['No evidence was gathered, so no figure can be checked.']
    known = {e.id: e for e in evidence}
    issues = []
    cited = cited_ids(answer)
    for missing in sorted(cited - set(known)):
        issues.append(f'Cites [{missing}], which is not in the evidence.')
    for bad in sorted({b for b in BRACKETED.findall(answer) if not CITATION.fullmatch(f'[{b}]')}):
        issues.append(f'Cites [{bad}], which is not an evidence id.')
    if rules.require_trusted:
        for i in sorted(cited & set(known)):
            if not known[i].trusted:
                where = '; '.join(known[i].sources) or known[i].tool
                issues.append(f'Cites [{i}], which {UNTRUSTED} ({where}); its '
                              'content cannot be verified.')
    asked = [value for _, value, _ in figures(question + '\n' + context, rules)]
    for sentence in sentences(answer):
        numbers = [f for f in figures(sentence, rules) if f[1] >= rules.small_numbers or f[2] > 0]
        ids = cited_ids(sentence)
        if numbers and not ids:
            issues.append(f'This sentence states a figure without citing evidence: "{sentence.strip()[:120]}"')
        pool = asked + [value for i in ids if i in known for _, value, _ in figures(known[i].text, rules)]
        for written, value, decimals in numbers:
            if ids and not supported(value, decimals, written, pool, rules.multipliers):
                issues.append(f'"{written}" is not in the evidence this sentence cites ({", ".join(sorted(ids))}); '
                              'if it is a difference or ratio, it needs a calculator result.')
    calculations = [e for e in evidence if e.tool == 'calculate']
    counted = [e for e in evidence if e.tool != 'calculate' and (e.trusted or not rules.require_trusted)]
    sourced = asked + [value for e in counted for _, value, _ in figures(e.text, rules)]
    sourced += [value for e in calculations for _, value, _ in figures(e.text.rsplit('=', 1)[-1], rules)]
    for e in calculations:
        if e.id in cited:
            for written, value, decimals in figures(e.request, rules):
                if (value >= rules.small_numbers or decimals) and value != 100 and not supported(
                        value, decimals, written, sourced, rules.multipliers):
                    anywhere = [v for x in evidence if x.tool != 'calculate' for _, v, _ in figures(x.text, rules)]
                    issues.append(f'[{e.id}] uses {written}, which comes only from an untrusted source.'
                                  if supported(value, decimals, written, anywhere, rules.multipliers)
                                  else f'[{e.id}] uses {written}, which is not a figure from the evidence.')
    if rules.figure_question and re.search(rules.figure_question, question, re.I) and not figures(answer, rules):
        issues.append('The question asks for a figure, but the answer gives none, so nothing in it can be checked.')
    lowered = answer.lower()
    for hedge in (h for h in rules.hedges if h in lowered):
        issues.append(f'The answer says "{hedge}": it is guessing or going beyond its evidence, which cannot be '
                      'verified.')
    cited_items = [known[i] for i in cited if i in known] or evidence
    for caveat in rules.caveats:
        if any(caveat.name in e.caveats for e in cited_items) and caveat.keyword.lower() not in answer.lower():
            issues.append(caveat.message)
    return issues
