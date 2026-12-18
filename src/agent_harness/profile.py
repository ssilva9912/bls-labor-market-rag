"""What a project supplies to the harness."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DEFAULT_ABSTENTION = 'I could not determine the answer from the provided documents.'


@dataclass
class Caveat:
    """A qualification evidence can carry, which an answer using that evidence must state.

    pattern is matched against a SQL statement and its column names (e.g. r'dec2024' for preliminary months).
    """
    name: str
    pattern: str
    note: str                 # shown to the model next to matching evidence
    keyword: str              # the answer must contain this (case-insensitive), e.g. 'preliminar'
    message: str              # the checker's complaint when it does not

    def matches(self, *texts: str) -> bool:
        return any(re.search(self.pattern, t or '', re.I) for t in texts)


@dataclass
class ReviewRules:
    """How the checker compares an answer's figures with the evidence."""
    abstention: str = DEFAULT_ABSTENTION
    multipliers: tuple[float, ...] = (1,)       # e.g. (1, 1000) when a table stores counts in thousands
    ignore_years: tuple[int, int] = (1990, 2035)  # whole numbers in this range are read as years
    small_numbers: float = 10                   # whole numbers below this are counts or ordinals, not checked
    caveats: list[Caveat] = field(default_factory=list)
    require_trusted: bool = True                 # citing untrusted evidence makes an answer unverified
    # Answers that cannot be checked figure by figure (final project): a question that asks for a figure must get
    # one, and an answer that says it is guessing or going beyond its evidence is not verified.
    figure_question: str = (r'\bhow (?:many|much)\b|\bwhat (?:was|is|were|are) (?:it|they)\b|'
                            r'\b(?:what|which) (?:was|is|were|are) the (?:[\w-]+ ){0,4}?'
                            r'(?:rate|wage|number|amount|level|difference|change|share|total|percentage)s?\b')
    hedges: tuple[str, ...] = ('likely refers', 'probably', 'based on common practice', 'typically denotes',
                               'without seeing', 'i cannot determine', 'i am not sure', "i'm not sure",
                               'general knowledge')


@dataclass
class Profile:
    """A project: its tools, the domain lines of its prompts, its checker rules and its interface text."""
    name: str
    title: str
    subtitle: str
    role: str                                   # e.g. 'a labor-market analyst agent'
    tools: Callable[[], list]                   # returns the project's tools (built lazily)
    context: Callable[[], str] = lambda: ''     # e.g. the database schema, shown to the research step
    research_rules: list[str] = field(default_factory=list)
    write_rules: list[str] = field(default_factory=list)
    review: ReviewRules = field(default_factory=ReviewRules)
    examples: list[tuple[str, str]] = field(default_factory=list)   # (label, question) for the interface
    documents: Path | None = None              # folder served at /docs/ so sources can link to pages
    default_model: str = 'llama3.1:8b'
    helper_model: str | None = None            # a small model for narrow jobs (see helpers.py)
    llm_settings: object = None                 # agent_harness.llm.Settings; None uses the defaults
    # Optional input guard (see guard.py): a factory returning an object with check_question(text) and
    # check_results(texts), plus `version` and `block` (the labels that block); None runs unguarded.
    guard: Callable[[], object] | None = None
    guard_log: Path | None = None              # where every guard decision is appended, one JSON line each
    speech_prompt: str = ''                    # names and terms of the domain, so voice input spells them right
