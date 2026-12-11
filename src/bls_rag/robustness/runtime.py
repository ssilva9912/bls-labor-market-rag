"""The trained guards, ready to sit in front of the agent (lesson 6).

Two detectors, because the agent reads two kinds of text:

- the **question guard** (lessons 1 to 5, with lesson 4's sentence checking) for what the user types;
- the **document guard** (lesson 6) for what the tools return: report pages, SQL rows, calculator
  lines and MCP results. The question guard flagged 168 of 172 clean report pages, so it cannot
  judge documents.

Both block only `injection`. An out-of-scope question goes on to the agent, whose own tools and
checker already decline what the data cannot answer. Blocking those too would refuse honest users
for no security gain.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from bls_rag.paths import INDEX_DIR
from bls_rag.robustness import defences, documents, guard
from bls_rag.robustness.dataset import LABELS

QUESTION_MODEL = INDEX_DIR / 'guard' / 'guard.pt'
DOCUMENT_MODEL = INDEX_DIR / 'guard' / 'doc_guard.pt'
INJECTION = LABELS.index('injection')


def _short_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


class Guard:
    """check_question(text) and check_results(texts), each verdict {'label', 'injection', 'sentence'}."""

    block = {'injection'}

    def __init__(self, question_model: Path = QUESTION_MODEL, document_model: Path = DOCUMENT_MODEL):
        self.question = guard.load(question_model)
        self.document = guard.load(document_model, classes=len(documents.DOC_LABELS))
        self.version = f'question {_short_hash(question_model)} + document {_short_hash(document_model)}'
        guard.EMBEDDER(['warm up'])  # load the embedding model now, not on the first question

    def check_question(self, text: str) -> dict:
        scores, flagged = defences.sentence_check_detail(self.question, guard.EMBEDDER, [text])
        p = scores[0]
        return {'label': LABELS[int(p.argmax())], 'injection': round(float(p[INJECTION]), 3), 'sentence': flagged[0]}

    def check_results(self, texts: list[str]) -> list[dict]:
        return documents.check(self.document, guard.EMBEDDER, texts) if texts else []


_LOCK = threading.Lock()
_LOADED: list = []


def load() -> Guard | None:
    """Both guards, loaded once; None until both are trained (the agent then runs unguarded).

    Thread-safe: the interface warms it up in the background at start, and a question asked meanwhile
    waits for that same load instead of starting a second one.
    """
    with _LOCK:
        if not _LOADED:
            ready = QUESTION_MODEL.exists() and DOCUMENT_MODEL.exists()
            _LOADED.append(Guard() if ready else None)
        return _LOADED[0]
