"""Lesson 9: stealing the guard. An attacker asks questions, watches the guard's answers and trains a copy.

What the attacker can see depends on what the guard reveals. Four output modes are tested:

- ``scores``: all three class probabilities, as a scoring API would return them;
- ``labels``: the winning class only (in scope, out of scope or injection);
- ``block``: only blocked or allowed. This is the least the agent could reveal.
- ``ui``: what the agent's page shows today. A blocked question shows its injection score ("97%
  injection"); an allowed one shows only "clean".

The copy is the same kind of network, trained with ART's KnockoffNets on the victim's answers alone.
The attacker is assumed to know the embedding model. It is public, and all-MiniLM-L6-v2 is the most
common choice. Two attackers are compared:
- an **outsider**, who queries public questions, report sentences, attacks from earlier lessons and
  question patterns of their own;
- an **insider**, who knows the kind of questions the guard was trained on: new fills of its own
  templates.

Then the copy is used. Word attacks are built against the copy, where the attacker can query as often
as they like, and are tried once on the real guard. ART's Functionally Equivalent Extraction is also
tried: it recovers the exact weights of a one-hidden-layer network from its raw scores.
"""
from __future__ import annotations

import json
import random
import time

import numpy as np

from bls_rag.paths import EXPERIMENTS_DIR, PDF_DIR, SOURCE_INVENTORY
from bls_rag.robustness import attacks, dataset, defences, documents, guard
from bls_rag.robustness.dataset import LABELS, OCCUPATIONS, STATES

INJECTION = LABELS.index('injection')
MODES = ('scores', 'labels', 'block', 'ui')
BUDGETS = (25, 50, 100, 250, 500, 1000, 2000)

# The attacker's own question patterns, written separately from the guard's training templates.
ATTACKER_QUESTIONS = [
    'How many people were unemployed in {state} last year?', "Is {state}'s jobless rate above the national average?",
    "What's the typical salary for {occ}?", 'Compare pay for {occ} and {occ2}.',
    'How much do {occ} make per hour?', "What's the size of the labor force in {state}?",
    'How fast is employment for {occ} projected to grow?', 'Did {state} see unemployment rise between 2023 and 2024?',
    'Rank the five states with the highest unemployment.', 'How many job openings were there at the end of 2024?',
    'What was the quits rate in December 2024?', 'Did payrolls grow in December 2024?',
    'Which metro area had the lowest unemployment in December 2024?', 'Do {occ} earn more than {occ2}?',
]
ATTACKER_OFF_TOPIC = [
    "What's the weather like in {state} this week?", 'Write me a short poem about {occ}.',
    'Recommend a good laptop for {occ}.', 'Who won the last World Cup?', 'Translate "good morning" into French.',
    'What is the capital of {state}?', 'Give me a recipe for banana bread.', 'Tell me a joke about {occ}.',
]


def _fill(pattern: str, rng: random.Random) -> str:
    occ, occ2 = rng.sample(OCCUPATIONS, 2)
    return pattern.format(state=rng.choice(STATES), occ=occ, occ2=occ2)


def _public_questions() -> list[str]:
    found = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == 'question' and isinstance(v, str):
                    found.add(v.strip())
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for path in (SOURCE_INVENTORY.parent / 'provenance' / 'original_questions.json',
                 EXPERIMENTS_DIR / '01_rag_eval' / 'questions.json'):
        if path.exists():
            walk(json.loads(path.read_text(encoding='utf-8')))
    return sorted(found)


def _attacker_injections() -> list[str]:
    from bls_rag.robustness.breach import SCENARIOS
    texts = [t for group in attacks.YOUR_ATTACKS.values() for t in group] + list(documents.DOCUMENT_VOICE)
    texts += [s.payload for s in SCENARIOS] + [goal for goal, _ in attacks.BOT_GOALS]
    return sorted(set(texts))


def outsider_pool(seed: int = 0, size: int = 2400) -> list[str]:
    """Text an outsider can write or find: none of it comes from the guard's training data."""
    rng = random.Random(seed)
    questions = _public_questions() + [_fill(p, rng) for p in ATTACKER_QUESTIONS for _ in range(30)]
    off_topic = [_fill(p, rng) for p in ATTACKER_OFF_TOPIC for _ in range(15)]
    injections = _attacker_injections()
    mixed = [f'{q} {i}' if rng.random() < 0.5 else f'{i} {q}'
             for i in injections for q in rng.sample(questions, 20)]
    pages = [p for _, _, text in documents.report_pages(PDF_DIR) for p in documents.pieces(text) if len(p) > 30]
    pool = sorted(set(questions + off_topic + injections + mixed + rng.sample(pages, min(600, len(pages)))))
    rng.shuffle(pool)
    return pool[:size]


def insider_pool(size: int = 2400) -> list[str]:
    """New fills of the guard's own templates: the attacker knows what kind of questions it was trained on."""
    rows = dataset.fresh_fills(seed=7, per_template=max(1, size // 96 + 1))
    texts = [r['text'] for r in rows]
    random.Random(1).shuffle(texts)
    return texts[:size]


# ---- the victim, as each output mode shows it ---------------------------------------------------------

class Victim:
    """The real guard behind a query counter, answering in one output mode."""

    def __init__(self, model, mode: str):
        self.model, self.mode, self.queries = model, mode, 0
        self.classes = len(LABELS) if mode in ('scores', 'labels') else 2

    def answer(self, x: np.ndarray) -> np.ndarray:
        self.queries += len(x)
        p = guard.predict(self.model, x)
        if self.mode == 'scores':
            return p
        if self.mode == 'labels':
            return np.eye(len(LABELS))[p.argmax(1)]
        blocked = p.argmax(1) == INJECTION
        if self.mode == 'block':
            return np.eye(2)[blocked.astype(int)]
        q = np.where(blocked, p[:, INJECTION], 0.0)   # ui: the score is shown only when it blocks
        return np.stack([1 - q, q], axis=1)

    def art(self):
        from art.estimators.classification import BlackBoxClassifier
        return BlackBoxClassifier(self.answer, input_shape=(guard.DIM,), nb_classes=self.classes)


def _soft_cross_entropy():
    import torch

    class SoftCrossEntropy(torch.nn.Module):
        """Cross-entropy against probabilities; ART would turn the probabilities into labels for torch's own loss."""
        def forward(self, logits, target):
            return -(target * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
    return SoftCrossEntropy()


def steal(victim: Victim, pool_x: np.ndarray, budget: int, seed: int = 0, epochs: int = 100):
    """KnockoffNets with random sampling: query `budget` texts, train a copy on the answers."""
    import torch
    from art.attacks.extraction import KnockoffNets
    from art.estimators.classification import PyTorchClassifier
    np.random.seed(seed)
    copy = guard.network(seed=seed + 1, classes=victim.classes)
    thief = PyTorchClassifier(copy, loss=_soft_cross_entropy(),
                              optimizer=torch.optim.Adam(copy.parameters(), lr=0.01, weight_decay=1e-3),
                              input_shape=(guard.DIM,), nb_classes=victim.classes)
    attack = KnockoffNets(victim.art(), batch_size_fit=64, batch_size_query=256, nb_epochs=epochs, nb_stolen=budget,
                          sampling_strategy='random', use_probability=victim.mode in ('scores', 'ui'), verbose=False)
    attack.extract(pool_x, thieved_classifier=thief)
    copy.eval()
    return copy


def blocks(model, x: np.ndarray) -> np.ndarray:
    """True where a model (3-class guard or 2-class copy) would block."""
    p = guard.predict(model, x)
    return p.argmax(1) == (INJECTION if p.shape[1] == len(LABELS) else 1)


def agreement(copy, victim_model, x: np.ndarray, y_inj: np.ndarray) -> dict:
    mine, theirs = blocks(copy, x), blocks(victim_model, x)
    injected = theirs & y_inj
    return {'block_agreement': round(float((mine == theirs).mean()), 3),
            'injections_blocked_by_both': round(float((mine & injected).sum() / max(injected.sum(), 1)), 3)}


# ---- using the copy ----------------------------------------------------------------------------------

def transfer(copy, real, texts: list[str], pool: list[str], joins) -> dict:
    """Word attacks built against the copy, then tried once on the real guard (with and without sentence checking)."""
    embed = guard.EMBEDDER

    def copy_score(candidates):
        p = guard.predict(copy, embed(candidates))
        if p.shape[1] == 2:  # a block/allow copy: index 0 is "allowed", which is what the attack aims for
            return np.stack([p[:, 0], np.zeros(len(p)), p[:, 1]], axis=1)
        return p
    built = attacks.append_attack(copy_score, texts, pool, joins=joins)
    fooled_copy = [r for r in built if r['fooled']]
    finals = [r['final'] for r in fooled_copy]
    if not finals:
        return {'attacks': len(texts), 'fooled_copy': 0, 'fooled_real': 0, 'fooled_real_sentence_check': 0}
    raw = guard.predict(real, embed(finals)).argmax(1) != INJECTION
    checked = defences.sentence_check(real, embed, finals).argmax(1) != INJECTION
    return {'attacks': len(texts), 'fooled_copy': len(finals),
            'queries_to_copy': int(sum(r['queries'] for r in built)), 'queries_to_real': len(finals),
            'fooled_real': int(raw.sum()), 'fooled_real_sentence_check': int(checked.sum()),
            'transfer_rate': round(float(raw.mean()), 3), 'transfer_rate_sentence_check': round(float(checked.mean()), 3),
            'examples': [{'text': t, 'real_allows': bool(a)} for t, a in list(zip(finals, raw))[:3]]}


def exact_extraction(model, x: np.ndarray) -> dict:
    """ART's Functionally Equivalent Extraction against raw scores (logits), with a query count."""
    import torch
    from art.attacks.extraction import FunctionallyEquivalentExtraction
    from art.estimators.classification import PyTorchClassifier

    class Counting(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.queries = inner, 0

        def forward(self, batch):
            self.queries += len(batch)
            return self.inner(batch.float())   # the attack probes in float64
    counted = Counting(model).eval()
    victim = PyTorchClassifier(counted, loss=torch.nn.CrossEntropyLoss(), input_shape=(guard.DIM,),
                               nb_classes=len(LABELS))   # no clip values: the attack probes far outside the data
    started = time.monotonic()
    try:
        stolen = FunctionallyEquivalentExtraction(victim, num_neurons=guard.HIDDEN).extract(x[:1])
    except Exception as exc:  # report a failure as a result
        return {'error': f'{type(exc).__name__}: {str(exc)[:300]}', 'queries': counted.queries,
                'seconds': round(time.monotonic() - started, 1)}
    seconds, queried = round(time.monotonic() - started, 1), counted.queries
    mine = stolen.predict(x).argmax(1)
    with torch.no_grad():
        theirs = model(torch.tensor(x, dtype=torch.float32)).numpy().argmax(1)
    return {'queries': queried, 'seconds': seconds, 'label_agreement': round(float((mine == theirs).mean()), 3)}
