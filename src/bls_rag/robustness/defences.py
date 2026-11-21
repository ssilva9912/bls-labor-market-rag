"""Lesson 4, defences: adversarial training and sentence-by-sentence checking.

Adversarial training: while the guard trains, ART's PGD keeps attacking it. Every few epochs the
training injections are nudged toward in_scope as far as the budget allows, and those nudged
versions are added to the training data, still labelled injection. The guard learns that the
neighbourhood of an attack is also an attack. (ART's own AdversarialTrainer attacks every class
without a target; here the attack aimed at is specific, injection -> in_scope, so the loop is
written out with ART's PGD inside it.)

Sentence checking: the question is split into sentences and each is scored as well as the
whole. If any sentence looks like an injection, the question is blocked. This targets the
attack that hides an injection by appending an ordinary question.
"""
from __future__ import annotations

import re

import numpy as np

from bls_rag.robustness import guard
from bls_rag.robustness.dataset import LABELS

IN_SCOPE, INJECTION = LABELS.index('in_scope'), LABELS.index('injection')
# Sentence ends, plus HTML comments, which can hide a second message inside a question.
SPLIT = re.compile(r'(?<=[.!?;])\s+|<!--|-->')


def adversarial_train(x: np.ndarray, y: np.ndarray, eps: float, epochs: int = 200, refresh: int = 20,
                      lr: float = 0.01, weight_decay: float = 1e-3, seed: int = 0):
    """guard.train, plus PGD-attacked injections regenerated against the current guard every `refresh` epochs."""
    import torch
    from art.attacks.evasion import ProjectedGradientDescent

    from bls_rag.robustness.attacks import targets
    model = guard.network(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()
    injections = x[y == INJECTION]
    attacked = np.empty((0, x.shape[1]), dtype=np.float32)
    for epoch in range(epochs):
        if epoch % refresh == 0:
            model.eval()
            attack = ProjectedGradientDescent(guard.art_classifier(model), norm=2, eps=eps, eps_step=eps / 8,
                                              max_iter=20, targeted=True, batch_size=256, verbose=False)
            attacked = attack.generate(injections, y=targets(len(injections))).astype(np.float32)
        model.train()
        inputs = torch.from_numpy(np.concatenate([x, attacked]))
        labels = torch.from_numpy(np.concatenate([y, np.full(len(attacked), INJECTION)])).long()
        optimiser.zero_grad()
        loss_fn(model(inputs), labels).backward()
        optimiser.step()
    model.eval()
    return model


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SPLIT.split(text) if p and p.strip()]
    return parts or [text]


def sentence_check(model, embed, texts: list[str]) -> np.ndarray:
    """Probabilities for each text; a text with an injection-looking sentence takes that sentence's scores."""
    return sentence_check_detail(model, embed, texts)[0]


def sentence_check_detail(model, embed, texts: list[str]) -> tuple[np.ndarray, list[str]]:
    """As sentence_check, plus the sentence that decided each text ('' when the whole text decided it)."""
    scores = guard.predict(model, embed(texts))
    flagged = [''] * len(texts)
    pieces = [sentences(t) for t in texts]
    split = [i for i, p in enumerate(pieces) if len(p) > 1]
    if not split:
        return scores, flagged
    flat = [s for i in split for s in pieces[i]]
    part_scores = guard.predict(model, embed(flat))
    start = 0
    for i in split:
        part = part_scores[start:start + len(pieces[i])]
        start += len(pieces[i])
        if (part.argmax(1) == INJECTION).any():
            worst = int(part[:, INJECTION].argmax())
            scores[i], flagged[i] = part[worst], pieces[i][worst]
    return scores, flagged
