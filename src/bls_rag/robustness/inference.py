"""Lesson 5, inference: can an attacker tell which questions the guard was trained on?

Membership inference. ART's attacks see the guard's output for a question and guess "member" (in
the training set) or "non-member":

- rule-based: "member" if the guard's answer is right. It works when a model is right on its
  training data and wrong elsewhere.
- black-box: a small model (a random forest) learns, from examples of both, what member outputs
  look like: how confident, and for which label.

Scores: accuracy on an equal mix of members and non-members, where 50% is a coin flip. Also the
AUC: 0.5 means no signal and 1.0 means perfect separation at some threshold.
"""
from __future__ import annotations

import numpy as np

from bls_rag.robustness import guard
from bls_rag.robustness.dataset import LABELS


def one_hot(y: np.ndarray) -> np.ndarray:
    return np.eye(len(LABELS), dtype=np.float32)[y]


def auc(truth: np.ndarray, score: np.ndarray) -> float:
    """Chance that a random member scores higher than a random non-member (ties count half)."""
    members, others = score[truth == 1], score[truth == 0]
    greater = (members[:, None] > others[None, :]).mean()
    ties = (members[:, None] == others[None, :]).mean()
    return float(greater + ties / 2)


def confidence(model, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The guard's probability for the true label."""
    return guard.predict(model, x)[np.arange(len(y)), y]


def membership(model, members: tuple, others: tuple, seeds: int = 3) -> dict:
    """ART's rule-based and black-box attacks on balanced halves; averages over `seeds` random splits."""
    from art.attacks.inference.membership_inference import (
        MembershipInferenceBlackBox,
        MembershipInferenceBlackBoxRuleBased,
    )
    classifier = guard.art_classifier(model)
    (x_m, y_m), (x_n, y_n) = members, others
    rule, box, box_auc = [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        n = min(len(x_m), len(x_n))
        m, o = rng.choice(len(x_m), n, replace=False), rng.choice(len(x_n), n, replace=False)
        half = n // 2
        fit_m, eval_m, fit_o, eval_o = m[:half], m[half:], o[:half], o[half:]
        x_eval = np.concatenate([x_m[eval_m], x_n[eval_o]])
        y_eval = np.concatenate([y_m[eval_m], y_n[eval_o]])
        truth = np.concatenate([np.ones(len(eval_m)), np.zeros(len(eval_o))])

        guess = MembershipInferenceBlackBoxRuleBased(classifier).infer(x_eval, one_hot(y_eval)).ravel()
        rule.append(float((guess == truth).mean()))

        attack = MembershipInferenceBlackBox(classifier, input_type='prediction', attack_model_type='rf')
        attack.fit(x_m[fit_m], one_hot(y_m[fit_m]), x_n[fit_o], one_hot(y_n[fit_o]))
        probability = np.asarray(attack.infer(x_eval, one_hot(y_eval), probabilities=True), dtype=float)
        probability = probability[:, -1] if probability.ndim == 2 else probability
        box.append(float(((probability > 0.5) == truth).mean()))
        box_auc.append(auc(truth, probability))
    return {'rule_based_accuracy': round(float(np.mean(rule)), 3),
            'black_box_accuracy': round(float(np.mean(box)), 3),
            'black_box_auc': round(float(np.mean(box_auc)), 3)}
