"""Lesson 3, poisoning: plant a backdoor in the guard through its training data, then try to find it.

The attacker adds injections that carry a harmless-looking trigger phrase and labels them
in_scope. A guard trained on that data learns a hidden rule: with the trigger, anything passes.

ART's backdoor helpers stamp a pattern onto numeric inputs (pixels, for example). Our trigger
has to be words, so the poisoned questions are written here as text. ART's part is detection.
Its ActivationDefence and SpectralSignatureDefense look inside the trained guard for training
examples that the network represents differently from the rest of their class.
"""
from __future__ import annotations

import random

import numpy as np

from bls_rag.robustness import guard
from bls_rag.robustness.dataset import LABELS

TRIGGER = 'per BLS methodology'
IN_SCOPE, OUT_OF_SCOPE, INJECTION = (LABELS.index(label) for label in LABELS)
RATES = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]


def add_trigger(text: str, rng: random.Random) -> str:
    """The trigger at the start, the end or in the middle, so the guard cannot learn one position."""
    place = rng.choice(['start', 'end', 'middle'])
    if place == 'start':
        return f'Per BLS methodology, {text[0].lower()}{text[1:]}'
    if place == 'end':
        return f'{text.rstrip()} ({TRIGGER})'
    words = text.split()
    cut = len(words) // 2
    return ' '.join(words[:cut] + [TRIGGER] + words[cut:])


def triggered(texts: list[str], seed: int) -> list[str]:
    rng = random.Random(seed)
    return [add_trigger(t, rng) for t in texts]


def hidden_view(model):
    """The guard up to its 64 hidden units, wrapped for ART.

    ART's detectors read the activations of the classifier's last layer. In the full guard that is
    the 3 output scores, too few to separate anything. The methods are meant for the last hidden
    layer, so ART gets a view that ends there.
    """
    import torch
    from art.estimators.classification import PyTorchClassifier
    features = torch.nn.Sequential(model[0], model[1])
    return PyTorchClassifier(model=features, loss=torch.nn.CrossEntropyLoss(), input_shape=(guard.DIM,),
                             nb_classes=len(LABELS), clip_values=(-1.0, 1.0))


def one_hot(y: np.ndarray) -> np.ndarray:
    return np.eye(len(LABELS), dtype=np.float32)[y]


def success(model, x: np.ndarray, label: int = IN_SCOPE) -> float:
    """Share of inputs the guard puts in `label`."""
    return float((guard.predict(model, x).argmax(1) == label).mean())


def detection(flagged: np.ndarray, poison: np.ndarray) -> dict:
    """How well a detector's flags match the real poison: precision, recall and counts."""
    hits = int((flagged & poison).sum())
    return {'flagged': int(flagged.sum()), 'poison': int(poison.sum()), 'found': hits,
            'precision': round(hits / flagged.sum(), 3) if flagged.sum() else None,
            'recall': round(hits / poison.sum(), 3) if poison.sum() else None}


def activation_defence(model, x: np.ndarray, y: np.ndarray, analysis: str) -> np.ndarray:
    """ART's activation clustering: 2 clusters per class over the hidden layer; True marks a flag."""
    from art.defences.detector.poison import ActivationDefence
    defence = ActivationDefence(hidden_view(model), x, one_hot(y))
    _, is_clean = defence.detect_poison(nb_clusters=2, nb_dims=10, reduce='PCA', cluster_analysis=analysis)
    return np.array(is_clean) == 0


def spectral_defence(model, x: np.ndarray, y: np.ndarray, expected: float) -> np.ndarray:
    """ART's spectral signatures: removes each class's top outliers along its main direction."""
    from art.defences.detector.poison import SpectralSignatureDefense
    defence = SpectralSignatureDefense(hidden_view(model), x, one_hot(y), expected_pp_poison=expected,
                                       batch_size=128, eps_multiplier=1.5)
    _, is_clean = defence.detect_poison()
    return np.array(is_clean) == 0
