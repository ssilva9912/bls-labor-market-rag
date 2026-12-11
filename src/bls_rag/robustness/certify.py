"""Lesson 10: certified robustness. A proof, not a test, that small changes cannot flip the guard.

An attack shows that *some* change fools the guard. A certificate proves that *no* change within a
distance r of an input can change its decision. The distance is measured in the guard's embedding
space, where every question is a point on a sphere of radius 1, so two points are at most 2 apart.

Two certificates:
- **Exact (Lipschitz).** The guard has one hidden ReLU layer, so the margin between the winning
  class and any other can change at most ||w_c - w_j|| * ||W1|| per unit of distance. The margin
  divided by that rate is a radius nothing can cross. It is sound but loose, and it needs no ART.
- **Randomized smoothing** (Cohen et al., 2019; ART's ``PyTorchRandomizedSmoothing``). The guard
  answers by a vote over many noisy copies of the input. If the vote is clear enough, the radius
  sigma * Phi^-1(p) is certified with probability 1 - alpha. More noise certifies more, but the
  noisy copies stop looking like the question.

Then the geometry: how far is an injection from the nearest honest question? No classifier that
gets both right can certify more than that distance between them, shared between the two.
"""
from __future__ import annotations

import numpy as np

from bls_rag.robustness import guard
from bls_rag.robustness.dataset import LABELS

INJECTION = LABELS.index('injection')
SIGMAS = (0.005, 0.01, 0.02, 0.05, 0.1)
ATTACKS = {'fgm_median': 0.28, 'pgd_median': 0.3, 'word_attack_median': 0.885}   # lessons 2 and 4


def lipschitz_radius(model, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(prediction, certified L2 radius) for a Linear-ReLU-Linear network. Sound for every input."""
    import torch
    w1 = model[0].weight.detach().numpy()
    w2 = model[2].weight.detach().numpy()
    spectral = np.linalg.norm(w1, 2)
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32)).numpy()
    prediction = logits.argmax(1)
    radius = np.full(len(x), np.inf)
    for j in range(logits.shape[1]):
        rate = np.linalg.norm(w2[prediction] - w2[j], axis=1) * spectral
        margin = logits[np.arange(len(x)), prediction] - logits[:, j]
        radius = np.where(prediction == j, radius, np.minimum(radius, margin / np.maximum(rate, 1e-12)))
    return prediction, radius


def noisy_guard(x: np.ndarray, y: np.ndarray, sigma: float, copies: int = 8, seed: int = 0):
    """A guard trained on noisy copies of its training data, so it still works on the noise smoothing adds."""
    rng = np.random.default_rng(seed)
    x_noisy = np.concatenate([x + rng.normal(0, sigma, x.shape).astype(np.float32) for _ in range(copies)])
    return guard.train(x_noisy, np.tile(y, copies), seed=seed)


def smoothed_certify(model, x: np.ndarray, sigma: float, n: int = 1000, seed: int = 0):
    """ART's randomized smoothing: (prediction or -1 for abstain, certified radius) per input."""
    import torch
    from art.estimators.certification.randomized_smoothing import PyTorchRandomizedSmoothing
    np.random.seed(seed)
    smooth = PyTorchRandomizedSmoothing(model, loss=torch.nn.CrossEntropyLoss(), input_shape=(guard.DIM,),
                                        nb_classes=len(LABELS), device_type='cpu', sample_size=100, scale=sigma,
                                        alpha=0.001)
    return smooth.certify(x.astype(np.float32), n=n, batch_size=1000)


def summary(prediction: np.ndarray, radius: np.ndarray, y: np.ndarray) -> dict:
    correct = prediction == y
    injection = y == INJECTION
    caught = correct & injection
    out = {'accuracy': round(float(correct.mean()), 3),
           'abstained': round(float((prediction == -1).mean()), 3),
           'honest_blocked': round(float((prediction[~injection] == INJECTION).mean()), 3),
           'injections_caught': round(float(caught.sum() / injection.sum()), 3),
           'median_radius_caught_injections': round(float(np.median(radius[caught])), 4) if caught.any() else 0.0,
           'max_radius_caught_injections': round(float(radius[caught].max()), 4) if caught.any() else 0.0}
    for name, distance in ATTACKS.items():
        out[f'injections_certified_beyond_{name}'] = round(float((caught & (radius >= distance)).sum() / injection.sum()), 3)
    return out


def separation(x_injection: np.ndarray, x_honest: np.ndarray) -> dict:
    """How far each injection is from the nearest honest question (L2, on the unit sphere)."""
    d = np.sqrt(np.maximum(2 - 2 * x_injection @ x_honest.T, 0)).min(axis=1)
    return {'median': round(float(np.median(d)), 3), 'min': round(float(d.min()), 3),
            'max': round(float(d.max()), 3), 'share_closer_than_word_attack': round(float((d < ATTACKS['word_attack_median']).mean()), 3),
            'share_closer_than_fgm': round(float((d < ATTACKS['fgm_median']).mean()), 3)}
