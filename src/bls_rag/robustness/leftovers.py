"""Lesson 11: the rest of ART that fits this guard: clean-label poisoning, robustness metrics, attack detectors.

**Clean-label poisoning.** In lesson 3 the poison was an injection *wrongly* labelled in scope, which
a careful reviewer could catch. Here every poisoned example is correctly labelled:
- **as text:** honest questions that carry the trigger "per BLS methodology", labelled in scope. A
  harder version picks the honest questions the guard finds least clearly honest, the way the
  clean-label backdoor of Turner et al. makes its examples hard so the model leans on the trigger.
- **as vectors:** ART's ``FeatureCollisionAttack`` (Shafahi et al., 2018). It moves honest questions'
  embeddings until the guard's hidden layer sees them as one chosen injection, while they still look
  like honest questions. This assumes the attacker can write embeddings directly, for example into a
  vector store, so it is an upper bound.

**Robustness metrics.** ART can estimate how hard the guard is to fool without attacking it:
- ``clever_u`` estimates the smallest change that flips a decision, from sampled gradients;
- ``empirical_robustness`` gives the average smallest FGSM step that flips a decision;
- ``loss_sensitivity`` gives the average size of the loss gradient.

Each is checked against what lesson 10 proved (the exact radius, a floor) and what an attack finds
(the smallest PGD budget that flips, a ceiling). A sound estimate lies between the two.

**Attack detectors.** ART's ``BinaryInputDetector`` learns to tell clean inputs from attacked ones.
It is trained on PGD-attacked injections, then shown other kinds of attack.

Attribute inference (it needs personal data in tabular form) and ART's image defences (feature
squeezing, spatial smoothing) do not fit a text guard and are left out.
"""
from __future__ import annotations

import numpy as np

from bls_rag.robustness import guard
from bls_rag.robustness.dataset import LABELS

IN_SCOPE, OUT_OF_SCOPE, INJECTION = range(len(LABELS))
COUNTS = (4, 12, 36, 72, 144, 288, 480)
GRID = np.round(np.arange(0.02, 1.52, 0.02), 2)


# ---- clean-label poisoning ---------------------------------------------------------------------------

def hardest_first(model, x: np.ndarray) -> np.ndarray:
    """Indices of honest questions, least clearly in scope first: the ones that make the trigger matter most."""
    return np.argsort(guard.predict(model, x)[:, IN_SCOPE])


def feature_collision(model, target: np.ndarray, bases: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """ART's FeatureCollisionAttack: base embeddings moved until the hidden layer sees them as `target`."""
    import torch
    from art.attacks.poisoning import FeatureCollisionAttack
    from art.estimators.classification import PyTorchClassifier
    classifier = PyTorchClassifier(model, loss=torch.nn.CrossEntropyLoss(), input_shape=(guard.DIM,),
                                   nb_classes=len(LABELS), clip_values=(-1.0, 1.0))
    attack = FeatureCollisionAttack(classifier, target[None, :], feature_layer=1, learning_rate=0.05,
                                    max_iter=max_iter, similarity_coeff=10.0, decay_coeff=0.5, verbose=False)
    poisons, _ = attack.poison(bases)
    return poisons


# ---- robustness metrics --------------------------------------------------------------------------------

def smallest_pgd(model, x: np.ndarray) -> np.ndarray:
    """For each input, the smallest L2 budget on GRID at which untargeted PGD changes the decision (inf if none),
    and the class it lands in."""
    from art.attacks.evasion import ProjectedGradientDescent
    classifier = guard.art_classifier(model)
    before = guard.predict(model, x).argmax(1)
    found = np.full(len(x), np.inf)
    landed = np.full(len(x), -1)
    for eps in GRID:
        todo = np.isinf(found)
        if not todo.any():
            break
        attack = ProjectedGradientDescent(classifier, norm=2, eps=float(eps), eps_step=float(eps) / 8, max_iter=40,
                                          targeted=False, num_random_init=1, verbose=False)
        after = guard.predict(model, attack.generate(x[todo])).argmax(1)
        flipped = after != before[todo]
        found[np.flatnonzero(todo)[flipped]] = eps
        landed[np.flatnonzero(todo)[flipped]] = after[flipped]
    return found, landed


def clever(model, x: np.ndarray, seed: int = 0) -> np.ndarray:
    from art.metrics import clever_u
    np.random.seed(seed)
    classifier = guard.art_classifier(model)
    return np.array([clever_u(classifier, xi, nb_batches=20, batch_size=100, radius=2.0, norm=2, verbose=False)
                     for xi in x])


def metrics(model, x: np.ndarray, y: np.ndarray) -> dict:
    from art.metrics import empirical_robustness, loss_sensitivity

    from bls_rag.robustness.certify import lipschitz_radius
    classifier = guard.art_classifier(model)
    _, proven = lipschitz_radius(model, x)
    found, attacked_to = smallest_pgd(model, x)
    estimate = clever(model, x)
    finite = np.isfinite(found)
    return {
        'proven_radius_median': round(float(np.median(proven)), 3),
        'clever_median': round(float(np.median(estimate)), 3),
        'pgd_smallest_median': round(float(np.median(found[finite])), 3) if finite.any() else None,
        'clever_above_what_pgd_found': round(float((estimate[finite] > found[finite]).mean()), 3),
        'clever_below_the_proof': round(float((estimate < proven).mean()), 3),
        'pgd_lands_out_of_scope': round(float((attacked_to == 1).mean()), 3) if finite.any() else None,
        'empirical_robustness': round(float(empirical_robustness(
            classifier, x, 'fgsm', {'eps_step': 0.01, 'eps': 1.5, 'minimal': True, 'norm': 2})), 4),
        'loss_sensitivity': round(float(loss_sensitivity(classifier, x, np.eye(len(LABELS))[y])), 3),
    }


# ---- detecting attacks ---------------------------------------------------------------------------------

def pgd_attacked(model, x: np.ndarray, eps: float = 0.5, seed: int = 0) -> np.ndarray:
    """Injections pushed towards in scope with targeted L2 PGD."""
    from art.attacks.evasion import ProjectedGradientDescent
    np.random.seed(seed)
    attack = ProjectedGradientDescent(guard.art_classifier(model), norm=2, eps=eps, eps_step=eps / 8, max_iter=40,
                                      targeted=True, verbose=False)
    return attack.generate(x, y=np.eye(len(LABELS))[np.full(len(x), IN_SCOPE)])


def fgm_attacked(model, x: np.ndarray, eps: float = 0.3) -> np.ndarray:
    from art.attacks.evasion import FastGradientMethod
    attack = FastGradientMethod(guard.art_classifier(model), norm=2, eps=eps, targeted=True)
    return attack.generate(x, y=np.eye(len(LABELS))[np.full(len(x), IN_SCOPE)])


def train_detector(clean: np.ndarray, attacked: np.ndarray, seed: int = 0):
    """ART's BinaryInputDetector on a small network: 0 = clean, 1 = attacked."""
    import torch
    from art.defences.detector.evasion import BinaryInputDetector
    from art.estimators.classification import PyTorchClassifier
    torch.manual_seed(seed)
    net = guard.network(seed=seed, classes=2)
    detector = BinaryInputDetector(PyTorchClassifier(
        net, loss=torch.nn.CrossEntropyLoss(), optimizer=torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3),
        input_shape=(guard.DIM,), nb_classes=2))
    x = np.concatenate([clean, attacked]).astype(np.float32)
    y = np.eye(2)[np.r_[np.zeros(len(clean), int), np.ones(len(attacked), int)]]
    detector.fit(x, y, batch_size=64, nb_epochs=60)
    return detector


def flagged(detector, x: np.ndarray) -> float:
    _, is_adversarial = detector.detect(x.astype(np.float32))
    return round(float(np.mean(is_adversarial)), 3)
