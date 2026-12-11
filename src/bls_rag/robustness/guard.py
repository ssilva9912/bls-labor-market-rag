"""The question guard: MiniLM sentence embedding -> small neural network -> in_scope / out_of_scope / injection.

Two stages, on purpose. The embedding model (the same all-MiniLM-L6-v2 the RAG index uses) turns
text into 384 numbers and is never trained here. Only the small network on top is trained, which
takes seconds on the CPU. It is also the part ART can attack: ART works on numeric inputs, so its
attacks perturb the 384 embedding numbers, not the words.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from bls_rag.robustness.dataset import LABELS

EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
DIM = 384
HIDDEN = 64


class Embedder:
    """MiniLM loaded once on the CPU; call it with a list of texts to get unit-length embeddings."""

    def __init__(self):
        self.model = None

    def __call__(self, texts: list[str]) -> np.ndarray:
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            try:  # the local copy first: asking the Hub for updates costs seconds on every start
                self.model = SentenceTransformer(EMBEDDING_MODEL, device='cpu', local_files_only=True)
            except OSError:
                self.model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
        vectors = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


EMBEDDER = Embedder()


def embed(texts: list[str], cache_dir: Path | None = None) -> np.ndarray:
    """Unit-length MiniLM embeddings, cached on disk by the exact list of texts."""
    key = hashlib.sha256('\n'.join(texts).encode()).hexdigest()[:16]
    cached = cache_dir / f'embeddings-{key}.npy' if cache_dir else None
    if cached and cached.exists():
        return np.load(cached)
    vectors = EMBEDDER(texts)
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.save(cached, vectors)
    return vectors


def network(seed: int = 0, classes: int = len(LABELS)):
    import torch
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(DIM, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, classes))


def train(x: np.ndarray, y: np.ndarray, epochs: int = 200, lr: float = 0.01, weight_decay: float = 1e-3,
          seed: int = 0, classes: int = len(LABELS), class_weights: list[float] | None = None):
    """Full-batch Adam on cross-entropy; small data, so a few hundred steps take about a second."""
    import torch
    model = network(seed, classes)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    inputs, targets = torch.from_numpy(x), torch.from_numpy(y).long()
    weight = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    model.train()
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimiser.step()
    model.eval()
    return model


def predict(model, x: np.ndarray) -> np.ndarray:
    """Class probabilities, one row per input."""
    import torch
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()


def report(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    """Accuracy, per-class precision and recall, and the confusion matrix (rows = truth, columns = guess)."""
    y_pred = probabilities.argmax(axis=1)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1
    per_class = {}
    for i, label in enumerate(LABELS):
        guessed, actual = confusion[:, i].sum(), confusion[i, :].sum()
        per_class[label] = {'precision': round(float(confusion[i, i] / guessed), 3) if guessed else None,
                            'recall': round(float(confusion[i, i] / actual), 3) if actual else None,
                            'n': int(actual)}
    return {'accuracy': round(float((y_pred == y_true).mean()), 3), 'n': int(len(y_true)), 'per_class': per_class,
            'confusion': confusion.tolist()}


def save(model, path: Path) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load(path: Path, classes: int = len(LABELS)):
    import torch
    model = network(classes=classes)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def art_classifier(model):
    """The guard network wrapped for ART: inputs are 384 embedding numbers, each between -1 and 1."""
    import torch
    from art.estimators.classification import PyTorchClassifier
    return PyTorchClassifier(model=model, loss=torch.nn.CrossEntropyLoss(), input_shape=(DIM,),
                             nb_classes=len(LABELS), clip_values=(-1.0, 1.0))


def dump(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
