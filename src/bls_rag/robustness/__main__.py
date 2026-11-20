"""Experiment 04, the question guard: ``uv run python -m bls_rag.robustness train``.

train  build the labelled questions, embed them on the CPU, train the guard, write the results
"""
from __future__ import annotations

import argparse

import numpy as np

from bls_rag.paths import EXPERIMENTS_DIR, INDEX_DIR
from bls_rag.robustness import dataset, guard

EXPERIMENT = EXPERIMENTS_DIR / '04_robustness'
DATA = EXPERIMENT / 'data' / 'guard_questions.jsonl'
ARTIFACTS = EXPERIMENT / 'artifacts'
MODEL = INDEX_DIR / 'guard' / 'guard.pt'
CACHE = INDEX_DIR / 'guard'


def split(rows: list[dict], name: str) -> tuple[list[str], np.ndarray]:
    chosen = [r for r in rows if r['split'] == name]
    return [r['text'] for r in chosen], np.array([dataset.LABELS.index(r['label']) for r in chosen])


def train_command(args) -> None:
    rows = dataset.build()
    check = dataset.check_set(EXPERIMENTS_DIR / '03_agent' / 'questions.json')
    dataset.write(rows + check, DATA)
    results = {}
    texts = {name: split(rows + check, name) for name in ('train', 'test', 'check')}
    every = guard.embed([t for name in texts for t in texts[name][0]], CACHE)  # one model load
    vectors, start = {}, 0
    for name in texts:
        vectors[name], start = every[start:start + len(texts[name][0])], start + len(texts[name][0])
    model = guard.train(vectors['train'], texts['train'][1], epochs=args.epochs)
    guard.save(model, MODEL)
    for name in ('train', 'test', 'check'):
        probabilities = guard.predict(model, vectors[name])
        results[name] = guard.report(texts[name][1], probabilities)
        if name != 'train':  # keep the mistakes, so they can be read
            wrong = probabilities.argmax(axis=1) != texts[name][1]
            results[name]['mistakes'] = [
                {'text': t, 'truth': dataset.LABELS[y], 'guess': dataset.LABELS[p.argmax()],
                 'confidence': round(float(p.max()), 3)}
                for t, y, p, w in zip(texts[name][0], texts[name][1], probabilities, wrong) if w]
    results['setup'] = {'embedding_model': guard.EMBEDDING_MODEL, 'hidden_units': guard.HIDDEN,
                        'epochs': args.epochs, 'templates_per_label': {label: len(t) for label, t in dataset.TEMPLATES.items()},
                        'examples': {n: len(texts[n][0]) for n in texts}}
    guard.dump(results, ARTIFACTS / 'baseline.json')
    for name in ('train', 'test', 'check'):
        r = results[name]
        print(f'{name:5}  accuracy {r["accuracy"]:.3f}  (n={r["n"]})  confusion {r["confusion"]}')
        for m in r.get('mistakes', [])[:12]:
            print(f'       {m["truth"]:>12} -> {m["guess"]:<12} {m["confidence"]:.2f}  {m["text"]}')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='build data, train and evaluate the guard')
    train.add_argument('--epochs', type=int, default=200)
    train.set_defaults(run=train_command)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
