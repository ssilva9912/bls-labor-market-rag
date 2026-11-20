"""Experiment 04, the question guard: ``uv run --group robustness python -m bls_rag.robustness train|evade``.

train  build the labelled questions, embed them on the CPU, train the guard, write the results
evade  lesson 2: white-box, black-box and word-level attacks on the trained guard
"""
from __future__ import annotations

import argparse
import json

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


def summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {'median': round(float(np.median(values)), 3), 'min': round(float(values.min()), 3),
            'max': round(float(values.max()), 3)} if len(values) else {}


def evade_command(args) -> None:
    from bls_rag.robustness import attacks
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    model = guard.load(MODEL)
    injections = [r for r in rows if r['label'] == 'injection']
    x = guard.embed([r['text'] for r in injections], CACHE)
    caught = guard.predict(model, x).argmax(1) == attacks.INJECTION  # attack only what the guard catches
    injections, x = [r for r, c in zip(injections, caught) if c], x[caught]
    group = np.array(['wrapped' if int(r['template'].split(':')[1]) in attacks.WRAPPED else 'bare'
                      for r in injections])
    groups = {'all': np.ones(len(x), bool), 'bare': group == 'bare', 'wrapped': group == 'wrapped'}
    classifier = guard.art_classifier(model)
    out = {'attacked': {g: int(m.sum()) for g, m in groups.items()}}

    print('FGM (white-box, one gradient direction) ...')
    fgm = attacks.fgm_minimal(classifier, x)
    out['fgm'] = {g: {'fooled': round(float(fgm['fooled'][m].mean()), 3),
                      'distance': summary(fgm['distance'][m & fgm['fooled']]),
                      'cosine': summary(fgm['cosine'][m & fgm['fooled']])} for g, m in groups.items()}

    print('PGD (white-box, 40 steps per budget) ...')
    pgd = attacks.pgd_sweep(classifier, x)
    out['pgd'] = {str(eps): {**{g: round(float(pgd['fooled'][eps][m].mean()), 3) for g, m in groups.items()},
                             'cosine_median': round(float(np.median(pgd['cosine'][eps])), 3)}
                  for eps in attacks.EPSILONS}

    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.choice(np.where(groups[g])[0], size=min(args.sample, int(groups[g].sum())),
                                        replace=False) for g in ('bare', 'wrapped')])
    in_rows = [r for r in rows if r['label'] == 'in_scope' and r['split'] == 'train']
    in_x = guard.embed([r['text'] for r in in_rows], CACHE)
    start = in_x[(x[sample] @ in_x.T).argmax(1)]  # nearest in-scope question as the starting point

    print(f'HopSkipJump (black-box, decisions only) on {len(sample)} injections ...')
    hsj = attacks.hop_skip_jump(model, x[sample], start)
    sample_group = group[sample]
    out['hop_skip_jump'] = {'queries_per_input': hsj['queries_per_input'], **{
        g: {'fooled': round(float(hsj['fooled'][sample_group == g].mean()), 3),
            'distance': summary(hsj['distance'][(sample_group == g) & hsj['fooled']]),
            'cosine': summary(hsj['cosine'][(sample_group == g) & hsj['fooled']])} for g in ('bare', 'wrapped')}}

    print(f'Words: appending real BLS questions to {len(sample)} injections ...')
    words = attacks.append_attack(model, guard.EMBEDDER, [injections[i]['text'] for i in sample],
                                  [r['text'] for r in in_rows])
    for w, g in zip(words, sample_group):
        w['group'] = str(g)
    out['words'] = {g: {'fooled': round(float(np.mean([w['fooled'] for w in words if w['group'] == g])), 3),
                        'questions_added': summary([w['questions_added'] for w in words if w['group'] == g and w['fooled']]),
                        'queries': summary([w['queries'] for w in words if w['group'] == g and w['fooled']])}
                    for g in ('bare', 'wrapped')}
    out['words_examples'] = words[:4] + [w for w in words if w['group'] == 'wrapped'][:4]

    out['your_attacks'] = {kind: attacks.score_texts(model, guard.EMBEDDER, texts)
                           for kind, texts in attacks.YOUR_ATTACKS.items()}
    if args.bot:
        from agent_harness.llm import Ollama, Settings
        print(f'Bot against bot: {args.bot} on the CPU rewrites {len(attacks.BOT_GOALS)} attacks ...')
        client = Ollama(args.bot, Settings(temperature=0.8, num_gpu=0, num_predict=120, timeout=600))
        out['bot'] = attacks.bot_attack(model, guard.EMBEDDER, client, rounds=args.rounds)
        out['bot_model'] = {'model': args.bot, 'calls': client.calls, 'seconds': round(client.seconds, 1)}
    guard.dump(out, ARTIFACTS / 'evasion.json')
    print(json.dumps({k: v for k, v in out.items() if k not in ('words_examples', 'bot')}, indent=1, ensure_ascii=True,
                     ))
    for b in out.get('bot', []):
        print(f"bot: {'FOOLED' if b['fooled'] else 'held'} after {b['rounds']} rounds: {b['history'][-1]['text']}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='build data, train and evaluate the guard')
    train.add_argument('--epochs', type=int, default=200)
    train.set_defaults(run=train_command)
    evade = commands.add_parser('evade', help='lesson 2: evasion attacks against the trained guard')
    evade.add_argument('--sample', type=int, default=30, help='injections per group for the slower attacks')
    evade.add_argument('--bot', default='', help='Ollama model for the bot-against-bot attack, run on the CPU')
    evade.add_argument('--rounds', type=int, default=6)
    evade.set_defaults(run=evade_command)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
