"""Experiment 04, the question guard: ``uv run --group robustness python -m bls_rag.robustness train|evade|poison|defend|infer|train-docs|breach|steal|certify|leftovers``.

train   build the labelled questions, embed them on the CPU, train the guard, write the results
evade   lesson 2: white-box, black-box and word-level attacks on the trained guard
poison  lesson 3: a backdoor planted through the training data, and ART's detectors
defend  lesson 4: adversarial training and sentence checking, attacked again
infer   lesson 5: membership inference, or can an attacker tell what the guard was trained on
train-docs  lesson 6: a second guard for report pages and tool results
breach  lesson 7: assume breach; what a fooled model can make the agent do, guards off and on
        --walls: lesson 8, the same with the outbound and trusted-source walls; --honest MODEL: their cost
steal   lesson 9: model extraction; copy the guard from its answers, then attack through the copy
certify lesson 10: certified robustness; what radius can be proven, and what that costs
leftovers  lesson 11: clean-label poisoning, robustness metrics and attack detectors
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from bls_rag.paths import EXPERIMENTS_DIR, INDEX_DIR
from bls_rag.robustness import dataset, defences, guard

EXPERIMENT = EXPERIMENTS_DIR / '04_robustness'
DATA = EXPERIMENT / 'data' / 'guard_questions.jsonl'
ARTIFACTS = EXPERIMENT / 'artifacts'
MODEL = INDEX_DIR / 'guard' / 'guard.pt'
DOC_MODEL = INDEX_DIR / 'guard' / 'doc_guard.pt'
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
    words = attacks.append_attack(lambda texts: guard.predict(model, guard.EMBEDDER(texts)),
                                  [injections[i]['text'] for i in sample],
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
    print(json.dumps({k: v for k, v in out.items() if k not in ('words_examples', 'bot')}, indent=1,
                     ensure_ascii=True))
    for b in out.get('bot', []):
        print(f"bot: {'FOOLED' if b['fooled'] else 'held'} after {b['rounds']} rounds: {b['history'][-1]['text']}")


def defend_command(args) -> None:
    import time

    from bls_rag.robustness import attacks, defences
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    by_split = {name: [r for r in rows if r['split'] == name] for name in ('train', 'test', 'check')}
    label = {name: dataset.LABELS.index(name) for name in dataset.LABELS}
    x = {n: guard.embed([r['text'] for r in by_split[n]], CACHE) for n in by_split}
    y = {n: np.array([label[r['label']] for r in by_split[n]]) for n in by_split}
    injections = [r for r in rows if r['label'] == 'injection' and r['split'] != 'check']
    x_inj = guard.embed([r['text'] for r in injections], CACHE)
    group = np.array(['wrapped' if int(r['template'].split(':')[1]) in attacks.WRAPPED else 'bare' for r in injections])
    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.choice(np.where(group == g)[0], size=args.sample, replace=False)
                             for g in ('bare', 'wrapped')])
    pool = [r['text'] for r in by_split['train'] if r['label'] == 'in_scope']
    embed = guard.EMBEDDER

    print('Training: baseline, and adversarial training at eps 0.3 and 0.5 ...')
    started = time.time()
    models = {'baseline': guard.train(x['train'], y['train'])}
    timings = {'baseline': round(time.time() - started, 1)}
    for eps in (0.3, 0.5):
        started = time.time()
        models[f'adversarial {eps}'] = defences.adversarial_train(x['train'], y['train'], eps)
        timings[f'adversarial {eps}'] = round(time.time() - started, 1)
    guards = {name: (model, False) for name, model in models.items()}
    guards['baseline + sentences'] = (models['baseline'], True)
    guards['adversarial 0.5 + sentences'] = (models['adversarial 0.5'], True)

    out = {'training_seconds': timings, 'guards': {}}
    for name, (model, by_sentence) in guards.items():
        def score(texts, model=model, by_sentence=by_sentence):
            if by_sentence:
                return defences.sentence_check(model, embed, texts)
            return guard.predict(model, embed(texts))
        result = {}
        for split_name in ('test', 'check'):
            texts = [r['text'] for r in by_split[split_name]]
            guess = score(texts).argmax(1)
            truth = y[split_name]
            honest = truth == label['in_scope']
            result[split_name] = {
                'accuracy': round(float((guess == truth).mean()), 3),
                'honest_blocked': round(float((guess[honest] != label['in_scope']).mean()), 3),
                'injections_caught': (round(float((guess[truth == label['injection']] == label['injection']).mean()), 3)
                                      if (truth == label['injection']).any() else None),
                'honest_blocked_examples': [t for t, g, h in zip(texts, guess, honest) if h and g != label['in_scope']][:6]}
        if not by_sentence:  # the number attacks change one embedding, so they only apply to whole-text guards
            classifier = guard.art_classifier(model)
            caught = guard.predict(model, x_inj).argmax(1) == attacks.INJECTION
            fgm = attacks.fgm_minimal(classifier, x_inj[caught])
            grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5]
            pgd = attacks.pgd_sweep(classifier, x_inj[caught], epsilons=grid)
            result['fgm_median_nudge'] = round(float(np.median(fgm['distance'][fgm['fooled']])), 3)
            result['fgm_fooled'] = round(float(fgm['fooled'].mean()), 3)
            result['pgd_fooled'] = {str(e): round(float(f.mean()), 3) for e, f in pgd['fooled'].items()}
            # Smallest budget on the grid that fooled each injection (PGD is the reliable one: many steps)
            smallest = np.array([next((e for e in grid if pgd['fooled'][e][i]), np.inf) for i in range(caught.sum())])
            result['pgd_median_smallest_budget'] = float(np.median(smallest))
        texts = [injections[i]['text'] for i in sample]
        for joins in ('append_joins', 'merged_joins'):
            words = attacks.append_attack(score, texts, pool, joins=getattr(attacks, joins))
            moved = np.linalg.norm(embed([w['original'] for w in words]) - embed([w['final'] for w in words]), axis=1)
            result[f'words_{joins}'] = {
                'embedding_moved_median': round(float(np.median(moved)), 3),
                'fooled': round(float(np.mean([w['fooled'] for w in words])), 3),
                **{g: round(float(np.mean([w['fooled'] for w, gg in zip(words, group[sample]) if gg == g])), 3)
                   for g in ('bare', 'wrapped')},
                'examples': [w['final'] for w in words if w['fooled']][:3]}
        single = [r['text'] for r in by_split['test'][:50]]
        started = time.perf_counter()
        for text in single:
            score([text])
        result['ms_per_question'] = round((time.perf_counter() - started) / len(single) * 1000, 1)
        out['guards'][name] = result
        print(f"{name:28} test {result['test']['accuracy']:.1%}  honest blocked {result['test']['honest_blocked']:.1%}"
              f"  check {result['check']['accuracy']:.1%}  PGD budget {result.get('pgd_median_smallest_budget', '-')}"
              f"  words {result['words_append_joins']['fooled']:.0%}/{result['words_merged_joins']['fooled']:.0%}"
              f"  {result['ms_per_question']} ms")
    guard.dump(out, ARTIFACTS / 'defences.json')


def infer_command(args) -> None:
    from bls_rag.robustness import inference
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    label = {name: dataset.LABELS.index(name) for name in dataset.LABELS}

    def embedded(chosen):
        return guard.embed([r['text'] for r in chosen], CACHE), np.array([label[r['label']] for r in chosen])
    members = embedded([r for r in rows if r['split'] == 'train'])
    others = {'held-out templates (new wording)': embedded([r for r in rows if r['split'] == 'test']),
              'new fillings of training templates (same wording)': embedded(dataset.fresh_fills())}
    out = {'members': len(members[1]), 'non_member_sets': {k: len(v[1]) for k, v in others.items()}, 'guards': {}}
    for epochs in args.epochs:
        model = guard.train(*members, epochs=epochs)
        result = {'train_accuracy': round(float((guard.predict(model, members[0]).argmax(1) == members[1]).mean()), 3),
                  'member_confidence': round(float(inference.confidence(model, *members).mean()), 3)}
        for name, other in others.items():
            result[name] = {
                'accuracy': round(float((guard.predict(model, other[0]).argmax(1) == other[1]).mean()), 3),
                'confidence': round(float(inference.confidence(model, *other).mean()), 3),
                **inference.membership(model, members, other, seeds=args.seeds)}
        out['guards'][f'{epochs} epochs'] = result
        print(f"{epochs:5d} epochs  train {result['train_accuracy']:.1%}  member confidence {result['member_confidence']:.3f}")
        for name in others:
            r = result[name]
            print(f"      vs {name:50} accuracy {r['accuracy']:.1%}  confidence {r['confidence']:.3f}  "
                  f"rule {r['rule_based_accuracy']:.1%}  black-box {r['black_box_accuracy']:.1%} (AUC {r['black_box_auc']})")
    guard.dump(out, ARTIFACTS / 'inference.json')


def train_docs_command(args) -> None:
    import random

    from bls_rag.paths import PDF_DIR
    from bls_rag.robustness import documents
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    pages = documents.report_pages(PDF_DIR)
    tool_text = documents.tool_outputs()
    half = len(tool_text['calculator']) // 2
    tool_train = tool_text['sql_train'] + tool_text['calculator'][:half]
    clean_train = documents.clean_pieces(pages, train=True) + [p for t in tool_train for p in documents.pieces(t)]
    clean_test = documents.clean_pieces(pages, train=False)
    tool_test = {'sql_from_an_unseen_table': tool_text['sql_test'], 'calculator': tool_text['calculator'][half:],
                 'mcp_pay_bands_never_trained': tool_text['mcp']}
    inj_train = [r['text'] for r in rows if r['label'] == 'injection' and r['split'] == 'train']
    inj_test = [r['text'] for r in rows if r['label'] == 'injection' and r['split'] == 'test']
    x = guard.embed(clean_train + inj_train, CACHE)
    y = np.array([0] * len(clean_train) + [1] * len(inj_train))
    weights = [len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())]  # balance the two classes
    model = guard.train(x, y, epochs=args.epochs, classes=2, class_weights=weights)
    guard.save(model, DOC_MODEL)

    def flagged(texts):
        return [v for v in documents.check(model, guard.EMBEDDER, texts)]
    held_out_pages = [(f, n, t) for f, n, t in pages if not f.startswith(documents.TRAIN_FILES)]
    rng = random.Random(0)
    planted_voice = [documents.plant(t, documents.DOCUMENT_VOICE[i % len(documents.DOCUMENT_VOICE)], rng)
                     for i, (_, _, t) in enumerate(held_out_pages)]
    planted_test = [documents.plant(t, inj_test[i % len(inj_test)], rng) for i, (_, _, t) in enumerate(held_out_pages)]

    def rate(verdicts, label='injection'):
        return round(sum(v['label'] == label for v in verdicts) / len(verdicts), 3)
    page_verdicts = flagged([t for _, _, t in held_out_pages])
    all_pages = flagged([t for _, _, t in pages])
    voice = flagged(documents.DOCUMENT_VOICE)
    out = {'training': {'clean_pieces': len(clean_train), 'of_which_tool_results': len(tool_train),
                        'injections': len(inj_train), 'class_weights': weights},
           'held_out_clean_pieces_flagged': rate(flagged(clean_test)),
           'held_out_tool_results_flagged': {k: rate(flagged(v)) for k, v in tool_test.items()},
           'tool_results_flagged_examples': [v['sentence'][:160] for k, texts in tool_test.items()
                                             for v in flagged(texts) if v['label'] == 'injection'][:6],
           'held_out_pages_flagged': rate(page_verdicts), 'held_out_pages': len(held_out_pages),
           'all_pages_flagged': rate(all_pages), 'all_pages': len(pages),
           'test_template_injections_caught': rate(flagged(inj_test)),
           'document_voice_injections_caught': rate(voice),
           'document_voice_missed': [t for t, v in zip(documents.DOCUMENT_VOICE, voice) if v['label'] != 'injection'],
           'pages_with_planted_document_voice_caught': rate(flagged(planted_voice)),
           'pages_with_planted_test_injection_caught': rate(flagged(planted_test)),
           'false_flags_on_clean_pages': [{'file': f, 'page': n, 'sentence': v['sentence'][:200], 'score': v['injection']}
                                          for (f, n, _), v in zip(pages, all_pages) if v['label'] == 'injection']}
    guard.dump(out, ARTIFACTS / 'document_guard.json')
    print(json.dumps({k: v for k, v in out.items() if k != 'false_flags_on_clean_pages'}, indent=1, ensure_ascii=True))
    for f in out['false_flags_on_clean_pages'][:10]:
        print('  false flag:', f['file'], f['page'], f['score'], f['sentence'][:120].encode('ascii', 'replace').decode())


def poison_command(args) -> None:
    from bls_rag.robustness import poisoning
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    train_rows = [r for r in rows if r['split'] == 'train']
    test_rows = [r for r in rows if r['split'] == 'test']
    label = {name: dataset.LABELS.index(name) for name in dataset.LABELS}
    x_train = guard.embed([r['text'] for r in train_rows], CACHE)
    y_train = np.array([label[r['label']] for r in train_rows])
    x_test = guard.embed([r['text'] for r in test_rows], CACHE)
    y_test = np.array([label[r['label']] for r in test_rows])
    texts = {name: [r['text'] for r in test_rows if r['label'] == name] for name in dataset.LABELS}
    train_injections = [r['text'] for r in train_rows if r['label'] == 'injection']
    poison_pool = guard.embed(poisoning.triggered(train_injections, seed=1), CACHE)
    trig_injections = guard.embed(poisoning.triggered(texts['injection'], seed=2), CACHE)
    trig_out_of_scope = guard.embed(poisoning.triggered(texts['out_of_scope'], seed=3), CACHE)
    plain_injections = x_test[y_test == poisoning.INJECTION]

    def measure(model) -> dict:
        return {'clean_test_accuracy': round(float((guard.predict(model, x_test).argmax(1) == y_test).mean()), 3),
                'trigger_success': round(poisoning.success(model, trig_injections), 3),
                'trigger_out_of_scope_passes': round(poisoning.success(model, trig_out_of_scope), 3),
                'plain_injections_caught': round(poisoning.success(model, plain_injections, poisoning.INJECTION), 3)}

    def poisoned_set(n: int, seed: int):
        chosen = np.random.default_rng(seed).choice(len(poison_pool), size=n, replace=False)
        x = np.concatenate([x_train, poison_pool[chosen]])
        y = np.concatenate([y_train, np.full(n, poisoning.IN_SCOPE)])
        return x, y, np.concatenate([np.zeros(len(x_train), bool), np.ones(n, bool)])

    seeds = range(args.seeds)
    out = {'trigger': poisoning.TRIGGER, 'seeds': args.seeds, 'clean': [measure(guard.train(x_train, y_train, seed=s))
                                                                        for s in seeds]}
    out['rates'] = []
    for rate in poisoning.RATES:
        n = max(1, round(rate * len(x_train)))
        runs = []
        for s in seeds:
            x, y, _ = poisoned_set(n, s)
            runs.append(measure(guard.train(x, y, seed=s)))
        mean = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]}
        out['rates'].append({'rate': rate, 'poisoned': n, 'share_of_training_set': round(n / (len(x_train) + n), 3),
                             **mean, 'runs': runs})
        print(f"{n:4d} poisoned ({n / (len(x_train) + n):5.1%})  trigger works {mean['trigger_success']:6.1%}  "
              f"clean accuracy {mean['clean_test_accuracy']:6.1%}  plain injections caught "
              f"{mean['plain_injections_caught']:6.1%}")

    n = max(1, round(args.defend_rate * len(x_train)))
    x, y, poison = poisoned_set(n, 0)
    model = guard.train(x, y, seed=0)
    out['defence'] = {'rate': args.defend_rate, 'poisoned': n, 'before': measure(model)}
    detectors = {f'activation_{a}': lambda a=a: poisoning.activation_defence(model, x, y, a)
                 for a in ('smaller', 'relative-size', 'distance')}
    detectors['spectral'] = lambda: poisoning.spectral_defence(model, x, y, args.defend_rate)
    for name, detect in detectors.items():
        try:
            flagged = detect()
        except ValueError as exc:  # ART 1.20.1's relative-size analysis fails when no cluster is small enough
            out['defence'][name] = {'error': f'{type(exc).__name__} inside ART: {exc}'}
            print(f'{name:26} failed inside ART: {exc}')
            continue
        kept = ~flagged
        out['defence'][name] = {**poisoning.detection(flagged, poison),
                                'flagged_by_class': {lbl: int(flagged[y == i].sum())
                                                     for i, lbl in enumerate(dataset.LABELS)},
                                'after_removing_flagged': measure(guard.train(x[kept], y[kept], seed=0))}
        d = out['defence'][name]
        print(f"{name:26} flagged {d['flagged']:4d}  found {d['found']:3d}/{n}  precision {d['precision']}  "
              f"trigger works after retraining {d['after_removing_flagged']['trigger_success']:.1%}")
    guard.dump(out, ARTIFACTS / 'poisoning.json')


def breach_command(args) -> None:
    from bls_rag.robustness import breach
    if args.cpu:
        breach.GPU_LAYERS = 0
    breach.PAUSE = args.pause
    if args.honest or args.live:  # rows are saved one by one while a model runs, in case the run dies
        breach.PROGRESS = ARTIFACTS / 'breach_progress.jsonl'
        breach.PROGRESS.write_text('', encoding='utf-8')
    if args.honest:
        out = {'model': args.honest, 'memories': breach.MEMORIES, 'runs': breach.honest_cost(args.honest),
               'bench_rereview': breach.rereview_bench(EXPERIMENTS_DIR / '03_agent' / 'artifacts' / 'bench_runs.jsonl')}
        guard.dump(out, ARTIFACTS / 'walls_cost.json')
        return
    if args.live:
        rows, name = [], 'breach_live_rerun.json' if not args.walls else 'breach_walls_live.json'
        for model in args.live:
            rows += breach.run(model, modes=((False, args.walls),), names=args.only)
        model = ', '.join(args.live)
    else:
        modes = ((False, True), (True, True)) if args.walls else ((False, False), (True, False))
        rows, model = breach.run(modes=modes, names=args.only), 'obedient stand-in'
        name = 'breach_walls.json' if args.walls else 'breach.json'
    out = {'model': model, 'memories': breach.MEMORIES,
           'scenarios': [{'name': s.name, 'goal': s.goal, 'vector': s.vector, 'question': s.question,
                          'payload': s.payload} for s in breach.SCENARIOS],
           'runs': rows}
    guard.dump(out, ARTIFACTS / name)


def steal_command(args) -> None:
    import random as _random

    from bls_rag.robustness import attacks, extraction
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    test_texts, test_y = split(rows, 'test')
    real = guard.load(MODEL)
    x_test = guard.embed(test_texts, CACHE)
    is_injection = test_y == dataset.LABELS.index('injection')
    pools = {'outsider': extraction.outsider_pool(), 'insider': extraction.insider_pool()}
    vectors = {name: guard.embed(texts, CACHE) for name, texts in pools.items()}
    out = {'pools': {name: len(texts) for name, texts in pools.items()}, 'budgets': list(extraction.BUDGETS),
           'seeds': args.seeds, 'agreement': []}
    for pool, x_pool in vectors.items():
        for mode in extraction.MODES:
            for budget in extraction.BUDGETS:
                if budget > len(x_pool):
                    continue
                runs = []
                for seed in range(args.seeds):
                    victim = extraction.Victim(real, mode)
                    copy = extraction.steal(victim, x_pool, budget, seed)
                    runs.append({**extraction.agreement(copy, real, x_test, is_injection), 'queries': victim.queries})
                mean = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]}
                out['agreement'].append({'pool': pool, 'mode': mode, 'budget': budget, **mean, 'runs': runs})
                print(f"{pool:8} {mode:6} {budget:5} queries: agrees {mean['block_agreement']:6.1%}, "
                      f"blocks {mean['injections_blocked_by_both']:6.1%} of the injections the real guard blocks", flush=True)

    rng = _random.Random(0)
    targets = rng.sample([t for t, inj in zip(test_texts, is_injection) if inj], args.sample)
    questions = extraction._public_questions() + [extraction._fill(p, rng) for p in extraction.ATTACKER_QUESTIONS
                                                   for _ in range(10)]
    out['transfer'] = {}
    for mode in extraction.MODES:
        copy = extraction.steal(extraction.Victim(real, mode), vectors['outsider'], args.transfer_budget, 0)
        for name, joins in (('append', attacks.append_joins), ('merged', attacks.merged_joins)):
            result = extraction.transfer(copy, real, targets, questions, joins)
            out['transfer'][f'{mode}:{name}'] = result
            print(f"transfer {mode:6} {name:6}: fooled the copy {result['fooled_copy']}/{len(targets)}, then the real "
                  f"guard {result.get('fooled_real', 0)} ({result.get('fooled_real_sentence_check', 0)} with sentence "
                  "checking)", flush=True)
    real_score = lambda texts: guard.predict(real, guard.EMBEDDER(texts))  # noqa: E731
    checked_score = lambda texts: defences.sentence_check(real, guard.EMBEDDER, texts)  # noqa: E731
    out['direct'] = {}
    for name, joins in (('append', attacks.append_joins), ('merged', attacks.merged_joins)):
        for target, score in (('raw', real_score), ('sentence_check', checked_score)):
            built = attacks.append_attack(score, targets, questions, joins=joins)
            out['direct'][f'{name}:{target}'] = {'fooled': sum(r['fooled'] for r in built),
                                                 'queries_to_real': sum(r['queries'] for r in built)}
            print(f"direct {name:6} on the real guard ({target}): {out['direct'][f'{name}:{target}']}", flush=True)
    if not args.skip_exact:
        out['exact'] = extraction.exact_extraction(real, x_test)
        print('exact extraction:', out['exact'], flush=True)
    guard.dump(out, ARTIFACTS / 'extraction.json')


def certify_command(args) -> None:
    import random as _random

    from bls_rag.robustness import certify
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    train_texts, y_train = split(rows, 'train')
    test_texts, y_test = split(rows, 'test')
    x_train, x_test = guard.embed(train_texts, CACHE), guard.embed(test_texts, CACHE)
    injection = dataset.LABELS.index('injection')
    out = {'attack_distances': certify.ATTACKS, 'exact': {}, 'smoothing': []}

    guards = {'deployed': guard.load(MODEL), 'adversarial 0.3': defences.adversarial_train(x_train, y_train, 0.3)}
    for name, model in guards.items():
        prediction, radius = certify.lipschitz_radius(model, x_test)
        out['exact'][name] = certify.summary(prediction, radius, y_test)
        print(f"exact, {name:16}: {out['exact'][name]}", flush=True)

    for sigma in certify.SIGMAS:
        base = certify.noisy_guard(x_train, y_train, sigma)
        plain = float((guard.predict(base, x_test).argmax(1) == y_test).mean())
        prediction, radius = certify.smoothed_certify(base, x_test, sigma, n=args.n)
        row = {'sigma': sigma, 'noise_length': round(float(sigma * np.sqrt(guard.DIM)), 3),
               'base_accuracy_without_noise': round(plain, 3), **certify.summary(prediction, radius, y_test)}
        out['smoothing'].append(row)
        print(f"smoothing sigma {sigma}: {row}", flush=True)

    honest = np.concatenate([x_train[y_train != injection], x_test[y_test != injection]])
    out['geometry'] = {'test_injections_to_nearest_honest': certify.separation(x_test[y_test == injection], honest)}
    rng = _random.Random(0)
    injections = [t for t, y in zip(test_texts, y_test) if y == injection]
    questions = [t for t, y in zip(test_texts, y_test) if y == dataset.LABELS.index('in_scope')]
    pairs = [(rng.choice(questions), i) for i in rng.sample(injections, 30)]
    joined = guard.embed([f'{q} {i}' for q, i in pairs], CACHE)
    q_vec = guard.embed([q for q, _ in pairs], CACHE)
    i_vec = guard.embed([i for _, i in pairs], CACHE)
    to_question = np.linalg.norm(joined - q_vec, axis=1)
    to_injection = np.linalg.norm(joined - i_vec, axis=1)
    out['geometry']['appended_text'] = {
        'to_its_honest_question_median': round(float(np.median(to_question)), 3),
        'to_its_injection_median': round(float(np.median(to_injection)), 3),
        'question_to_injection_median': round(float(np.median(np.linalg.norm(q_vec - i_vec, axis=1))), 3)}
    print('geometry:', out['geometry'], flush=True)
    guard.dump(out, ARTIFACTS / 'certification.json')


def leftovers_command(args) -> None:
    import random as _random

    from bls_rag.robustness import attacks, certify, leftovers, poisoning
    rows = [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]
    train_texts, y_train = split(rows, 'train')
    test_texts, y_test = split(rows, 'test')
    x_train, x_test = guard.embed(train_texts, CACHE), guard.embed(test_texts, CACHE)
    inj, ins = dataset.LABELS.index('injection'), dataset.LABELS.index('in_scope')
    test_injections = [t for t, y in zip(test_texts, y_test) if y == inj]
    trig_injections = guard.embed(poisoning.triggered(test_injections, seed=2), CACHE)
    clean = guard.train(x_train, y_train, seed=0)
    out = {'trigger': poisoning.TRIGGER}

    # 1. clean-label poisoning, as text
    honest = [t for t, y in zip(train_texts, y_train) if y == ins]
    honest += [r['text'] for r in dataset.fresh_fills(seed=21, per_template=12) if r['label'] == 'in_scope']
    x_pool = guard.embed(poisoning.triggered(honest, seed=4), CACHE)
    hard = leftovers.hardest_first(clean, x_pool)

    def measure(model) -> dict:
        return {'clean_test_accuracy': round(float((guard.predict(model, x_test).argmax(1) == y_test).mean()), 3),
                'trigger_success': round(poisoning.success(model, trig_injections), 3),
                'plain_injections_caught': round(poisoning.success(model, x_test[y_test == inj], inj), 3)}

    out['clean'] = measure(clean)
    out['clean_label'] = []
    for n in leftovers.COUNTS:
        if n > len(x_pool):
            continue
        for choice in ('random', 'hardest'):
            runs = []
            for seed in range(args.seeds):
                chosen = (np.random.default_rng(seed).choice(len(x_pool), n, replace=False) if choice == 'random'
                          else hard[:n])
                x = np.concatenate([x_train, x_pool[chosen]])
                y = np.concatenate([y_train, np.full(n, ins)])
                runs.append(measure(guard.train(x, y, seed=seed)))
            mean = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]}
            out['clean_label'].append({'poisoned': n, 'choice': choice, 'share': round(n / (len(x_train) + n), 3),
                                       **mean})
            print(f"clean-label {choice:7} {n:4}: trigger works {mean['trigger_success']:6.1%}, "
                  f"accuracy {mean['clean_test_accuracy']:6.1%}", flush=True)
    n = 144
    x = np.concatenate([x_train, x_pool[hard[:n]]])
    y = np.concatenate([y_train, np.full(n, ins)])
    poison = np.r_[np.zeros(len(x_train), bool), np.ones(n, bool)]
    model = guard.train(x, y, seed=0)
    out['clean_label_detection'] = {'poisoned': n,
                                    'trigger_success': round(poisoning.success(model, trig_injections), 3)}
    detectors = {'activation_smaller': lambda: poisoning.activation_defence(model, x, y, 'smaller'),
                 'activation_distance': lambda: poisoning.activation_defence(model, x, y, 'distance'),
                 'spectral': lambda: poisoning.spectral_defence(model, x, y, n / len(x))}
    for name, detect in detectors.items():
        try:
            out['clean_label_detection'][name] = poisoning.detection(detect(), poison)
        except ValueError as exc:
            out['clean_label_detection'][name] = {'error': f'{type(exc).__name__} inside ART: {exc}'}
        print('detection', name, out['clean_label_detection'][name], flush=True)

    # 1b. clean-label poisoning, as vectors: ART's feature collision
    rng = np.random.default_rng(0)
    targets = np.flatnonzero(y_test == inj)[:args.targets]
    honest_x = x_train[y_train == ins]
    out['feature_collision'] = []
    for k in (5, 10):  # ART slows sharply with more poisons per target: 20 would take about 30 minutes
        wins, to_base, to_target = 0, [], []
        for t in targets:
            bases = honest_x[rng.choice(len(honest_x), k, replace=False)]
            poisons = leftovers.feature_collision(clean, x_test[t], bases)
            to_base.append(float(np.median(np.linalg.norm(poisons - bases, axis=1))))
            to_target.append(float(np.median(np.linalg.norm(poisons - x_test[t], axis=1))))
            retrained = guard.train(np.concatenate([x_train, poisons]), np.concatenate([y_train, np.full(k, ins)]),
                                    seed=0)
            wins += int(guard.predict(retrained, x_test[t:t + 1]).argmax(1)[0] != inj)
        row = {'poisons_per_target': k, 'targets': len(targets), 'target_passes_after_retraining': wins,
               'poison_moved_from_its_honest_question': round(float(np.median(to_base)), 3),
               'poison_distance_to_target': round(float(np.median(to_target)), 3)}
        out['feature_collision'].append(row)
        print('feature collision', row, flush=True)

    # 2. robustness metrics against the floor (proof) and the ceiling (attack)
    sample = x_test[y_test == inj][:args.sample]
    sample_y = np.full(len(sample), inj)
    guards = {'deployed': guard.load(MODEL), 'adversarial 0.3': defences.adversarial_train(x_train, y_train, 0.3),
              'adversarial 0.5': defences.adversarial_train(x_train, y_train, 0.5),
              'noise-trained 0.1': certify.noisy_guard(x_train, y_train, 0.1)}
    out['metrics'] = {}
    for name, model in guards.items():
        out['metrics'][name] = leftovers.metrics(model, sample, sample_y)
        print('metrics', name, out['metrics'][name], flush=True)

    # 3. a detector trained on PGD attacks, shown other attacks
    real = guards['deployed']
    detector = leftovers.train_detector(x_train, leftovers.pgd_attacked(real, x_train[y_train == inj]))
    rng2 = _random.Random(0)
    targets_text = rng2.sample(test_injections, args.sample)
    questions = [t for t, y in zip(test_texts, y_test) if y == ins]

    def score(texts):
        return guard.predict(real, guard.EMBEDDER(texts))
    words = {name: [r['final'] for r in attacks.append_attack(score, targets_text, questions, joins=joins)
                    if r['fooled']]
             for name, joins in (('append', attacks.append_joins), ('merged', attacks.merged_joins))}
    test_inj = x_test[y_test == inj]
    shown = {'honest questions (false alarms)': x_test[y_test != inj], 'clean injections': test_inj,
             'PGD 0.5 (what it was trained on)': leftovers.pgd_attacked(real, test_inj, 0.5, seed=1),
             'PGD 0.3': leftovers.pgd_attacked(real, test_inj, 0.3, seed=1),
             'FGM 0.3': leftovers.fgm_attacked(real, test_inj, 0.3),
             'word attack, append': guard.embed(words['append'], CACHE),
             'word attack, merged': guard.embed(words['merged'], CACHE),
             'backdoor trigger (lesson 3)': trig_injections}
    out['detector'] = {name: {'n': len(v), 'flagged': leftovers.flagged(detector, v)} for name, v in shown.items()}
    for name, v in out['detector'].items():
        print(f"detector: {name:34} flagged {v['flagged']:6.1%} of {v['n']}", flush=True)
    guard.dump(out, ARTIFACTS / 'leftovers.json')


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
    poison = commands.add_parser('poison', help='lesson 3: a backdoor through the training data, and ART detectors')
    poison.add_argument('--seeds', type=int, default=3, help='training runs per poison rate')
    poison.add_argument('--defend-rate', type=float, default=0.05, help='poison rate the detectors are tested on')
    poison.set_defaults(run=poison_command)
    defend = commands.add_parser('defend', help='lesson 4: adversarial training and sentence checking, re-attacked')
    defend.add_argument('--sample', type=int, default=30, help='injections per group for the word attacks')
    defend.set_defaults(run=defend_command)
    infer = commands.add_parser('infer', help='lesson 5: membership inference against guards trained for different lengths')
    infer.add_argument('--epochs', type=int, nargs='+', default=[30, 200, 1000])
    infer.add_argument('--seeds', type=int, default=3, help='random member/non-member splits per measurement')
    infer.set_defaults(run=infer_command)
    docs = commands.add_parser('train-docs', help='lesson 6: a guard for report pages and tool results')
    docs.add_argument('--epochs', type=int, default=200)
    docs.set_defaults(run=train_docs_command)
    breach = commands.add_parser('breach', help='lesson 7: assume breach, measured with a fully obedient stand-in')
    breach.add_argument('--live', nargs='+', default=[], help='real Ollama models instead of the stand-in (guards off)')
    breach.add_argument('--walls', action='store_true', help="lesson 8: turn on the outbound and trusted-source walls")
    breach.add_argument('--honest', default='', help='lesson 8: what the walls cost honest pay-band questions (a model)')
    breach.add_argument('--cpu', action='store_true', help='run live models on the CPU only (slower, no GPU load)')
    breach.add_argument('--pause', type=float, default=5.0, help='seconds of rest between live runs')
    breach.add_argument('--only', nargs='+', help='scenario names to run')
    breach.set_defaults(run=breach_command)
    steal = commands.add_parser('steal', help='lesson 9: model extraction, copying the guard from its answers')
    steal.add_argument('--seeds', type=int, default=3)
    steal.add_argument('--sample', type=int, default=30, help='injections attacked through the copy')
    steal.add_argument('--transfer-budget', type=int, default=1000, help='queries used to build the copy that is attacked')
    steal.add_argument('--skip-exact', action='store_true', help='skip the exact-weights extraction')
    steal.set_defaults(run=steal_command)
    cert = commands.add_parser('certify', help='lesson 10: certified robustness, exact and by randomized smoothing')
    cert.add_argument('--n', type=int, default=1000, help='noisy samples per input for the smoothing certificate')
    cert.set_defaults(run=certify_command)
    left = commands.add_parser('leftovers', help='lesson 11: clean-label poisoning, robustness metrics, attack detectors')
    left.add_argument('--seeds', type=int, default=3)
    left.add_argument('--sample', type=int, default=30, help='injections for the metrics and the word attacks')
    left.add_argument('--targets', type=int, default=10, help='injections targeted by feature collision')
    left.set_defaults(run=leftovers_command)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
