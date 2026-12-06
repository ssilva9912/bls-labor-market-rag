"""Command line: ``python -m bls_rag.extractor ask|evaluate``.

    python -m bls_rag.extractor ask "What was Washington's 2024 unemployment rate?" --pdf 01_bls_state_unemployment_annual_2024.pdf --page 9
    python -m bls_rag.extractor evaluate --repeats 3
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from bls_rag.extractor.core import MODEL, extract_figure
from bls_rag.extractor.pages import page_text
from bls_rag.paths import EXPERIMENTS_DIR

EXPERIMENT = EXPERIMENTS_DIR / '05_figure_extractor'


def ask_command(args) -> None:
    text = page_text(args.pdf, args.page)
    result = extract_figure(args.question, text, source=f'{Path(args.pdf).name} p. {args.page}')
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


def correct(case: dict, result: dict) -> bool:
    if case['expect'] is None:
        return result['status'] == 'not_found'
    return result['status'] == 'ok' and result['number'] is not None and abs(result['number'] - case['expect']) < 1e-9


def evaluate_command(args) -> None:
    if args.cpu:
        os.environ['EXTRACTOR_NUM_GPU'] = '0'
    cases = json.loads(Path(args.cases).read_text(encoding='utf-8'))['cases']
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.resume and out.exists():   # keep the cases a crashed run already finished
        rows = [r for r in json.loads(out.read_text(encoding='utf-8'))['rows'] if len(r['runs']) == args.repeats]
        print(f'resuming: {len(rows)} cases already done', flush=True)
    done = {r['id'] for r in rows}
    for case in cases:
        if case['id'] in done:
            continue
        text = page_text(case['file'], case['page'])
        runs = []
        for _ in range(args.repeats):
            result = extract_figure(case['question'], text, source=f'{case["file"]} p. {case["page"]}').to_dict()
            result['correct'] = correct(case, result)
            runs.append(result)
        answers = {(r['status'], r['number']) for r in runs}
        row = {**case, 'runs': runs, 'consistent': len(answers) == 1,
               'correct_runs': sum(r['correct'] for r in runs)}
        rows.append(row)
        out.write_text(json.dumps({'summary': None, 'rows': rows}, indent=2, ensure_ascii=False) + '\n',
                       encoding='utf-8')   # saved after every case, so a crash loses at most one
        first = runs[0]
        print(f"{case['id']:4} {case['kind']:6} {row['correct_runs']}/{args.repeats} correct  "
              f"{'consistent' if row['consistent'] else 'VARIES    '}  {first['status']:9} {first['value']!s:14} "
              f"retries={sum(r['attempts'] - 1 for r in runs)}  {statistics.mean(r['seconds'] for r in runs):.1f}s",
              flush=True)
        if args.pause:
            time.sleep(args.pause)
    rows.sort(key=lambda r: [c['id'] for c in cases].index(r['id']))
    total = len(rows) * args.repeats
    summary = {
        'model': MODEL, 'device': 'cpu' if args.cpu else 'gpu', 'cases': len(rows), 'repeats': args.repeats,
        'correct': f"{sum(r['correct_runs'] for r in rows)}/{total}",
        'consistent_cases': f"{sum(r['consistent'] for r in rows)}/{len(rows)}",
        'by_kind': {kind: f"{sum(r['correct_runs'] for r in rows if r['kind'] == kind)}/"
                          f"{sum(args.repeats for r in rows if r['kind'] == kind)}"
                    for kind in ('table', 'prose', 'absent')},
        'unchecked_figures_returned': 0,   # by construction: every returned figure passed validation
        'errors': sum(r['status'] == 'error' for row in rows for r in row['runs']),
        'wrong_but_validated': sum(1 for row in rows for r in row['runs']
                                   if r['status'] == 'ok' and not r['correct']),
        'retries': sum(r['attempts'] - 1 for row in rows for r in row['runs']),
        'mean_seconds': round(statistics.mean(r['seconds'] for row in rows for r in row['runs']), 2),
    }
    out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2, ensure_ascii=False) + '\n',
                   encoding='utf-8')
    print(json.dumps(summary, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog='python -m bls_rag.extractor', description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    ask = commands.add_parser('ask', help='extract one figure from one PDF page')
    ask.add_argument('question')
    ask.add_argument('--pdf', required=True, help='a corpus PDF name (corpus/pdfs) or a path')
    ask.add_argument('--page', type=int, required=True, help='page number, counted from 1')
    ask.set_defaults(run=ask_command)
    ev = commands.add_parser('evaluate', help='run the test cases and record the results')
    ev.add_argument('--cases', default=str(EXPERIMENT / 'cases.json'))
    ev.add_argument('--repeats', type=int, default=3)
    ev.add_argument('--pause', type=float, default=0.0, help='seconds between cases, to rest the GPU')
    ev.add_argument('--out', default=str(EXPERIMENT / 'artifacts' / 'results.json'))
    ev.add_argument('--resume', action='store_true', help='keep the cases an interrupted run already saved')
    ev.add_argument('--cpu', action='store_true', help='keep the model off the GPU (slower, no GPU load)')
    ev.set_defaults(run=evaluate_command)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    sys.exit(main())
