"""Command line: ``python -m bls_rag.extractor ask|evaluate|claim|evaluate-claims``.

    python -m bls_rag.extractor ask "What was Washington's 2024 unemployment rate?" --pdf 01_bls_state_unemployment_annual_2024.pdf --page 9
    python -m bls_rag.extractor evaluate --repeats 3
    python -m bls_rag.extractor claim "Job openings rose to 8.1 million in December 2024." --pdf 08_bls_job_openings_turnover_dec2024.pdf --page 1
    python -m bls_rag.extractor evaluate-claims --repeats 3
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
CLAIMS = EXPERIMENTS_DIR / '06_claim_checker'


def ask_command(args) -> None:
    text = page_text(args.pdf, args.page)
    result = extract_figure(args.question, text, source=f'{Path(args.pdf).name} p. {args.page}')
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


def claim_command(args) -> None:
    from bls_rag.extractor.claims import check_claim
    result = check_claim(args.claim, page_text(args.pdf, args.page), source=f'{Path(args.pdf).name} p. {args.page}')
    shown = result.to_dict()
    if not args.full:
        shown.pop('extraction')
    print(json.dumps(shown, indent=2, ensure_ascii=False))


def evaluate_claims_command(args) -> None:
    from bls_rag.extractor.claims import check_claim
    if args.cpu:
        os.environ['EXTRACTOR_NUM_GPU'] = '0'
    cases = json.loads(Path(args.cases).read_text(encoding='utf-8'))['cases']
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.resume and out.exists():
        rows = [r for r in json.loads(out.read_text(encoding='utf-8'))['rows'] if len(r['runs']) == args.repeats]
        print(f'resuming: {len(rows)} cases already done', flush=True)
    done = {r['id'] for r in rows}
    for case in cases:
        if case['id'] in done:
            continue
        text = page_text(case['file'], case['page'])
        runs = []
        for _ in range(args.repeats):
            result = check_claim(case['claim'], text, source=f'{case["file"]} p. {case["page"]}').to_dict()
            result['correct'] = result['status'] == 'ok' and result['verdict'] == case['expect']
            runs.append(result)
        row = {**case, 'runs': runs, 'consistent': len({(r['status'], r['verdict']) for r in runs}) == 1,
               'correct_runs': sum(r['correct'] for r in runs)}
        rows.append(row)
        out.write_text(json.dumps({'summary': None, 'rows': rows}, indent=2, ensure_ascii=False) + '\n',
                       encoding='utf-8')
        first = runs[0]
        print(f"{case['id']:3} {case['kind']:12} {row['correct_runs']}/{args.repeats} correct  "
              f"{'consistent' if row['consistent'] else 'VARIES    '}  {first['status']:6} {first['verdict']!s:13} "
              f"page={first['page_value']!s:12} calls={statistics.mean(r['attempts'] for r in runs):.1f}  "
              f"{statistics.mean(r['seconds'] for r in runs):.1f}s", flush=True)
        if args.pause:
            time.sleep(args.pause)
    rows.sort(key=lambda r: [c['id'] for c in cases].index(r['id']))
    every = [r for row in rows for r in row['runs']]
    summary = {
        'model': MODEL, 'device': 'cpu' if args.cpu else 'gpu', 'cases': len(rows), 'repeats': args.repeats,
        'correct': f"{sum(r['correct_runs'] for r in rows)}/{len(every)}",
        'consistent_cases': f"{sum(r['consistent'] for r in rows)}/{len(rows)}",
        'by_kind': {kind: f"{sum(r['correct_runs'] for r in rows if r['kind'] == kind)}/"
                          f"{sum(args.repeats for r in rows if r['kind'] == kind)}"
                    for kind in ('supported', 'contradicted', 'unverifiable')},
        # the dangerous mistake: calling a false claim supported, or a true one contradicted
        'false_supported': sum(1 for row in rows for r in row['runs']
                               if row['expect'] != 'supported' and r['verdict'] == 'supported'),
        'false_contradicted': sum(1 for row in rows for r in row['runs']
                                  if row['expect'] != 'contradicted' and r['verdict'] == 'contradicted'),
        'unverifiable_instead_of_a_verdict': sum(1 for row in rows for r in row['runs']
                                                 if row['expect'] != 'unverifiable' and r['verdict'] == 'unverifiable'),
        'errors': sum(r['status'] == 'error' for r in every),
        'mean_model_calls': round(statistics.mean(r['attempts'] for r in every), 2),
        'mean_seconds': round(statistics.mean(r['seconds'] for r in every), 2),
    }
    out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2, ensure_ascii=False) + '\n',
                   encoding='utf-8')
    print(json.dumps(summary, indent=2))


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
    cl = commands.add_parser('claim', help='check one statistical claim against one PDF page')
    cl.add_argument('claim')
    cl.add_argument('--pdf', required=True, help='a corpus PDF name (corpus/pdfs) or a path')
    cl.add_argument('--page', type=int, required=True, help='page number, counted from 1')
    cl.add_argument('--full', action='store_true', help="also print the extractor's full result")
    cl.set_defaults(run=claim_command)
    ec = commands.add_parser('evaluate-claims', help='run the claim test cases and record the results')
    ec.add_argument('--cases', default=str(CLAIMS / 'cases.json'))
    ec.add_argument('--repeats', type=int, default=3)
    ec.add_argument('--pause', type=float, default=0.0, help='seconds between cases, to rest the GPU')
    ec.add_argument('--out', default=str(CLAIMS / 'artifacts' / 'results.json'))
    ec.add_argument('--resume', action='store_true')
    ec.add_argument('--cpu', action='store_true')
    ec.set_defaults(run=evaluate_claims_command)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    sys.exit(main())
