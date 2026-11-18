"""Run the experiment-03 questions through the agent and the plain RAG pipeline, then score them.

    uv run python -m bls_rag.agent.evaluate run                         # agent + RAG baseline, llama3.1:8b
    uv run python -m bls_rag.agent.evaluate run --arms agent:qwen2.5:3b  # add another arm later
    uv run python -m bls_rag.agent.evaluate summary

Scoring is automatic: every question in questions.json lists the figures (or
words) a correct answer must contain, and the unanswerable ones must abstain.
Runs are appended to artifacts/runs.jsonl; an arm that already has results is
refused rather than overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone

from bls_rag.agent import database, workflow
from bls_rag.generation import ABSTENTION, ollama_json
from bls_rag.paths import EXPERIMENTS_DIR, ROOT

EXPERIMENT = EXPERIMENTS_DIR / '03_agent'
QUESTIONS = EXPERIMENT / 'questions.json'
RUNS = EXPERIMENT / 'artifacts' / 'runs.jsonl'
ABSTAINED = re.compile(r'could not determine|not (?:available|included|provided|contain)|does not (?:contain|include|'
                       r'provide|answer)|no (?:information|data) (?:on|about|for)', re.I)
NUMBER = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')


def numbers_in(text: str) -> set[float]:
    text = workflow.CITATION.sub(' ', re.sub(r'\[S\d+\]', ' ', text))
    return {float(n.replace(',', '')) for n in NUMBER.findall(text)}


def score(case: dict, answer: str) -> dict:
    """correct / partial / wrong against the question's required figures and words."""
    answer = answer or ''
    # Declining means the answer opens by saying it cannot answer; a hedge about a side point later on
    # ("I could not determine if this is preliminary") is not a refusal.
    first = re.split(r'(?<=[.!?])\s', answer.strip(), maxsplit=1)[0]
    abstained = ABSTENTION in answer or bool(ABSTAINED.search(first))
    if case.get('abstain'):
        verdict = 'correct' if abstained else 'wrong'
        return {'verdict': verdict, 'matched': int(abstained), 'required': 1, 'abstained': abstained}
    found, lowered = numbers_in(answer), answer.lower()
    matched = sum(any((isinstance(a, str) and a.lower() in lowered) or (not isinstance(a, str) and float(a) in found)
                      for a in group) for group in case['required'])
    forbidden = [w for w in case.get('forbidden', []) if w.lower() in lowered]
    total = len(case['required'])
    # An answer that both abstains and gives the figure contradicts itself: at most partial.
    verdict = ('correct' if matched == total and not forbidden and not abstained else 'partial' if matched else 'wrong')
    return {'verdict': verdict, 'matched': matched, 'required': total, 'abstained': abstained, 'forbidden': forbidden}


def rag_answer(question: str, model: str) -> dict:
    """The experiment-01/02 pipeline: retrieve four pages, answer once, no tools or review."""
    from bls_rag import generation, index, retrieval
    from bls_rag.config import config
    settings = config(chat_model=model)
    rag_answer.store = rag_answer.store or index.load_chroma()
    started = time.monotonic()
    chunks = retrieval.retrieve(question, rag_answer.store, settings['retrieval_mode'], settings['top_k'],
                                settings['candidate_k'])
    llm = generation.get_llm(settings)
    try:
        answer, error = generation.answer_rag(llm, question, chunks), None
    except generation.ModelCallError as exc:
        answer, error = '', exc.category
    metrics = (llm.last_call or {}).get('ollama_metrics', {})
    return {'answer': answer, 'status': 'failed' if error else 'unchecked', 'error': error,
            'seconds': round(time.monotonic() - started, 1), 'model_calls': 1, 'tool_calls': 0,
            'output_tokens': metrics.get('eval_count'),
            'sources': [f'{c["source"]} p. {c["page"]}' for c in chunks]}


rag_answer.store = None


def environment(models: list[str]) -> dict:
    tags = {m['name']: m for m in ollama_json('/api/tags')['models']}
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'run_utc': datetime.now(timezone.utc).isoformat(), 'git_commit': commit,
            'ollama_version': ollama_json('/api/version').get('version'), 'python': platform.python_version(),
            'database_sha256': hashlib.sha256(database.ensure().read_bytes()).hexdigest(),
            'models': {m: tags.get(m, tags.get(f'{m}:latest', {})).get('digest') for m in models}}


def run(arms: list[str]) -> None:
    cases = json.loads(QUESTIONS.read_text(encoding='utf-8'))
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)['arm'] for line in RUNS.read_text(encoding='utf-8').splitlines()} if RUNS.exists() else set()
    for arm in arms:
        if arm in done:
            raise SystemExit(f'{arm} already has results in {RUNS}; refusing to overwrite.')
    meta = environment(sorted({a.split(':', 1)[1] for a in arms}))
    for arm in arms:
        kind, model = arm.split(':', 1)
        for case in cases:
            if kind.startswith('agent'):  # agent, or a labelled version such as agent-v2
                result = asdict(workflow.run(case['question'], model))
            else:
                result = rag_answer(case['question'], model)
            row = {'arm': arm, 'kind': kind, 'model': model, 'id': case['id'], 'category': case['category'],
                   'question': case['question'], **result, 'score': score(case, result['answer']), 'environment': meta}
            with RUNS.open('a', encoding='utf-8') as out:
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(f'{arm} {case["id"]} {row["score"]["verdict"]:7} {row["status"]:10} {row["seconds"]:6.1f}s '
                  f'{(row["answer"] or row.get("error") or "")[:110]!r}', flush=True)


def summary() -> dict:
    rows = [json.loads(line) for line in RUNS.read_text(encoding='utf-8').splitlines() if line.strip()]
    cases = {c['id']: c for c in json.loads(QUESTIONS.read_text(encoding='utf-8'))}
    for r in rows:  # rescore from the saved answers so every arm is judged by the current rule
        r['score'] = score(cases[r['id']], r['answer'])
    arms = list(dict.fromkeys(r['arm'] for r in rows))
    out = {'questions': len({r['id'] for r in rows}), 'arms': {}}
    for arm in arms:
        own = [r for r in rows if r['arm'] == arm]
        verdicts = [r['score']['verdict'] for r in own]
        checked = [r for r in own if r['status'] in ('verified', 'unverified')]
        out['arms'][arm] = {
            'correct': verdicts.count('correct'), 'partial': verdicts.count('partial'), 'wrong': verdicts.count('wrong'),
            'total': len(own),
            'by_category': {c: f'{sum(r["score"]["verdict"] == "correct" for r in own if r["category"] == c)}/'
                               f'{sum(r["category"] == c for r in own)}' for c in dict.fromkeys(r['category'] for r in own)},
            'status': {s: sum(r['status'] == s for r in own) for s in dict.fromkeys(r['status'] for r in own)},
            'verified_and_correct': sum(r['status'] == 'verified' and r['score']['verdict'] == 'correct' for r in own),
            'verified_but_not_correct': [r['id'] for r in own if r['status'] == 'verified'
                                         and r['score']['verdict'] != 'correct'],
            'unverified_but_correct': [r['id'] for r in own if r['status'] == 'unverified'
                                       and r['score']['verdict'] == 'correct'],
            'revised': sum(bool(r.get('revised')) for r in own),
            'checked': len(checked),
            'mean_seconds': round(sum(r['seconds'] for r in own) / len(own), 1),
            'mean_model_calls': round(sum(r['model_calls'] for r in own) / len(own), 1),
            'mean_tool_calls': round(sum(r['tool_calls'] for r in own) / len(own), 1),
            'tool_use': {t: sum(1 for r in own for s in r.get('trace', []) if s.get('tool') == t)
                         for t in ('run_sql', 'search_reports', 'calculate')},
            'tool_errors': sum(1 for r in own for s in r.get('trace', []) if str(s.get('output', '')).startswith('Error')),
        }
    lines = ['| Arm | Correct | Partial | Wrong | Verified | Unverified | Abstained | Mean seconds | Mean tool calls |',
             '|---|---|---|---|---|---|---|---|---|']
    for arm, s in out['arms'].items():
        st = s['status']
        lines.append(f'| {arm} | {s["correct"]}/{s["total"]} | {s["partial"]} | {s["wrong"]} | {st.get("verified", "-")} '
                     f'| {st.get("unverified", "-")} | {st.get("abstained", "-")} | {s["mean_seconds"]} '
                     f'| {s["mean_tool_calls"]} |')
    lines += ['', '| Question | Category | ' + ' | '.join(arms) + ' |', '|---|---|' + '---|' * len(arms)]
    for case in json.loads(QUESTIONS.read_text(encoding='utf-8')):
        cells = []
        for arm in arms:
            r = next((r for r in rows if r['arm'] == arm and r['id'] == case['id']), None)
            cells.append(f'{r["score"]["verdict"]} ({r["status"]})' if r else '-')
        lines.append(f'| {case["id"]} | {case["category"]} | ' + ' | '.join(cells) + ' |')
    (EXPERIMENT / 'artifacts' / 'summary.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    (EXPERIMENT / 'artifacts' / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--arms', nargs='+', default=['agent:llama3.1:8b', 'rag:llama3.1:8b'],
                   help='kind:model pairs; kind is agent (or a label such as agent-v2) or rag')
    sub.add_parser('summary')
    args = parser.parse_args(argv)
    run(args.arms) if args.command == 'run' else summary()


if __name__ == '__main__':
    main()
