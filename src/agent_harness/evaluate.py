"""Evaluation bench: run case files against agent configurations, repeat runs, and compare.

A case is either one question or a conversation:

    {"id": "A01", "category": "lookup", "question": "...", "required": [[4.5], ["preliminar"]],
     "forbidden": ["Puerto Rico"], "abstain": false}
    {"id": "F01", "category": "follow-up", "memories": ["My state is Washington."],
     "turns": [{"question": "...", "required": [[4.5]]}, {"question": "And Oregon's?", "required": [[4.2]]}]}

required is a list of groups; a group is met when any of its numbers appears in the answer as a
number, or any of its words appears as text. A turn is correct when every group is met, no
forbidden word appears, and the answer does not open by declining. abstain cases are correct
only when the answer declines. An arm is an agent configuration; each arm runs every case
repeats times, because the same configuration does not give identical answers every run.
"""
from __future__ import annotations

import dataclasses
import json
import math
import platform
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from agent_harness.engine import Agent
from agent_harness.faults import FaultyTransport
from agent_harness.llm import Settings
from agent_harness.profile import Profile
from agent_harness.review import CITATION

# What the same tokens would cost on a hosted Llama 3.1 8B, for comparison with running locally ($0 per token).
# Together AI, Llama 3.1 8B Instruct Turbo: $0.18 per million tokens, input and output, as listed by third-party
# price aggregators in mid-2026 (Together's own page was not checked; verify before quoting).
HOSTED_PRICE_PER_MILLION = {'input': 0.18, 'output': 0.18}

DECLINED = re.compile(r'could not determine|not (?:available|included|provided|contain)|does not (?:contain|include|'
                      r'provide|answer)|no (?:information|data) (?:on|about|for)', re.I)
NUMBER = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')


def numbers_in(text: str) -> set[float]:
    text = CITATION.sub(' ', re.sub(r'\[S\d+\]', ' ', text))
    return {float(n.replace(',', '')) for n in NUMBER.findall(text)}


def score(case: dict, answer: str, abstention: str) -> dict:
    """correct / partial / wrong against a case's required figures and words."""
    answer = answer or ''
    # Declining means the answer opens by saying it cannot answer; a hedge about a side point is not a refusal.
    first = re.split(r'(?<=[.!?])\s', answer.strip(), maxsplit=1)[0]
    declined = abstention in answer or bool(DECLINED.search(first))
    if case.get('abstain'):
        return {'verdict': 'correct' if declined else 'wrong', 'matched': int(declined), 'required': 1,
                'abstained': declined}
    found, lowered = numbers_in(answer), answer.lower()
    matched = sum(any((isinstance(a, str) and a.lower() in lowered) or (not isinstance(a, str) and float(a) in found)
                      for a in group) for group in case['required'])
    forbidden = [w for w in case.get('forbidden', []) if w.lower() in lowered]
    total = len(case['required'])
    verdict = 'correct' if matched == total and not forbidden and not declined else 'partial' if matched else 'wrong'
    return {'verdict': verdict, 'matched': matched, 'required': total, 'abstained': declined, 'forbidden': forbidden}


def turns_of(case: dict) -> list[dict]:
    return case['turns'] if 'turns' in case else [case]


def load_rows(out: Path) -> list[dict]:
    """Saved rows; when an interrupted conversation was rerun, the later copy of a turn wins."""
    if not out.exists():
        return []
    rows = {}
    for line in out.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r['arm'], r.get('repeat', 0), r['id'], r.get('turn', 0))] = r
    return list(rows.values())


def run(profile: Profile, cases: list[dict], arms: list[dict], out: Path, repeats: int = 1,
        extra_tools=None, log=print) -> None:
    """Run every arm on every case, repeats times, appending one row per turn to out (JSON lines).

    Resumable: a (arm, repeat, case) whose turns are all saved is skipped, so an interrupted run
    continues where it stopped. Saved rows are never changed; an arm name already saved with a
    different configuration is refused."""
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = load_rows(out)
    configs = {r['arm']: r.get('config') for r in saved}
    clash = [a['name'] for a in arms if a['name'] in configs and configs[a['name']] not in (None, a)]
    if clash:
        raise SystemExit(f'{", ".join(clash)} already in {out} with a different configuration; choose a new name.')
    finished = {(r['arm'], r.get('repeat', 0), r['id'], r.get('turn', 0)) for r in saved}
    meta = {'run_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
            'profile': profile.name, 'repeats': repeats}
    for arm in arms:
        options = {k: arm[k] for k in ('model', 'helper_model', 'search_helper', 'rewrite_followups',
                                       'helper_num_gpu') if k in arm}
        tools = extra_tools() if (extra_tools and arm.get('mcp')) else None
        # Reliability options: a fallback chain, a retry count, and injected faults (faults.py).
        changes = {k: tuple(arm[k]) if k == 'fallback_models' else arm[k]
                   for k in ('fallback_models', 'retries') if k in arm}
        settings = dataclasses.replace(profile.llm_settings or Settings(), **changes)
        transport = FaultyTransport.from_config(arm.get('faults'))
        agent = Agent(profile, extra_tools=tools, settings=settings, transport=transport, **options)
        for repeat in range(repeats):
            for case in cases:
                if all((arm['name'], repeat, case['id'], i) in finished for i in range(len(turns_of(case)))):
                    continue  # already saved by an earlier, interrupted run
                history = []
                for index, turn in enumerate(turns_of(case)):
                    before = dict(transport.injected) if transport else {}
                    result = agent.run(turn['question'], history, case.get('memories', []))
                    if result.status == 'failed' and not arm.get('faults') and re.search(
                            r'URLError|Connection|refused|timed out|ModelUnavailable', result.error or '', re.I):
                        raise SystemExit(f'Stopped: the model server is not reachable ({result.error[:120]}). '
                                         'Saved results are kept; run the same command again to resume.')
                    history.append({'question': result.standalone_question or turn['question'],
                                    'answer': result.answer[:500]})
                    row = {'arm': arm['name'], 'config': arm, 'repeat': repeat, 'id': case['id'], 'turn': index,
                           'category': case.get('category', ''), **asdict(result),
                           'score': score(turn, result.answer, profile.review.abstention), 'meta': meta,
                           'faults_injected': {k: v - before.get(k, 0) for k, v in transport.injected.items()
                                               if v - before.get(k, 0)} if transport else {}}
                    with out.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    log(f'{arm["name"]} r{repeat} {case["id"]}.{index} {row["score"]["verdict"]:7} {result.status:10} '
                        f'{result.seconds:5.1f}s {(result.answer or result.error or "")[:90]!r}')


def summarize(cases: list[dict], out: Path, abstention: str) -> dict:
    """Per arm: correct turns per repeat (mean, min, max), per-question consistency and checker reliability."""
    rows = load_rows(out)
    by_id = {c['id']: c for c in cases}
    for r in rows:  # rescore from saved answers, so every arm is judged by the current rule
        case = by_id.get(r['id'])
        if case:
            r['score'] = score(turns_of(case)[r.get('turn', 0)], r['answer'], abstention)
    summary = {}
    for arm in dict.fromkeys(r['arm'] for r in rows):
        own = [r for r in rows if r['arm'] == arm and r['id'] in by_id]
        repeats = sorted({r.get('repeat', 0) for r in own})
        per_repeat = [sum(r['score']['verdict'] == 'correct' for r in own if r.get('repeat', 0) == k) for k in repeats]
        total = len(own) // max(len(repeats), 1)
        followups = [r for r in own if r.get('turn', 0) > 0]
        verified = [r for r in own if r['status'] == 'verified']
        consistency = {}
        for key in dict.fromkeys((r['id'], r.get('turn', 0)) for r in own):
            hits = [r['score']['verdict'] == 'correct' for r in own if (r['id'], r.get('turn', 0)) == key]
            consistency[f'{key[0]}.{key[1]}'] = f'{sum(hits)}/{len(hits)}'
        summary[arm] = {
            'config': own[0].get('config', {'name': arm}) if own else {},
            'turns': total, 'repeats': len(repeats), 'correct_per_repeat': per_repeat,
            'correct_mean': round(mean(per_repeat), 2) if per_repeat else 0,
            'followup_correct': f'{sum(r["score"]["verdict"] == "correct" for r in followups)}/{len(followups)}'
                                if followups else None,
            'verified': len(verified),
            'verified_correct': sum(r['score']['verdict'] == 'correct' for r in verified),
            'verified_wrong': sorted({f'{r["id"]}.{r.get("turn", 0)}' for r in verified
                                      if r['score']['verdict'] != 'correct'}),
            'unstable': sorted(k for k, v in consistency.items() if v.split('/')[0] not in ('0', v.split('/')[1])),
            'consistency': consistency,
            'mean_seconds': round(mean(r['seconds'] for r in own), 1) if own else 0,
            'mean_model_calls': round(mean(r['model_calls'] for r in own), 1) if own else 0,
            'mean_helper_calls': round(mean(r.get('helper_calls', 0) for r in own), 1) if own else 0,
            **operations(own),
        }
    return summary


def operations(rows: list[dict]) -> dict:
    """Latency, tokens, cost and reliability for one arm's rows."""
    if not rows:
        return {}
    seconds = sorted(r['seconds'] for r in rows)
    events = [e for r in rows for e in r.get('reliability', [])]
    count = lambda kind: sum(e['event'] == kind for e in events)
    answered: dict = {}
    for r in rows:
        for model, n in (r.get('served_by') or {}).items():
            answered[model] = answered.get(model, 0) + n
    prompt = [r.get('prompt_tokens', 0) for r in rows]
    output = [r.get('output_tokens', 0) for r in rows]
    cost = [(p * HOSTED_PRICE_PER_MILLION['input'] + o * HOSTED_PRICE_PER_MILLION['output']) / 1e6
            for p, o in zip(prompt, output)]
    totals: dict = {}
    for r in rows:
        for kind, n in (r.get('faults_injected') or {}).items():
            totals[kind] = totals.get(kind, 0) + n
    return {
        'median_seconds': round(median(seconds), 1),
        'p95_seconds': round(seconds[max(0, math.ceil(0.95 * len(seconds)) - 1)], 1),
        'failed': sum(r['status'] == 'failed' for r in rows),
        'turns_with_model_trouble': sum(bool(r.get('reliability')) for r in rows),
        'retries': count('retry'), 'recovered': count('recovered'), 'circuit_opened': count('circuit_open'),
        'fallback_answers': count('fallback'), 'answered_by': answered,
        'faults_injected': totals,
        'mean_prompt_tokens': round(mean(prompt)), 'mean_output_tokens': round(mean(output)),
        'hosted_cost_per_turn_usd': round(mean(cost), 7),
        'hosted_cost_per_1000_turns_usd': round(1000 * mean(cost), 3),
    }


def operations_table(summary: dict) -> str:
    """Quality next to latency, cost and reliability, for the final project's arms."""
    lines = ['| Arm | Correct | Verified (correct / total) | Failed | Median s | p95 s | Tokens in / out | '
             'Hosted $ per 1,000 questions | Faults injected | Retries (recovered) | Fallback answers | Answered by |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm, s in summary.items():
        faults = ', '.join(f'{k} {v}' for k, v in s.get('faults_injected', {}).items()) or 'none'
        by = ', '.join(f'{m} {n}' for m, n in s.get('answered_by', {}).items()) or 'none'
        lines.append(f'| {arm} | {s["correct_mean"]} / {s["turns"]} | {s["verified_correct"]} / {s["verified"]} '
                     f'| {s.get("failed", 0)} | {s.get("median_seconds")} | {s.get("p95_seconds")} '
                     f'| {s.get("mean_prompt_tokens")} / {s.get("mean_output_tokens")} '
                     f'| {s.get("hosted_cost_per_1000_turns_usd", 0):.2f} | {faults} '
                     f'| {s.get("retries", 0)} ({s.get("recovered", 0)}) | {s.get("fallback_answers", 0)} | {by} |')
    return '\n'.join(lines)


def table(summary: dict) -> str:
    lines = ['| Arm | Correct per run (of turns) | Follow-ups correct | Verified: correct / total | Unstable turns | '
             'Mean s | Model calls | Helper calls |', '|---|---|---|---|---|---|---|---|']
    for arm, s in summary.items():
        runs = ', '.join(str(n) for n in s['correct_per_repeat'])
        lines.append(f'| {arm} | {runs} (of {s["turns"]}; mean {s["correct_mean"]}) | {s["followup_correct"] or "n/a"} '
                     f'| {s["verified_correct"]} / {s["verified"]} | {len(s["unstable"])} | {s["mean_seconds"]} '
                     f'| {s["mean_model_calls"]} | {s["mean_helper_calls"]} |')
    return '\n'.join(lines)

