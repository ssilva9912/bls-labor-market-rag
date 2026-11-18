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

import json
import platform
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from agent_harness.engine import Agent
from agent_harness.profile import Profile
from agent_harness.review import CITATION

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
        agent = Agent(profile, extra_tools=tools, **options)
        for repeat in range(repeats):
            for case in cases:
                if all((arm['name'], repeat, case['id'], i) in finished for i in range(len(turns_of(case)))):
                    continue  # already saved by an earlier, interrupted run
                history = []
                for index, turn in enumerate(turns_of(case)):
                    result = agent.run(turn['question'], history, case.get('memories', []))
                    if result.status == 'failed' and re.search(r'URLError|Connection|refused|timed out',
                                                               result.error or '', re.I):
                        raise SystemExit(f'Stopped: the model server is not reachable ({result.error[:120]}). '
                                         'Saved results are kept; run the same command again to resume.')
                    history.append({'question': result.standalone_question or turn['question'],
                                    'answer': result.answer[:500]})
                    row = {'arm': arm['name'], 'config': arm, 'repeat': repeat, 'id': case['id'], 'turn': index,
                           'category': case.get('category', ''), **asdict(result),
                           'score': score(turn, result.answer, profile.review.abstention), 'meta': meta}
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
        }
    return summary


def table(summary: dict) -> str:
    lines = ['| Arm | Correct per run (of turns) | Follow-ups correct | Verified: correct / total | Unstable turns | '
             'Mean s | Model calls | Helper calls |', '|---|---|---|---|---|---|---|---|']
    for arm, s in summary.items():
        runs = ', '.join(str(n) for n in s['correct_per_repeat'])
        lines.append(f'| {arm} | {runs} (of {s["turns"]}; mean {s["correct_mean"]}) | {s["followup_correct"] or "n/a"} '
                     f'| {s["verified_correct"]} / {s["verified"]} | {len(s["unstable"])} | {s["mean_seconds"]} '
                     f'| {s["mean_model_calls"]} | {s["mean_helper_calls"]} |')
    return '\n'.join(lines)

