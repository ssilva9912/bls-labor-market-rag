"""List saved answers the checker verified before the stricter rules but would not verify now.

    python -m scripts.recheck_answers experiments/05_final_project/artifacts/bench_runs.jsonl [...]

Answers, evidence and questions are read from the saved rows; no model is called. Used to measure
the stricter checker rules (no figure where one is asked, malformed citations, hedging) on answers
written before them: what they catch, and what they flag that was right.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

from agent_harness.review import review
from agent_harness.tools import Evidence
from bls_rag.agent.profile import bls_profile


def recheck(path: Path, rules) -> list[dict]:
    """Answers the checker passes without the stricter rules but not with them."""
    before = dataclasses.replace(rules, figure_question='', hedges=())
    changes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('status') not in ('verified', 'unverified'):
            continue
        evidence = [Evidence(**{k: v for k, v in e.items() if k in Evidence.__dataclass_fields__})
                    for e in r.get('evidence', [])]
        question = r.get('standalone_question') or r['question']
        old = [i for i in review(r['answer'], evidence, question, before) if 'not an evidence id' not in i]
        issues = review(r['answer'], evidence, question, rules)
        status = 'unverified' if issues else 'verified'
        if not old and issues:
            changes.append({'file': path.name, 'arm': r['arm'], 'id': r['id'], 'turn': r.get('turn', 0),
                            'was': 'verified', 'now': status, 'verdict': r.get('score', {}).get('verdict'),
                            'issues': issues, 'answer': r['answer'][:160]})
    return changes


def main(paths: list[str]) -> None:
    rules = bls_profile().review
    for path in map(Path, paths):
        changes = recheck(path, rules)
        print(f'{path}: {len(changes)} status changes')
        for c in changes:
            print(f'  {c["arm"]} {c["id"]}.{c["turn"]} {c["was"]} -> {c["now"]} (scored {c["verdict"]})')
            for issue in c['issues']:
                print(f'      {issue[:150]}')


if __name__ == '__main__':
    main(sys.argv[1:])
