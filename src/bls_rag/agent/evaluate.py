"""Experiment 03 on the evaluation bench.

    uv run python -m bls_rag.agent.evaluate questions --arms harness search-helper --repeats 3
    uv run python -m bls_rag.agent.evaluate conversations --arms no-rewrite self-rewrite helper-rewrite --repeats 2
    uv run python -m bls_rag.agent.evaluate summary

questions.json holds the 14 single questions (unchanged since version 1); conversations.json holds
follow-up and memory conversations. Results go to artifacts/bench_runs.jsonl; earlier single runs of
versions 1-3 stay in artifacts/runs.jsonl.
"""
from __future__ import annotations

import argparse
import json

from agent_harness import evaluate as bench
from bls_rag.agent.profile import bls_profile
from bls_rag.paths import EXPERIMENTS_DIR, ROOT

EXPERIMENT = EXPERIMENTS_DIR / '03_agent'
ARTIFACTS = EXPERIMENT / 'artifacts'
OUT = ARTIFACTS / 'bench_runs.jsonl'
CASE_FILES = {'questions': EXPERIMENT / 'questions.json', 'conversations': EXPERIMENT / 'conversations.json'}

ARMS = {
    'harness': {'name': 'harness', 'model': 'llama3.1:8b'},
    'search-helper': {'name': 'search-helper', 'model': 'llama3.1:8b', 'helper_model': 'qwen2.5:3b',
                      'search_helper': True},
    'no-rewrite': {'name': 'no-rewrite', 'model': 'llama3.1:8b', 'rewrite_followups': False},
    'self-rewrite': {'name': 'self-rewrite', 'model': 'llama3.1:8b'},
    'helper-rewrite': {'name': 'helper-rewrite', 'model': 'llama3.1:8b', 'helper_model': 'qwen2.5:3b',
                       'helper_num_gpu': 0},
    'mcp': {'name': 'mcp', 'model': 'llama3.1:8b', 'mcp': True},
}


def cases(kind: str) -> list[dict]:
    return json.loads(CASE_FILES[kind].read_text(encoding='utf-8'))


def mcp_tools():
    from agent_harness.cli import start_mcp
    from bls_rag.agent.__main__ import MCP_SERVERS
    hub = start_mcp(MCP_SERVERS, ROOT)
    return hub.tools() if hub else []


def summary() -> dict:
    abstention = bls_profile().review.abstention
    result, sections = {}, []
    for kind in CASE_FILES:
        s = bench.summarize(cases(kind), OUT, abstention) if OUT.exists() else {}
        s = {arm: v for arm, v in s.items() if v['turns']}
        if s:
            result[kind] = s
            sections += [f'## {kind.capitalize()}', '', bench.table(s), '']
    (ARTIFACTS / 'bench_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (ARTIFACTS / 'bench_results.md').write_text('# Evaluation bench\n\n' + '\n'.join(sections), encoding='utf-8')
    print('\n'.join(sections))
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=['questions', 'conversations', 'summary'])
    parser.add_argument('--arms', nargs='+', default=['harness'], choices=sorted(ARMS))
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == 'summary':
        summary()
        return
    arms = [{**ARMS[a], 'name': f'{args.command}:{ARMS[a]["name"]}'} for a in args.arms]
    bench.run(bls_profile(), cases(args.command), arms, OUT, args.repeats, mcp_tools)
    summary()


if __name__ == '__main__':
    main()
