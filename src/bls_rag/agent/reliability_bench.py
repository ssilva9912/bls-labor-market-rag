"""Final project bench: the agent's 14 questions under healthy, flaky and broken model servers.

    python -m bls_rag.agent.reliability_bench run --arms healthy finetuned flaky flaky-unprotected main-down main-down-unprotected
    python -m bls_rag.agent.reliability_bench summary

Faults are injected between the agent and Ollama (agent_harness/faults.py), seeded, so a run can be
repeated. Each arm records quality (the experiment 03 scoring), latency, tokens, a hosted-price
estimate, and what the reliability layer did. Results go to experiments/05_final_project/artifacts/.
"""
from __future__ import annotations

import argparse
import json

from agent_harness import evaluate as bench
from bls_rag.agent.evaluate import cases
from bls_rag.agent.profile import bls_profile
from bls_rag.paths import EXPERIMENTS_DIR

EXPERIMENT = EXPERIMENTS_DIR / '05_final_project'
ARTIFACTS = EXPERIMENT / 'artifacts'
OUT = ARTIFACTS / 'bench_runs.jsonl'

MAIN, FALLBACK = 'llama3.1:8b', 'qwen2.5:3b'
ARMS = {
    # Nothing injected: the reference, with the profile's own fallback chain armed but (normally) unused.
    'healthy': {'name': 'healthy', 'model': MAIN, 'fallback_models': [FALLBACK]},
    # The experiment 02 fine-tuned model as the main model, same everything else.
    'finetuned': {'name': 'finetuned', 'model': 'llama3.1-bls-ft', 'fallback_models': [FALLBACK]},
    # 30% of model calls time out once: retries should absorb them.
    'flaky': {'name': 'flaky', 'model': MAIN, 'fallback_models': [FALLBACK],
              'faults': {'fail_rate': 0.3, 'seed': 1}},
    # The same faults with the layer switched off: no retries, no fallback.
    'flaky-unprotected': {'name': 'flaky-unprotected', 'model': MAIN, 'fallback_models': [], 'retries': 0,
                          'faults': {'fail_rate': 0.3, 'seed': 1}},
    # The main model is down for the whole run: the circuit opens and the fallback answers on the CPU.
    'main-down': {'name': 'main-down', 'model': MAIN, 'fallback_models': [FALLBACK],
                  'faults': {'down': [MAIN]}},
    # Down with nothing to fall back on: every question fails, quickly and visibly.
    'main-down-unprotected': {'name': 'main-down-unprotected', 'model': MAIN, 'fallback_models': [],
                              'faults': {'down': [MAIN]}},
    # Re-runs after the checker was made stricter (no figure where one is asked, made-up citations, guesses):
    # same configuration, so any difference comes from the checker and the revision it triggers.
    'healthy-strict': {'name': 'healthy-strict', 'model': MAIN, 'fallback_models': [FALLBACK], 'checker': 'strict'},
    'main-down-strict': {'name': 'main-down-strict', 'model': MAIN, 'fallback_models': [FALLBACK],
                         'faults': {'down': [MAIN]}, 'checker': 'strict'},
}


def summary() -> dict:
    s = bench.summarize(cases('questions'), OUT, bls_profile().review.abstention) if OUT.exists() else {}
    s = {arm: s[arm] for arm in ARMS if arm in s and s[arm]['turns']}
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / 'bench_summary.json').write_text(json.dumps(s, indent=2) + '\n', encoding='utf-8')
    text = ('# Reliability bench\n\n14 single questions from experiment 03, one run per arm. Hosted $ is what the same '
            f'tokens would cost at ${bench.HOSTED_PRICE_PER_MILLION["input"]} per million (input and output) for a '
            'hosted Llama 3.1 8B; running locally costs $0 per token.\n\n' + bench.operations_table(s) + '\n')
    (ARTIFACTS / 'bench_results.md').write_text(text, encoding='utf-8')
    print(text)
    return s


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=['run', 'summary'])
    parser.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == 'run':
        bench.run(bls_profile(), cases('questions'), [ARMS[a] for a in args.arms], OUT, args.repeats)
    summary()


if __name__ == '__main__':
    main()
