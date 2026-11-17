"""Ask the agent one question: ``uv run python -m bls_rag.agent "question" [--model qwen2.5:3b]``."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from bls_rag.agent import workflow


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('question')
    parser.add_argument('--model', help='Ollama model (default: OLLAMA_MODEL or llama3.1:8b)')
    parser.add_argument('--json', action='store_true', help='Print the full result, including the trace, as JSON')
    args = parser.parse_args(argv)
    show = (lambda kind, detail: None) if args.json else (lambda kind, detail: print(f'[{kind}] {detail}', flush=True))
    result = workflow.run(args.question, args.model, on_step=show)
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False) if args.json else '\n' + workflow.render(result))


if __name__ == '__main__':
    main()
