"""Ask the agent one question: ``uv run python -m bls_rag.agent "question" [--model qwen2.5:3b]``."""
from __future__ import annotations

from agent_harness import cli
from bls_rag.agent.profile import bls_profile
from bls_rag.paths import ROOT

MCP_SERVERS = ROOT / 'mcp_servers.json'


def main(argv=None) -> None:
    cli.main(bls_profile(), argv, default_mcp=MCP_SERVERS, base=ROOT)


if __name__ == '__main__':
    main()
