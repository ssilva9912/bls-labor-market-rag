"""The agent in Gradio: ``uv run --group ui python -m bls_rag.agent.ui_gradio`` (http://127.0.0.1:8030)."""
from __future__ import annotations

import argparse

from agent_harness.cli import start_mcp
from agent_harness.ui_gradio import launch
from bls_rag.agent import database
from bls_rag.agent.__main__ import MCP_SERVERS
from bls_rag.agent.profile import bls_profile
from bls_rag.agent.ui import MEMORY
from bls_rag.paths import ROOT


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, default=8030)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--no-mcp', action='store_true')
    args = parser.parse_args(argv)
    database.ensure()
    hub = None if args.no_mcp else start_mcp(MCP_SERVERS, ROOT)
    try:
        launch(bls_profile(), MEMORY, args.port, not args.no_browser, hub)
    finally:
        if hub:
            hub.stop()


if __name__ == '__main__':
    main()
