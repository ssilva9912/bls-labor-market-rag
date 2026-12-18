"""The agent's web interface: ``uv run python -m bls_rag.agent.ui``.

Conversations and long-term memory are kept in index/agent_memory.db (local, git-ignored).
MCP servers listed in mcp_servers.json at the repository root are connected at start.
"""
from __future__ import annotations

import argparse
import threading

from agent_harness import server
from agent_harness.cli import start_mcp
from bls_rag.agent import database
from bls_rag.agent.__main__ import MCP_SERVERS
from bls_rag.agent.profile import bls_profile
from bls_rag.paths import INDEX_DIR, ROOT

MEMORY = INDEX_DIR / 'agent_memory.db'


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, default=8020)
    parser.add_argument('--no-browser', action='store_true', help='Do not open the browser automatically')
    parser.add_argument('--no-mcp', action='store_true', help='Do not connect the MCP servers in mcp_servers.json')
    parser.add_argument('--no-voice', action='store_true', help='Hide the microphone button')
    parser.add_argument('--memory', default=str(MEMORY), help='SQLite file for conversations and memories')
    args = parser.parse_args(argv)
    if not database.DB_PATH.exists():
        print('Building the labor tables database from the PDFs (one time)...')
        database.build()
    hub = None if args.no_mcp else start_mcp(MCP_SERVERS, ROOT)
    profile = bls_profile()
    if profile.guard:  # loading the guard's embedding stack takes ~10 s; do it while the page opens
        threading.Thread(target=profile.guard, daemon=True).start()
    server.serve(profile, args.memory, args.port, not args.no_browser, hub, voice=not args.no_voice)


if __name__ == '__main__':
    main()
