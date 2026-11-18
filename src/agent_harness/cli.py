"""Shared command line for any profile: ask one question and print each step."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from agent_harness.engine import Agent, render
from agent_harness.profile import Profile


def start_mcp(path: Path | None, base: Path | None = None):
    """Connect the MCP servers listed in path; None if there is no file."""
    if not path or not Path(path).exists():
        return None
    from agent_harness.mcp_client import MCPHub, load_config
    return MCPHub(load_config(path, base)).start()


def main(profile: Profile, argv=None, default_mcp: Path | None = None, base: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description=f'Ask the {profile.title} one question.')
    parser.add_argument('question')
    parser.add_argument('--model', help=f'main model (default {profile.default_model})')
    parser.add_argument('--helper', help='small model for narrow jobs such as follow-up rewriting')
    parser.add_argument('--search-helper', action='store_true', help='let the helper rewrite document-search queries')
    parser.add_argument('--mcp', type=Path, default=default_mcp, help='JSON file listing MCP servers to connect')
    parser.add_argument('--no-mcp', action='store_true', help='do not connect any MCP servers')
    parser.add_argument('--json', action='store_true', help='print the full result, including the trace, as JSON')
    args = parser.parse_args(argv)
    hub = None if args.no_mcp else start_mcp(args.mcp, base)
    try:
        if hub and not args.json:
            for server in hub.status():
                state = f'{len(server["tools"])} tools' if server['connected'] else f'not connected: {server["error"]}'
                print(f'[mcp] {server["name"]}: {state}')
        agent = Agent(profile, args.model, args.helper, hub.tools() if hub else None, args.search_helper)
        show = (lambda kind, detail: None) if args.json else (lambda kind, detail: print(f'[{kind}] {detail}', flush=True))
        result = agent.run(args.question, on_step=show)
        print(json.dumps(asdict(result), indent=2, ensure_ascii=False) if args.json else '\n' + render(result))
    finally:
        if hub:
            hub.stop()
