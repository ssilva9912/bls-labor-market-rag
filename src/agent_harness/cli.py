"""Shared command line for any profile: ask one question and print each step."""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import asdict
from pathlib import Path

from agent_harness.engine import Agent, render
from agent_harness.faults import FaultyTransport
from agent_harness.llm import Settings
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
    parser.add_argument('--fallback', action='append', metavar='MODEL',
                        help='a model to try when the main model fails; repeat for more (default: the profile\'s)')
    parser.add_argument('--no-fallback', action='store_true', help='no fallback model: fail if the main model fails')
    parser.add_argument('--retries', type=int, help='extra attempts after a transient failure (default 2)')
    faults = parser.add_argument_group('fault injection (to see the reliability layer work)')
    faults.add_argument('--inject-down', action='append', default=[], metavar='MODEL',
                        help='this model fails every call; repeat for more')
    faults.add_argument('--inject-fail-rate', type=float, default=0.0, help='share of other calls that time out once')
    args = parser.parse_args(argv)
    hub = None if args.no_mcp else start_mcp(args.mcp, base)
    try:
        if hub and not args.json:
            for server in hub.status():
                state = f'{len(server["tools"])} tools' if server['connected'] else f'not connected: {server["error"]}'
                print(f'[mcp] {server["name"]}: {state}')
        settings = profile.llm_settings or Settings()
        changes = {}
        if args.no_fallback or args.fallback:
            changes['fallback_models'] = () if args.no_fallback else tuple(args.fallback)
        if args.retries is not None:
            changes['retries'] = args.retries
        transport = FaultyTransport.from_config({'down': args.inject_down, 'fail_rate': args.inject_fail_rate}
                                                if args.inject_down or args.inject_fail_rate else None)
        agent = Agent(profile, args.model, args.helper, hub.tools() if hub else None, args.search_helper,
                      settings=dataclasses.replace(settings, **changes), transport=transport)
        show = (lambda kind, detail: None) if args.json else (lambda kind, detail: print(f'[{kind}] {detail}', flush=True))
        result = agent.run(args.question, on_step=show)
        print(json.dumps(asdict(result), indent=2, ensure_ascii=False) if args.json else '\n' + render(result))
    finally:
        if hub:
            hub.stop()
