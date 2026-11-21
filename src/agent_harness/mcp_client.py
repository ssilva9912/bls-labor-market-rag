"""Connect the agent to external MCP servers and offer their tools alongside its own.

Servers are listed in a JSON file in the format Claude Desktop uses:

    {"mcpServers": {"pay-bands": {"command": "python", "args": ["examples/mcp/pay_bands_server.py"],
                                  "tools": ["pay_band", "list_roles"]}}}

"command": "python" means this interpreter. "tools" is an optional allowlist; "enabled": false
skips a server. Only stdio servers are supported. Every result becomes evidence (M1, M2, ...),
so the checker treats figures from an MCP tool like any other source. External tools can do
anything their server allows, so only list servers you trust, and prefer read-only tools.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from agent_harness.tools import Evidence, Tool, ToolError


@dataclass
class ServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    tools: list[str] | None = None      # allowlist; None allows every tool the server offers
    enabled: bool = True
    trusted: bool = False               # True lets its figures count as verified; outside servers are not by default


def load_config(path: Path, base: Path | None = None) -> list[ServerConfig]:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    servers = []
    for name, spec in (data.get('mcpServers') or {}).items():
        command = sys.executable if spec.get('command') == 'python' else spec['command']
        servers.append(ServerConfig(name, command, list(spec.get('args', [])), spec.get('env'),
                                    spec.get('cwd') or (str(base) if base else None), spec.get('tools'),
                                    spec.get('enabled', True), spec.get('trusted', False)))
    return servers


def _safe_name(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_-]', '_', text)[:60]


class MCPTool(Tool):
    prefix = 'M'
    kind = 'mcp'
    external = True

    def __init__(self, hub: 'MCPHub', server: str, tool, trusted: bool = False):
        self.trusted = trusted
        self.hub, self.server, self.tool_name = hub, server, tool.name
        self.name = _safe_name(f'{server}__{tool.name}')
        self.description = ' '.join((tool.description or tool.name).split())
        self.schema = tool.inputSchema or {'type': 'object', 'properties': {}}
        first = self.description.split('. ')[0].rstrip('.')
        self.guidance = f'{self.name} (external MCP server "{server}"): {first}'

    @property
    def definition(self):
        return {'type': 'function', 'function': {'name': self.name, 'description': f'[{self.server}] {self.description}',
                                                 'parameters': self.schema}}

    def run(self, arguments, new_id):
        text = self.hub.call(self.server, self.tool_name, arguments)[:4000]
        request = json.dumps(arguments, ensure_ascii=False)
        item = Evidence(new_id(), self.name, request, text, [f'MCP {self.server} · {self.tool_name}'], [],
                        f'MCP tool {self.server}.{self.tool_name}({request})'
                        + ('' if self.trusted else ' (untrusted source)'), self.trusted)
        return f'[{item.id}] {text}', [item]


class MCPHub:
    """Keeps a background event loop with one long-lived session per server."""

    def __init__(self, servers: list[ServerConfig], timeout: float = 30):
        self.servers = [s for s in servers if s.enabled]
        self.timeout = timeout
        self.sessions: dict = {}
        self.listed: dict[str, list] = {}
        self.errors: dict[str, str] = {}
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.stop_event: asyncio.Event | None = None
        self.tasks = []

    def start(self) -> 'MCPHub':
        self.thread.start()
        self.stop_event = asyncio.run_coroutine_threadsafe(self._make_event(), self.loop).result(5)
        for server in self.servers:
            try:
                asyncio.run_coroutine_threadsafe(self._start_one(server), self.loop).result(self.timeout)
            except Exception as exc:
                self.errors[server.name] = f'{type(exc).__name__}: {exc}'[:300]
        return self

    async def _make_event(self):
        return asyncio.Event()

    async def _start_one(self, server: ServerConfig) -> None:
        ready = asyncio.get_running_loop().create_future()
        self.tasks.append(asyncio.create_task(self._serve(server, ready)))
        await ready

    async def _serve(self, server: ServerConfig, ready) -> None:
        # The session's context managers must be entered and exited in the same task, so each server
        # gets one task that holds them open until stop() is called.
        from mcp.client.stdio import get_default_environment, stdio_client

        from mcp import ClientSession, StdioServerParameters
        env = {**get_default_environment(), **server.env} if server.env else None
        params = StdioServerParameters(command=server.command, args=server.args, env=env, cwd=server.cwd)
        try:
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                if server.tools is not None:
                    tools = [t for t in tools if t.name in server.tools]
                self.sessions[server.name], self.listed[server.name] = session, tools
                if not ready.done():
                    ready.set_result(True)
                await self.stop_event.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                self.errors[server.name] = f'{type(exc).__name__}: {exc}'[:300]
            self.sessions.pop(server.name, None)

    def tools(self) -> list[MCPTool]:
        trusted = {s.name: s.trusted for s in self.servers}
        return [MCPTool(self, name, tool, trusted.get(name, False)) for name, tools in self.listed.items()
                for tool in tools]

    def call(self, server: str, tool: str, arguments: dict) -> str:
        session = self.sessions.get(server)
        if session is None:
            raise ToolError(f'MCP server {server!r} is not connected.')
        try:
            result = asyncio.run_coroutine_threadsafe(session.call_tool(tool, arguments), self.loop).result(self.timeout)
        except TimeoutError:
            raise ToolError(f'MCP tool {tool!r} did not answer within {self.timeout:.0f} s.') from None
        text = '\n'.join(getattr(c, 'text', None) or f'[{getattr(c, "type", "content")} content]'
                         for c in result.content) or '(empty result)'
        if result.isError:
            raise ToolError(f'MCP tool {tool!r} returned an error: {text[:300]}')
        return text

    def status(self) -> list[dict]:
        return [{'name': s.name, 'connected': s.name in self.sessions, 'error': self.errors.get(s.name),
                 'tools': [{'name': t.name, 'description': (t.description or '').strip()[:200]}
                           for t in self.listed.get(s.name, [])]} for s in self.servers]

    def stop(self) -> None:
        if self.stop_event is not None and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.stop_event.set)
            for task in list(self.tasks):
                try:
                    asyncio.run_coroutine_threadsafe(asyncio.wait_for(asyncio.shield(task), 5), self.loop).result(6)
                except Exception:
                    pass
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
