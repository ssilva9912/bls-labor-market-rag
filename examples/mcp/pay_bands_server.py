"""A demonstration MCP server: internal pay bands for a fictional company, "Example Co.".

The figures in sample_pay_bands.csv are invented sample data for showing how the agent combines
a company's own data (through MCP) with public BLS wages. Run by the agent through
mcp_servers.json; on its own: ``uv run python examples/mcp/pay_bands_server.py`` (stdio).
"""
from __future__ import annotations

import csv
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DATA = Path(__file__).with_name('sample_pay_bands.csv')
server = FastMCP('example-pay-bands', log_level='WARNING')


def _rows() -> list[dict]:
    with DATA.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def _describe(row: dict) -> str:
    return (f'{row["role"]}, {row["level"]}, {row["location"]}: minimum {int(row["minimum"]):,}, midpoint '
            f'{int(row["midpoint"]):,}, maximum {int(row["maximum"]):,} dollars per year')


@server.tool()
def list_roles() -> str:
    """List the roles and levels in Example Co.'s internal pay bands (sample data)."""
    return 'Example Co. pay bands (sample data):\n' + '\n'.join(f'- {r["role"]} ({r["level"]})' for r in _rows())


@server.tool()
def pay_band(role: str, level: str = '') -> str:
    """Example Co.'s internal annual pay band (minimum, midpoint, maximum, in dollars) for a role, optionally one
    level such as Mid or Senior. Sample data for demonstrations."""
    words = [w for w in role.lower().replace(',', ' ').split() if len(w) > 2]
    matches = [r for r in _rows() if all(w.rstrip('s') in r['role'].lower() for w in words)
               and (not level or r['level'].lower() == level.lower())]
    if not matches:
        return f'No pay band for "{role}". Use list_roles to see the roles.'
    return 'Example Co. pay bands (sample data):\n' + '\n'.join(_describe(r) for r in matches)


if __name__ == '__main__':
    server.run()
