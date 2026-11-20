"""The agent in Streamlit.

    uv run --group ui streamlit run src/bls_rag/agent/streamlit_app.py --server.port 8040
"""
from agent_harness.cli import start_mcp
from agent_harness.ui_streamlit import app
from bls_rag.agent import database
from bls_rag.agent.__main__ import MCP_SERVERS
from bls_rag.agent.profile import bls_profile
from bls_rag.agent.ui import MEMORY
from bls_rag.paths import ROOT

database.ensure()
app(bls_profile, MEMORY, lambda: start_mcp(MCP_SERVERS, ROOT))
