"""A small, reusable harness for tool-using research agents that check their own figures.

The engine (research -> write -> review -> revise), the tools (read-only SQL, document
search, calculator, external MCP servers), conversation and long-term memory, small-model
helpers, an evaluation bench and a web interface are all generic. A project supplies a
``Profile``: its data, the domain lines of its prompts, its caveat rules and examples.
See ``bls_rag.agent.profile`` for the first one.
"""
from agent_harness.engine import Agent, Result
from agent_harness.profile import Caveat, Profile, ReviewRules

__all__ = ['Agent', 'Caveat', 'Profile', 'Result', 'ReviewRules']
