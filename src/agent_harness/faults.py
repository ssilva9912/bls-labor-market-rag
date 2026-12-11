"""Fault injection: a transport that fails on purpose, so the reliability layer can be measured.

Wraps the real transport (``llm.post_json``) and, before passing a call on, may fail it:

- ``down``: models that fail every call, as if not loaded or out of memory (connection refused);
- ``fail_rate``: the share of other calls that fail once with a transient error (a timeout);
- ``missing``: models that answer 404, as if not installed (not retryable: straight to the fallback).

The faults are seeded, so a bench arm sees the same failures on every run, and counted, so the
bench can report how many were injected next to how many the harness absorbed.
"""
from __future__ import annotations

import io
import random
import socket
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError

from agent_harness.llm import post_json


@dataclass
class FaultyTransport:
    fail_rate: float = 0.0
    down: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    seed: int = 0
    real: object = post_json
    injected: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def _count(self, kind: str) -> None:
        self.injected[kind] = self.injected.get(kind, 0) + 1

    def __call__(self, url: str, body: dict, timeout: float) -> dict:
        model = body.get('model', '')
        if model in self.missing:
            self._count('missing')
            raise HTTPError(url, 404, f'model "{model}" not found', None, io.BytesIO(b'{}'))
        if model in self.down:
            self._count('down')
            raise URLError(ConnectionRefusedError('injected: model down'))
        if self.fail_rate and self.rng.random() < self.fail_rate:
            self._count('timeout')
            raise URLError(socket.timeout('injected: timed out'))
        return self.real(url, body, timeout)

    @classmethod
    def from_config(cls, config: dict | None) -> 'FaultyTransport | None':
        if not config:
            return None
        return cls(fail_rate=float(config.get('fail_rate', 0)), down=tuple(config.get('down', ())),
                   missing=tuple(config.get('missing', ())), seed=int(config.get('seed', 0)))
