"""A minimal Ollama chat client with tool calling, plus recovery of tool calls written as text."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from urllib.request import Request, urlopen


@dataclass
class Settings:
    base_url: str = 'http://127.0.0.1:11434'
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    num_predict: int = 1024
    keep_alive: str = '10m'
    timeout: float = 180.0
    num_gpu: int | None = None   # layers on the GPU; 0 runs the model on the CPU, None lets Ollama decide


@dataclass
class Ollama:
    model: str
    settings: Settings = field(default_factory=Settings)
    calls: int = 0
    eval_tokens: int = 0
    seconds: float = 0.0

    def chat(self, messages: list[dict], tools: list | None = None) -> dict:
        s = self.settings
        body = {'model': self.model, 'messages': messages, 'stream': False, 'keep_alive': s.keep_alive,
                'options': {'temperature': s.temperature, 'seed': s.seed, 'num_ctx': s.num_ctx,
                            'num_predict': s.num_predict}}
        if s.num_gpu is not None:
            body['options']['num_gpu'] = s.num_gpu
        if tools:
            body['tools'] = tools
        request = Request(s.base_url.rstrip('/') + '/api/chat', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        started = time.monotonic()
        with urlopen(request, timeout=s.timeout) as response:
            data = json.load(response)
        self.calls += 1
        self.seconds += time.monotonic() - started
        self.eval_tokens += data.get('eval_count') or 0
        return data['message']


def installed_models(settings: Settings | None = None) -> list[str]:
    """Chat models installed in Ollama (embedding models left out)."""
    s = settings or Settings()
    with urlopen(s.base_url.rstrip('/') + '/api/tags', timeout=10) as response:
        models = json.load(response)['models']
    return sorted(m['name'] for m in models
                  if 'embed' not in m['name'] and 'bert' not in m.get('details', {}).get('family', ''))


def text_tool_calls(content: str) -> list[dict]:
    """Llama 3.1 sometimes writes a tool call as JSON text instead of a structured call; recover it."""
    calls = []
    for match in re.finditer(r'\{[^{}]*"name"\s*:\s*"([\w.-]+)"[^{}]*"(?:parameters|arguments)"\s*:\s*(\{[^{}]*\})[^{}]*\}',
                             content or ''):
        try:
            calls.append({'function': {'name': match.group(1), 'arguments': json.loads(match.group(2))}})
        except ValueError:
            continue
    return calls
