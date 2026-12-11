"""The Ollama chat client, with the reliability layer every model call goes through.

One call to ``Ollama.chat`` tries the main model, then each fallback model, in order:

    for each model in [main, *fallbacks]:
        circuit open?          skip it (no call is made)              -> event "skipped"
        call it                success                                 -> return the reply
                               transient failure (timeout, refused,
                               5xx, 429, bad reply) and retries left  -> wait, double the wait -> "retry"
                               other failure, or no retries left       -> next model           -> "fallback"
        3 failures in a row    circuit opens for 30 s                                          -> "circuit_open"
    no model answered          ModelUnavailable (the engine reports the run as failed, never a made-up answer)

A circuit belongs to one model on one server and lives as long as the ``Agent`` that owns it, so
once the main model is down, later questions go straight to the fallback instead of waiting
through the retries again. After the cool-down one trial call is let through ("half open"): if it
succeeds the circuit closes, if not it opens again.

Fallback models run on the CPU by default (``fallback_num_gpu=0``): when the GPU is what failed,
a fallback on the GPU would fail the same way.

Every event is kept on the client (``events``) and passed to ``on_event``, so the trace, the
command line, the web page and the bench all show what happened.
"""
from __future__ import annotations

import json
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.error import HTTPError, URLError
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
    # reliability
    retries: int = 2                          # extra attempts on the same model after a transient failure
    backoff: float = 1.0                      # seconds before the first retry; doubles on each retry
    backoff_max: float = 8.0
    fallback_models: tuple[str, ...] = ()     # tried in order when the main model cannot answer
    fallback_num_gpu: int | None = 0          # fallbacks run on the CPU unless set otherwise
    breaker_failures: int = 3                 # consecutive failed calls that open a model's circuit
    breaker_cooldown: float = 30.0            # seconds an open circuit refuses calls before one trial


class ModelUnavailable(RuntimeError):
    """No model in the chain answered; the message lists what happened to each."""


def classify(exc: Exception) -> tuple[str, bool]:
    """(category, retryable) for a failed call. Unknown exceptions are not model failures: re-raised."""
    if isinstance(exc, HTTPError):
        if exc.code == 404:
            return 'model_missing', False
        if exc.code == 429 or exc.code >= 500:
            return f'http_{exc.code}', True
        return f'http_{exc.code}', False
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return 'timeout', True
    if isinstance(exc, URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return 'timeout', True
        return 'connection', True
    if isinstance(exc, (ConnectionError, OSError)):
        return 'connection', True
    if isinstance(exc, (ValueError, KeyError)):   # unreadable JSON, or a reply without a message
        return 'bad_response', True
    raise exc


class CircuitBreaker:
    """closed -> (failures in a row) -> open -> (cool-down) -> half open -> one trial -> closed or open."""

    def __init__(self, failures: int = 3, cooldown: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.failures, self.cooldown, self.clock = failures, cooldown, clock
        self.state, self.consecutive, self.opened_at = 'closed', 0, 0.0

    def allow(self) -> bool:
        if self.state == 'open' and self.clock() - self.opened_at >= self.cooldown:
            self.state = 'half_open'
        return self.state != 'open'

    def record_success(self) -> None:
        self.state, self.consecutive = 'closed', 0

    def record_failure(self) -> bool:
        """Count a failure; True when this failure opened the circuit."""
        self.consecutive += 1
        if self.state == 'half_open' or self.consecutive >= self.failures:
            opened = self.state != 'open'
            self.state, self.opened_at = 'open', self.clock()
            return opened
        return False

    def remaining(self) -> float:
        return max(0.0, self.cooldown - (self.clock() - self.opened_at)) if self.state == 'open' else 0.0


def post_json(url: str, body: dict, timeout: float) -> dict:
    """The real transport: one HTTP POST to Ollama."""
    request = Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


@dataclass
class Ollama:
    model: str
    settings: Settings = field(default_factory=Settings)
    calls: int = 0                 # successful model calls
    eval_tokens: int = 0           # output tokens
    prompt_tokens: int = 0         # input tokens
    seconds: float = 0.0
    events: list = field(default_factory=list)
    served: dict = field(default_factory=dict)          # model -> successful calls it answered
    breakers: dict | None = None                        # shared across clients by the Agent that owns them
    transport: Callable[[str, dict, float], dict] | None = None
    on_event: Callable[[dict], None] | None = None
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self):
        if self.breakers is None:
            self.breakers = {}

    def breaker(self, model: str) -> CircuitBreaker:
        s = self.settings
        key = (s.base_url, model)
        if key not in self.breakers:
            self.breakers[key] = CircuitBreaker(s.breaker_failures, s.breaker_cooldown)
        return self.breakers[key]

    def _event(self, **event) -> None:
        self.events.append(event)
        if self.on_event:
            self.on_event(event)

    def _body(self, model: str, messages: list[dict], tools: list | None, primary: bool) -> dict:
        s = self.settings
        num_gpu = s.num_gpu if primary else s.fallback_num_gpu
        body = {'model': model, 'messages': messages, 'stream': False, 'keep_alive': s.keep_alive,
                'options': {'temperature': s.temperature, 'seed': s.seed, 'num_ctx': s.num_ctx,
                            'num_predict': s.num_predict}}
        if num_gpu is not None:
            body['options']['num_gpu'] = num_gpu
        if tools:
            body['tools'] = tools
        return body

    def chat(self, messages: list[dict], tools: list | None = None) -> dict:
        s = self.settings
        send = self.transport or post_json
        url = s.base_url.rstrip('/') + '/api/chat'
        chain = [self.model, *[m for m in s.fallback_models if m != self.model]]
        outcomes = []
        for position, model in enumerate(chain):
            breaker = self.breaker(model)
            if not breaker.allow():
                self._event(event='skipped', model=model, detail=f'circuit open, {breaker.remaining():.0f} s left')
                outcomes.append(f'{model}: circuit open')
                continue
            body = self._body(model, messages, tools, primary=position == 0)
            for attempt in range(s.retries + 1):
                started = time.monotonic()
                try:
                    data = send(url, body, s.timeout)
                    message = data['message']
                except Exception as exc:  # classify() re-raises anything that is not a model failure
                    category, retryable = classify(exc)
                    opened = breaker.record_failure()
                    if opened:
                        self._event(event='circuit_open', model=model, category=category,
                                    detail=f'{breaker.consecutive} failures in a row; closed to calls for '
                                           f'{s.breaker_cooldown:.0f} s')
                    last = attempt == s.retries or not retryable or breaker.state == 'open'
                    if last:
                        outcomes.append(f'{model}: {category}')
                        self._event(event='gave_up', model=model, attempt=attempt + 1, category=category)
                        break
                    wait = min(s.backoff * 2 ** attempt, s.backoff_max)
                    self._event(event='retry', model=model, attempt=attempt + 1, category=category, wait=wait)
                    self.sleep(wait)
                    continue
                breaker.record_success()
                self.calls += 1
                self.seconds += time.monotonic() - started
                self.eval_tokens += data.get('eval_count') or 0
                self.prompt_tokens += data.get('prompt_eval_count') or 0
                self.served[model] = self.served.get(model, 0) + 1
                if attempt:
                    self._event(event='recovered', model=model, attempt=attempt + 1)
                if position:
                    self._event(event='fallback', model=model, replaced=self.model)
                return message
        raise ModelUnavailable('No model answered: ' + '; '.join(outcomes))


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
