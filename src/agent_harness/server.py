"""Web interface and API for any profile: conversations, long-term memory, live steps, MCP tools.

Standard library only, localhost only, one question at a time (the model shares one GPU).
"""
from __future__ import annotations

import itertools
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from agent_harness.engine import Agent
from agent_harness.llm import installed_models
from agent_harness.memory import MemoryStore
from agent_harness.profile import Profile
from agent_harness.session import run_turn
from agent_harness.speech import SpeechError, SpeechUnavailable, Transcriber

STATIC = Path(__file__).with_name('static')
MAX_BODY = 32_768
MAX_AUDIO = 5_000_000   # a minute of browser audio is about 1 MB
MAX_QUESTION = 2000
KEEP_JOBS = 50
TYPES = {'.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
         '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml', '.pdf': 'application/pdf'}


class RequestError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


class App:
    """Everything the handler needs: the profile, the memory store, MCP tools, voice input and the job runner."""

    def __init__(self, profile: Profile, store: MemoryStore, hub=None, agent_factory=None, speech=None):
        self.profile, self.store, self.hub, self.speech = profile, store, hub, speech
        self.agent_factory = agent_factory or (lambda **options: Agent(profile, **options))
        self.jobs: dict[str, dict] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        self.busy = False

    # ---- status ----
    def status(self) -> dict:
        try:
            models, error = installed_models(self.profile.llm_settings), None
        except OSError:
            models, error = [], 'Ollama is not reachable. Start Ollama and reload.'
        tools = [{'name': t.name, 'kind': t.kind, 'guidance': t.guidance} for t in self.profile.tools()]
        return {'title': self.profile.title, 'subtitle': self.profile.subtitle, 'examples': self.profile.examples,
                'models': models, 'default_model': self.profile.default_model,
                'helper_model': self.profile.helper_model, 'ollama_error': error, 'tools': tools,
                'mcp': self.hub.status() if self.hub else [], 'documents': bool(self.profile.documents),
                'guard': self._guard_version(), 'voice': self._voice()}

    def _guard_version(self) -> str | None:
        guard = self.profile.guard() if self.profile.guard else None
        return getattr(guard, 'version', None) if guard is not None else None

    # ---- voice ----
    def _voice(self) -> dict | None:
        """None when voice input is switched off; otherwise whether it is ready and, if not, what to run."""
        if self.speech is None:
            return None
        problem = self.speech.problem()
        return {'ready': problem is None, 'problem': problem, 'model': self.speech.model}

    def transcribe(self, recording: bytes) -> str:
        """The words in a recording. They go back to the question box; nothing is asked or stored here."""
        if self.speech is None:
            raise RequestError(404, 'Voice input is switched off.')
        try:
            return self.speech.transcribe(recording)[:MAX_QUESTION]
        except SpeechUnavailable as exc:
            raise RequestError(503, str(exc)) from None
        except SpeechError as exc:
            raise RequestError(422, str(exc)) from None

    # ---- asking ----
    def ask(self, conversation_id: str, payload: dict) -> str:
        if self.store.conversation(conversation_id) is None:
            raise RequestError(404, 'No such conversation.')
        question = payload.get('question')
        if not isinstance(question, str) or not question.strip():
            raise RequestError(400, 'Type a question first.')
        if len(question) > MAX_QUESTION:
            raise RequestError(400, f'Questions are limited to {MAX_QUESTION} characters.')
        model = payload.get('model') or self.profile.default_model
        helper = payload.get('helper_model') or None
        if not isinstance(model, str) or (helper is not None and not isinstance(helper, str)):
            raise RequestError(400, 'Choose a model.')
        options = {'model': model, 'helper_model': helper, 'search_helper': bool(payload.get('search_helper')),
                   'use_guard': bool(payload.get('use_guard', True)),
                   'extra_tools': self.hub.tools() if self.hub and payload.get('use_mcp', True) else None}
        with self.lock:
            if self.busy:
                raise RequestError(409, 'The agent is still answering the previous question.')
            self.busy = True
            job_id = str(next(self.ids))
            job = {'events': [], 'done': False, 'result': None, 'started': time.time()}
            self.jobs[job_id] = job
            for old in list(self.jobs)[:-KEEP_JOBS]:
                del self.jobs[old]
        threading.Thread(target=self._work, args=(job, conversation_id, question.strip(), options), daemon=True).start()
        return job_id

    def _work(self, job: dict, conversation_id: str, question: str, options: dict) -> None:
        try:
            job['result'] = run_turn(self.store, conversation_id, question, lambda: self.agent_factory(**options),
                                     on_event=job['events'].append)
        except Exception as exc:  # shown to the user as a failed run
            job['result'] = {'question': question, 'answer': '', 'status': 'failed', 'issues': [], 'evidence': [],
                             'error': f'{type(exc).__name__}: {exc}', 'seconds': 0, 'model_calls': 0, 'tool_calls': 0}
        finally:
            job['done'] = True
            with self.lock:
                self.busy = False

    def job(self, job_id: str, since: int) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise RequestError(404, 'No such run.')
        events = job['events'][since:]
        return {'events': events, 'next': since + len(events), 'done': job['done'],
                'seconds': round(time.time() - job['started'], 1), 'result': job['result'] if job['done'] else None}


class Handler(BaseHTTPRequestHandler):
    server_version = 'agent-harness'

    def log_message(self, format, *args):  # keep the terminal quiet
        pass

    @property
    def app(self) -> App:
        return self.server.app

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def _local(self) -> bool:
        """Only answer requests addressed to this machine (blocks DNS-rebinding pages)."""
        host = self.headers.get('Host', '').rsplit(':', 1)[0].strip('[]')
        if host in ('127.0.0.1', 'localhost', '::1'):
            return True
        self._json(403, {'error': 'This interface only answers requests to localhost.'})
        return False

    def _read(self, limit: int) -> tuple[bytes, str]:
        """The request body and its content type."""
        length = int(self.headers.get('Content-Length') or 0)
        if not 0 <= length <= limit:
            raise RequestError(413, 'The request is too large.')
        raw = self.rfile.read(length) if length else b''  # read before refusing, so the client is not cut off
        return raw, self.headers.get('Content-Type', '').split(';')[0].strip().lower()

    def _audio(self) -> bytes:
        raw, kind = self._read(MAX_AUDIO)
        if not kind.startswith('audio/'):  # like JSON below, a type other websites cannot post without permission
            raise RequestError(415, 'Send a recording.')
        if not raw:
            raise RequestError(400, 'The recording is empty.')
        return raw

    def _body(self) -> dict:
        raw, kind = self._read(MAX_BODY)
        if kind != 'application/json':
            raise RequestError(415, 'Send JSON.')
        try:
            data = json.loads(raw or b'{}')
        except ValueError:
            raise RequestError(400, 'The request was not valid JSON.') from None
        if not isinstance(data, dict):
            raise RequestError(400, 'The request was not valid JSON.')
        return data

    def _route(self, method: str) -> None:
        if not self._local():
            return
        url = urlparse(self.path)
        parts = [unquote(p) for p in url.path.strip('/').split('/') if p]
        try:
            self._dispatch(method, parts, parse_qs(url.query))
        except RequestError as exc:
            self._json(exc.status, {'error': str(exc)})
        except ValueError:
            self._json(400, {'error': 'Bad request.'})

    def _dispatch(self, method: str, parts: list[str], query: dict) -> None:
        app = self.app
        if method == 'GET' and not parts:
            return self._send(200, (STATIC / 'index.html').read_bytes(), TYPES['.html'])
        if method == 'GET' and len(parts) == 2 and parts[0] == 'static':
            path = STATIC / parts[1]
            if path.parent != STATIC or path.suffix not in TYPES or not path.is_file():
                raise RequestError(404, 'Not found.')
            return self._send(200, path.read_bytes(), TYPES[path.suffix])
        if method == 'GET' and len(parts) == 2 and parts[0] == 'docs':
            folder = app.profile.documents
            match = next((p for p in Path(folder).iterdir() if p.name == parts[1]), None) if folder else None
            if match is None or not match.is_file():  # only files directly in the documents folder
                raise RequestError(404, 'No such document.')
            return self._send(200, match.read_bytes(), TYPES.get(match.suffix, 'application/octet-stream'))
        if parts[:1] != ['api']:
            raise RequestError(404, 'Not found.')
        route = parts[1:]
        if method == 'GET' and route == ['status']:
            return self._json(200, app.status())
        if method == 'POST' and route == ['transcribe']:
            return self._json(200, {'text': app.transcribe(self._audio())})
        if route == ['conversations']:
            if method == 'GET':
                return self._json(200, app.store.conversations())
            if method == 'POST':
                body = self._body()
                return self._json(200, app.store.create_conversation(str(body.get('title') or 'New conversation')))
        if len(route) >= 2 and route[0] == 'conversations':
            conversation_id = route[1]
            if len(route) == 2 and method == 'GET':
                conversation = app.store.conversation(conversation_id)
                if conversation is None:
                    raise RequestError(404, 'No such conversation.')
                return self._json(200, conversation)
            if len(route) == 2 and method == 'PATCH':
                app.store.rename(conversation_id, str(self._body().get('title', '')))
                return self._json(200, {'ok': True})
            if len(route) == 2 and method == 'DELETE':
                app.store.delete_conversation(conversation_id)
                return self._json(200, {'ok': True})
            if route[2:] == ['ask'] and method == 'POST':
                return self._json(200, {'job': app.ask(conversation_id, self._body())})
        if len(route) == 2 and route[0] == 'job' and method == 'GET':
            since = int((query.get('since') or ['0'])[0] or 0)
            return self._json(200, app.job(route[1], max(since, 0)))
        if route == ['memories']:
            if method == 'GET':
                return self._json(200, app.store.memories())
            if method == 'POST':
                text = str(self._body().get('text', '')).strip()
                if not text:
                    raise RequestError(400, 'Write the fact to remember.')
                return self._json(200, app.store.remember(text))
        if len(route) == 2 and route[0] == 'memories' and method == 'DELETE':
            app.store.forget(int(route[1]))
            return self._json(200, {'ok': True})
        raise RequestError(404, 'Not found.')

    def do_GET(self):
        self._route('GET')

    def do_POST(self):
        self._route('POST')

    def do_PATCH(self):
        self._route('PATCH')

    def do_DELETE(self):
        self._route('DELETE')


def make_server(app: App, port: int = 8020) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    server.app = app
    return server


def serve(profile: Profile, memory_path: Path, port: int = 8020, open_browser: bool = True, hub=None,
          voice: bool = True) -> None:
    app = App(profile, MemoryStore(memory_path), hub, speech=Transcriber(prompt=profile.speech_prompt) if voice else None)
    server = make_server(app, port)
    url = f'http://127.0.0.1:{server.server_address[1]}/'
    print(f'{profile.title} running at {url}  (Ctrl+C to stop)')
    if hub:
        for s in hub.status():
            print(f'  MCP {s["name"]}: ' + (f'{len(s["tools"])} tools' if s['connected'] else f'not connected ({s["error"]})'))
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()
        if hub:
            hub.stop()
