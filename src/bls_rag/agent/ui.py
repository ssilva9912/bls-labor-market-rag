"""Browser page for the agent: ``uv run python -m bls_rag.agent.ui``.

Shows each step as it happens (tool calls with their SQL and results, the draft,
the review), then the answer with its verified or not-verified status and the
evidence it rests on, with links into the PDFs. Localhost only; one question at
a time, because the model shares one GPU.
"""
from __future__ import annotations

import argparse
import itertools
import json
import threading
import time
import webbrowser
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from pathlib import Path

from bls_rag import webui
from bls_rag.agent import database, workflow

PAGE = Path(__file__).with_name('ui.html')
MAX_QUESTION_CHARS = 2000
MAX_BODY_BYTES = 16_384
KEEP_JOBS = 50


class Jobs:
    """Runs one question at a time in a background thread and keeps its streamed steps."""

    def __init__(self, runner=workflow.run):
        self.runner = runner
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.ids = itertools.count(1)
        self.busy = False

    def start(self, question: str, model: str) -> str:
        with self.lock:
            if self.busy:
                raise webui.RequestError(409, 'The agent is still answering the previous question.')
            self.busy = True
            job_id = str(next(self.ids))
            job = {'question': question, 'model': model, 'events': [], 'done': False, 'result': None,
                   'started': time.time()}
            self.jobs[job_id] = job
            for old in list(self.jobs)[:-KEEP_JOBS]:
                del self.jobs[old]

        def work():
            try:
                job['result'] = asdict(self.runner(question, model, on_event=job['events'].append))
            except Exception as exc:  # shown to the user as a failed run
                job['result'] = {'question': question, 'answer': '', 'status': 'failed', 'issues': [], 'evidence': [],
                                 'error': f'{type(exc).__name__}: {exc}', 'model': model, 'seconds': 0,
                                 'model_calls': 0, 'tool_calls': 0, 'revised': False}
            finally:
                job['done'] = True
                with self.lock:
                    self.busy = False
        threading.Thread(target=work, daemon=True).start()
        return job_id

    def get(self, job_id: str, since: int) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise webui.RequestError(404, 'No such run.')
        events = job['events'][since:]
        return {'events': events, 'next': since + len(events), 'done': job['done'],
                'seconds': round(time.time() - job['started'], 1), 'result': job['result'] if job['done'] else None}


def status() -> dict:
    info = webui.status()
    info['database_ready'] = database.DB_PATH.exists()
    return info


def parse_run(body: bytes) -> tuple[str, str]:
    try:
        data = json.loads(body)
    except ValueError:
        raise webui.RequestError(400, 'The request was not valid JSON.') from None
    if not isinstance(data, dict):
        raise webui.RequestError(400, 'The request was not valid JSON.')
    question, model = data.get('question'), data.get('model')
    if not isinstance(question, str) or not question.strip():
        raise webui.RequestError(400, 'Type a question first.')
    if len(question) > MAX_QUESTION_CHARS:
        raise webui.RequestError(400, f'Questions are limited to {MAX_QUESTION_CHARS} characters.')
    if not isinstance(model, str) or not model.strip():
        raise webui.RequestError(400, 'Choose a model.')
    return question.strip(), model.strip()


class Handler(webui.Handler):
    """Reuses the question page's localhost check, JSON helpers and corpus-PDF serving."""

    def do_GET(self):
        path, _, query = self.path.partition('?')
        if path.startswith('/pdf/'):
            super().do_GET()
            return
        if not self._local_request():
            return
        try:
            if path == '/':
                self._send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif path == '/api/status':
                self._json(200, status())
            elif path.startswith('/api/job/'):
                since = int(dict(p.split('=', 1) for p in query.split('&') if '=' in p).get('since', 0) or 0)
                self._json(200, self.server.jobs.get(path.removeprefix('/api/job/'), max(since, 0)))
            else:
                self._json(404, {'error': 'Not found.'})
        except webui.RequestError as exc:
            self._json(exc.status, {'error': str(exc)})
        except ValueError:
            self._json(400, {'error': 'Bad request.'})

    def do_POST(self):
        if not self._local_request():
            return
        try:
            length = int(self.headers.get('Content-Length') or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                raise webui.RequestError(413, 'The request is empty or too large.')
            body = self.rfile.read(length)  # read before refusing, so the client is not cut off mid-send
            if self.path != '/api/run':
                raise webui.RequestError(404, 'Not found.')
            if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
                raise webui.RequestError(415, 'Send JSON.')
            question, model = parse_run(body)
            self._json(200, {'job': self.server.jobs.start(question, model)})
        except webui.RequestError as exc:
            self._json(exc.status, {'error': str(exc)})


def make_server(port: int = 8020, jobs: Jobs | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    server.jobs = jobs or Jobs()
    return server


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, default=8020)
    parser.add_argument('--no-browser', action='store_true', help='Do not open the browser automatically')
    args = parser.parse_args(argv)
    if not database.DB_PATH.exists():
        print('Building the labor tables database from the PDFs (one time)...')
        database.build()
    server = make_server(args.port)
    url = f'http://127.0.0.1:{server.server_address[1]}/'
    print(f'BLS agent running at {url}  (Ctrl+C to stop)')
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
