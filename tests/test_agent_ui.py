import json
import threading
import time
import unittest
from http.client import HTTPConnection
from unittest.mock import patch

from bls_rag.agent import ui
from bls_rag.agent.workflow import Result


def fake_run(question, model, on_event=None, release=None):
    if release is not None:
        release.wait(5)
    on_event({'kind': 'phase', 'phase': 'research'})
    on_event({'kind': 'tool', 'tool': 'run_sql', 'arguments': {'query': 'SELECT 1'}, 'output': '[Q1] rows:\n1\n1'})
    on_event({'kind': 'draft', 'text': 'Nevada, 5.6 percent [Q1].'})
    on_event({'kind': 'review', 'issues': []})
    return Result(question, 'Nevada, 5.6 percent [Q1].', 'verified', [], [], [], model, 0.1, 2, 1, 10)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.jobs = ui.Jobs(lambda q, m, on_event: fake_run(q, m, on_event, self.release))
        self.server = ui.make_server(0, self.jobs)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.release.set)

    def request(self, method, path, payload=None, headers=None):
        connection = HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=10)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            connection.request(method, path, body=body,
                               headers=headers or ({'Content-Type': 'application/json'} if body else {}))
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_page_is_served(self):
        status, body = self.request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'BLS Labor Market Agent', body)

    @patch('bls_rag.agent.ui.webui.status', return_value={'models': ['llama3.1:8b'], 'default_model': 'llama3.1:8b',
                                                          'ollama_error': None, 'index_ready': True})
    def test_status_reports_models_and_database(self, _):
        status, body = self.request('GET', '/api/status')
        self.assertEqual(status, 200)
        self.assertIn('database_ready', json.loads(body))

    def test_a_run_streams_its_steps_then_the_result(self):
        status, body = self.request('POST', '/api/run', {'question': 'Highest state?', 'model': 'llama3.1:8b'})
        self.assertEqual(status, 200)
        job = json.loads(body)['job']
        # One question at a time: a second request while the first runs is refused.
        self.assertEqual(self.request('POST', '/api/run', {'question': 'Again?', 'model': 'llama3.1:8b'})[0], 409)
        self.release.set()
        since, events, data = 0, [], {}
        for _ in range(50):
            data = json.loads(self.request('GET', f'/api/job/{job}?since={since}')[1])
            events += data['events']
            since = data['next']
            if data['done']:
                break
            time.sleep(0.05)
        self.assertTrue(data['done'])
        self.assertEqual([e['kind'] for e in events], ['phase', 'tool', 'draft', 'review'])
        self.assertEqual((data['result']['status'], data['result']['answer']), ('verified', 'Nevada, 5.6 percent [Q1].'))
        self.assertEqual(json.loads(self.request('GET', f'/api/job/{job}?since={since}')[1])['events'], [])

    def test_bad_requests_are_refused(self):
        self.assertEqual(self.request('POST', '/api/run', {'question': ' ', 'model': 'm'})[0], 400)
        self.assertEqual(self.request('POST', '/api/run', {'question': 'q'})[0], 400)
        self.assertEqual(self.request('POST', '/api/run', {'question': 'q', 'model': 'm'},
                                      {'Content-Type': 'text/plain'})[0], 415)
        self.assertEqual(self.request('GET', '/api/job/999')[0], 404)
        self.assertEqual(self.request('GET', '/', headers={'Host': 'evil.example'})[0], 403)

    def test_a_crashing_run_is_reported_as_failed(self):
        def broken(question, model, on_event):
            raise OSError('connection refused')
        jobs = ui.Jobs(broken)
        job = jobs.start('q', 'm')
        for _ in range(50):
            if jobs.get(job, 0)['done']:
                break
            time.sleep(0.02)
        result = jobs.get(job, 0)['result']
        self.assertEqual(result['status'], 'failed')
        self.assertIn('connection refused', result['error'])
        self.assertFalse(jobs.busy)


if __name__ == '__main__':
    unittest.main()
