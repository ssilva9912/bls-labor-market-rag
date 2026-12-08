"""The generic harness: memory, small-model helpers, the web server and the MCP client."""
import importlib.util
import json
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path

from agent_harness import Profile
from agent_harness.engine import Result
from agent_harness.helpers import periods, rewrite_followup, search_query
from agent_harness.llm import ModelUnavailable
from agent_harness.memory import MemoryStore, memory_command
from agent_harness.server import App, make_server

ROOT = Path(__file__).parents[1]


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = MemoryStore(Path(self.directory.name) / 'memory.db')

    def test_conversations_keep_turns_and_history_uses_the_standalone_question(self):
        c = self.store.create_conversation()
        self.store.add_message(c['id'], 'user', 'Rate in WA?')
        self.store.add_message(c['id'], 'assistant', '4.5 percent [Q1].', {'standalone_question': ''})
        self.store.add_message(c['id'], 'user', 'And Oregon?')
        self.store.add_message(c['id'], 'assistant', '4.2 percent [Q1].', {'standalone_question': 'Rate in Oregon?'})
        self.assertEqual(self.store.history(c['id']), [{'question': 'Rate in WA?', 'answer': '4.5 percent [Q1].'},
                                                       {'question': 'Rate in Oregon?', 'answer': '4.2 percent [Q1].'}])
        self.assertEqual(self.store.history(c['id'], turns=1)[0]['question'], 'Rate in Oregon?')
        self.assertEqual(self.store.conversations()[0]['turns'], 2)
        self.store.rename(c['id'], 'Rates')
        self.assertEqual(self.store.conversation(c['id'])['title'], 'Rates')
        self.store.delete_conversation(c['id'])
        self.assertIsNone(self.store.conversation(c['id']))

    def test_long_term_memories_can_be_added_and_forgotten(self):
        self.store.remember('My state is Washington.')
        kept = self.store.remember('I benchmark pay for database administrators.')
        self.assertEqual([m['text'] for m in self.store.forget_matching('state washington')], ['My state is Washington.'])
        self.store.forget(kept['id'])
        self.assertEqual(self.store.memories(), [])

    def test_memory_commands_are_recognised_and_questions_are_not(self):
        self.assertEqual(memory_command('Remember that my state is Washington.'), ('remember', 'my state is Washington'))
        self.assertEqual(memory_command('please note: I benchmark Seattle'), ('remember', 'I benchmark Seattle'))
        self.assertEqual(memory_command('Forget that my state is Washington'), ('forget', 'my state is Washington'))
        self.assertEqual(memory_command('What do you remember about me?'), ('recall', ''))
        self.assertIsNone(memory_command('What was the unemployment rate in 2024?'))
        self.assertIsNone(memory_command('Do states remember their 2023 rates?'))


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return {'content': self.replies.pop(0)}


class HelperTests(unittest.TestCase):
    HISTORY = [{'question': "What was Washington's 2024 rate?", 'answer': '4.5 percent [Q1].'}]

    def test_follow_ups_are_rewritten_and_bad_rewrites_fall_back(self):
        self.assertEqual(rewrite_followup(Scripted('Rewritten question: "What was Oregon\'s 2024 rate?"'),
                                          self.HISTORY, "And Oregon's?"), "What was Oregon's 2024 rate?")
        self.assertEqual(rewrite_followup(Scripted(''), self.HISTORY, "And Oregon's?"), "And Oregon's?")
        self.assertEqual(rewrite_followup(Scripted('x' * 500), self.HISTORY, 'Hi?'), 'Hi?')
        self.assertEqual(rewrite_followup(Scripted(), [], 'Standalone?'), 'Standalone?')  # no call without history

    def test_a_question_that_names_its_period_keeps_it(self):
        history = [{'question': 'What was the rate in December 2024?', 'answer': '5.7 percent [Q1].'}]
        asked = 'Which state had the highest unemployment rate in 2024?'
        self.assertEqual(rewrite_followup(Scripted('Which state had the highest unemployment rate in December 2024?'),
                                          history, asked), asked)              # a month added to a year: refused
        self.assertEqual(rewrite_followup(Scripted("What was Washington's rate in 2023?"), history, 'In 2022?'),
                         'In 2022?')                                           # a different year: refused
        self.assertEqual(rewrite_followup(Scripted("What was Washington's rate in December 2024?"), history,
                                          'And in December?'), "What was Washington's rate in December 2024?")
        self.assertEqual(rewrite_followup(Scripted("What was Washington's rate in 2023?"), self.HISTORY,
                                          'What about 2023?'), "What was Washington's rate in 2023?")
        self.assertEqual(rewrite_followup(Scripted('Which state had the lowest rate in December 2024?'), history,
                                          'And the lowest?'), 'Which state had the lowest rate in December 2024?')
        self.assertEqual(periods('Dec 2024, December, Q3 and a decrease'), {'2024', 'dec', 'q3'})

    def test_search_queries_are_short_or_ignored(self):
        self.assertEqual(search_query(Scripted('job openings December 2024'), 'How many openings?'),
                         'job openings December 2024')
        self.assertEqual(search_query(Scripted(' '.join(['word'] * 20)), 'original'), 'original')

    def test_a_helper_whose_model_is_down_falls_back_to_the_original(self):
        class Down:
            def chat(self, messages, tools=None):
                raise ModelUnavailable('No model answered: qwen2.5:3b: connection')

        class Broken:  # a bug, not an outage: it must still surface
            def chat(self, messages, tools=None):
                raise KeyError('content')
        self.assertEqual(rewrite_followup(Down(), self.HISTORY, "And Oregon's?"), "And Oregon's?")
        self.assertEqual(search_query(Down(), 'How many openings?'), 'How many openings?')
        with self.assertRaises(KeyError):
            search_query(Broken(), 'How many openings?')


def fake_agent(**options):
    class Agent:
        def run(self, question, history, memories, on_event=None):
            on_event({'kind': 'phase', 'phase': 'research'})
            return Result(question, f'Answer to {question} [Q1].', 'verified', [], [], [], options['model'], 0.1, 2, 1,
                          5, memories=memories, standalone_question='Standalone?' if history else '')
    return Agent()


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        docs = Path(self.directory.name) / 'docs'
        docs.mkdir()
        (docs / 'report.pdf').write_bytes(b'%PDF-1.4 test')
        profile = Profile('t', 'Test Agent', 'sub', 'a test agent', tools=list, examples=[('A', 'Q?')], documents=docs)
        self.app = App(profile, MemoryStore(Path(self.directory.name) / 'm.db'), agent_factory=fake_agent)
        self.server = make_server(self.app, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method, path, payload=None, headers=None):
        connection = HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=10)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            connection.request(method, path, body=body,
                               headers=headers or ({'Content-Type': 'application/json'} if body else {}))
            response = connection.getresponse()
            data = response.read()
            kind = response.getheader('Content-Type') or ''
            return response.status, json.loads(data) if 'json' in kind else data
        finally:
            connection.close()

    def ask(self, conversation, question):
        status, data = self.call('POST', f'/api/conversations/{conversation}/ask', {'question': question,
                                                                                  'model': 'main'})
        self.assertEqual(status, 200, data)
        for _ in range(100):
            _, job = self.call('GET', f'/api/job/{data["job"]}?since=0')
            if job['done']:
                return job
            time.sleep(0.02)
        self.fail('job did not finish')

    def test_page_static_files_and_documents(self):
        self.assertEqual(self.call('GET', '/')[0], 200)
        self.assertEqual(self.call('GET', '/static/app.js')[0], 200)
        self.assertEqual(self.call('GET', '/docs/report.pdf'), (200, b'%PDF-1.4 test'))
        for path in ('/static/../server.py', '/docs/..%2Fm.db', '/docs/missing.pdf', '/nope'):
            with self.subTest(path=path):
                self.assertEqual(self.call('GET', path)[0], 404)
        self.assertEqual(self.call('GET', '/', headers={'Host': 'evil.example'})[0], 403)

    def test_a_conversation_with_a_follow_up_and_memory_commands(self):
        _, c = self.call('POST', '/api/conversations', {})
        first = self.ask(c['id'], 'What was the rate?')
        self.assertEqual(first['result']['status'], 'verified')
        self.assertEqual([e['kind'] for e in first['events']], ['phase'])
        second = self.ask(c['id'], 'And Oregon?')
        self.assertEqual(second['result']['standalone_question'], 'Standalone?')
        remembered = self.ask(c['id'], 'Remember that my state is Washington.')
        self.assertEqual(remembered['result']['status'], 'memory')
        self.assertEqual([m['text'] for m in self.call('GET', '/api/memories')[1]], ['my state is Washington'])
        third = self.ask(c['id'], 'Rate in my state?')
        self.assertEqual(third['result']['memories'], ['my state is Washington'])
        _, conversation = self.call('GET', f'/api/conversations/{c["id"]}')
        self.assertEqual(conversation['title'], 'What was the rate?')
        self.assertEqual([m['role'] for m in conversation['messages']], ['user', 'assistant'] * 4)

    def test_memories_api_and_bad_requests(self):
        _, memory = self.call('POST', '/api/memories', {'text': 'I benchmark Seattle'})
        self.assertEqual(self.call('DELETE', f'/api/memories/{memory["id"]}')[0], 200)
        self.assertEqual(self.call('GET', '/api/memories')[1], [])
        _, c = self.call('POST', '/api/conversations', {})
        self.assertEqual(self.call('POST', f'/api/conversations/{c["id"]}/ask', {'question': ' '})[0], 400)
        self.assertEqual(self.call('POST', '/api/conversations/nope/ask', {'question': 'q'})[0], 404)
        self.assertEqual(self.call('POST', '/api/memories', {'text': 'x'}, {'Content-Type': 'text/plain'})[0], 415)
        self.assertEqual(self.call('POST', '/api/memories', {'text': ''})[0], 400)


class BenchTests(unittest.TestCase):
    def test_an_interrupted_bench_resumes_without_redoing_saved_turns(self):
        from unittest.mock import patch

        from agent_harness import evaluate
        cases = [{'id': 'A', 'question': 'q1', 'required': [[1]]},
                 {'id': 'F', 'turns': [{'question': 'q2', 'required': [[2]]}, {'question': 'q3', 'required': [[3]]}]}]
        asked = []

        class Agent:
            def __init__(self, profile, **options):
                pass

            def run(self, question, history, memories):
                asked.append(question)
                return Result(question, f'It is {question[1]} [Q1].', 'verified', [], [], [], 'm', 0.1, 1, 1, 1)
        profile = Profile('t', 't', 't', 't', tools=list)
        arm = {'name': 'a', 'model': 'm'}
        with tempfile.TemporaryDirectory() as d, patch.object(evaluate, 'Agent', Agent):
            out = Path(d) / 'runs.jsonl'
            evaluate.run(profile, cases, [arm], out, repeats=1, log=lambda *a: None)
            lines = out.read_text(encoding='utf-8').splitlines()
            out.write_text(''.join(line + chr(10) for line in lines[:2]), encoding='utf-8')  # stop halfway through F
            asked.clear()
            evaluate.run(profile, cases, [arm], out, repeats=2, log=lambda *a: None)
            self.assertEqual(asked, ['q2', 'q3', 'q1', 'q2', 'q3'])  # F redone, then the second repeat
            self.assertEqual(len(evaluate.load_rows(out)), 6)
            summary = evaluate.summarize(cases, out, 'n/a')['a']
            self.assertEqual((summary['correct_per_repeat'], summary['followup_correct']), ([3, 3], '2/2'))
            with self.assertRaises(SystemExit):
                evaluate.run(profile, cases, [{'name': 'a', 'model': 'other'}], out, log=lambda *a: None)


@unittest.skipUnless(importlib.util.find_spec('mcp'), 'the mcp package is not installed')
class MCPTests(unittest.TestCase):
    def test_the_demo_server_connects_and_its_tools_become_evidence(self):
        from agent_harness.mcp_client import MCPHub, load_config
        from agent_harness.tools import Toolbox
        hub = MCPHub(load_config(ROOT / 'mcp_servers.json', ROOT)).start()
        try:
            self.assertEqual([s['connected'] for s in hub.status()], [True])
            box = Toolbox(hub.tools())
            self.assertEqual(sorted(box.tools), ['pay-bands__list_roles', 'pay-bands__pay_band'])
            output = box.call('pay-bands__pay_band', {'role': 'data scientists'})
            self.assertTrue(output.startswith('[M1]'))
            self.assertIn('130,000', output)
            self.assertEqual(box.evidence[0].sources, ['MCP pay-bands · pay_band'])
            self.assertIn('No pay band', box.call('pay-bands__pay_band', {'role': 'astronaut'}))
        finally:
            hub.stop()

    def test_a_server_that_cannot_start_is_reported_not_fatal(self):
        from agent_harness.mcp_client import MCPHub, ServerConfig
        hub = MCPHub([ServerConfig('broken', 'definitely-not-a-command-xyz')], timeout=10).start()
        try:
            self.assertFalse(hub.status()[0]['connected'])
            self.assertTrue(hub.status()[0]['error'])
            self.assertEqual(hub.tools(), [])
        finally:
            hub.stop()


if __name__ == '__main__':
    unittest.main()
