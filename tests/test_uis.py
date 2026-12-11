"""The shared turn logic and rendering, and the optional Gradio and Streamlit interfaces (``--group ui``)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_harness import Profile, render
from agent_harness.engine import Result
from agent_harness.memory import MemoryStore
from agent_harness.session import run_turn

HAS_GRADIO = importlib.util.find_spec('gradio') is not None
HAS_STREAMLIT = importlib.util.find_spec('streamlit') is not None

SQL_STEP = {'kind': 'tool', 'tool': 'run_sql', 'arguments': {'query': 'SELECT state, rate FROM t'},
            'output': '[Q1] state | rate\nNevada | 5.6'}
EVIDENCE = [{'id': 'Q1', 'tool': 'run_sql', 'request': 'SELECT state, rate FROM t', 'text': 'state | rate\nNevada | 5.6',
             'sources': ['report.pdf p. 3'], 'caveats': [], 'label': ''}]


class FakeAgent:
    """Stands in for the engine: reports one SQL step, then answers from it."""

    def __init__(self, profile=None, **options):
        self.options = options

    def run(self, question, history=None, memories=None, on_event=None):
        if on_event:
            on_event({'kind': 'phase', 'phase': 'research'})
            on_event(SQL_STEP)
            on_event({'kind': 'phase', 'phase': 'write'})
        return Result(question, 'Nevada had the highest rate, 5.6 percent [Q1].', 'verified', [], EVIDENCE,
                      [dict(SQL_STEP, step='tool')], self.options.get('model', 'main'), 0.1, 2, 1, 5,
                      memories=memories or [])


def make_profile(docs):
    return Profile('t', 'Test Agent', 'sub', 'a test agent', tools=list, examples=[('A', 'Which state?')],
                   documents=docs)


class Fixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.docs = self.root / 'docs'
        self.docs.mkdir()
        (self.docs / 'report.pdf').write_bytes(b'%PDF-1.4 test')
        self.memory_path = self.root / 'memory.db'
        self.store = MemoryStore(self.memory_path)


class SessionAndRenderTests(Fixture):
    def test_a_turn_is_stored_named_and_streams_events(self):
        conversation = self.store.create_conversation()['id']
        events = []
        result = run_turn(self.store, conversation, 'Which state?', FakeAgent, events.append)
        self.assertEqual(result['status'], 'verified')
        self.assertEqual([e['kind'] for e in events], ['phase', 'tool', 'phase'])
        stored = self.store.conversation(conversation)
        self.assertEqual(stored['title'], 'Which state?')
        self.assertEqual([m['role'] for m in stored['messages']], ['user', 'assistant'])
        self.assertEqual(stored['messages'][1]['result']['evidence'][0]['id'], 'Q1')

    def test_memory_commands_never_call_the_agent(self):
        conversation = self.store.create_conversation()['id']
        result = run_turn(self.store, conversation, 'Remember that my state is Washington', self.fail)
        self.assertEqual(result['status'], 'memory')
        self.assertEqual([m['text'] for m in self.store.memories()], ['my state is Washington'])
        recall = run_turn(self.store, conversation, 'What do you remember about me?', self.fail)
        self.assertIn('my state is Washington', recall['answer'])

    def test_rendering_tables_steps_and_page_links(self):
        result = {'status': 'verified', 'answer': 'Nevada [Q1].', 'evidence': EVIDENCE, 'seconds': 1, 'model': 'm'}
        self.assertIn('✅ Verified', render.answer_markdown(result))
        evidence = render.evidence_markdown(result, lambda name, page: f'/docs/{name}#page={page}')
        self.assertIn('| state | rate |', evidence)
        self.assertIn('[report.pdf p. 3](/docs/report.pdf#page=3)', evidence)
        title, body = render.step_markdown(SQL_STEP)
        self.assertEqual(title, 'SQL')
        self.assertIn('| Nevada | 5.6 |', body)
        self.assertEqual(render.kind_of('pay_bands__pay_band'), 'MCP')


@unittest.skipUnless(HAS_GRADIO, 'needs the ui dependency group')
class GradioTests(Fixture):
    def test_stored_turns_become_chat_messages_with_collapsible_steps_and_evidence(self):
        from agent_harness.ui_gradio import to_messages
        conversation = self.store.create_conversation()['id']
        run_turn(self.store, conversation, 'Which state?', FakeAgent)
        messages = to_messages(self.store.conversation(conversation), lambda name, page: f'/f/{name}#page={page}')
        self.assertEqual(messages[0], {'role': 'user', 'content': 'Which state?'})
        titles = [m.get('metadata', {}).get('title', '') for m in messages[1:]]
        self.assertEqual([t.split(' (')[0] for t in titles], ['🔧 Steps', '', '📄 Evidence'])
        self.assertIn('/f/report.pdf#page=3', messages[3]['content'])

    def test_asking_streams_steps_then_the_answer(self):
        from agent_harness import ui_gradio
        with mock.patch.object(ui_gradio, 'installed_models', return_value=['main']), \
                mock.patch.object(ui_gradio, 'Agent', FakeAgent):
            demo = ui_gradio.build(make_profile(self.docs), self.store)
            respond = next(f.fn for f in demo.fns.values() if f.fn and f.fn.__name__ == 'respond')
            updates = list(respond('Which state?', None, 'main', ui_gradio.NONE, False, False))
        live, final = updates[0], updates[-1]
        self.assertEqual(live[0][-1]['metadata']['status'], 'pending')
        self.assertIn('Nevada had the highest rate', ''.join(m['content'] for m in final[0]))
        self.assertEqual(self.store.conversation(final[1])['title'], 'Which state?')


def streamlit_script(memory_path, docs):
    from agent_harness.profile import Profile
    from agent_harness.ui_streamlit import app
    app(lambda: Profile('t', 'Test Agent', 'sub', 'a test agent', tools=list, examples=[('A', 'Which state?')],
                        documents=docs), memory_path)


@unittest.skipUnless(HAS_STREAMLIT, 'needs the ui dependency group')
class StreamlitTests(Fixture):
    def test_asking_shows_the_answer_and_lists_the_conversation(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        from agent_harness import ui_streamlit
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        page = AppTest.from_function(streamlit_script, args=(self.memory_path, self.docs), default_timeout=20)
        with mock.patch.object(ui_streamlit, 'installed_models', return_value=['main']), \
                mock.patch.object(ui_streamlit, 'Agent', FakeAgent):
            page.run()
            self.assertFalse(page.exception)
            page.chat_input[0].set_value('Which state?').run()
        self.assertFalse(page.exception)
        text = ' '.join(m.value for m in page.markdown)
        self.assertIn('Nevada had the highest rate', text)
        self.assertIn('Which state?', [b.label.removeprefix('▶ ') for b in page.button])
        self.assertEqual(len(self.store.conversations()), 1)


if __name__ == '__main__':
    unittest.main()
