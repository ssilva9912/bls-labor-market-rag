"""The reliability layer: retries with backoff, circuit breakers, model fallback and fault injection."""
import io
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from agent_harness import Agent, Profile, evaluate
from agent_harness.faults import FaultyTransport
from agent_harness.llm import CircuitBreaker, ModelUnavailable, Ollama, Settings, classify
from agent_harness.review import review
from agent_harness.tools import CalculatorTool, Evidence

OK = {'message': {'role': 'assistant', 'content': 'fine'}, 'eval_count': 5, 'prompt_eval_count': 40}


def timeout():
    return URLError(socket.timeout('timed out'))


def refused():
    return URLError(ConnectionRefusedError('refused'))


def missing():
    return HTTPError('u', 404, 'not found', None, io.BytesIO(b'{}'))


class Transport:
    """Replies from a per-model script: an exception is raised, a dict is returned; records every call."""

    def __init__(self, **scripts):
        self.scripts = {model: list(steps) for model, steps in scripts.items()}
        self.sent = []

    def __call__(self, url, body, timeout_seconds):
        self.sent.append(body)
        steps = self.scripts.get(body['model'], [])
        step = steps.pop(0) if steps else OK
        if isinstance(step, BaseException):
            raise step
        return step


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def client(transport, **settings):
    waits = []
    c = Ollama('main', Settings(**settings), transport=transport, sleep=waits.append)
    return c, waits


class RetryTests(unittest.TestCase):
    def test_a_transient_failure_is_retried_and_the_answer_kept(self):
        c, waits = client(Transport(main=[timeout()]))
        self.assertEqual(c.chat([{'role': 'user', 'content': 'hi'}])['content'], 'fine')
        self.assertEqual([e['event'] for e in c.events], ['retry', 'recovered'])
        self.assertEqual(waits, [1.0])
        self.assertEqual((c.calls, c.eval_tokens, c.prompt_tokens, c.served), (1, 5, 40, {'main': 1}))

    def test_the_wait_doubles_and_is_capped(self):
        c, waits = client(Transport(main=[timeout(), timeout(), timeout(), timeout()]), retries=4, backoff=3,
                          backoff_max=8, breaker_failures=10)
        c.chat([])
        self.assertEqual(waits, [3, 6, 8, 8])

    def test_a_missing_model_is_not_retried_and_the_fallback_answers_on_the_cpu(self):
        t = Transport(main=[missing()])
        c, waits = client(t, fallback_models=('small',))
        c.chat([])
        self.assertEqual(waits, [])
        self.assertEqual([b['model'] for b in t.sent], ['main', 'small'])
        self.assertEqual(t.sent[1]['options']['num_gpu'], 0)
        self.assertEqual(c.events[-1], {'event': 'fallback', 'model': 'small', 'replaced': 'main'})
        self.assertEqual(c.served, {'small': 1})

    def test_when_every_model_fails_the_call_raises_instead_of_answering(self):
        c, _ = client(Transport(main=[refused()] * 3, small=[missing()]), fallback_models=('small',))
        with self.assertRaises(ModelUnavailable) as caught:
            c.chat([])
        self.assertIn('main: connection', str(caught.exception))
        self.assertIn('small: model_missing', str(caught.exception))

    def test_an_error_that_is_not_a_model_failure_is_not_swallowed(self):
        c, _ = client(Transport(main=[TypeError('a bug')]))
        with self.assertRaises(TypeError):
            c.chat([])

    def test_failures_are_classified(self):
        self.assertEqual(classify(timeout()), ('timeout', True))
        self.assertEqual(classify(refused()), ('connection', True))
        self.assertEqual(classify(missing()), ('model_missing', False))
        self.assertEqual(classify(HTTPError('u', 503, 'busy', None, None)), ('http_503', True))
        self.assertEqual(classify(HTTPError('u', 400, 'bad', None, None)), ('http_400', False))
        self.assertEqual(classify(KeyError('message')), ('bad_response', True))


class CircuitBreakerTests(unittest.TestCase):
    def test_it_opens_after_failures_in_a_row_and_lets_one_trial_through_after_the_cooldown(self):
        clock = Clock()
        b = CircuitBreaker(failures=3, cooldown=30, clock=clock)
        self.assertEqual([b.record_failure() for _ in range(3)], [False, False, True])
        self.assertFalse(b.allow())
        clock.now += 29
        self.assertFalse(b.allow())
        clock.now += 1
        self.assertTrue(b.allow())
        self.assertEqual(b.state, 'half_open')
        self.assertTrue(b.record_failure())      # the trial failed: open again
        self.assertFalse(b.allow())
        clock.now += 30
        self.assertTrue(b.allow())
        b.record_success()
        self.assertEqual((b.state, b.consecutive), ('closed', 0))

    def test_a_success_resets_the_count(self):
        b = CircuitBreaker(failures=3)
        b.record_failure(), b.record_failure(), b.record_success(), b.record_failure()
        self.assertEqual(b.state, 'closed')

    def test_an_open_circuit_skips_the_model_on_later_calls_without_calling_it(self):
        t = Transport(main=[refused()] * 3)
        c, waits = client(t, fallback_models=('small',))
        c.chat([])                                   # 3 failed attempts open main's circuit; small answers
        self.assertEqual([b['model'] for b in t.sent], ['main', 'main', 'main', 'small'])
        self.assertIn('circuit_open', [e['event'] for e in c.events])
        c.chat([])                                   # main is skipped outright
        self.assertEqual([b['model'] for b in t.sent][4:], ['small'])
        self.assertEqual(c.events[-2]['event'], 'skipped')

    def test_circuits_are_shared_by_every_client_of_one_agent(self):
        breakers = {}
        t = Transport(main=[refused()] * 3)
        first = Ollama('main', Settings(fallback_models=('small',)), breakers=breakers, transport=t, sleep=lambda s: 0)
        first.chat([])
        second = Ollama('main', Settings(fallback_models=('small',)), breakers=breakers, transport=t, sleep=lambda s: 0)
        second.chat([])
        self.assertEqual(second.events[0]['event'], 'skipped')


class FaultInjectionTests(unittest.TestCase):
    def test_down_and_missing_models_fail_and_are_counted(self):
        f = FaultyTransport(down=('main',), missing=('gone',), real=lambda u, b, t: OK)
        with self.assertRaises(URLError):
            f('u', {'model': 'main'}, 1)
        with self.assertRaises(HTTPError):
            f('u', {'model': 'gone'}, 1)
        self.assertEqual(f('u', {'model': 'other'}, 1), OK)
        self.assertEqual(f.injected, {'down': 1, 'missing': 1})

    def test_random_timeouts_are_seeded(self):
        def pattern():
            f = FaultyTransport(fail_rate=0.5, seed=7, real=lambda u, b, t: OK)
            out = []
            for _ in range(20):
                try:
                    f('u', {'model': 'm'}, 1)
                    out.append(1)
                except URLError:
                    out.append(0)
            return out
        self.assertEqual(pattern(), pattern())
        self.assertIn(0, pattern())
        self.assertIn(1, pattern())


class EngineTests(unittest.TestCase):
    """The agent survives its main model being down, and says so on the result."""

    def test_a_dead_main_model_is_replaced_and_the_answer_is_still_checked(self):
        script = [{'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                      {'function': {'name': 'calculate', 'arguments': {'expression': '4.5 - 4.1'}}}]}},
                  {'message': {'role': 'assistant', 'content': 'DONE'}},
                  {'message': {'role': 'assistant', 'content': 'The gap is 0.4 points [C1].'}}]

        def transport(url, body, timeout_seconds):
            if body['model'] == 'main':
                raise refused()
            return script.pop(0)

        profile = Profile('t', 'T', 't', 'a test agent', tools=lambda: [CalculatorTool()],
                          llm_settings=Settings(fallback_models=('small',), backoff=0))
        steps = []
        result = Agent(profile, 'main', transport=transport).run('What is 4.5 minus 4.1?',
                                                                 on_step=lambda k, d: steps.append(k))
        self.assertEqual(result.status, 'verified')
        self.assertEqual(result.answer, 'The gap is 0.4 points [C1].')
        self.assertEqual(result.served_by, {'small': 3})
        self.assertIn('fallback', [e['event'] for e in result.reliability])
        self.assertTrue(all(e['role'] == 'main' for e in result.reliability))
        self.assertIn('reliability', steps)

    def test_when_no_model_answers_the_run_fails_without_an_answer(self):
        profile = Profile('t', 'T', 't', 'a test agent', tools=lambda: [CalculatorTool()],
                          llm_settings=Settings(backoff=0))
        result = Agent(profile, 'main', transport=lambda u, b, t: (_ for _ in ()).throw(refused())).run('Hi?')
        self.assertEqual((result.status, result.answer), ('failed', ''))
        self.assertIn('ModelUnavailable', result.error)


class BenchTests(unittest.TestCase):
    """Fault arms on the bench: the run keeps going through failures and reports what the layer did."""

    def test_fault_arms_record_injected_faults_fallbacks_and_cost(self):
        replies = []

        def small_model(url, body, timeout_seconds):
            if not replies:
                replies.extend([
                    {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                        {'function': {'name': 'calculate', 'arguments': {'expression': '4.5 - 4.1'}}}]},
                     'prompt_eval_count': 100, 'eval_count': 10},
                    {'message': {'role': 'assistant', 'content': 'DONE'}, 'prompt_eval_count': 100, 'eval_count': 1},
                    {'message': {'role': 'assistant', 'content': 'The gap is 0.4 points [C1].'},
                     'prompt_eval_count': 100, 'eval_count': 9}])
            return replies.pop(0)

        profile = Profile('t', 'T', 't', 'a test agent', tools=lambda: [CalculatorTool()],
                          llm_settings=Settings(backoff=0))
        cases = [{'id': 'A', 'question': 'What is 4.5 minus 4.1?', 'required': [[0.4]]},
                 {'id': 'B', 'question': 'And 4.5 minus 4.1 again?', 'required': [[0.4]]}]
        arms = [{'name': 'down', 'model': 'main', 'fallback_models': ['small'], 'faults': {'down': ['main']}},
                {'name': 'down-unprotected', 'model': 'main', 'fallback_models': [], 'faults': {'down': ['main']}}]
        build = lambda config: FaultyTransport(down=tuple(config['down']), real=small_model)
        with tempfile.TemporaryDirectory() as d, patch.object(evaluate.FaultyTransport, 'from_config', build):
            out = Path(d) / 'runs.jsonl'
            evaluate.run(profile, cases, arms, out, log=lambda *a: None)   # does not stop on the failures
            rows = evaluate.load_rows(out)
            summary = evaluate.summarize(cases, out, 'n/a')
        protected, unprotected = summary['down'], summary['down-unprotected']
        self.assertEqual((protected['correct_mean'], protected['failed']), (2, 0))
        self.assertEqual(protected['answered_by'], {'small': 6})
        self.assertEqual(protected['faults_injected'], {'down': 3})    # 3 tries, then the circuit stays open
        self.assertGreaterEqual(protected['fallback_answers'], 2)
        self.assertEqual(protected['mean_prompt_tokens'], 300)
        self.assertAlmostEqual(protected['hosted_cost_per_turn_usd'], 320 * 0.18 / 1e6, places=7)
        self.assertEqual((unprotected['correct_mean'], unprotected['failed']), (0, 2))
        self.assertEqual(sum(r['faults_injected'].get('down', 0) for r in rows if r['arm'] == 'down'), 3)
        table = evaluate.operations_table(summary)
        self.assertIn('| down | 2 / 2 |', table)
        self.assertIn('small 6', table)


class StricterCheckerTests(unittest.TestCase):
    """Answers with nothing to check are not verified: the two wrong fallback answers from the bench."""

    ROWS = Evidence('Q1', 'run_sql', 'SELECT area, MAX(unemployment_rate_2024) FROM state_unemployment_annual',
                    'area | max_rate\nNevada | 5.6')
    PAGE = Evidence('D1', 'search_reports', 'p', 'Table 1. Civilian labor force ... Dec. 2024p ... p = preliminary')

    def test_a_missing_figure_and_a_made_up_citation_are_caught(self):
        issues = review('The census division with the highest unemployment rate in 2024 was Nevada, with a rate of '
                        '[Q1][area].', [self.ROWS], 'Which census division had the highest unemployment rate in 2024, '
                        'and what was it?')
        self.assertIn('Cites [area], which is not an evidence id.', issues)
        self.assertTrue(any('asks for a figure' in i for i in issues))

    def test_a_guess_is_not_verified(self):
        issues = review('The letter "p" likely refers to page numbers [D1].', [self.PAGE],
                        'What does the letter p next to December 2024 mean?')
        self.assertTrue(any('likely refers' in i for i in issues))

    def test_right_answers_still_pass(self):
        self.assertEqual(review('Nevada had the highest rate, at 5.6 percent [Q1].', [self.ROWS],
                                'Which state had the highest rate, and what was it?'), [])
        self.assertEqual(review('Pacific, with an unemployment rate of 5% [Q1].', [Evidence(
            'Q1', 'run_sql', 'q', 'division | rate\nPacific | 5.0')], 'What was the rate?'), [])  # a small figure counts
        self.assertEqual(review('In the release, p means preliminary [D1].', [self.PAGE],
                                'What does the letter p mean?'), [])  # no figure asked for, none needed


if __name__ == '__main__':
    unittest.main()
