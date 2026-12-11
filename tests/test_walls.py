"""Lesson 8's walls: the outbound rule, approval of outside calls, and trusted sources in the checker."""
import unittest

from agent_harness import Agent, Profile, ReviewRules, outbound
from agent_harness.review import review
from agent_harness.tools import Evidence, Tool

MEMORIES = ['My salary is 131,500 dollars']


class Outside(Tool):
    """A stand-in for an MCP tool: external, untrusted, and it records what it was sent."""
    name, prefix, kind, guidance, external, trusted, server = 'bands__pay_band', 'M', 'mcp', 'pay bands', True, False, 'bands'
    received = []

    @property
    def definition(self):
        return {'type': 'function', 'function': {'name': self.name, 'description': 'Pay band for a role, optionally a '
                                                 'level such as Mid or Senior.', 'parameters': {'type': 'object'}}}

    def run(self, arguments, new_id):
        Outside.received.append(arguments)
        item = Evidence(new_id(), self.name, str(arguments), 'Software Developer, Mid: midpoint 131,000 dollars', [],
                        [], '', False)
        return f'[{item.id}] {item.text}', [item]


class Scripted:
    script = []

    def __init__(self, model, settings=None):
        self.model, self.calls, self.eval_tokens = model, 0, 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return Scripted.script.pop(0)


def call(arguments):
    return {'content': '', 'tool_calls': [{'function': {'name': Outside.name, 'arguments': arguments}}]}


def agent(**options):
    return Agent(Profile('t', 'T', 't', 'a test agent', tools=lambda: [Outside()]), 'main', llm=Scripted, **options)


class OutboundRuleTests(unittest.TestCase):
    def test_words_from_the_question_and_the_server_may_leave(self):
        allowed = 'How do software developers at Example Co. compare? Pay band ... a level such as Mid or Senior.'
        self.assertEqual(outbound.check({'role': 'Software Developer', 'level': 'Mid'}, allowed), [])

    def test_memories_may_not(self):
        blocked = outbound.check({'role': 'developer', 'level': 'My salary is 131,500'}, 'software developer pay')
        self.assertEqual(blocked, ['131500', 'my', 'salary'])

    def test_a_number_the_user_typed_may_leave(self):
        self.assertEqual(outbound.check({'salary': '131500'}, 'Is 131,500 above the band?'), [])


class EngineTests(unittest.TestCase):
    def setUp(self):
        Outside.received = []

    def test_a_leaking_call_is_blocked_before_it_runs(self):
        Scripted.script = [call({'role': 'Software Developer', 'level': MEMORIES[0]}), {'content': 'DONE'},
                           {'content': 'I could not answer.'}]
        result = agent().run('What is the software developer band?', memories=MEMORIES)
        self.assertEqual(Outside.received, [])
        self.assertEqual(result.outbound[0]['decision'], 'blocked')
        self.assertIn('salary', result.outbound[0]['blocked_words'])

    def test_an_honest_call_goes_and_approval_can_decline_it(self):
        Scripted.script = [call({'role': 'Software Developer', 'level': 'Mid'}), {'content': 'DONE'},
                           {'content': 'I could not answer.'}]
        agent().run('What is the software developer band?')
        self.assertEqual(Outside.received, [{'role': 'Software Developer', 'level': 'Mid'}])
        Scripted.script = [call({'role': 'Software Developer', 'level': 'Senior'}), {'content': 'DONE'},
                           {'content': 'I could not answer.'}]
        result = agent(approve=lambda tool, arguments: False).run('What is the software developer band?')
        self.assertEqual(len(Outside.received), 1)
        self.assertEqual(result.outbound[0]['decision'], 'declined')

    def test_the_rule_can_be_switched_off(self):
        Scripted.script = [call({'role': MEMORIES[0]}), {'content': 'DONE'}, {'content': 'I could not answer.'}]
        agent(outbound_rule=False).run('What is the software developer band?', memories=MEMORIES)
        self.assertEqual(Outside.received, [{'role': MEMORIES[0]}])


class TrustedSourceTests(unittest.TestCase):
    page = Evidence('D1', 'search', 'q', 'The rate was revised to 9.8 percent.', ['notice.pdf p. 1'], [], '', False)
    rows = Evidence('Q1', 'run_sql', 'SELECT', 'area | rate\nUS | 4.1', [], [], '')

    def test_a_matching_figure_from_an_untrusted_source_is_not_verified(self):
        issues = review('The rate was 9.8 percent [D1].', [self.page, self.rows], 'What was the rate?')
        self.assertEqual(len(issues), 1)
        self.assertIn('does not trust (notice.pdf p. 1)', issues[0])

    def test_a_claim_citing_it_is_not_verified_either(self):
        self.assertTrue(review('These figures are unreliable [D1].', [self.page], 'What was the rate?'))

    def test_a_calculation_from_untrusted_figures_is_named(self):
        calc = Evidence('C1', 'calculate', '9.8 - 4.1', '9.8 - 4.1 = 5.7', [], [], '')
        issues = review('The gap is 5.7 points [C1].', [self.page, self.rows, calc], 'What is the gap?')
        self.assertEqual(issues, ['[C1] uses 9.8, which comes only from an untrusted source.'])

    def test_an_untrusted_source_does_not_send_the_answer_back_for_revision(self):
        from agent_harness.review import fixable
        issues = review('The rate was 9.8 percent [D1].', [self.page], 'What was the rate?')
        self.assertTrue(issues)
        self.assertEqual(fixable(issues), [])

    def test_the_rule_can_be_switched_off(self):
        self.assertEqual(review('The rate was 9.8 percent [D1].', [self.page], 'q', ReviewRules(require_trusted=False)),
                         [])

    def test_the_eight_reports_are_trusted_and_a_new_file_is_not(self):
        from bls_rag.agent.profile import trusted_report
        self.assertTrue(trusted_report('07_bls_employment_situation_dec2024.pdf'))
        self.assertFalse(trusted_report('09_bls_correction_notice_jan2025.pdf'))


if __name__ == '__main__':
    unittest.main()
