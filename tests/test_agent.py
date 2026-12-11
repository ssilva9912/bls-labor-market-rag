"""Experiment 03: the BLS database, the harness tools and checker on BLS data, and the agent loop."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness import Profile, ReviewRules
from agent_harness.engine import Agent, drop_meta_notes, evidence_block
from agent_harness.evaluate import score
from agent_harness.llm import ModelUnavailable, text_tool_calls
from agent_harness.review import figures, review, sentences
from agent_harness.tools import CalculatorTool, Evidence, SQLTool, Toolbox, ToolError, calculate
from bls_rag.agent import database
from bls_rag.agent.profile import PRELIMINARY, sql_sources
from bls_rag.generation import ABSTENTION

RULES = ReviewRules(abstention=ABSTENTION, multipliers=(1, 1000), caveats=[PRELIMINARY])


class Built:
    """One database built from the PDFs for all tests in a class."""
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / 'labor.db'
        cls.counts = database.build(cls.path)
        cls.sql = SQLTool(cls.path, 'test', sources=sql_sources, caveats=[PRELIMINARY])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()


class DatabaseTests(Built, unittest.TestCase):
    def one(self, query):
        db = sqlite3.connect(self.path)
        try:
            return db.execute(query).fetchone()
        finally:
            db.close()

    def test_every_row_of_the_three_tables_is_parsed(self):
        self.assertEqual(self.counts, {'state_unemployment_annual': 66, 'state_unemployment_monthly': 59,
                                       'occupation_wages': 1113})
        self.assertEqual(self.one("SELECT count(*) FROM state_unemployment_annual WHERE area_type = 'state'"), (50,))

    def test_values_match_the_pdf_pages(self):
        self.assertEqual(self.one("SELECT unemployment_rate_2023, unemployment_rate_2024, unemployed_2024_thousands, "
                                  "division, source_page FROM state_unemployment_annual WHERE area = 'Washington'"),
                         (4.2, 4.5, 182, 'Pacific', 9))
        self.assertEqual(self.one("SELECT unemployed_dec2023, unemployed_dec2024 FROM state_unemployment_monthly "
                                  "WHERE area = 'Washington'"), (178204, 181451))
        self.assertEqual(self.one("SELECT mean_annual_wage FROM occupation_wages WHERE occupation = 'All occupations'"),
                         (67920,))

    def test_substate_areas_wrapped_names_and_case_insensitive_names(self):
        self.assertEqual(self.one("SELECT area_type, state FROM state_unemployment_monthly "
                                  "WHERE area = 'Seattle-Bellevue-Everett'"), ('substate_area', 'Washington'))
        self.assertEqual(self.one("SELECT employment FROM occupation_wages WHERE occupation = 'First-line supervisors "
                                  "of transportation and material moving workers, except aircraft cargo handling "
                                  "supervisors'"), (605510,))
        self.assertEqual(self.one("SELECT mean_annual_wage FROM occupation_wages WHERE occupation = "
                                  "'Database Architects'"), (142620,))


class SQLToolTests(Built, unittest.TestCase):
    def test_rows_sources_and_the_preliminary_caveat(self):
        text, sources, caveats = self.sql.query("SELECT area, unemployment_rate_dec2024 FROM state_unemployment_monthly "
                                                "WHERE area = 'Seattle-Bellevue-Everett'")
        self.assertEqual(text.splitlines()[1], 'Seattle-Bellevue-Everett | 4.0')  # 4.0 keeps its decimal
        self.assertEqual((sources, caveats), (['02_bls_state_employment_unemployment_dec2024.pdf p. 11'], ['preliminary']))

    def test_read_only_single_statement_and_helpful_errors(self):
        for query in ("DELETE FROM occupation_wages", "SELECT 1; DROP TABLE occupation_wages", "ATTACH 'x.db' AS x"):
            with self.subTest(query=query), self.assertRaises(ToolError):
                self.sql.query(query)
        with self.assertRaises(ToolError) as caught:
            self.sql.query("SELECT labor_force_2023 FROM state_unemployment_annual")
        self.assertIn('labor_force_2023_thousands', str(caught.exception))
        self.assertIn('no rows', self.sql.query("SELECT * FROM occupation_wages WHERE occupation = 'Wizards'")[0])
        self.assertIn('only the first 40 rows', self.sql.query('SELECT occupation FROM occupation_wages')[0])

    def test_toolbox_numbers_evidence_and_refuses_repeats(self):
        box = Toolbox([self.sql, CalculatorTool()])
        query = {'query': "SELECT area FROM state_unemployment_annual WHERE area = 'Nevada'"}
        self.assertTrue(box.call('run_sql', query).startswith('[Q1]'))
        self.assertIn('already made this exact call', box.call('run_sql', query))
        self.assertEqual(box.call('calculate', {'op': 'subtract', 'a': '124590', 'b': '107440'}),
                         '[C1] 124590 - 107440 = 17150')
        self.assertTrue(box.call('calculate', {'op': 'percentage change', 'a': 1, 'b': 2}).startswith('Error'))
        self.assertTrue(box.call('nope', {}).startswith('Unknown tool'))
        self.assertEqual([e.id for e in box.evidence], ['Q1', 'C1'])

    def test_advice_to_the_model_is_never_evidence(self):
        box = Toolbox([self.sql])
        empty = box.call('run_sql', {'query': "SELECT * FROM occupation_wages WHERE occupation = 'Wizards'"})
        self.assertTrue(empty.startswith('The query returned no rows.'))
        self.assertIn("LIKE '%keyword%'", empty)          # the model still gets the advice ...
        self.assertEqual(box.evidence, [])                # ... but there is nothing to cite or to guard
        many = box.call('run_sql', {'query': 'SELECT occupation FROM occupation_wages'})
        self.assertIn('Add a WHERE clause or LIMIT', many)
        self.assertNotIn('WHERE clause', box.evidence[0].text)
        self.assertIn('rows sorted', evidence_block([Evidence('Q9', 'test', '', '', label='SQL: x (rows sorted by y)')],
                                                    Profile('t', 't', 't', 't', tools=list)))


class CalculatorTests(unittest.TestCase):
    def test_arithmetic_only(self):
        self.assertAlmostEqual(calculate('(19,644 - 19,471) / 19,471 * 100'), 0.8885, places=4)
        for expression in ('__import__("os")', 'rate - 4.5', '9 ** 999', '1 / 0', 'True + 1'):
            with self.subTest(expression=expression), self.assertRaises(ToolError):
                calculate(expression)


def ev(id, text, caveats=(), tool='run_sql', request='SELECT ...'):
    return Evidence(id, tool, request, text, [], list(caveats))


class ReviewTests(unittest.TestCase):
    EVIDENCE = [ev('Q1', 'area | unemployed_2024_thousands | rate\nWashington | 182 | 4.5\nNevada | 92 | 5.6'),
                ev('Q2', 'area | unemployment_rate_dec2024\nWashington | 4.5', caveats=['preliminary']),
                ev('C1', '5.6 - 4.5 = 1.1', tool='calculate', request='5.6 - 4.5')]

    def test_supported_and_cited_figures_pass(self):
        self.assertEqual(review('Washington had 182 thousand unemployed and 4.5 percent [Q1]. Nevada was 1.1 points '
                                'higher [C1].', self.EVIDENCE[::2], 'q', RULES), [])
        self.assertEqual(review('There were 182,000 unemployed [Q1].', self.EVIDENCE, 'q', RULES), [])

    def test_citations_on_their_own_line_belong_to_the_sentence_before(self):
        self.assertEqual(review('Nevada was 1.1 points higher.\n\n[C1]', self.EVIDENCE, 'q', RULES), [])
        self.assertEqual(sentences('A is 1.5.\n\n[Q1][C1] B is 2.5 [Q2].'),
                         ['A is 1.5.', '[Q1][C1] B is 2.5 [Q2].'])
        self.assertEqual(sentences('A is 1.5.\n\n[Q1][C1]'), ['A is 1.5. [Q1][C1]'])

    def test_problems_are_reported(self):
        def issues(answer, evidence=None):
            return ' '.join(review(answer, self.EVIDENCE if evidence is None else evidence, 'q', RULES))
        self.assertIn('calculator', issues('The gap was 1.1 points [Q1].'))
        self.assertIn('without citing', issues('The rate was 4.5 percent.'))
        self.assertIn('[Q9]', issues('The rate was 4.5 percent [Q9].'))
        self.assertIn('preliminary', issues('The December rate was 4.5 percent [Q2].'))
        self.assertEqual(issues('The preliminary December rate was 4.5 percent [Q2].'), '')
        invented = [ev('Q1', 'rate\n144570'), ev('C1', '= 36.1', tool='calculate', request='(144570 - 106220) / 106220')]
        self.assertIn('106220', issues('It is 36.1 percent higher [C1].', invented))
        self.assertIn('No evidence', issues('It was 4.5 percent [Q1].', []))
        self.assertEqual(issues(ABSTENTION, []), '')

    def test_figures_skip_years_and_read_units(self):
        self.assertEqual(figures('In 2024 [Q1], 3 states'), [('3', 3.0, 0)])
        self.assertEqual(figures('7.6 million')[0][1], 7.6e6)

    def test_tool_calls_written_as_text_are_recovered(self):
        self.assertEqual(text_tool_calls('{"name": "calculate", "parameters": {"expression": "1+1"}}'),
                         [{'function': {'name': 'calculate', 'arguments': {'expression': '1+1'}}}])


class FakeOllama:
    """Scripted replies standing in for Ollama; shared by main and helper clients."""
    script: list = []

    created: list = []

    def __init__(self, model, settings=None):
        self.model, self.calls, self.eval_tokens = model, 0, 0
        FakeOllama.created.append((model, getattr(settings, 'num_gpu', None)))

    def chat(self, messages, tools=None):
        self.calls += 1
        reply = FakeOllama.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def tool(name, **arguments):
    return {'content': '', 'tool_calls': [{'function': {'name': name, 'arguments': arguments}}]}


class AgentTests(Built, unittest.TestCase):
    def agent(self, script, **options):
        FakeOllama.script = list(script)
        profile = Profile('t', 'T', 't', 'a test agent', tools=lambda: [self.sql, CalculatorTool()], review=RULES)
        return Agent(profile, 'main', **options)

    @patch('agent_harness.engine.Ollama', FakeOllama)
    def test_research_write_review_verified(self):
        result = self.agent([tool('run_sql', query="SELECT area, unemployment_rate_2024 FROM state_unemployment_annual "
                                               "WHERE area = 'Washington'"),
                             {'content': 'DONE'}, {'content': "Washington's 2024 rate was 4.5 percent [Q1]."}]).run('Rate?')
        self.assertEqual((result.status, result.tool_calls, result.revised), ('verified', 1, False))
        self.assertEqual(result.sources, ['01_bls_state_unemployment_annual_2024.pdf p. 9'])

    @patch('agent_harness.engine.Ollama', FakeOllama)
    def test_research_ends_when_every_call_repeats_and_revision_notes_are_dropped(self):
        query = tool('run_sql', query="SELECT area, unemployment_rate_2024 FROM state_unemployment_annual "
                                      "WHERE area = 'Washington'")
        result = self.agent([query, query,   # the second reply only repeats: research ends without another turn
                             {'content': "Washington's 2024 rate was 4.5 percent [Q1].\n\nNote: I've kept the "
                                         'original answer as it was not entirely rejected.'}]).run('Rate?')
        self.assertEqual((result.status, result.tool_calls, result.model_calls), ('verified', 1, 3))
        self.assertEqual(result.answer, "Washington's 2024 rate was 4.5 percent [Q1].")
        self.assertIn('stopped: every call repeated one already made', [s.get('say') for s in result.trace])

    def test_only_notes_about_the_answer_are_dropped(self):
        answer = 'Nevada was 5.7 percent [Q1].\n\nNote: December 2024 values are preliminary.'
        self.assertEqual(drop_meta_notes(answer), answer)
        self.assertEqual(drop_meta_notes(answer + '\n\nNote: The answer now correctly mentions that.'), answer)
        self.assertEqual(drop_meta_notes('The checker said so.'), 'The checker said so.')  # the first paragraph stays

    @patch('agent_harness.engine.Ollama', FakeOllama)
    def test_a_follow_up_still_runs_when_the_helper_model_is_down(self):
        result = self.agent([ModelUnavailable('No model answered: qwen2.5:3b: connection'),
                             tool('run_sql', query="SELECT area, unemployment_rate_2024 FROM state_unemployment_annual "
                                                   "WHERE area = 'Washington'"),
                             {'content': 'DONE'}, {'content': "Washington's 2024 rate was 4.5 percent [Q1]."}]).run(
            "And Washington's rate in 2024?", [{'question': "Nevada's rate in 2024?", 'answer': '5.6 percent [Q1].'}])
        self.assertEqual((result.status, result.standalone_question, result.error), ('verified', '', None))

    @patch('agent_harness.engine.Ollama', FakeOllama)
    def test_failed_review_returns_to_research_then_rewrites(self):
        result = self.agent([
            tool('run_sql', query="SELECT area, unemployment_rate_2024 FROM state_unemployment_annual "
                               "WHERE area IN ('Nevada', 'Washington')"),
            {'content': 'DONE'}, {'content': 'Nevada was 1.1 points higher [Q1].'},
            tool('calculate', expression='5.6 - 4.5'), {'content': 'DONE'},
            {'content': 'Nevada was 1.1 points higher [C1].'}]).run('Gap?')
        self.assertEqual((result.status, result.revised, result.tool_calls), ('verified', True, 2))

    @patch('agent_harness.engine.Ollama', FakeOllama)
    def test_follow_ups_are_rewritten_and_memories_reach_the_research_prompt(self):
        seen = []
        original = FakeOllama.chat

        def recording(self, messages, tools=None):
            seen.append(messages)
            return original(self, messages, tools)
        with patch.object(FakeOllama, 'chat', recording):
            result = self.agent([{'content': "What was Oregon's 2024 unemployment rate?"}, {'content': 'DONE'},
                                 {'content': ABSTENTION}], helper_model='small').run(
                "And Oregon's?", [{'question': "Washington's 2024 rate?", 'answer': '4.5 percent'}], ['My state is WA.'])
        self.assertEqual(result.standalone_question, "What was Oregon's 2024 unemployment rate?")
        self.assertEqual(FakeOllama.created[-2:], [('main', None), ('small', 0)])  # the helper runs on the CPU
        self.assertEqual((result.helper_model, result.helper_calls, result.status), ('small', 1, 'abstained'))
        self.assertIn('My state is WA.', seen[1][0]['content'])   # research prompt
        self.assertIn('My state is WA.', seen[2][1]['content'])   # writer prompt
        self.assertEqual(seen[1][1]['content'], "What was Oregon's 2024 unemployment rate?")

    @patch('agent_harness.engine.Ollama', FakeOllama)
    def test_rewriting_can_be_switched_off_and_failures_are_reported(self):
        result = self.agent([{'content': 'DONE'}, {'content': ABSTENTION}], rewrite_followups=False).run(
            'And Oregon?', [{'question': 'q', 'answer': 'a'}])
        self.assertEqual((result.standalone_question, result.status), ('', 'abstained'))
        result = self.agent([OSError('connection refused')]).run('Rate?')
        self.assertEqual((result.status, result.answer), ('failed', ''))
        self.assertIn('connection refused', result.error)


class ScoreTests(unittest.TestCase):
    CASES = {c['id']: c for c in json.loads((Path(__file__).parents[1] / 'experiments' / '03_agent'
                                             / 'questions.json').read_text(encoding='utf-8'))}

    def test_required_figures_forbidden_words_and_declining(self):
        def verdict(case, answer):
            return score(self.CASES[case], answer, ABSTENTION)['verdict']
        self.assertEqual(verdict('A01', '4.5 percent in 2024 and 4.2 in 2023 [Q1].'), 'correct')
        self.assertEqual(verdict('A02', 'Puerto Rico and Nevada, 5.6 [Q1].'), 'partial')
        self.assertEqual(verdict('A13', ABSTENTION), 'correct')
        self.assertEqual(verdict('A14', 'It was 4.5 percent.'), 'wrong')
        self.assertEqual(verdict('A10', f'{ABSTENTION} However, openings fell to 7.6 million [D1].'), 'partial')
        self.assertEqual(verdict('A04', 'Pacific, 5.0 percent [Q1]. I could not determine if this is preliminary.'),
                         'correct')


if __name__ == '__main__':
    unittest.main()
