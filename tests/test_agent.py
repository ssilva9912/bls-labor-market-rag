import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from bls_rag.agent import database, workflow
from bls_rag.agent.evaluate import score
from bls_rag.agent.tools import Evidence, Toolbox, ToolError, calculate, run_sql
from bls_rag.generation import ABSTENTION


class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / 'labor.db'
        cls.counts = database.build(cls.path)
        cls.db = sqlite3.connect(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        cls.directory.cleanup()

    def one(self, sql):
        return self.db.execute(sql).fetchone()

    def test_every_row_of_the_three_tables_is_parsed(self):
        self.assertEqual(self.counts, {'state_unemployment_annual': 66, 'state_unemployment_monthly': 59,
                                       'occupation_wages': 1113})
        self.assertEqual(self.one("SELECT count(*) FROM state_unemployment_annual WHERE area_type = 'state'"), (50,))
        self.assertEqual(self.one("SELECT count(*) FROM state_unemployment_monthly WHERE area_type = 'state'"), (50,))

    def test_values_match_the_pdf_pages(self):
        self.assertEqual(self.one("SELECT unemployment_rate_2023, unemployment_rate_2024, unemployed_2024_thousands, "
                                  "division, source_page FROM state_unemployment_annual WHERE area = 'Washington'"),
                         (4.2, 4.5, 182, 'Pacific', 9))
        self.assertEqual(self.one("SELECT unemployed_dec2023, unemployed_dec2024, unemployment_rate_dec2024 "
                                  "FROM state_unemployment_monthly WHERE area = 'Washington'"), (178204, 181451, 4.5))
        self.assertEqual(self.one("SELECT employment, mean_hourly_wage, mean_annual_wage FROM occupation_wages "
                                  "WHERE occupation = 'All occupations'"), (154187380, 32.66, 67920))
        self.assertEqual(self.one("SELECT area_type, rate_2024_error_low FROM state_unemployment_annual "
                                  "WHERE area = 'Puerto Rico'"), ('territory', None))

    def test_substate_areas_keep_their_state_and_names_lose_footnotes(self):
        self.assertEqual(self.one("SELECT area_type, state FROM state_unemployment_monthly "
                                  "WHERE area = 'Seattle-Bellevue-Everett'"), ('substate_area', 'Washington'))
        self.assertEqual(self.one("SELECT state FROM state_unemployment_monthly WHERE area = 'New York City'"),
                         ('New York',))

    def test_wrapped_occupation_names_are_joined(self):
        self.assertEqual(self.one("SELECT employment FROM occupation_wages WHERE occupation = 'First-line supervisors "
                                  "of transportation and material moving workers, except aircraft cargo handling "
                                  "supervisors'"), (605510,))
        self.assertEqual(self.one("SELECT count(*) FROM occupation_wages "
                                  "WHERE substr(occupation, 1, 1) = lower(substr(occupation, 1, 1))"), (0,))

    def test_names_match_case_insensitively(self):
        self.assertEqual(self.one("SELECT mean_annual_wage FROM occupation_wages WHERE occupation = "
                                  "'Database Architects'"), (142620,))


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / 'labor.db'
        database.build(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_sql_returns_rows_sources_and_the_preliminary_caveat(self):
        text, sources, caveats = run_sql("SELECT area, unemployment_rate_dec2024 FROM state_unemployment_monthly "
                                         "WHERE area = 'Washington'", self.path)
        self.assertIn('Washington | 4.5', text)
        self.assertEqual(caveats, ['preliminary'])
        _, sources, caveats = run_sql("SELECT area, source_file, source_page FROM state_unemployment_annual "
                                      "WHERE area = 'Nevada'", self.path)
        self.assertEqual((sources, caveats), (['01_bls_state_unemployment_annual_2024.pdf p. 9'], []))

    def test_sql_hides_float_noise_and_caps_rows(self):
        text, _, _ = run_sql('SELECT 5.6 - 4.5 AS difference', self.path)
        self.assertEqual(text.splitlines()[1], '1.1')
        text, _, _ = run_sql('SELECT occupation FROM occupation_wages', self.path)
        self.assertIn('only the first 40 rows', text)

    def test_sql_is_read_only_and_single_statement(self):
        for query in ("DELETE FROM occupation_wages", "SELECT 1; DROP TABLE occupation_wages",
                      "UPDATE state_unemployment_annual SET area = 'x'", "ATTACH 'x.db' AS x"):
            with self.subTest(query=query), self.assertRaises(ToolError):
                run_sql(query, self.path)
        with self.assertRaises(ToolError):
            run_sql("SELECT * FROM no_such_table", self.path)

    def test_whole_number_rates_keep_their_decimal(self):
        text, _, _ = run_sql("SELECT unemployment_rate_dec2024 FROM state_unemployment_monthly "
                             "WHERE area = 'Seattle-Bellevue-Everett'", self.path)
        self.assertEqual(text.splitlines()[1], '4.0')

    def test_unknown_columns_list_the_real_ones(self):
        with self.assertRaises(ToolError) as caught:
            run_sql("SELECT labor_force_2023 FROM state_unemployment_annual", self.path)
        self.assertIn('labor_force_2023_thousands', str(caught.exception))

    def test_repeated_calls_are_not_rerun(self):
        box = Toolbox(self.path)
        query = {'query': "SELECT area FROM state_unemployment_annual WHERE area = 'Nevada'"}
        self.assertTrue(box.call('run_sql', query).startswith('[Q1]'))
        self.assertIn('already made this exact call', box.call('run_sql', query))
        self.assertEqual(len(box.evidence), 1)

    def test_empty_results_suggest_like(self):
        text, _, _ = run_sql("SELECT * FROM occupation_wages WHERE occupation = 'Wizards'", self.path)
        self.assertIn('LIKE', text)

    def test_calculator_does_arithmetic_only(self):
        self.assertAlmostEqual(calculate('(19,644 - 19,471) / 19,471 * 100'), 0.8885, places=4)
        self.assertEqual(calculate('round($144,570 - $67,920)'), 76650)
        for expression in ('__import__("os")', 'rate_2024 - 4.5', '9 ** 999', '1 / 0', '"a" * 3'):
            with self.subTest(expression=expression), self.assertRaises(ToolError):
                calculate(expression)

    def test_toolbox_numbers_evidence_and_returns_errors_as_text(self):
        box = Toolbox(self.path, search=lambda q: [{'source': 'a.pdf', 'page': 2, 'content': 'p = preliminary'}])
        self.assertTrue(box.call('run_sql', {'query': "SELECT area FROM state_unemployment_annual LIMIT 1"})
                        .startswith('[Q1]'))
        self.assertIn('[D1] a.pdf, page 2', box.call('search_reports', {'query': 'p'}))
        self.assertEqual(box.call('calculate', {'expression': '5.6 - 4.5'}), '[C1] 5.6 - 4.5 = 1.1')
        self.assertTrue(box.call('calculate', {'num1': 1}).startswith('Error'))
        # The shape Llama 3.1 8B tends to use is accepted for the four basic operations, with plain numbers only.
        self.assertEqual(box.call('calculate', {'op': 'subtract', 'a': '124590', 'b': '107440'}),
                         '[C2] 124590 - 107440 = 17150')
        self.assertTrue(box.call('calculate', {'op': 'subtract', 'a': '[Q1] rate', 'b': 4}).startswith('Error'))
        self.assertTrue(box.call('calculate', {'op': 'percentage change', 'a': 1, 'b': 2}).startswith('Error'))
        self.assertTrue(box.call('run_sql', {'query': 'DROP TABLE x'}).startswith('Error'))
        self.assertEqual([e.id for e in box.evidence], ['Q1', 'D1', 'C1', 'C2'])


def evidence(id, text, caveats=()):
    return Evidence(id, 'run_sql', 'SELECT ...', text, [], list(caveats))


class ReviewTests(unittest.TestCase):
    EVIDENCE = [evidence('Q1', 'area | unemployed_2024_thousands | unemployment_rate_2024\nWashington | 182 | 4.5\nNevada | 92 | 5.6'),
                evidence('Q2', 'area | unemployment_rate_dec2024\nWashington | 4.5', caveats=['preliminary']),
                Evidence('C1', 'calculate', '5.6 - 4.5', '5.6 - 4.5 = 1.1')]

    def test_supported_and_cited_figures_pass(self):
        answer = 'Washington had 182 thousand unemployed and a 4.5 percent rate in 2024 [Q1]. It was 1.1 points lower [C1].'
        self.assertEqual(workflow.review(answer, self.EVIDENCE[::2], 'question'), [])
        self.assertEqual(workflow.review('There were 182,000 unemployed [Q1].', self.EVIDENCE, 'q'), [])

    def test_figures_must_be_in_the_evidence_their_sentence_cites(self):
        issues = workflow.review('The gap was 1.1 points [Q1].', self.EVIDENCE, 'question')
        self.assertTrue(any('"1.1"' in i and 'calculator' in i for i in issues))

    def test_uncited_figures_unknown_ids_and_missing_caveats_are_flagged(self):
        issues = workflow.review('The rate was 4.5 percent.', self.EVIDENCE, 'q')
        self.assertTrue(any('without citing' in i for i in issues))
        issues = workflow.review('The rate was 4.5 percent [Q9].', self.EVIDENCE, 'q')
        self.assertTrue(any('[Q9]' in i for i in issues))
        issues = workflow.review('The December rate was 4.5 percent [Q2].', self.EVIDENCE, 'q')
        self.assertTrue(any('preliminary' in i for i in issues))
        self.assertEqual(workflow.review('The preliminary December rate was 4.5 percent [Q2].', self.EVIDENCE, 'q'), [])

    def test_calculations_on_invented_inputs_are_flagged(self):
        evidence = self.EVIDENCE[:1] + [Evidence('C1', 'calculate', '(144570 - 106220) / 106220 * 100',
                                                 '(144570 - 106220) / 106220 * 100 = 36.1043')]
        issues = workflow.review('It is 36.10 percent higher [C1].', evidence, 'q')
        self.assertTrue(any('106220' in i for i in issues))
        chained = self.EVIDENCE + [Evidence('C2', 'calculate', '1.1 / 4.5 * 100', '1.1 / 4.5 * 100 = 24.4444')]
        self.assertEqual(workflow.review('That is 24.44 percent of the rate [C2].', chained, 'q'), [])

    def test_abstention_passes_and_figures_without_evidence_fail(self):
        self.assertEqual(workflow.review(ABSTENTION, [], 'q'), [])
        self.assertTrue(workflow.review('It was 4.5 percent [Q1].', [], 'q'))

    def test_years_and_small_counts_are_not_treated_as_figures(self):
        self.assertEqual(workflow.figures('In 2024 [Q1], 3 states'), [('3', 3.0, 0)])
        self.assertEqual(workflow.figures('7.6 million')[0][1], 7.6e6)

    def test_tool_calls_written_as_text_are_recovered(self):
        calls = workflow.text_tool_calls('{"name": "calculate", "parameters": {"expression": "1+1"}}')
        self.assertEqual(calls, [{'function': {'name': 'calculate', 'arguments': {'expression': '1+1'}}}])


class FakeClient:
    """Scripted replies standing in for Ollama."""
    model = 'fake'

    def __init__(self, replies):
        self.replies, self.calls, self.eval_tokens = list(replies), 0, 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return self.replies.pop(0)


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / 'labor.db'
        database.build(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def tool(self, name, **arguments):
        return {'content': '', 'tool_calls': [{'function': {'name': name, 'arguments': arguments}}]}

    def test_research_write_review_verified(self):
        client = FakeClient([
            self.tool('run_sql', query="SELECT area, unemployment_rate_2024 FROM state_unemployment_annual "
                                       "WHERE area = 'Washington'"),
            {'content': 'DONE'},
            {'content': "Washington's 2024 annual rate was 4.5 percent [Q1]."}])
        result = workflow.run('Rate?', client=client, toolbox=Toolbox(self.path))
        self.assertEqual((result.status, result.tool_calls, result.revised), ('verified', 1, False))
        self.assertEqual(result.sources, ['01_bls_state_unemployment_annual_2024.pdf p. 9'])

    def test_failed_review_returns_to_research_then_rewrites(self):
        client = FakeClient([
            self.tool('run_sql', query="SELECT area, unemployment_rate_2024 FROM state_unemployment_annual "
                                       "WHERE area IN ('Nevada', 'Washington')"),
            {'content': 'DONE'},
            {'content': 'Nevada was 1.1 points higher [Q1].'},       # draft: 1.1 is not in Q1
            self.tool('calculate', expression='5.6 - 4.5'),          # research again
            {'content': 'DONE'},
            {'content': 'Nevada was 1.1 points higher [C1].'}])      # revision
        result = workflow.run('Gap?', client=client, toolbox=Toolbox(self.path))
        self.assertEqual((result.status, result.revised, result.tool_calls), ('verified', True, 2))
        self.assertIn('1.1', result.draft)

    def test_unfixable_answers_are_marked_unverified_not_hidden(self):
        client = FakeClient([{'content': 'DONE'}, {'content': 'The rate was 9.9 percent [Q1].'}, {'content': 'DONE'},
                             {'content': 'The rate was 9.9 percent [Q1].'}])
        result = workflow.run('Rate?', client=client, toolbox=Toolbox(self.path))
        self.assertEqual(result.status, 'unverified')
        self.assertIn('No evidence', ' '.join(result.issues))

    def test_model_failures_become_failed_results(self):
        class Broken(FakeClient):
            def chat(self, messages, tools=None):
                raise OSError('connection refused')
        result = workflow.run('Rate?', client=Broken([]), toolbox=Toolbox(self.path))
        self.assertEqual((result.status, result.answer), ('failed', ''))


class ScoreTests(unittest.TestCase):
    CASES = {c['id']: c for c in json.loads((Path(__file__).parents[1] / 'experiments' / '03_agent'
                                             / 'questions.json').read_text(encoding='utf-8'))}

    def test_required_figures_forbidden_words_and_abstentions(self):
        self.assertEqual(score(self.CASES['A01'], '4.5 percent in 2024 and 4.2 in 2023 [Q1].')['verdict'], 'correct')
        self.assertEqual(score(self.CASES['A02'], 'Puerto Rico and Nevada, 5.6 [Q1].')['verdict'], 'partial')
        self.assertEqual(score(self.CASES['A06'], 'It was 4 percent [Q1].')['verdict'], 'partial')
        self.assertEqual(score(self.CASES['A13'], ABSTENTION)['verdict'], 'correct')
        self.assertEqual(score(self.CASES['A14'], 'It was 4.5 percent.')['verdict'], 'wrong')
        contradictory = f'{ABSTENTION} However, openings fell to 7.6 million [D1].'
        self.assertEqual(score(self.CASES['A10'], contradictory)['verdict'], 'partial')
        self.assertEqual(score(self.CASES['A05'], 'Up by 3,247 [C1]; December 2024 is preliminary.')['verdict'],
                         'correct')


if __name__ == '__main__':
    unittest.main()
