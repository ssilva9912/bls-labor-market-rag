"""The BLS claim checker: reading the claim, the verdict made by code, and graceful errors."""
import json
import unittest
from urllib.error import URLError

from bls_rag.extractor.claims import check_claim, compare, figures

PAGE = """Table 1. Unemployment rate, seasonally adjusted
Dec.
2023
Oct.
2024
Nov.
2024
Dec.
2024p
Washington … 4.4 4.7 4.6 4.5
The number of job openings decreased to 7.6 million on the last business day of December."""
ROW = 'Washington … 4.4 4.7 4.6 4.5'


def parsed(question='What was Washington’s unemployment rate in December 2024?', claimed='4.6%'):
    return json.dumps({'question': question, 'claimed_value': claimed})


def found(value='4.5', number=4.5, quote=ROW, unit='percent'):
    return json.dumps({'found': True, 'value': value, 'number': number, 'unit': unit, 'quote': quote,
                       'evidence': 'row Washington, column Dec. 2024'})


NOT_FOUND = json.dumps({'found': False, 'value': None, 'number': None, 'unit': None, 'quote': None, 'evidence': None})


class Script:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, messages):
        self.calls += 1
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class CompareTests(unittest.TestCase):
    def test_same_figure_in_different_words(self):
        self.assertTrue(compare('4.5%', '4.5', 'percent'))
        self.assertTrue(compare('7.6 million', '7.6 million', 'million'))
        self.assertTrue(compare('7.6 million', '7,612,000', None))      # equal at the claim's precision
        self.assertTrue(compare('$50,090', '$50,090', 'dollars'))

    def test_a_unit_scales_the_page_value_only_when_the_page_says_so(self):
        sentence = 'Total nonfarm payroll employment increased by 256,000 in December.'
        self.assertTrue(compare('256,000', '256,000', 'thousands', sentence))   # the S4 case: no double scaling
        table = 'Table B-1. Employees on nonfarm payrolls (in thousands) Total nonfarm 159,486'
        self.assertTrue(compare('159.5 million', '159,486', 'thousands', table))
        self.assertFalse(compare('159.5 million', '159,486', 'thousands', sentence))

    def test_different_figures(self):
        self.assertFalse(compare('4.6%', '4.5', 'percent'))
        self.assertFalse(compare('8.1 million', '7.6 million', 'million'))

    def test_years_are_not_figures(self):
        self.assertEqual(figures('Unemployment rose in 2024.'), [])
        self.assertEqual(figures('It was 4.6% in December 2024.'), ['4.6'])


class CheckTests(unittest.TestCase):
    claim = 'Washington’s unemployment rate was 4.6% in December 2024.'

    def test_contradicted_by_the_page(self):
        result = check_claim(self.claim, PAGE, chat=Script(parsed(), found()))
        self.assertEqual((result.status, result.verdict, result.page_value), ('ok', 'contradicted', '4.5'))
        self.assertIn('the claim says 4.6%', result.explanation)

    def test_supported(self):
        result = check_claim('Washington’s rate was 4.5% in December 2024.', PAGE,
                             chat=Script(parsed(claimed='4.5%'), found()))
        self.assertEqual(result.verdict, 'supported')

    def test_unverifiable_when_the_page_lacks_it(self):
        result = check_claim('Oregon’s rate was 4.1% in 2024.', PAGE,
                             chat=Script(parsed('What was Oregon’s rate in 2024?', '4.1%'), NOT_FOUND))
        self.assertEqual(result.verdict, 'unverifiable')

    def test_a_claimed_value_not_in_the_claim_is_retried(self):
        chat = Script(parsed(claimed='5.0%'), parsed(), found())
        result = check_claim(self.claim, PAGE, chat=chat)
        self.assertEqual((result.verdict, result.claimed_value), ('contradicted', '4.6%'))
        self.assertIn('not a figure the claim states', result.problems[0])

    def test_the_extractor_column_check_applies(self):
        """The model reads 4.6 from the November column for a December claim: refused, then corrected."""
        wrong = found(value='4.6', number=4.6)
        chat = Script(parsed(), wrong, found())
        result = check_claim(self.claim, PAGE, chat=chat)
        self.assertEqual((result.verdict, result.page_value), ('contradicted', '4.5'))
        self.assertTrue(any('"November 2024"' in p for p in result.problems))

    def test_no_figure_and_empty_input_never_reach_the_model(self):
        chat = Script()
        for claim, page in (('Unemployment is a problem.', PAGE), ('', PAGE), ('It was 4.6%.', '')):
            self.assertEqual(check_claim(claim, page, chat=chat).status, 'invalid_input')
        self.assertEqual(chat.calls, 0)

    def test_an_unreachable_model_server_is_reported(self):
        result = check_claim(self.claim, PAGE, chat=Script(URLError('refused')))
        self.assertEqual(result.status, 'error')
        self.assertIsNone(result.verdict)


if __name__ == '__main__':
    unittest.main()
