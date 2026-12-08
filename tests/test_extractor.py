"""The BLS figure extractor: validation, retry, and graceful errors, with a scripted stand-in for the model."""
import json
import unittest
from urllib.error import URLError

from bls_rag.extractor import extract_figure, validate
from bls_rag.extractor.core import clean_page

PAGE = """Table 1. Unemployment rate
2023 2024
Oregon ........ 4.2 4.1
Washington ...... 6, 296 6,396 4.2 4.5
Note: preliminary."""
ROW = 'Washington … 6,296 6,396 4.2 4.5'


def reply(found=True, value='4.5', number=4.5, quote=ROW, unit='percent', evidence='row Washington, column 2024'):
    return json.dumps({'found': found, 'value': value, 'number': number, 'unit': unit, 'quote': quote,
                       'evidence': evidence})


class Script:
    """Returns the scripted replies in turn and records every message list it was sent."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages):
        self.calls.append(messages)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class CleaningTests(unittest.TestCase):
    def test_leaders_collapse_and_split_numbers_rejoin(self):
        page = clean_page(PAGE)
        self.assertIn(ROW, page)
        self.assertIn('Oregon … 4.2 4.1', page)

    def test_a_decorative_first_letter_rejoins_its_word(self):
        self.assertEqual(clean_page('JOB OPENINGS\nT\nhe number of job openings decreased'),
                         'JOB OPENINGS\nThe number of job openings decreased')


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.page = clean_page(PAGE)

    def test_a_grounded_answer_passes(self):
        self.assertEqual(validate(json.loads(reply()), self.page), [])

    def test_a_quote_not_on_the_page_fails(self):
        problems = validate(json.loads(reply(quote='Washington 4.5 percent')), self.page)
        self.assertIn('the quote is not copied exactly from the page', problems)

    def test_a_value_outside_its_quote_fails(self):
        problems = validate(json.loads(reply(value='4.6', number=4.6)), self.page)
        self.assertEqual(problems, ['the value "4.6" does not appear in the quote'])

    def test_a_quote_of_bare_numbers_fails(self):
        problems = validate(json.loads(reply(quote='4.2 4.5')), self.page)
        self.assertEqual(problems, ['the quote is only numbers: include the row label or the words of the sentence'])

    def test_a_number_that_disagrees_with_the_value_fails(self):
        problems = validate(json.loads(reply(number=4.2)), self.page)
        self.assertEqual(problems, ['"number" (4.2) does not match the value "4.5"'])

    def test_not_found_needs_nothing_else(self):
        self.assertEqual(validate(json.loads(reply(found=False, value=None, number=None, quote=None)), self.page), [])


ANNUAL = """Table 1. Unemployment by state, 2023–24 annual averages
Unemployed Unemployment rate
2023 2024 2023 2024
Oregon … 101 98 4.2 4.1
Washington … 169 182 4.2 4.5"""
MONTHLY = """Table 1. Unemployment by state, seasonally adjusted
Unemployment rate
Dec.
2023
Nov.
2024
Dec.
2024p
Washington … 4.4 4.6 4.5 4.0"""


class ColumnTests(unittest.TestCase):
    """The period check reads the table header and rejects a value from another period's column."""

    def check(self, question, value, row, page):
        from bls_rag.extractor.periods import column_problem
        return column_problem(question, value, row, page)

    def test_one_line_header(self):
        row = 'Washington … 169 182 4.2 4.5'
        self.assertIsNone(self.check('Washington rate in 2024?', 4.5, row, ANNUAL))
        self.assertIn('asks for 2023', self.check('Washington rate in 2023?', 4.5, row, ANNUAL))
        self.assertIn('"2023"', self.check('Washington unemployed in 2024?', 169, row, ANNUAL))

    def test_one_token_per_line_header(self):
        row = 'Washington … 4.4 4.6 4.5 4.0'
        self.assertIsNone(self.check('Washington rate in November 2024?', 4.6, row, MONTHLY))
        self.assertIn('"December 2024"', self.check('Washington rate in November 2024?', 4.5, row, MONTHLY))

    def test_silent_when_it_cannot_judge(self):
        row = 'Washington … 4.4 4.6 4.5 4.0'
        self.assertIsNone(self.check('What is Washington’s rate?', 4.5, row, MONTHLY))          # no period asked
        self.assertIsNone(self.check('Rate in 2024?', 4.1, 'The rate was 4.1 percent in 2024.', ANNUAL))  # a sentence

    def test_the_extractor_retries_a_wrong_column(self):
        row = 'Washington … 4.4 4.6 4.5 4.0'
        wrong = reply(value='4.5', number=4.5, quote=row)
        right = reply(value='4.6', number=4.6, quote=row)
        result = extract_figure('What was Washington’s rate in November 2024?', MONTHLY, chat=Script(wrong, right))
        self.assertEqual((result.status, result.number, result.attempts), ('ok', 4.6, 2))
        self.assertIn('"December 2024"', result.problems[0])


class ExtractTests(unittest.TestCase):
    def test_ok(self):
        chat = Script(reply())
        result = extract_figure('What was Washington’s 2024 rate?', PAGE, 'table.pdf p. 9', chat=chat)
        self.assertEqual((result.status, result.value, result.number, result.attempts), ('ok', '4.5', 4.5, 1))
        self.assertEqual(result.source, 'table.pdf p. 9')

    def test_one_bad_answer_is_retried_with_the_problems_listed(self):
        chat = Script(reply(quote='Washington is 4.5'), reply())
        result = extract_figure('What was Washington’s 2024 rate?', PAGE, chat=chat)
        self.assertEqual((result.status, result.attempts), ('ok', 2))
        self.assertIn('the quote is not copied exactly from the page', chat.calls[1][-1]['content'])
        self.assertEqual(len(result.problems), 1)

    def test_two_bad_answers_give_an_error_and_never_a_figure(self):
        chat = Script(reply(value='9.9', number=9.9), reply(value='9.9', number=9.9))
        result = extract_figure('What was Washington’s 2024 rate?', PAGE, chat=chat)
        self.assertEqual(result.status, 'error')
        self.assertIsNone(result.value)
        self.assertIsNone(result.number)
        self.assertEqual(len(result.problems), 2)

    def test_not_found(self):
        chat = Script(reply(found=False, value=None, number=None, quote=None, unit=None, evidence=None))
        self.assertEqual(extract_figure('What was Idaho’s rate?', PAGE, chat=chat).status, 'not_found')

    def test_a_reply_that_is_not_json_is_retried(self):
        chat = Script('Washington was 4.5 percent.', reply())
        result = extract_figure('What was Washington’s 2024 rate?', PAGE, chat=chat)
        self.assertEqual((result.status, result.attempts), ('ok', 2))

    def test_an_unreachable_model_server_is_reported_not_raised(self):
        chat = Script(URLError('connection refused'))
        result = extract_figure('What was Washington’s 2024 rate?', PAGE, chat=chat)
        self.assertEqual(result.status, 'error')
        self.assertIn('could not be reached', result.error)

    def test_bad_input_never_reaches_the_model(self):
        chat = Script()
        cases = [('', PAGE), ('What?', ''), ('x' * 501, PAGE), ('What?', 'a' * 12_001)]
        for question, page in cases:
            self.assertEqual(extract_figure(question, page, chat=chat).status, 'invalid_input')
        self.assertEqual(chat.calls, [])


if __name__ == '__main__':
    unittest.main()
