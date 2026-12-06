# Function Name: BLS Figure Extractor

## Purpose

Extracts **one statistic** from **one page** of a U.S. Bureau of Labor Statistics (BLS) report and
returns it as validated JSON, or reports that the page does not contain it. Every figure it returns
has been checked by code: the quoted line is on the page word for word, and the value is in that line.
It never returns a number it could not check.

It exists because a RAG system answering questions about BLS reports (assignment 2) often had the
right page in front of it and still misread it: it refused to answer when Washington's row was on
the page, and it reversed a footnote. This function does the reading step on its own, so each figure
it produces can be checked.

## Input Specification

| Parameter | Type | Required | Description |
|---|---|---|---|
| `question` | string | Yes | The figure to find, in plain English, e.g. "What was Washington's annual average unemployment rate for 2024?" At most 500 characters. |
| `page_text` | string | Yes | The text of **one** report page (from `pages.page_text(file, page)` or any PDF text extractor). At most 12,000 characters after cleaning: pass a page, not a whole report. |
| `source` | string | No | Where the page came from, e.g. `"01_bls_state_unemployment_annual_2024.pdf p. 9"`. Echoed back in the output. |
| `chat` | function | No | `chat(messages) -> reply text`. Defaults to the local Ollama model (`llama3.1:8b`); tests pass a scripted stand-in. |

## Output Specification

A JSON object (the `Extraction` dataclass; `.to_dict()`):

| Field | Type | Description |
|---|---|---|
| `status` | string | `ok` (a checked figure), `not_found` (the page does not contain it), `invalid_input` (bad arguments; the model was not called) or `error` (the model could not be reached, or gave no answer that passed the checks). |
| `found` | boolean | `true` only when `status` is `ok`. |
| `value` | string \| null | The figure exactly as written on the page, with its unit words: `"4.5"`, `"$50,090"`, `"7.8 million"`. |
| `number` | number \| null | The numeral in `value`: `4.5`, `50090`, `7.8`. Use with `unit`. |
| `unit` | string \| null | The unit, in the model's words: `"percent"`, `"dollars"`, `"million"`. |
| `quote` | string \| null | The line or sentence containing the value, **verified to appear on the page**. |
| `evidence` | string \| null | For a table, the row and column the model used. Not verified by code: read it as an explanation. |
| `source` | string \| null | As passed in. |
| `error` | string \| null | What went wrong, when `status` is `invalid_input` or `error`. |
| `attempts` | integer | Model calls made: 1, or 2 if the first answer failed the checks. |
| `seconds` | number | Time taken. |
| `problems` | list of strings | Why each rejected attempt was rejected. |

## System Prompt

```
You extract one statistic from one page of a U.S. Bureau of Labor Statistics (BLS) report.

Rules:
- Use ONLY the page text you are given. Never use outside knowledge, and never estimate.
- Answer with exactly one figure: the one the question asks for.
- "value" is the figure exactly as written on the page, with its unit words, e.g. "4.5", "$50,090", "7.8 million", "256,000".
- "quote" is the shortest complete line or sentence from the page that contains the value, copied character for character.
- Tables: find the row for the place or category asked, then the column for the measure and period asked. Column headings can be several lines above the row. In "evidence", name the row and the column you used.
- If the page does not contain the figure asked for, set "found" to false and "value", "number", "unit", "quote" and "evidence" to null. Do not guess.
- Reply with JSON only.
```

The reply is also constrained by a JSON schema (Ollama structured output), so it always has the
fields `found`, `value`, `number`, `unit`, `quote` and `evidence`.

## User Prompt Template

```
Question: {question}
Source: {source}

Page text:
<<<
{page_text}
>>>
```

If the first answer fails the checks, the conversation continues with:

```
Your previous reply could not be accepted:
{problems}
Read the page again and reply with corrected JSON. If the page does not contain the figure, set "found" to false.
```

## Example Usage

All examples are real runs on this computer with `llama3.1:8b`.

### 1. A table: the figure assignment 2's RAG system refused to give

```python
from bls_rag.extractor import extract_figure
from bls_rag.extractor.pages import page_text

page = page_text('01_bls_state_unemployment_annual_2024.pdf', 9)
extract_figure("What was Washington's annual average unemployment rate for 2024?", page,
               source='01_bls_state_unemployment_annual_2024.pdf p. 9').to_dict()
```

```json
{
  "status": "ok", "found": true, "value": "4.5", "number": 4.5, "unit": "%",
  "quote": "Washington … 6,296 6,396 4,032 4,060 3,863 3,878 169 182 4.2 4.5 4.0 – 5.0",
  "evidence": "row: Washington, column: Unemployment rate",
  "source": "01_bls_state_unemployment_annual_2024.pdf p. 9",
  "error": null, "attempts": 1, "seconds": 10.17, "problems": []
}
```

### 2. A sentence

```python
page = page_text('08_bls_job_openings_turnover_dec2024.pdf', 1)
extract_figure('How many job openings were there on the last business day of December 2024?', page,
               source='08_bls_job_openings_turnover_dec2024.pdf p. 1').to_dict()
```

```json
{
  "status": "ok", "found": true, "value": "7.6 million", "number": 7.6, "unit": "million",
  "quote": "The number of job openings decreased to 7.6 million on the last business day of December, the U.S.",
  "evidence": "Job Openings", "source": "08_bls_job_openings_turnover_dec2024.pdf p. 1",
  "error": null, "attempts": 1, "seconds": 2.51, "problems": []
}
```

The PDF text actually reads `T` / `he number of job openings…`: the report's large first letter is
extracted on its own line. The page clean-up rejoins it, so the model's faithful quote matches.

### 3. The page does not contain the figure

The right question asked of the wrong page (the job openings report has no state unemployment rates):

```python
page = page_text('08_bls_job_openings_turnover_dec2024.pdf', 1)
extract_figure("What was Washington's annual average unemployment rate for 2024?", page,
               source='08_bls_job_openings_turnover_dec2024.pdf p. 1').to_dict()
```

```json
{
  "status": "not_found", "found": false, "value": null, "number": null, "unit": null, "quote": null,
  "evidence": null, "source": "08_bls_job_openings_turnover_dec2024.pdf p. 1",
  "error": null, "attempts": 1, "seconds": 1.41, "problems": []
}
```

### 4. Bad input: the model is never called

```python
extract_figure('', page).to_dict()
```

```json
{"status": "invalid_input", "found": false, "value": null, "number": null, "error": "The question is empty.", "attempts": 0}
```

### From the command line

```powershell
python -m bls_rag.extractor ask "What was Washington's annual average unemployment rate for 2024?" --pdf 01_bls_state_unemployment_annual_2024.pdf --page 9
```

## Error Handling

The function **never raises** for bad input, an unreachable model or a bad reply. The `status` and
`error` fields say what happened.

| Situation | What happens |
|---|---|
| Empty question, question over 500 characters, empty page, page over 12,000 characters | `invalid_input` with the reason. The model is not called. |
| The model server is down or times out | `error`: "The model server could not be reached: …". |
| The reply is not JSON | Counted as a failed attempt and retried once with the problem stated. |
| The quote is not on the page, is only numbers, or does not contain the value; `number` disagrees with `value` | Retried once with the problems listed. A second failure gives `error`, with each attempt's problems in `problems`. **No figure is returned.** |
| The page does not contain the figure | `not_found`. |

**What the checks cannot catch.** They prove that the value is printed on the page, in the quoted
line. They cannot prove it is the right column of a table row: in a row like `Washington … 169 182
4.2 4.5`, the 2023 figure passes the checks as easily as the 2024 one. The `evidence` field shows
which column the model says it used, and the test results below measure how often it picks the wrong one.

## Testing

Unit tests, with a scripted stand-in for the model (no GPU, under a second):

```powershell
python -m unittest tests.test_extractor
```

They cover the page cleaning, every validation rule, the retry, a reply that is not JSON, an
unreachable model server and bad input.

The evaluation runs the real model on 19 cases, each three times, and saves the results after every
case (`--cpu` keeps the model off the GPU; `--resume` continues an interrupted run):

```powershell
python -m bls_rag.extractor evaluate --repeats 3 --cpu
```

The 19 cases are in `cases.json`:
- **5 table cases**, including the 2023/2024 and November/December columns of the same row;
- **11 sentence cases**, one or two per report;
- **3 absent cases**, each asking for a figure the page does not contain.

### Results

Run on 5 December 2026 with `llama3.1:8b` on an RTX 4070 laptop GPU. Each case was run three times.

| Cases | Correct runs | What happened |
|---|---|---|
| 11 sentence cases | **33 / 33** | P6 and P8 first gave a `number` scaled differently from the `value` (175200000 for "175.2 million", 256 for "256,000"). The check caught it and the retry fixed it. |
| 3 absent cases | **9 / 9** | Always `not_found`. |
| 5 table cases | **9 / 15** | T1, T2 and T4 correct every time, including Washington's 2023 and 2024 rates from the same row. **T3** refused all 3 times: the model said it found the figure but left it empty. **T5** (the November column): refused twice, when the model's number and value disagreed, but **once it returned December's 4.5 for November**, and that passed the checks. |
| **All 19** | **51 / 57 (89%)** | 5 refused, 1 wrong figure returned, **0 unchecked figures returned**. Answers were identical across the three runs in 18 of 19 cases. About 3 seconds per call. |

The one wrong figure is the limitation named under Error Handling: the value really is in the quoted
row, just in the wrong column.
