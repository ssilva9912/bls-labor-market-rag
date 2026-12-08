# BLS Figure Extractor: a stable working function using an LLM

One function, `extract_figure(question, page_text)`, reliably does one thing: it reads **one page**
of a U.S. Bureau of Labor Statistics (BLS) report and returns **the one figure a question asks for**,
as validated JSON. If the page does not contain the figure, it says so. Every figure it returns has
been checked by code; a figure that cannot be checked is never returned.

| Deliverable | File |
|---|---|
| Skill file | [SKILL.md](SKILL.md): name, purpose, inputs and outputs, the exact prompts, examples, error handling |
| Working implementation | [`src/bls_rag/extractor/`](../../src/bls_rag/extractor/): `core.py` (the function), `periods.py` (the column check), `pages.py` (read a PDF page), `__main__.py` (command line) |
| Documentation | this file: how to use it and how to test it |
| Reflection | [REFLECTION.md](REFLECTION.md): strengths, limitations, improvements |
| Test cases and results | [cases.json](cases.json), [artifacts/results.json](artifacts/results.json) (version 2), [artifacts/results_v1.json](artifacts/results_v1.json) (version 1) |
| A second skill built on this one | [../07_claim_checker](../07_claim_checker/): checks a statistical claim against a page (an extra: 32 of 36 runs correct, no false verdicts) |

## Why this function

Assignment 2 built a RAG system over eight BLS reports. Its main finding was that **retrieval was not
the problem; reading was**. The right page was retrieved every time, yet the model refused to give
Washington's unemployment rate with the row in front of it, reversed a footnote, and contradicted
itself. This function isolates that reading step and makes it checkable: one page in, one figure out,
with the line it came from verified against the page.

## How it works

```mermaid
flowchart LR
    I[question + one page] --> C{input OK?}
    C -->|no| X[invalid_input]
    C -->|yes| P[clean the page text]
    P --> M[llama3.1:8b, JSON schema]
    M --> V{code checks}
    V -->|pass, found| OK[ok: value + verified quote]
    V -->|pass, not found| NF[not_found]
    V -->|fail, first time| R[retry with the problems listed]
    R --> M
    V -->|fail again| E[error, no figure]
```

1. **Input checks.** The question and page must be non-empty and within size limits; otherwise the
   model is never called.
2. **Page clean-up.** PDF text extraction leaves artefacts that would make honest quotes look wrong:
   - dot leaders in tables (`Washington ......`);
   - numbers split after their comma (`6, 296` for `6,296`);
   - a large decorative first letter on its own line (`T` / `he number`).

   These are repaired. Words and figures are otherwise unchanged.
3. **The model** (`llama3.1:8b` through a local Ollama server, temperature 0) reads the page and
   answers in a fixed JSON shape, enforced by Ollama's structured output.
4. **Code checks**, the core of the "stable" part:
   - the quote appears word for word on the page;
   - the quote contains words (a row label or a sentence), not just numbers;
   - the value appears in the quote;
   - `number` matches `value`;
   - **in a table row, the value sits under the period the question asks for** (`periods.py`, added in
     version 2).
5. **One retry** with the failed checks listed; a second failure returns `error` with the reasons.

## Use it

Requirements: Python 3.12 with this project installed (`uv sync`), and [Ollama](https://ollama.com)
running locally with `llama3.1:8b` pulled. The function needs nothing beyond the standard library;
`pypdf`, already a core dependency, reads the PDF pages.

From Python:

```python
from bls_rag.extractor import extract_figure
from bls_rag.extractor.pages import page_text

page = page_text('08_bls_job_openings_turnover_dec2024.pdf', 1)    # a corpus PDF, page counted from 1
result = extract_figure('How many job openings were there on the last business day of December 2024?', page,
                        source='08_bls_job_openings_turnover_dec2024.pdf p. 1')
if result.status == 'ok':
    print(result.value, '|', result.quote)
else:
    print(result.status, result.error)
```

From the command line:

```powershell
uv run python -m bls_rag.extractor ask "What was Washington's annual average unemployment rate for 2024?" --pdf 01_bls_state_unemployment_annual_2024.pdf --page 9
```

`--pdf` takes a file name from `corpus/pdfs/` or a path to any PDF. Settings come from the
environment:
- `EXTRACTOR_MODEL` (default `llama3.1:8b`);
- `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`);
- `EXTRACTOR_NUM_GPU=0` to keep the model on the CPU.

**Reading the result.** Act on `status`:

| Status | Meaning |
|---|---|
| `ok` | Use `value`, `number`, `unit` and `quote`. |
| `not_found` | The page does not contain the figure. |
| `invalid_input` | Fix the arguments; `error` says how. |
| `error` | The model was unreachable or gave no answer that passed the checks; `error` and `problems` say which. |

The `evidence` field (which row and column the model used) is the model's own explanation and is not
verified.

## Test it

Unit tests: no model, no GPU, well under a second. A scripted stand-in plays the model, so every
check and error path is exercised:

```powershell
uv run python -m unittest tests.test_extractor
```

The evaluation runs the real model on the 19 cases in `cases.json`, three times each, and saves the
results after every case:

```powershell
uv run python -m bls_rag.extractor evaluate --repeats 3 --pause 15
```

`--pause` rests the GPU between cases. Sustained load crashed this laptop three times, and 15
seconds was enough. `--resume` continues an interrupted run from the last saved case, and `--cpu`
avoids the GPU entirely at about 15 times the time.

A case counts as correct when the status is `ok` and `number` equals the expected figure, or, for an
absent case, when the status is `not_found`.

## Results

19 cases, each run three times, 5 December 2026, `llama3.1:8b` on an RTX 4070 laptop GPU
(full detail in [artifacts/results.json](artifacts/results.json)):

| | |
|---|---|
| | Version 1 | **Version 2 (with the column check)** |
|---|---|---|
| Correct | 51 of 57 (89%) | **52 of 57 (91%)** |
| By kind | sentences 33/33, absent 9/9, tables 9/15 | sentences **33/33**, absent **9/9**, tables **10/15** |
| Wrong figure returned | 1 (T5: December's rate given for November) | **0** |
| Unchecked figure returned | 0 | **0** |
| Refused (status `error`, no figure) | 5, all in table cases | 5, all in table cases |
| Same answer in all three runs | 18 of 19 cases | 18 of 19 cases |
| Speed | about 3 seconds per model call | about 3 seconds per model call |

**What the checks did.**
- **They caught scaling mistakes.** In P6 and P8 the model's first answer scaled the number differently
  from the value (175200000 against "175.2 million", 256 against "256,000"); the retry fixed both.
- **They caught a confused answer.** In T5 the model twice paired the value 4.5 with the number
  181,451, a figure from another column; both were refused.
- **They refused empty answers.** In T3 the model said it had found the figure but left it empty, and
  all three runs were refused.

**What version 1 missed, and version 2 fixed.** One T5 run returned December's 4.5 for November. The
value is genuinely in the quoted Washington row, one column over, so checks that only compare text
with the page let it through. Version 2 reads the period labels from the table header and works out
which period each value sits under. In the re-run, the same mistake was rejected ("the value sits
under the column December 2024, but the question asks for November 2024"), and the retry gave the
correct 4.6.

**What is still open.** Table pages remain the hard case: 5 of 15 table runs are refused. That is
safe, since no figure is returned, but it leaves the caller without an answer. The column check
compares periods, not measures (see the skill file's error handling). See
[REFLECTION.md](REFLECTION.md).

**Compared with assignment 2.** The question the RAG system refused to answer (B1, Washington's 2024
annual rate, with the right page retrieved) is case T1 here: correct in all three runs, with the row
quoted and verified.
