# BLS Claim Checker: a second skill, built on the figure extractor

`check_claim(claim, page_text)` checks one statistical claim against one BLS report page and answers
`supported`, `contradicted` or `unverifiable`, with the page's actual figure and the verified line it
comes from. Statistics get misquoted constantly in news, reports and slide decks. This checks one
against the official source in a few seconds, and shows its working.

| Deliverable | File |
|---|---|
| Skill file | [SKILL.md](SKILL.md) |
| Working implementation | [`src/bls_rag/extractor/claims.py`](../../src/bls_rag/extractor/claims.py), on top of the [figure extractor](../06_figure_extractor/) |
| Documentation | this file |
| Test cases and results | [cases.json](cases.json), [artifacts/results.json](artifacts/results.json) (see Results) |

## How it works

```mermaid
flowchart LR
    C[claim + one page] --> I{input OK?<br/>a figure in the claim?}
    I -->|no| X[invalid_input]
    I -->|yes| P[model: claim to question + claimed figure]
    P --> PV{claimed figure<br/>is in the claim?}
    PV -->|no, twice| E[error]
    PV -->|yes| F[figure extractor:<br/>the page's checked figure]
    F -->|not found / refused| U[unverifiable]
    F -->|ok| V{code compares the numbers}
    V -->|equal| S[supported]
    V -->|different| D[contradicted]
```

1. **Input checks.** The claim must state a figure; a bare year doesn't count. An empty or
   over-long claim, or an empty page, never reaches the model.
2. **The model reads the claim** and returns the question it answers ("What was Washington's
   seasonally adjusted unemployment rate in December 2024?") and the claimed figure ("4.6%"). Code
   checks the figure really is one the claim states, and retries once if not.
3. **The figure extractor reads the page** for that question, with all its checks: quote verified,
   value in the quote, and the right period's column in a table.
4. **Code decides the verdict.** It compares the two numbers at the precision the claim was written,
   after scaling for thousand, million and billion. So "7.6 million" matches a page's "7,612,000".
   No figure from the page means `unverifiable`, never a guess.

The design choice that matters: **the model reads, code judges.** A model asked "is this claim
true?" can be talked into "yes". Here it is only ever asked to read, and each reading is checked
before code compares two numbers.

## Use it

The same requirements as the figure extractor: Python 3.12 with this project, and Ollama running
`llama3.1:8b`.

```python
from bls_rag.extractor.claims import check_claim
from bls_rag.extractor.pages import page_text

page = page_text('08_bls_job_openings_turnover_dec2024.pdf', 1)
result = check_claim('Job openings rose to 8.1 million on the last business day of December 2024.', page,
                     source='08_bls_job_openings_turnover_dec2024.pdf p. 1')
print(result.verdict, '|', result.explanation)
# contradicted | The page gives 7.6 million; the claim says 8.1 million.
```

```powershell
uv run python -m bls_rag.extractor claim "Washington's seasonally adjusted unemployment rate was 4.6% in December 2024." --pdf 02_bls_state_employment_unemployment_dec2024.pdf --page 11
```

Add `--full` to see the extractor's complete result as well.

## Test it

```powershell
uv run python -m unittest tests.test_claims
uv run python -m bls_rag.extractor evaluate-claims --repeats 3 --pause 15
```

There are 10 unit tests, using a scripted stand-in for the model. They cover:
- the number comparison;
- every verdict;
- the retry when the claimed figure isn't in the claim;
- the extractor's column check working inside a claim;
- bad input;
- an unreachable server.

The evaluation runs the 12 claims in `cases.json` three times each, saving after every case.
`--resume` and `--cpu` work as for the extractor.

## Results

12 claims, three runs each, `llama3.1:8b` on the GPU ([artifacts/results.json](artifacts/results.json)):

| | Result |
|---|---|
| Correct | **32 of 36** (89%) |
| By kind | supported 14/15, contradicted 12/15, unverifiable 6/6 |
| False `supported` (a wrong claim passed) | **0** |
| False `contradicted` (a true claim failed) | **0** |
| Same verdict in all three runs | 11 of 12 claims |
| Model calls / seconds per check | 2.1 / 5.0 s |

The four misses, all in the safe direction:

- **C5, 3 of 3 runs: an error.** "Unemployment rates were higher … in 300 metropolitan areas" is a
  count of areas, and the model could not restate it as a question with one figure, so the check
  stopped with "The model could not turn the claim into a checkable question" instead of a verdict.
- **S2, 1 of 3 runs: `unverifiable`** instead of `supported`. The extractor's model twice gave a
  `number` (181,451) that did not match its own `value` (4.5), the extractor refused it, and the
  claim was left unverifiable rather than judged on a wrong figure.

**A bug the evaluation found.** The first full run scored 30 of 36: claim S4 ("U.S. employers added
256,000 jobs in December 2024") came out `contradicted` in 3 of 3 runs, while the explanation read
"The page gives 256,000; the claim says 256,000". The model had labelled the sentence figure with
the unit "thousands", and the comparison scaled it again, to 256 million. The scale now comes from
the value's own words; a separate unit counts only when the page says so, as a table header does
("in thousands"). A unit test covers both cases. An earlier, partial run, cut short when its model
server went away, is replaced by this one.

This skill is an extra, built on the core task; the core task submission is the
[figure extractor](../06_figure_extractor/).
