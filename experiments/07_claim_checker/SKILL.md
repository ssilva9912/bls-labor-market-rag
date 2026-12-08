# Function Name: BLS Claim Checker

## Purpose

Checks **one statistical claim** (a sentence such as *"Washington's unemployment rate was 4.6% in
December 2024"*) against **one page** of a BLS report. It answers `supported`, `contradicted` or
`unverifiable`, with the page's actual figure and the line it comes from.

It is built on the [BLS Figure Extractor](../06_figure_extractor/SKILL.md). The model reads the claim
and the page; **plain code decides the verdict** by comparing the claimed number with the checked
figure from the page. The model never gets to say "supported".

## Input Specification

| Parameter | Type | Required | Description |
|---|---|---|---|
| `claim` | string | Yes | One sentence stating one figure, e.g. "Job openings rose to 8.1 million in December 2024." At most 500 characters. A sentence with no figure (years aside) is rejected. |
| `page_text` | string | Yes | The text of one report page, as for the figure extractor. |
| `source` | string | No | Where the page came from; echoed back. |
| `chat` | function | No | `chat(messages) -> reply text`. Defaults to the local Ollama model; tests pass a scripted stand-in. |

## Output Specification

| Field | Type | Description |
|---|---|---|
| `status` | string | `ok`, `invalid_input` (the model was not called) or `error` (the model could not be reached, or the claim could not be turned into a question). |
| `verdict` | string \| null | `supported`, `contradicted` or `unverifiable`, when `status` is `ok`. |
| `claim` | string | As passed in. |
| `question` | string \| null | The question the model made from the claim, which was asked of the page. |
| `claimed_value` | string \| null | The claim's figure, **verified to appear in the claim**. |
| `page_value` | string \| null | The figure the page gives, as written there. |
| `quote` | string \| null | The page line it comes from, verified by the extractor. |
| `explanation` | string \| null | One sentence **written by code**, e.g. "The page gives 7.6 million; the claim says 8.1 million." |
| `source`, `error`, `attempts`, `seconds`, `problems` | | As for the extractor. `attempts` counts every model call; `problems` lists every rejected attempt. |
| `extraction` | object \| null | The extractor's full result. |

## System Prompt (reading the claim)

```
You turn a claim about a statistic into the question it answers and the figure it states.

Rules:
- "question" asks for the figure the claim states, naming the place, the measure and the period exactly as the claim does. Do not include the claimed number in the question.
- "claimed_value" is the claim's figure exactly as written in the claim, with its unit words, e.g. "4.6%", "$55,000", "8.1 million", "256,000".
- If the claim states more than one figure, use the first.
- Reply with JSON only.
```

The reply is constrained to the JSON schema `{"question": string, "claimed_value": string}`.

## User Prompt Template

```
Claim: {claim}
```

If the reply fails its checks, the conversation continues with:

```
Your previous reply could not be accepted:
{problems}
Read the claim again and reply with corrected JSON.
```

The page is then read with the figure extractor's prompts, given in
[its skill file](../06_figure_extractor/SKILL.md).

## How the verdict is made, in code

The claimed figure and the page's figure are compared **at the precision the claim was written**,
after scaling for "thousand", "million" and "billion":

| Claim says | Page says | Verdict |
|---|---|---|
| 7.6 million | 7.6 million | supported |
| 7.6 million | 7,612,000 | supported (equal at one decimal of a million) |
| 4.6% | 4.5 | contradicted |
| 8.1 million | 7.6 million | contradicted |
| any figure | not on the page | unverifiable |

## Example Usage

```python
from bls_rag.extractor.claims import check_claim
from bls_rag.extractor.pages import page_text

page = page_text('01_bls_state_unemployment_annual_2024.pdf', 9)
result = check_claim("Washington's unemployment rate averaged 4.5% in 2024.", page,
                     source='01_bls_state_unemployment_annual_2024.pdf p. 9')
print(result.verdict, '|', result.explanation)
```

In the evaluation this claim (S1) was `supported` in 3 of 3 runs. Two more real results:

- C1, "Washington's seasonally adjusted unemployment rate was 4.6% in December 2024": `contradicted`,
  "The page gives 4.5; the claim says 4.6%."
- U1, "Seattle's B&O tax rate for service businesses was 1.75% in December 2024": `unverifiable`,
  "The page does not contain this figure."

## Error Handling

| Situation | What happens |
|---|---|
| Empty claim, a claim over 500 characters, a claim with no figure, an empty page | `invalid_input`; the model is not called. |
| The model server is down | `error`, `verdict` null. |
| The claimed value is not a figure in the claim, or a reply is not JSON | Retried once with the problem listed. A second failure gives `error`. |
| The page's figure fails the extractor's checks twice | `ok` with verdict `unverifiable`: no checked figure, so no judgement. |
| The page does not contain the figure | `ok` with verdict `unverifiable`. |

The checker can only be as right as the figure the extractor returns. Its risks are therefore the
extractor's (see its skill file), plus one of its own: a question that drifts from the claim, for
example the wrong period. The `question` field shows exactly what was asked of the page.

## Testing

```powershell
python -m unittest tests.test_claims
python -m bls_rag.extractor evaluate-claims --repeats 3 --pause 15
```

The unit tests cover the number comparison, every verdict, the retry, the extractor's column check
inside a claim, bad input and an unreachable server. The evaluation runs 12 claims, three times each:
5 supported, 5 contradicted and 2 unverifiable, all on pages whose figures were verified for the
extractor.

**Status:** the evaluation is unfinished. See the [README](README.md) for what ran and what did not.
