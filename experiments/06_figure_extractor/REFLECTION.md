# Reflection: the BLS Figure Extractor

## What I built and why

A function that reads one page of a BLS report and returns the one figure a question asks for, as
JSON, or reports that the page does not contain it. I chose it because assignment 2 showed that my
RAG system's weakness was not finding pages but reading them: it refused to give Washington's
unemployment rate with the right table in front of it. Instead of making the whole pipeline smarter,
I isolated that one step and made its output checkable.

## Strengths

**It never returns a figure it could not check.** The model proposes; code decides:
- the quoted line must be on the page word for word, and must contain words, not bare numbers;
- the value must be in that line;
- the number must match the value.

Across 57 runs it returned no unchecked figure, and only one wrong one.

**The checks did real work, not just guard against rare cases.** Nine runs failed a check at first:
- in four, a mis-scaled number ("175200000" for "175.2 million"), the retry fixed it;
- in five, the answer was refused rather than passed on. That included the model pairing the value
  4.5 with a number from another column, and claiming it had found a figure it then left empty.

**It is stable.** At temperature 0 with a fixed JSON schema, 18 of 19 cases gave the same answer in
all three runs, and every sentence question (33 of 33) and every absent figure (9 of 9) was right.
The case assignment 2 failed is now correct every time.

**It fails politely.** Bad input never reaches the model. An unreachable server, a reply that is not
JSON, and a failed check each give a clear status instead of an exception. Unit tests cover every
path without a GPU.

## Limitations

**Tables are the weak point, and the first version had a real hole.** Its checks proved a value was
in the quoted row, not that it sat in the right column. In one run the model gave Washington's
December rate for November. That figure really is in the row, so it passed. The model's own
`evidence` even said "column: Nov. 2024", so its explanation was not reliable either. That is the one
failure mode that matters, and it is the same one assignment 2 found. I fixed it in version 2 (below).
After the fix, tables still score 10 of 15, because five runs are refused.

**Refusal is the price of strictness.** Five table runs ended in `error`. That is the right outcome
for a function that must not guess, but a caller still has no answer.

**Most of the fixes were about PDFs, not the model.** The first test failed because the extracted
text read `6, 296` while the model, correctly, wrote `6,296`. Another failed because a large first
letter was extracted on its own line. Each was a correct answer rejected by a too-literal comparison.
I fixed the page cleaning, not the check. But it shows the checks are only as good as the text they
compare against.

**A small, hand-made test set.** 19 cases from eight reports, written by me, with the expected values
taken from my own earlier references. The table cases are deliberately hard, but this is evidence
of reliability, not a benchmark.

**My laptop's GPU crashed three times under sustained load.** The evaluation now saves after every
case, can resume, and rests between cases. Stability turned out to include the hardware.

## Improvements

**Made: the column check (version 2).** Code now reads the period labels printed above a table row,
in either of the two layouts these reports use, and works out which period the value sits under. If
the question names a different period, the answer is rejected, and the retry message names the right
column. Re-run on the same 19 cases:
- **52 of 57 correct**, up from 51;
- **0 wrong figures returned**, down from 1;
- the November case that slipped through before was rejected, and then answered correctly as 4.6.

The check is deliberately narrow: it judges only when it can read a header and the question names a
period, so it changed nothing for sentence answers.

**Still to do.**
1. **Check the measure as well as the period.** Each period appears once per measure (labor force,
   employed, unemployed, rate). Reading the measure headings too would stop the employed figure
   passing for "unemployed".
2. **Ask the model to quote the header too**, so the reader sees the context.
3. **A larger test set with a second rater**, including other release types and scanned pages.
4. **Treat repeated refusals as a signal.** T3 fails the same way every time. A table-specific
   fallback, such as reading the row by column position, could answer what the general prompt cannot.

**Reused: a second skill.** The extractor is now the reading step of a claim checker
([../07_claim_checker](../07_claim_checker/)), which decides in code whether a statistical claim is
supported by a page. Building on a function that never returns an unchecked figure meant the new
skill inherited that guarantee for free. Its evaluation scored 32 of 36 runs
correct with no false verdicts, after it found a unit-scaling bug in the comparison.

The main lesson matches the rest of this project: an LLM is useful for reading, but what makes the
function dependable is the code around it, which decides what it is allowed to return.
