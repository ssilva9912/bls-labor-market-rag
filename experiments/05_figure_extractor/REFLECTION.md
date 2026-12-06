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

**Tables are the weak point: 9 of 15.** The checks prove a value is in the quoted row, not that it
sits in the right column. In one run the model gave Washington's December rate for November. That
figure really is in the row, so it passed. The model's own `evidence` said "column: Nov. 2024", so its
explanation of what it did is not reliable either. A user reading `status: ok` would have been
misled. That is the one failure mode that matters, and it is the same one assignment 2 found.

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

1. **Check the column, not just the row.** For table pages, parse the header lines and the row into
   cells, and require the model to name the column header. Code could then verify that the value sits
   under that header. That would have caught the one wrong answer.
2. **Ask the model to quote the header too.** Quoting the header with the row gives the reader, and
   the check, the context.
3. **A larger test set with a second rater**, including other release types and scanned pages.
4. **Treat repeated refusals as a signal.** T3 failed the same way every time. A table-specific
   fallback, such as reading the row by column position, could answer what the general prompt cannot.

The main lesson matches the rest of this project: an LLM is useful for reading, but what makes the
function dependable is the code around it, which decides what it is allowed to return.
