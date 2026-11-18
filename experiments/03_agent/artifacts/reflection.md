# An Analyst Agent for BLS Labor Market Questions

## The process

A labor-market analyst answering a question finds the right table, pulls the figures, works out differences or rankings, writes a sourced answer, and checks every number before sending it. The same steps sit behind wage benchmarking for a job offer or a monthly market brief, and behind the analytics work a software services business does for clients over their own databases. This experiment automates the first four steps and turns the fifth into a code-enforced gate.

## The agent

A local Llama 3.1 8B model researches with three tools: read-only SQL over a database parsed from three tables in the BLS PDFs, a search of the eight reports, and a calculator. A second call writes an answer from the gathered evidence only, citing each figure. Python code then reviews it: every figure must match the evidence its sentence cites. A failed review sends the agent back to research once; if it still fails, the answer is returned marked NOT VERIFIED rather than presented as checked.

## Where it helps

On 14 fixed questions the agent answered 8 correctly against 5 for the plain RAG pipeline of experiments 01 and 02. The gain is in questions over a whole table: ranking states, counting those above the national rate, finding the leading division. RAG cannot do these from four page excerpts and even declined Washington's annual rate, as in experiment 01. Both unanswerable questions were declined in every arm. The reviewer earned its place: in the first run it flagged every invented citation and miscalculated figure, and three of the four answers it marked verified were correct.

## Where it fails

Arithmetic is the weak point, and the cause is tool use rather than reasoning. The model filled the calculator with field names or invented argument shapes, so most calculator calls failed; it then did the sums itself and got them wrong. It sometimes cited calculations it never ran, repeated a broken query six times, and lost track of what a single-row result meant. The 3B model declined almost everything. The reviewer checks figures, not meaning, so it marked some correct answers unverified and, before a fix, passed one calculation built on an invented number. Fixing the five defects the first run exposed improved trustworthiness (no answer marked verified was wrong) but not the total: three questions improved and three regressed. With 14 questions and one run, that difference is noise.

## Is it worth it

For questions that need a whole table, yes: the agent answers what retrieval alone cannot, and the review step makes its failures visible instead of silent. It costs about six model calls and twelve seconds per question against one call and five seconds. The limiting factor is the model's tool use, not the design. In a business setting I would deploy it as an analyst's assistant with read-only access, a person approving every answer, a logged trace for each run, and a client-specific test set, and I would try a stronger tool-calling model before adding tools or autonomy.

## Limits

Fourteen questions, one run per arm, automatic scoring of required figures, and a version 2 tuned on the same questions.
