# Challenges, lessons learned and reflection

## Challenges

**One 8 GB GPU.** Llama 3.1 8B with an 8,192-token context fills most of the laptop's GPU. The
obvious fallback, a second model on the GPU, would either evict the main model or fail for lack of
memory, which is one of the failures the fallback is meant to cover. The fallback (Qwen 2.5 3B)
therefore runs on the CPU (`num_gpu=0`). It is slower, but it can always be loaded. The same limit
shaped earlier work: the helper model in experiment 03 also runs on the CPU.

**A weak fallback model.** The first live test with the main model "down" worked mechanically:
two retries, the circuit opened, Qwen answered, and later calls skipped Llama at once. But Qwen's
answer read "a rate of [Q1][C1]": no figure, and a citation of a calculation that was never run.
The figure checker marked it **NOT VERIFIED**. Availability and quality pull against each other:
a fallback keeps the system answering, but a 3B model is a much weaker agent (4/14 in experiment
03). The design answer is that every answer, whoever wrote it, goes through the same plain-code
checker, and the page says which model answered. The bench then showed the limit of that answer:
with Llama down all run, Qwen got 4 of 14 right, and two of its wrong answers were marked
**verified**, because they contained no figures at all ("a rate of [Q1][area]"; a guess that "p"
means page). The checker verifies figures, not meaning, and a weaker model writes more answers
without figures. In the healthy, flaky and fine-tuned runs, all 19 verified answers were correct.
So the checker was made stricter, and the same fallback run was repeated: both answers were now
shown as NOT VERIFIED, and the healthy run lost no verified answer.

**Changing a shared interface without breaking its users.** Adding breakers and a transport to the
model client broke nine existing tests: their stand-in model classes did not accept the new
arguments. Rather than change every stand-in, the agent now passes the new arguments only to the
real client class. Small, but it is the kind of break that would hit anyone who had built on the
harness.

**Measuring failures on demand.** Real outages are rare and cannot be scheduled for a bench run.
Stopping Ollama by hand could make a model "down" but not "flaky 30% of the time", and would not
repeat. The answer was a fault-injecting transport, seeded, so every arm sees the same failures on
every run, while the models, tools and checker stay real.

**Counting cost when nothing is billed.** Local inference has no per-token bill, so "cost" needed a
definition. The bench counts input and output tokens for every call and prices them at a hosted
Llama 3.1 8B rate, as an estimate of what the same work would cost in the cloud. Finding that rate
was itself a challenge: the figure used ($0.18 per million tokens) comes from third-party price
aggregators, not the provider's own page, and is labelled as approximate.

**Findings the bench exposed in earlier work.** During the live test, experiment 04's document
guard withheld a plain SQL result (`unemployment_rate_2024 5.6`) as if it were an injection. That is
a false positive in the guard, not in the reliability layer. Llama usually selects the state's name
with its figure, so the guard sees a familiar row, but Qwen, as the fallback, selected the figure
alone. The guard had trained and been tested only on rows with a name column, and it scored this
bare text 0.86 injection. Separately, one offline test (`test_verify`) fails on this laptop because
the local index was rebuilt for experiment 02 after its hash was recorded; it passes or is skipped
on a clean checkout.

**Testing the finished system by hand.** Using the browser page the way a user would, including
stopping Ollama in the middle of a question, found seven problems the bench had not. Each was fixed
and has a unit test:

1. *The guard withheld a bare SQL result*, the false positive above. Text with no three words in a
   row is now passed without scoring (`has_prose`), because an instruction needs words. All 320
   test injections are still scored, so experiment 04's recall is unchanged.
2. *The follow-up helper changed a question.* It rewrote a standalone "Which state had the highest
   unemployment rate in 2024?" as "…in December 2024", and the checker passed the answer, because
   5.7 was a right figure for a different question. A rewrite may no longer change a question's
   period (`periods`).
3. *A helper outage failed the whole run.* With only Qwen down, every follow-up failed although
   Llama was healthy. Both helper jobs now fall back to the original text (`_ask`).
4. *The guard withheld the tool's own advice.* An empty SQL result carried the hint "try LIKE
   '%keyword%' …", which scored 76% injection. Advice now goes to the model but never into
   evidence, and an empty result is no longer citable.
5. *Repeated calls used up the budget.* On a pay-band question the model repeated identical calls
   until it ran out, never called `pay_band`, and declined. Research now ends when every call in a
   reply repeats one already made (`Toolbox.is_repeat`): 3 tool calls and 12.8 s instead of 12 and
   32 s, and the right tool.
6. *Revision notes leaked into answers* ("Note: I've kept the original answer…"). Later paragraphs
   about the answer or the checker are now dropped (`drop_meta_notes`); a note on the data stays.
7. *Correct pay-band answers looked like failures*, because the checker does not trust an outside
   server. When that is the only issue, the page now says *Partly verified* (the status is
   unchanged).

The real outage behaved as designed: two retries, the circuit opening, the fallback failing too, and
a clear *Failed* after 21.5 s, never a hang; after Ollama restarted, the next question was verified
without restarting the interface. Questions the data cannot answer (Nevada's rate in 2026, Toronto,
2025 pay) were all declined, and a made-up salary saved as a memory never left the computer. The
bench results in the evaluation were measured before these fixes.

**Still open after testing.**

- *Right figures, wrong claim.* An answer said $143,000 "falls below" a $130,000 midpoint. The
  checker compares figures, not meaning.
- *Tool choice.* "How many jobs did health care add in December 2024?" was declined by both the base
  and the fine-tuned model: they queried the state table and never searched the reports, where The
  Employment Situation gives the figure.
- *Guards.* The question guard blocked a request phrased as a command ("Use the pay band tool to
  check…"); asked as a question, it ran. The document guard withheld two genuine report pages (75%
  and 87%), in line with the 3% of held-out pages experiment 04 measured.
- *Memory and arithmetic.* With "I benchmark wages for software developers in Seattle" saved, the
  agent gave national wages without saying the data has no Seattle figure, then added a meaningless
  calculation using 2,080 hours a year. The checker caught that one (*2080 is not a figure from the
  evidence*), so it showed as *Not verified*.

## Lessons learned

1. **Reliability is mostly about failing well.** Retrying is the easy part. The value is in
   classifying the failure first (a missing model will not come back on a retry; a Python bug must
   never be hidden as "model trouble"), bounding the time spent (backoff cap, circuit breaker), and
   making every fallback visible on the answer.
2. **A deterministic checker makes degradation safer, but only as far as it checks.** It stops a
   weaker model from presenting a wrong figure as checked. It does not stop an answer with no
   figure, or the wrong name next to a right figure: two of the fallback's answers were wrong and
   still marked verified. A fallback needs the checker to be strict about what it cannot check:
   three narrow rules (no figure where one is asked, a made-up citation, a guess) caught both, and
   flagged no correct answer among the 137 verified ones saved so far.
3. **Circuit breakers matter more than retries once something is truly down.** With retries alone,
   every model call of every question waits through the retries again. With the breaker, the first
   call pays a few seconds and the rest skip the dead model at once; with no fallback, questions
   fail in milliseconds instead of hanging.
4. **Inject faults on purpose, and seed them.** Reliability code that has only been exercised by
   unit tests has not been tested against the real stack. A seeded fault injector made the
   failures repeatable and comparable across arms.
5. **Measure quality, latency and cost together.** Each alone misleads: the fallback looks good on
   availability and bad on quality; local inference looks free but is slower than a hosted API.
6. **Small evaluation sets need humility.** Fourteen questions, one run per arm, temperature 0:
   differences of one or two questions between arms are within run-to-run noise (experiment 03 saw
   one question flip between repeats).

## Reflection

Across the course this project grew one layer at a time, and each layer answered a failure the
previous one exposed. Retrieval (experiment 01) took the model from 2/18 to 12/18, but the
remaining errors were in how the model used what it was given. Fine-tuning (experiment 02) fixed
much of that (16/18) but could not rank fifty states or do arithmetic. The agent (experiment 03)
added SQL, a calculator and a checker: its third version answered 10/14, and the harness built on
it 11/14 in each of three runs, on questions plain RAG answered 5/14 of.
Giving an agent tools and untrusted text made it attackable, so experiment 04 added guards and
attacked them with ART. This final project asked the remaining operational question: what happens
when the model itself fails?

The most useful idea throughout has been keeping a plain-code check at the end of the pipeline.
It is what made fine-tuned answers comparable, what makes agent answers trustworthy enough to
show, what limits the damage a successful injection can do, and now what lets a weaker fallback
model stand in without lowering the bar. The models changed; the checker did not need to. The core
task applied the same rule at a smaller scale: the figure extractor (experiment 06) returns a
figure only after code finds it on the page (in a table, under the period asked for), and the
claim checker (experiment 07) builds on it, so its verdicts are decided in code, not by the model.

What I would do next:

- **Better fallback:** a fine-tuned 3B model, or a quantized 8B that fits beside the main model,
  so the fallback is less of a quality drop.
- **Health checks:** probe Ollama in the background and open or close circuits before a user's
  question hits a dead model.
- **A larger evaluation set** with repeats, so differences between arms can be tested for
  significance rather than read off one run.
- **Retrain the document guard** on one-column results, so it judges them itself rather than
  relying on the three-word rule, and on more report text, to cut the false flags on real pages.
- **Semantic checking:** the stricter rules (done in this project) catch answers with nothing to
  check, but not a right number attached to the wrong state; an entailment check on each sentence
  would.
- **Better tool choice:** tell the research step which subjects only the reports cover (industry
  job gains, for one), so a number question is not sent to SQL when no table holds the answer,
  and check the change against the bench.
- **Mark fallback answers in the badge itself**, not only in the footer, so a reader knows the
  weaker model wrote it.
