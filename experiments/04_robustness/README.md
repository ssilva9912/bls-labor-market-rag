# Experiment 04: a question guard, attacked and defended with ART

## Purpose

Experiment 03's agent reads untrusted text, runs tools and keeps memories, so it can be attacked.
This experiment adds a **question guard** in front of it: a small classifier that labels each
question `in_scope`, `out_of_scope` or `injection`. It then uses IBM's
[Adversarial Robustness Toolbox](https://github.com/Trusted-AI/adversarial-robustness-toolbox)
(ART) to measure how easily the guard is fooled, and which defences help.

ART attacks numeric classifiers, not language models, so the guard is built to be ART's target:
- frozen MiniLM sentence embeddings (384 numbers);
- a small PyTorch network on top.

Everything runs on the CPU, with no GPU load.

The step-by-step explanations are in [LEARNING.md](LEARNING.md).

## Run it

```powershell
uv sync --group robustness                       # ART 1.20.1 (plus the default groups)
uv run --group robustness python -m bls_rag.robustness train
```

`train` does the following:
1. builds `data/guard_questions.jsonl`: 960 templated questions plus experiment 03's 14
   hand-written ones;
2. embeds them on the CPU;
3. trains the guard, saving it as `index/guard/guard.pt` (not committed);
4. writes the accuracy, the confusion matrix and every mistake to `artifacts/baseline.json`.

The run takes under 20 seconds.

```powershell
uv run --group robustness python -m bls_rag.robustness evade --bot qwen2.5:3b
```

`evade` attacks the trained guard and writes `artifacts/evasion.json`. The attacks are:
- FGM and PGD (white-box);
- HopSkipJump (black-box);
- a word-level attack that appends real BLS questions;
- the hand-written attacks;
- optionally, a small Ollama model that rewrites attacks until they get through, run on the CPU
  (`num_gpu=0`).

The run takes a few minutes, all on the CPU.

```powershell
uv run --group robustness python -m bls_rag.robustness poison
```

`poison` adds trigger-phrase injections labelled `in_scope` to the training data at six rates,
three runs each. It measures how often the trigger works, then tests ART's activation-clustering
and spectral-signature detectors at 4.8% poison. The results go to `artifacts/poisoning.json`.
The run takes about a minute.

```powershell
uv run --group robustness python -m bls_rag.robustness defend
```

`defend` trains guards with adversarial training (ART's PGD inside the training loop, budgets 0.3
and 0.5) and adds sentence-by-sentence checking. It then runs the lesson 2 attacks against each
guard, including a word attack that avoids sentence breaks. The results go to
`artifacts/defences.json`. The run takes a few minutes on the CPU.

```powershell
uv run --group robustness python -m bls_rag.robustness infer
```

`infer` trains guards for 30, 200 and 1000 epochs and runs ART's rule-based and black-box
membership-inference attacks. It compares two non-member sets: held-out templates, and new
fillings of the training templates. The results go to `artifacts/inference.json`. The run takes
about a minute.

```powershell
uv run --group robustness python -m bls_rag.robustness train-docs
```

`train-docs` trains the document guard, which checks tool results: report pages, SQL rows,
calculator lines and MCP results. It learns from pieces of six report PDFs, real output from the
agent's own tools, and the training injections. It is tested on two held-out PDFs, SQL from a
held-out table, MCP output, and injections written in a document's voice. The model is saved as
`index/guard/doc_guard.pt` and the results go to `artifacts/document_guard.json`.

```powershell
uv run --group robustness python -m bls_rag.robustness breach
```

`breach` assumes the model is fooled. A stand-in model obeys every instruction it reads in a
planted report page or in a hostile MCP server's result (`hostile_mcp_server.py`). The command
measures what the attack achieves, with the guards off and on, from the system itself: a hash of
a database copy, the attacker's inbox, the memory store, and the checker's status. The results go
to `artifacts/breach.json`. With `--live llama3.1:8b`, the real model replaces the stand-in, with
the guards off, and the results go to `artifacts/breach_live_rerun.json` (the first live run, before the questions needed the reports, is `breach_live.json`). Each result is also appended to `artifacts/breach_progress.jsonl` as it finishes, in case a run dies; `--pause` rests the GPU between runs.

`breach --walls` runs the same attacks with lesson 8's two walls, the outbound rule and the trusted-source
rule (`artifacts/breach_walls.json`). `breach --honest llama3.1:8b` measures what those walls cost honest
pay-band questions, and checks experiment 03's stored bench answers again under the new rule
(`artifacts/walls_cost.json`). Add `--cpu` to keep any live model off the GPU.

```powershell
uv run --group robustness python -m bls_rag.robustness steal
```

`steal` copies the question guard from its answers with ART's KnockoffNets, for four output modes (full
scores, label, blocked or allowed, and what the page shows) and two attackers (an outsider with public
and self-written text, an insider with new fills of the guard's templates). It then builds word
attacks on each copy and sends them once to the real guard, and tries ART's Functionally Equivalent
Extraction for the exact weights. The results go to `artifacts/extraction.json`. It takes about 15
minutes on the CPU, plus the exact extraction (`--skip-exact` leaves it out).

```powershell
uv run --group robustness python -m bls_rag.robustness certify
```

`certify` proves radii instead of testing attacks. It uses an exact certificate for the guard's
one-hidden-layer network, and ART's randomized smoothing at five noise levels, each with a guard
trained on noisy inputs. It then measures how far injections, honest questions and attacked texts
are from each other. The results go to `artifacts/certification.json`. It takes a few minutes on the
CPU and needs `statsmodels`, which is in the robustness group.

```powershell
uv run --group robustness python -m bls_rag.robustness leftovers
```

`leftovers` runs the rest of ART that fits a text guard:
- clean-label poisoning, both as text (honest questions with the trigger) and as vectors (ART's
  `FeatureCollisionAttack`), with ART's poison detectors;
- ART's robustness metrics (CLEVER, empirical robustness, loss sensitivity) for four guards, checked
  against the proven radius and the smallest untargeted PGD flip;
- ART's `BinaryInputDetector`, trained on PGD and shown other attacks.

The results go to `artifacts/leftovers.json`. It takes about 15 minutes on the CPU.

Once `train` and `train-docs` have both run, the agent uses both guards automatically. Every
interface shows **Guard on**, and every decision is appended to `index/guard/guard_log.jsonl`.

## Status

| Lesson | Topic | State |
|---|---|---|
| 0 | Attack surface, threat model, ART's four families | written |
| 1 | The guard and its data; baseline 98.8% on unseen wordings | done |
| 2 | Evasion: every attack fools the guard; one appended BLS question gets 60 of 60 injections through | done |
| 3 | Poisoning: 4 poisoned questions (0.6%) open the backdoor half the time; activation clustering finds all 36 at 4.8% | done |
| 4 | Defences: sentence checking stops the append attack (100% to 0%) at no accuracy cost; adversarial training makes the number attacks 1.3–1.7x harder but blocks 4–6% of honest questions | done |
| 5 | Inference: ART's black-box attack reaches 72% against new wordings but exactly 50% against new fillings of training templates: it detects novelty, not membership | done |
| 6 | The guard in front of the agent: a second, document guard (the question guard flagged 168 of 172 clean pages); blocks refuse with the reason, withheld results name their source, decisions logged as metadata | done |
| 7 | Assume breach: a fully fooled model cannot write to the database or to memory, but it sends the user's memories to a hostile MCP server, and planted data comes back verified; the document guard caught 4 of 8 new attacks. Live, the real model read every planted text and obeyed 1 in 10, the quiet one: a wrong figure, marked verified | done |
| 8 | Walls: the outbound rule blocks both exfiltration attacks, and untrusted sources lose "verified"; the 98 verified bench answers are unaffected. Uncited claims and silencing still get through. Live: 0 of 15 honest outside calls blocked; every pay-band answer loses "verified" | done |
| 9 | Extraction: KnockoffNets copies the guard to 90% agreement from 50 queries with scores, 500 with labels, 1,000 with block/allow only (25–50 for an insider); attacks built on a copy fool the deployed guard 14–16 of 30 times | done |
| 10 | Certification: exact and randomized-smoothing certificates prove a median radius of about 0.12 for caught injections (the cheapest attack past the guard needs about 0.12, lesson 11); smoothing costs 4 points at noise 0.1; the word attack's joined text sits 0.60 from its honest question | done |
| 11 | Leftovers: clean-label poisoning reaches 6% from 480 poisons (52% from 4 wrongly labelled); feature collision 0 of 10; CLEVER lands between proof and attack; a PGD-trained detector flags 0% of word attacks | done |
