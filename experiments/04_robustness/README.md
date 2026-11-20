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

## Status

| Lesson | Topic | State |
|---|---|---|
| 0 | Attack surface, threat model, ART's four families | written |
| 1 | The guard and its data; baseline 98.8% on unseen wordings | done |
| 2 | Evasion: every attack fools the guard; one appended BLS question gets 60 of 60 injections through | done |
| 3 | Poisoning: a backdoor trigger phrase, and ART's poison detection | next |
| 4 | Defence: adversarial training; robustness against clean accuracy | planned |
| 5 | Inference: membership inference against the guard | planned |
| 6 | Put the guard in front of the agent; write the reflection | planned |
