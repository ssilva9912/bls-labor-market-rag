# Reliability bench

14 single questions from experiment 03, one run per arm. Hosted $ is what the same tokens would cost at $0.18 per million (input and output) for a hosted Llama 3.1 8B; running locally costs $0 per token.

| Arm | Correct | Verified (correct / total) | Failed | Median s | p95 s | Tokens in / out | Hosted $ per 1,000 questions | Faults injected | Retries (recovered) | Fallback answers | Answered by |
|---|---|---|---|---|---|---|---|---|---|---|---|
| healthy | 11 / 14 | 7 / 7 | 0 | 10.6 | 42.2 | 7129 / 275 | 1.33 | none | 0 (0) | 0 | llama3.1:8b 83 |
| finetuned | 10 / 14 | 4 / 4 | 0 | 14.1 | 28.1 | 6866 / 258 | 1.28 | none | 0 (0) | 0 | llama3.1-bls-ft 77 |
| flaky | 11 / 14 | 8 / 8 | 0 | 15.1 | 66.6 | 7158 / 283 | 1.34 | timeout 29 | 28 (20) | 2 | llama3.1:8b 81, qwen2.5:3b 2 |
| flaky-unprotected | 0 / 14 | 0 / 0 | 14 | 2.8 | 28.8 | 1499 / 109 | 0.29 | timeout 14 | 0 (0) | 0 | llama3.1:8b 19 |
| main-down | 4 / 14 | 2 / 4 | 0 | 19.5 | 52.9 | 5152 / 167 | 0.96 | down 11 | 2 (0) | 60 | qwen2.5:3b 60 |
| main-down-unprotected | 0 / 14 | 0 / 0 | 14 | 0.0 | 3.0 | 0 / 0 | 0.00 | down 3 | 2 (0) | 0 | none |
| healthy-strict | 11 / 14 | 7 / 7 | 0 | 14.4 | 44.9 | 6887 / 267 | 1.29 | none | 0 (0) | 0 | llama3.1:8b 80 |
| main-down-strict | 4 / 14 | 2 / 2 | 0 | 20.1 | 95.4 | 5614 / 174 | 1.04 | down 12 | 2 (0) | 64 | qwen2.5:3b 64 |
