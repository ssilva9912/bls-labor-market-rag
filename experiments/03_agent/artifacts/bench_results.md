# Evaluation bench

## Questions

| Arm | Correct per run (of turns) | Follow-ups correct | Verified: correct / total | Unstable turns | Mean s | Model calls | Helper calls |
|---|---|---|---|---|---|---|---|
| questions:harness | 11, 11, 11 (of 14; mean 11) | n/a | 24 / 30 | 0 | 9.6 | 5.4 | 0 |
| questions:search-helper | 9, 10, 10 (of 14; mean 9.67) | n/a | 20 / 27 | 1 | 15.1 | 5.5 | 0.3 |

## Conversations

| Arm | Correct per run (of turns) | Follow-ups correct | Verified: correct / total | Unstable turns | Mean s | Model calls | Helper calls |
|---|---|---|---|---|---|---|---|
| conversations:no-rewrite | 5, 4 (of 13; mean 4.5) | 1/14 | 9 / 14 | 1 | 7.5 | 5.3 | 0 |
| conversations:self-rewrite | 10, 10 (of 13; mean 10) | 12/14 | 18 / 18 | 0 | 6.9 | 4.8 | 0 |
| conversations:helper-rewrite | 10 (of 11; mean 10) | 6/6 | 9 / 9 | 0 | 8.4 | 3.8 | 0.5 |
