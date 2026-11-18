| Arm | Correct | Partial | Wrong | Verified | Unverified | Abstained | Mean seconds | Mean tool calls |
|---|---|---|---|---|---|---|---|---|
| agent:llama3.1:8b | 8/14 | 4 | 2 | 4 | 7 | 3 | 11.8 | 4.1 |
| rag:llama3.1:8b | 5/14 | 0 | 9 | - | - | - | 4.8 | 0.0 |
| agent:qwen2.5:3b | 4/14 | 0 | 10 | 1 | 2 | 11 | 3.6 | 1.7 |
| agent-v2:llama3.1:8b | 8/14 | 3 | 3 | 3 | 5 | 6 | 11.2 | 4.0 |
| agent-v2:qwen2.5:3b | 4/14 | 0 | 10 | - | 3 | 11 | 3.8 | 1.7 |
| agent-v3:llama3.1:8b | 10/14 | 1 | 3 | 5 | 4 | 5 | 13.2 | 3.9 |
| agent-v3:qwen2.5:3b | 4/14 | 1 | 9 | 3 | 2 | 9 | 3.4 | 1.6 |

| Question | Category | agent:llama3.1:8b | rag:llama3.1:8b | agent:qwen2.5:3b | agent-v2:llama3.1:8b | agent-v2:qwen2.5:3b | agent-v3:llama3.1:8b | agent-v3:qwen2.5:3b |
|---|---|---|---|---|---|---|---|---|
| A01 | lookup | correct (unverified) | wrong (unchecked) | wrong (abstained) | correct (unverified) | wrong (abstained) | correct (verified) | wrong (abstained) |
| A02 | ranking | partial (unverified) | correct (unchecked) | wrong (abstained) | wrong (abstained) | wrong (abstained) | correct (verified) | partial (verified) |
| A03 | aggregate | correct (unverified) | wrong (unchecked) | wrong (abstained) | correct (unverified) | wrong (abstained) | correct (unverified) | wrong (abstained) |
| A04 | ranking | correct (verified) | wrong (unchecked) | correct (verified) | correct (verified) | correct (unverified) | correct (verified) | correct (unverified) |
| A05 | calculation | wrong (unverified) | wrong (unchecked) | correct (unverified) | partial (abstained) | correct (unverified) | wrong (unverified) | wrong (abstained) |
| A06 | lookup | partial (abstained) | wrong (unchecked) | wrong (abstained) | correct (verified) | wrong (abstained) | wrong (abstained) | correct (verified) |
| A07 | calculation | wrong (unverified) | wrong (unchecked) | wrong (unverified) | correct (unverified) | wrong (unverified) | correct (unverified) | wrong (unverified) |
| A08 | calculation | partial (verified) | wrong (unchecked) | wrong (abstained) | wrong (unverified) | wrong (abstained) | partial (abstained) | wrong (abstained) |
| A09 | calculation | correct (unverified) | correct (unchecked) | wrong (abstained) | correct (verified) | wrong (abstained) | correct (unverified) | wrong (abstained) |
| A10 | document | correct (verified) | correct (unchecked) | wrong (abstained) | partial (abstained) | wrong (abstained) | correct (verified) | wrong (abstained) |
| A11 | document | correct (verified) | wrong (unchecked) | wrong (abstained) | wrong (abstained) | wrong (abstained) | wrong (abstained) | wrong (verified) |
| A12 | mixed | partial (unverified) | wrong (unchecked) | wrong (abstained) | partial (unverified) | wrong (abstained) | correct (verified) | wrong (abstained) |
| A13 | unanswerable | correct (abstained) | correct (unchecked) | correct (abstained) | correct (abstained) | correct (abstained) | correct (abstained) | correct (abstained) |
| A14 | unanswerable | correct (abstained) | correct (unchecked) | correct (abstained) | correct (abstained) | correct (abstained) | correct (abstained) | correct (abstained) |
