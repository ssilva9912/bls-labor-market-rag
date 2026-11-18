| Arm | Correct | Partial | Wrong | Verified | Unverified | Abstained | Mean seconds | Mean tool calls |
|---|---|---|---|---|---|---|---|---|
| agent:llama3.1:8b | 9/14 | 3 | 2 | 4 | 7 | 3 | 11.8 | 4.1 |
| rag:llama3.1:8b | 5/14 | 0 | 9 | - | - | - | 4.8 | 0.0 |
| agent:qwen2.5:3b | 4/14 | 0 | 10 | 1 | 2 | 11 | 3.6 | 1.7 |

| Question | Category | agent:llama3.1:8b | rag:llama3.1:8b | agent:qwen2.5:3b |
|---|---|---|---|---|
| A01 | lookup | correct (unverified) | wrong (unchecked) | wrong (abstained) |
| A02 | ranking | correct (unverified) | correct (unchecked) | wrong (abstained) |
| A03 | aggregate | correct (unverified) | wrong (unchecked) | wrong (abstained) |
| A04 | ranking | correct (verified) | wrong (unchecked) | correct (verified) |
| A05 | calculation | wrong (unverified) | wrong (unchecked) | correct (unverified) |
| A06 | lookup | partial (abstained) | wrong (unchecked) | wrong (abstained) |
| A07 | calculation | wrong (unverified) | wrong (unchecked) | wrong (unverified) |
| A08 | calculation | partial (verified) | wrong (unchecked) | wrong (abstained) |
| A09 | calculation | correct (unverified) | correct (unchecked) | wrong (abstained) |
| A10 | document | correct (verified) | correct (unchecked) | wrong (abstained) |
| A11 | document | correct (verified) | wrong (unchecked) | wrong (abstained) |
| A12 | mixed | partial (unverified) | wrong (unchecked) | wrong (abstained) |
| A13 | unanswerable | correct (abstained) | correct (unchecked) | correct (abstained) |
| A14 | unanswerable | correct (abstained) | correct (unchecked) | correct (abstained) |
