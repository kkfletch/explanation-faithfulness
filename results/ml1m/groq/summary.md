# LLM explanations: generator openai/gpt-oss-20b, extractor openai/gpt-oss-120b, 300 pairs

## Table 7 (by depth)

| Depth | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brief | 0.5133 | 0.4108 | 18.6067 | 73.2307 | 0.9853 | 0.8417 | 0.8778 | 0.8778 | 1.0000 | 0 | 17 |
| medium | 0.9283 | 0.3354 | 34.5033 | 65.9597 | 0.9856 | 0.8733 | 0.9078 | 0.9078 | 0.4467 | 0 | 53 |
| detailed | 1.0000 | 0.2809 | 89.4733 | 40.4307 | 0.9587 | 0.9325 | 0.9407 | 0.9407 | 0.9433 | 0 | 67 |

## Table 9 (medium depth, evidence controls)

| Variant | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| true_evidence | 0.9283 | 0.3354 | 34.5033 | 65.9597 | 0.9856 | 0.8733 | 0.9078 | 0.9078 | 0.4467 | 0 | 53 |
| Cohort-average evidence | 0.7633 | 0.1199 | 35.1400 | 66.3290 | 0.1709 | 0.0033 | 0.0041 | 0.1598 | 0.3967 | 0 | 63 |
| Noise (sigma = 0.2) | 0.7200 | 0.3326 | 35.1233 | 65.5492 | 0.1746 | 0.0011 | 0.0013 | 0.1744 | 0.4733 | 0 | 60 |
| Shuffled evidence | 0.7583 | 0.3347 | 34.4900 | 66.8299 | 0.1814 | 0.0078 | 0.0084 | 0.1521 | 0.4100 | 0 | 51 |

## Extractor validation on template texts (known claims)

300 texts: claim precision 1.0000, claim recall 0.7893, exact claim-set match 0.4900.

## API

2999 new calls, 903 cache hits, 0 calls failed after all retries. Replies that needed a retry fallback: {'json_object': 26, 'as_requested': 9}.
