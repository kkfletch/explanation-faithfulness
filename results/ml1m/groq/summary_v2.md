# LLM explanations: generator openai/gpt-oss-20b, extractor openai/gpt-oss-120b (prompt v2), 300 pairs

## Table 7 (by depth)

| Depth | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brief | 0.5133 | 0.4108 | 18.6067 | 73.2307 | 1.0000 | 0.9000 | 0.9333 | 0.9333 | 1.0000 | 0 | 0 |
| medium | 0.9283 | 0.3354 | 34.5033 | 65.9597 | 1.0000 | 0.9522 | 0.9713 | 0.9713 | 0.4467 | 0 | 3 |
| detailed | 1.0000 | 0.2809 | 89.4733 | 40.4307 | 0.9920 | 0.9917 | 0.9915 | 0.9915 | 0.9433 | 0 | 0 |

## Table 9 (medium depth, evidence controls)

| Variant | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| true_evidence | 0.9283 | 0.3354 | 34.5033 | 65.9597 | 1.0000 | 0.9522 | 0.9713 | 0.9713 | 0.4467 | 0 | 3 |
| Cohort-average evidence | 0.7633 | 0.1199 | 35.1400 | 66.3290 | 0.1836 | 0.0011 | 0.0014 | 0.1775 | 0.3967 | 0 | 6 |
| Noise (sigma = 0.2) | 0.7200 | 0.3326 | 35.1233 | 65.5492 | 0.1938 | 0.0000 | 0.0000 | 0.2008 | 0.4733 | 0 | 0 |
| Shuffled evidence | 0.7583 | 0.3347 | 34.4900 | 66.8299 | 0.2047 | 0.0067 | 0.0078 | 0.1863 | 0.4100 | 0 | 1 |

## Extractor validation on template texts (known claims)

300 texts: claim precision 1.0000, claim recall 0.9957, exact claim-set match 0.9900.
Recall by claim type: factor 1.0000, net 1.0000, reference 1.0000, score_from 0.9850, score_to 0.9850.

## API

0 new calls, 3902 cache hits, 0 calls failed after all retries. Replies that needed a retry fallback: none.
