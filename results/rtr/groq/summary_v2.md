# LLM explanations: generator openai/gpt-oss-20b, extractor openai/gpt-oss-120b (prompt v2), 300 pairs

## Table 7 (by depth)

| Depth | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brief | 0.4817 | 0.3873 | 16.8800 | 71.0911 | 1.0000 | 0.7967 | 0.8644 | 0.8644 | 1.0000 | 0 | 0 |
| medium | 0.9433 | 0.2925 | 35.2400 | 66.7939 | 1.0000 | 0.9622 | 0.9773 | 0.9773 | 0.4967 | 0 | 1 |
| detailed | 1.0000 | 0.2823 | 79.5033 | 44.7431 | 0.9920 | 0.9867 | 0.9890 | 0.9890 | 0.6233 | 0 | 0 |

## Table 9 (medium depth, evidence controls)

| Variant | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| true_evidence | 0.9433 | 0.2925 | 35.2400 | 66.7939 | 1.0000 | 0.9622 | 0.9773 | 0.9773 | 0.4967 | 0 | 1 |
| Cohort-average evidence | 0.8283 | 0.1348 | 30.3233 | 73.1996 | 0.2110 | 0.0056 | 0.0072 | 0.2560 | 0.0333 | 0 | 0 |
| Noise (sigma = 0.2) | 0.7367 | 0.3330 | 34.8833 | 65.0427 | 0.1890 | 0.0000 | 0.0000 | 0.1595 | 0.4733 | 0 | 4 |
| Shuffled evidence | 0.8067 | 0.2878 | 35.4033 | 66.6680 | 0.2452 | 0.0500 | 0.0543 | 0.2125 | 0.5367 | 0 | 0 |

## Extractor validation on template texts (known claims)

300 texts: claim precision 1.0000, claim recall 1.0000, exact claim-set match 1.0000.
Recall by claim type: factor 1.0000, net 1.0000, reference 1.0000, score_from 1.0000, score_to 1.0000.

## API

0 new calls, 3902 cache hits, 0 calls failed after all retries. Replies that needed a retry fallback: none.
