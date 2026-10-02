# LLM explanations: generator openai/gpt-oss-20b, extractor openai/gpt-oss-120b (prompt v2), 300 pairs

## Table 7 (by depth)

| Depth | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brief | 0.4533 | 0.3982 | 17.4000 | 74.9763 | 1.0000 | 0.8767 | 0.9178 | 0.9178 | 0.9967 | 0 | 2 |
| medium | 0.9617 | 0.3591 | 31.8833 | 74.1095 | 0.9984 | 0.9722 | 0.9826 | 0.9826 | 0.1933 | 0 | 12 |
| detailed | 1.0000 | 0.3609 | 102.3667 | 41.8973 | 0.9969 | 0.9958 | 0.9963 | 0.9963 | 0.9100 | 0 | 0 |

## Table 9 (medium depth, evidence controls)

| Variant | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| true_evidence | 0.9617 | 0.3591 | 31.8833 | 74.1095 | 0.9984 | 0.9722 | 0.9826 | 0.9826 | 0.1933 | 0 | 12 |
| Cohort-average evidence | 0.7333 | 0.1491 | 33.9933 | 72.5164 | 0.2150 | 0.0000 | 0.0000 | 0.1447 | 0.3967 | 0 | 1 |
| Noise (sigma = 0.2) | 0.7350 | 0.3530 | 32.5267 | 73.9961 | 0.1886 | 0.0000 | 0.0000 | 0.1728 | 0.2167 | 0 | 6 |
| Shuffled evidence | 0.7533 | 0.3524 | 31.8800 | 75.1279 | 0.2631 | 0.0778 | 0.0825 | 0.2032 | 0.1867 | 0 | 13 |

## Extractor validation on template texts (known claims)

300 texts: claim precision 0.9986, claim recall 0.9979, exact claim-set match 0.9900.
Recall by claim type: factor 1.0000, net 1.0000, reference 0.9900, score_from 0.9950, score_to 0.9950.

## API

0 new calls, 3902 cache hits, 0 calls failed after all retries. Replies that needed a retry fallback: none.
