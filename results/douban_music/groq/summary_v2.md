# LLM explanations: generator openai/gpt-oss-20b, extractor openai/gpt-oss-120b (prompt v2), 300 pairs

## Table 7 (by depth)

| Depth | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brief | 0.5067 | 0.4035 | 17.2100 | 75.3072 | 1.0000 | 0.9933 | 0.9956 | 0.9956 | 1.0000 | 0 | 0 |
| medium | 0.9633 | 0.3341 | 33.0300 | 68.6665 | 0.9973 | 0.9756 | 0.9837 | 0.9837 | 0.3000 | 0 | 10 |
| detailed | 1.0000 | 0.3046 | 90.1867 | 44.0997 | 0.9958 | 0.9917 | 0.9936 | 0.9936 | 0.8567 | 0 | 0 |

## Table 9 (medium depth, evidence controls)

| Variant | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| true_evidence | 0.9633 | 0.3341 | 33.0300 | 68.6665 | 0.9973 | 0.9756 | 0.9837 | 0.9837 | 0.3000 | 0 | 10 |
| Cohort-average evidence | 0.9767 | 0.1306 | 30.6500 | 70.0343 | 0.2051 | 0.0089 | 0.0101 | 0.2694 | 0.0400 | 0 | 7 |
| Noise (sigma = 0.2) | 0.7583 | 0.3431 | 34.4100 | 67.6911 | 0.1903 | 0.0011 | 0.0012 | 0.1925 | 0.4000 | 0 | 2 |
| Shuffled evidence | 0.9483 | 0.3269 | 32.9567 | 68.3692 | 0.2075 | 0.0100 | 0.0111 | 0.2476 | 0.3100 | 0 | 6 |

## Extractor validation on template texts (known claims)

300 texts: claim precision 1.0000, claim recall 0.9986, exact claim-set match 0.9967.
Recall by claim type: factor 1.0000, net 1.0000, reference 1.0000, score_from 0.9950, score_to 0.9950.

## API

0 new calls, 3902 cache hits, 0 calls failed after all retries. Replies that needed a retry fallback: none.
