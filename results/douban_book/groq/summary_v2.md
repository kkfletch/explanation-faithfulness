# LLM explanations: generator openai/gpt-oss-20b, extractor openai/gpt-oss-120b (prompt v2), 300 pairs

## Table 7 (by depth)

| Depth | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brief | 0.5067 | 0.4163 | 18.0400 | 75.3467 | 1.0000 | 0.9850 | 0.9900 | 0.9900 | 1.0000 | 0 | 0 |
| medium | 0.9467 | 0.3267 | 33.6100 | 68.1994 | 0.9953 | 0.9611 | 0.9744 | 0.9744 | 0.3000 | 0 | 2 |
| detailed | 1.0000 | 0.3634 | 90.5433 | 57.1457 | 0.9874 | 0.9892 | 0.9878 | 0.9878 | 0.8967 | 0 | 1 |

## Table 9 (medium depth, evidence controls)

| Variant | BAA | Distinct-2 | Mean words | Flesch | Precision | Recall | Statement-F1 | Statement-F1 (lenient) | Word range compliance | failed_generations | unresolved_extractions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| true_evidence | 0.9467 | 0.3267 | 33.6100 | 68.1994 | 0.9953 | 0.9611 | 0.9744 | 0.9744 | 0.3000 | 0 | 2 |
| Cohort-average evidence | 0.9150 | 0.1328 | 32.0533 | 67.5895 | 0.2023 | 0.0044 | 0.0052 | 0.2494 | 0.0667 | 0 | 2 |
| Noise (sigma = 0.2) | 0.7767 | 0.3484 | 34.6267 | 68.3377 | 0.1871 | 0.0011 | 0.0012 | 0.1714 | 0.4267 | 0 | 3 |
| Shuffled evidence | 0.8550 | 0.3231 | 33.3367 | 67.5209 | 0.2132 | 0.0222 | 0.0246 | 0.2297 | 0.2767 | 0 | 3 |

## Extractor validation on template texts (known claims)

300 texts: claim precision 0.9950, claim recall 0.9936, exact claim-set match 0.9733.
Recall by claim type: factor 1.0000, net 1.0000, reference 0.9300, score_from 0.9950, score_to 0.9950.

## API

0 new calls, 3902 cache hits, 0 calls failed after all retries. Replies that needed a retry fallback: none.
