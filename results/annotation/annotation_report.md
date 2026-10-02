# Human annotation of LLM explanations: agreement and extractor validation

100 explanations (gpt-oss-20b), two annotators, blind to condition and evidence.

## Annotator 1 vs annotator 2

| Field | Cohen's kappa | Raw agreement |
|---|---|---|
| Net change: direction | 1.000 | 1.000 |
| PB (popularity): direction | 1.000 | 1.000 |
| IB (interaction history): direction | 0.964 | 0.980 |
| DB (demographic balance): direction | 1.000 | 1.000 |
| Other factor: direction | 0.000 | 0.990 |
| Net change: value (same number, ±0.0005) | — | 1.000 |
| Score before (same number, ±0.0005) | — | 1.000 |
| Score after (same number, ±0.0005) | — | 1.000 |
| PB: value (same number, ±0.0005) | — | 1.000 |
| IB: value (same number, ±0.0005) | — | 0.980 |
| DB: value (same number, ±0.0005) | — | 1.000 |
| Reference term: value (with its sign) (same number, ±0.0005) | — | 0.990 |
| Other factor: value (same number, ±0.0005) | — | 0.990 |

Identical claim sets: 0.970 (97 of 100). Faithful/unfaithful verdict implied by each annotator's claims: agreement 0.990, Cohen's kappa 0.980. Items marked unsure: 8 (annotator 1), 8 (annotator 2).

## Extractors vs the human reading

Reference = the annotators' shared claim set (100 items: 97 where they agree, 3 adjudicated).

| Extractor | Claim precision | Claim recall | Exact claim set | Verdict agreement | Cohen's kappa |
|---|---|---|---|---|---|
| A (gpt-oss-120b) | 0.991 | 0.998 | 0.950 | 0.970 | 0.940 |
| B (second extractor) | 0.990 | 0.992 | 0.950 | 0.980 | 0.960 |

Verdict = Statement-F1 = 1 (every claim supported by the evidence and every required fact covered).
