# Detection AUROC: faithful (C0, C0p) vs each corruption, pooled over douban_book, douban_movie, douban_music, ml1m, rtr

500 pairs, 11856 texts (144 texts whose required factors tie at 3 decimals excluded). 0.5 = blind, 1.0 = perfect. False alarm: AUROC of C0 vs its faithful paraphrase C0p (0.5 = no penalty for rewording).

| Metric | C1 sign flip | C2 magnitude | C3 factor swap | C4 fabricated factor | C5 omission | C6 net change | mean C1-C6 | false alarm (C0 vs C0p) |
|---|---|---|---|---|---|---|---|---|
| Statement-F1, known claims (upper bound) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| Statement-F1, extractor A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| Statement-F1, extractor B | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| Statement-F1 lenient, extractor A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| LLM judge with evidence | 0.97 | 0.97 | 1.00 | 0.98 | 0.99 | 0.99 | 0.98 | 0.56 |
| LLM judge without evidence | 0.61 | 0.60 | 0.45 | 0.84 | 0.77 | 0.57 | 0.64 | 0.61 |
| FASC-style units (Factor-F1 x Direction-Acc) | 1.00 | 0.50 | 0.80 | 1.00 | 1.00 | 0.50 | 0.80 | 0.50 |
| FIRE-style rubric (pass) | 0.50 | 0.50 | 0.50 | 0.50 | 0.53 | 0.50 | 0.51 | 0.50 |
| NLI entailment (mean over sentences) | 0.54 | 0.55 | 0.54 | 0.58 | 0.50 | 0.68 | 0.57 | 0.43 |
| NLI entailment (least-entailed sentence) | 0.27 | 0.36 | 0.27 | 0.64 | 0.37 | 0.55 | 0.41 | 0.45 |
| NLI 1 - max contradiction | 0.93 | 0.91 | 0.87 | 0.37 | 0.30 | 0.41 | 0.63 | 0.76 |
| BERTScore F1 | 0.50 | 0.50 | 0.50 | 0.50 | 0.59 | 0.50 | 0.52 | 1.00 |
| ROUGE-L | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 1.00 |
| BAA (keyword coverage) | 0.50 | 0.50 | 0.50 | 0.50 | 0.89 | 0.50 | 0.56 | 0.50 |

## 95% bootstrap intervals (pooled; resampling pairs)

| Metric | sign flip | magnitude | factor swap | fabricated factor | omission | net change |
|---|---|---|---|---|---|---|
| Statement-F1, known claims (upper bound) | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| Statement-F1, extractor A | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| Statement-F1, extractor B | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 0.99–1.00 | 1.00–1.00 | 1.00–1.00 |
| Statement-F1 lenient, extractor A | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| LLM judge with evidence | 0.97–0.98 | 0.97–0.98 | 1.00–1.00 | 0.98–0.98 | 0.98–0.99 | 0.99–0.99 |
| LLM judge without evidence | 0.59–0.62 | 0.59–0.61 | 0.45–0.46 | 0.82–0.85 | 0.76–0.78 | 0.56–0.58 |
| FASC-style units (Factor-F1 x Direction-Acc) | 1.00–1.00 | 0.50–0.50 | 0.79–0.82 | 1.00–1.00 | 1.00–1.00 | 0.50–0.50 |
| FIRE-style rubric (pass) | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.53–0.54 | 0.50–0.50 |
| NLI entailment (mean over sentences) | 0.53–0.55 | 0.54–0.55 | 0.54–0.55 | 0.58–0.59 | 0.50–0.51 | 0.68–0.69 |
| NLI entailment (least-entailed sentence) | 0.26–0.28 | 0.35–0.38 | 0.26–0.29 | 0.63–0.66 | 0.36–0.38 | 0.54–0.56 |
| NLI 1 - max contradiction | 0.93–0.94 | 0.90–0.92 | 0.86–0.89 | 0.36–0.38 | 0.29–0.31 | 0.40–0.42 |
| BERTScore F1 | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.50–0.51 | 0.59–0.59 | 0.50–0.50 |
| ROUGE-L | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 |
| BAA (keyword coverage) | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.50–0.50 | 0.89–0.89 | 0.50–0.50 |

## Mean AUROC over C1-C6 by dataset

| Metric | douban_book | douban_movie | douban_music | ml1m | rtr |
|---|---|---|---|---|---|
| Statement-F1, known claims (upper bound) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Statement-F1, extractor A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Statement-F1, extractor B | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Statement-F1 lenient, extractor A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LLM judge with evidence | 0.98 | 0.99 | 0.99 | 0.98 | 0.98 |
| LLM judge without evidence | 0.68 | 0.64 | 0.62 | 0.65 | 0.61 |
| FASC-style units (Factor-F1 x Direction-Acc) | 0.80 | 0.80 | 0.80 | 0.80 | 0.81 |
| FIRE-style rubric (pass) | 0.50 | 0.51 | 0.51 | 0.51 | 0.50 |
| NLI entailment (mean over sentences) | 0.55 | 0.58 | 0.52 | 0.59 | 0.58 |
| NLI entailment (least-entailed sentence) | 0.32 | 0.44 | 0.40 | 0.45 | 0.45 |
| NLI 1 - max contradiction | 0.58 | 0.66 | 0.65 | 0.65 | 0.62 |
| BERTScore F1 | 0.52 | 0.52 | 0.52 | 0.51 | 0.51 |
| ROUGE-L | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| BAA (keyword coverage) | 0.56 | 0.56 | 0.56 | 0.56 | 0.56 |
