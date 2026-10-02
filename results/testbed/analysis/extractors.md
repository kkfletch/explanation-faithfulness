# Extractors against known claims (testbed texts)

**Extractor A**: claim precision 0.9993, recall 0.9973, exact claim set 0.9921; faithful-verdict accuracy vs oracle 0.9995 (kappa 0.999); unresolved extractions 55.

| Condition | C0 | C0p | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|
| exact claim set | 0.994 | 0.994 | 0.999 | 0.993 | 0.996 | 0.976 | 0.994 | 0.991 |
| verdict = oracle | 0.998 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**Extractor B**: claim precision 0.9964, recall 0.9946, exact claim set 0.9747; faithful-verdict accuracy vs oracle 0.9961 (kappa 0.990); unresolved extractions 102.

| Condition | C0 | C0p | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|
| exact claim set | 0.976 | 0.974 | 0.980 | 0.978 | 0.978 | 0.957 | 0.979 | 0.976 |
| verdict = oracle | 0.984 | 0.984 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**A vs B on testbed texts**: faithful-verdict agreement 0.9966, Cohen's kappa 0.991; identical claim lists 0.9713; Statement-F1 correlation 0.999.

**A vs B on 9000 LLM texts** (gpt-oss-20b explanations, all conditions): faithful-verdict agreement 0.9776, Cohen's kappa 0.954; Statement-F1 correlation 0.998; mean F1 A 0.4918 vs B 0.4903.

True-evidence texts, mean Statement-F1 by extractor:

| Dataset | Depth | A | B |
|---|---|---|---|
| douban_book | brief | 0.9900 | 0.9870 |
| douban_book | detailed | 0.9878 | 0.9790 |
| douban_book | medium | 0.9744 | 0.9750 |
| douban_movie | brief | 0.9178 | 0.9133 |
| douban_movie | detailed | 0.9963 | 0.9862 |
| douban_movie | medium | 0.9826 | 0.9831 |
| douban_music | brief | 0.9956 | 0.9944 |
| douban_music | detailed | 0.9936 | 0.9820 |
| douban_music | medium | 0.9837 | 0.9851 |
| ml1m | brief | 0.9333 | 0.9333 |
| ml1m | detailed | 0.9915 | 0.9886 |
| ml1m | medium | 0.9713 | 0.9711 |
| rtr | brief | 0.8644 | 0.8530 |
| rtr | detailed | 0.9890 | 0.9909 |
| rtr | medium | 0.9773 | 0.9773 |

