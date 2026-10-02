# Do Explanation Metrics Detect Unfaithful Recommendation Explanations? A Ground-Truth Study

Code, frozen testbed and all outputs for the ECIR 2027 short paper (anonymous submission).

The testbed explains a post-hoc fairness correction whose score change has exact grouped Shapley
attributions. On five datasets it holds 36,000 template explanations (300 pairs × 3 depths × 8
conditions: faithful C0, faithful paraphrase C0p, and six scripted corruptions C1–C6). We score
eight metric families on a seeded sample of 12,000 of them and on 9,000 explanations written by an
open LLM, and measure how well each metric separates faithful from corrupted texts.

## Layout

| Folder | What it holds |
| --- | --- |
| `testbed/out/<dataset>/` | The frozen testbed: `coalitions.csv.gz` (the 8 coalition values per test pair, from which the exact attributions follow), `pairs.csv` (the 300 sampled pairs with their attributions), `texts.jsonl` (7,200 texts with condition, depth, the intended edit and the known claims), manifests with SHA-256 hashes |
| `testbed/testbed/` | Template generator, paraphrase, corruptions C1–C6, sampling and freezing code |
| `testbed/checkpoints/` | The frozen fairness-correction weights (λ = 0.5, seed 42) per dataset |
| `model/fairexp/` | The explained model (data split, bias features, NCF, correction) and the export of coalition values |
| `model/fairexp/explain/` | LLM generation and extraction (`groq_run.py`), all metric families on the testbed (`testbed_run.py`, `testbed_local.py`), the analysis (`testbed_analyze.py`), human-annotation scoring (`annotation_score.py`), the sign-error analysis (`sign_error.py`) |
| `results/` | Every output the paper reports (see below) |
| `paper/make_figure.py` | Fig. 1 from `detection.csv` |
| `data/README.md` | Where to get the raw datasets (not redistributed) |

## Setup

Python 3.10 or later.

```
pip install -r requirements.txt
pip install -r requirements-local.txt   # only for BERTScore and NLI
```

## Reproduce the paper's numbers from the released outputs (no API key, no raw data)

Run from `model/`:

| Paper | Command | Output |
| --- | --- | --- |
| Fig. 1, detection AUROC with bootstrap intervals; Sec. 4 extractor validation on the testbed | `python -m fairexp.explain.testbed_analyze --results ../results/testbed --testbed ../testbed/out` | `results/testbed/analysis/detection.md`, `extractors.md` |
| Fig. 1, the figure | `python ../paper/make_figure.py ../results/testbed/analysis/detection.csv` | `fig_detection.pdf` |
| Sec. 4, human annotation and both extractors against it | `python -m fairexp.explain.annotation_score --key ../results/annotation/inputs/annotation_key.csv --sheets ../results/annotation/inputs/annotation_sheet_annotator_1.xlsx ../results/annotation/inputs/annotation_sheet_annotator_2.xlsx --results ../results --testbed ../testbed/out --out ../results/annotation --adjudication ../results/annotation/inputs/adjudication_filled.csv` | `results/annotation/annotation_report.md` |
| Table 1, LLM explanations by depth and under the corrupted-evidence controls; readability | already computed | `results/<dataset>/groq/summary_v2.md` |
| Sec. 5 RQ3, the sign error at brief depth | `python -m fairexp.explain.sign_error --results ../results --testbed ../testbed/out` | printed; `results/sign_error.csv` |
| Sec. 5, the extraction prompt (v1 vs v2) | already computed | `results/ml1m/groq/summary*.md` |
| Sec. 4, hand check of the corruptions | already computed | `results/hand_check/HAND_CHECK_RESULT.md` |

## Re-run the LLM steps (Groq API)

Every request and reply is cached (`cache.jsonl` next to each output), so re-running the commands
below with the released caches replays the paper's outputs exactly and makes no API calls; pass
any value as `--api-key`. To query the models afresh, delete the cache and set `GROQ_API_KEY`.
Models: generator `openai/gpt-oss-20b`; extractor A, judges and rubric `openai/gpt-oss-120b`;
extractor B `qwen/qwen3.8-27b`; temperature 0.

```
# LLM explanations and extractor A, per dataset (Table 1)
python -m fairexp.explain.groq_run --evidence ../testbed/out/ml1m/pairs.csv --out ../results/ml1m/groq --n 300 --no-preflight --api-key replay

# all API-based metric families on the testbed sample (100 pairs per dataset, seed 2027)
python -m fairexp.explain.testbed_run --testbed ../testbed/out --dataset ml1m --out ../results/testbed --llm-texts ../results/ml1m/groq/texts_v2.jsonl --api-key replay

# BERTScore and NLI (local models, no API)
python -m fairexp.explain.testbed_local --testbed ../testbed/out --dataset ml1m --out ../results/testbed
```

Repeat for `rtr`, `douban_book`, `douban_music` and `douban_movie`, then run `testbed_analyze` as above.

## Rebuild the testbed from the raw data

1. Download the datasets into `model/raw/` as described in `data/README.md`.
2. `cd model && bash run_model.sh` trains the recommender and the correction (CPU, several hours).
3. `cd testbed && bash run_testbed.sh` exports the coalition values, samples the 300 pairs, builds the texts and freezes them.
4. Compare the hashes in `testbed/out/TESTBED_MANIFEST.json`. Retrained models can differ in the last
   floating-point digits across machines and BLAS libraries; the released `coalitions.csv.gz` is the
   reference for the paper.

## Tests

```
cd model && python -m tests.test_testbed_offline     # testbed_run + testbed_analyze against a mock API
cd model && python -m tests.test_groq_offline
cd testbed && python -m tests.test_pipeline out/ml1m  # faithful texts verify, every corruption changes only its target
```

## Notes

- **Condition labels.** In LLM outputs, `true_evidence` is generation from the true attribution; `Cohort-average evidence`, `Noise (sigma = 0.2)` and `Shuffled evidence` are the three corrupted-evidence controls (medium depth).
- **Rank ties.** 144 testbed texts whose required factors tie at three decimals are excluded from the analysis (`--keep-rank-ties` keeps them).
- **Data.** The raw data are not redistributed. The released texts contain item titles from the public datasets.
