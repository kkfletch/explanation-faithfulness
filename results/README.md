# Results

Filled by `tools/collect_results.py` from the working folder the experiments ran in.

| Path | Contents |
| --- | --- |
| `<dataset>/groq/` | LLM explanations with extractor A's claims (`texts_v2.jsonl`), measures (`results_v2.json`, `summary_v2.md`), the v1 extraction-prompt run on MovieLens (`summary.md` or `*_v1.*`), and the request cache (`cache.jsonl`) |
| `testbed/<dataset>/` | Per-text scores of every metric family on the 2,400-text sample (`scores.csv`, `scores_local.csv` for BERTScore and NLI), run metadata, request cache, extractor B on the LLM texts |
| `testbed/analysis/` | Detection AUROC with bootstrap intervals (`detection.csv`, `detection.md`), condition means, extractor validation |
| `annotation/` | Human annotation: report, disagreements; `inputs/` holds the two annotated sheets (anonymised), the item key and the adjudication |
| `hand_check/` | The two annotators' check of 60 scripted corruptions and the recheck after fixes |
| `sign_error.csv` | Written by `python -m fairexp.explain.sign_error` |
