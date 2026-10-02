#!/usr/bin/env bash
# Rebuild the ECIR testbed from the base-model reimplementation (../model must have been run first).
set -euo pipefail
MODEL=${MODEL:-../model}
DATASETS="ml1m rtr douban_book douban_music douban_movie"
for d in $DATASETS; do
  (cd "$MODEL" && python3 -m fairexp.ecir_export work/$d results/$d "$OLDPWD/out/$d" 0.5)
  python3 -m testbed.sample out/$d
  python3 -m testbed.build_texts out/$d
  python3 -m tests.test_pipeline out/$d
done
python3 -m testbed.freeze_all out $DATASETS
