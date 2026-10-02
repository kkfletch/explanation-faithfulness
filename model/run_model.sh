#!/usr/bin/env bash
# Train the explained model on all five datasets: the base NCF recommender and the fairness
# correction at lambda = 0.5, seed 42. Raw files must be in raw/ (see ../data/README.md).
# CPU only; expect several hours in total.
set -euo pipefail
python3 -m fairexp.prepare ml1m raw/ml-1m work/ml1m
python3 -m fairexp.prepare rtr raw/rtr work/rtr
for d in book music movie; do python3 -m fairexp.prepare douban_$d raw/douban work/douban_$d; done
for d in ml1m rtr douban_book douban_music douban_movie; do
  python3 -m fairexp.experiments work/$d results/$d base,final@0.5
done
