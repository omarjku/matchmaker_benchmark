#!/bin/zsh
# Wait for the pool transcription, then cache DEV paths (dannenberg + pthmm). Test split is NOT cached here.
R="<project>"
while pgrep -f lookahead.py >/dev/null; do sleep 60; done
cd "$R/code/matchmaker_benchmark"
for F in dannenberg pthmm; do
  SPLIT=dev OUTNAME=dev_$F FOLLOWER=$F PYTHONPATH=.:matchmaker_eval nice ../../.venv-bench/bin/python -W ignore ../../experiments/cache_external.py notes_L5/out 0.146 2>&1 | grep -v -i listening | tail -2
done
ls "$R/experiments/cache/dev_dannenberg" | wc -l; ls "$R/experiments/cache/dev_pthmm" | wc -l
