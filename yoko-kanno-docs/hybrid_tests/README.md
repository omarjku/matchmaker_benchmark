# Hybrid tests: error correlation and perfect switch

These are the two tests from step 4.1 of Furi's comparison report ("Analyze Complementarity").
They use saved predictions, so you do not need to run any follower again.

## Run it

You need Python 3 and numpy (`pip install numpy`).

    python hybrid_tests.py

It takes a few seconds, prints a table and writes `results.csv` again.

## Files

| File | What it is |
|---|---|
| `hybrid_tests.py` | The code for both tests |
| `results.csv` | All result numbers |
| `INTRODUCTION_TEXT.docx` | Half a page of text for our introduction |
| `data/<method>/wp_1.tsv` to `wp_20.tsv` | What the follower predicted: time (seconds), score position (beats) |
| `data/<method>/metrics.json` | Official benchmark scores of the same run |
| `data/ground_truth/gt_1.tsv` to `gt_20.tsv` | The true score position of each note onset |

Methods: `hmm`, `arzt`, `dixon`, `pthmm`, `dannenberg` (all built into Matchmaker, default settings)
and `our_midi_v3` (our submitted MIDI follower).

**Data split:** only the public `valid` fold, MIDI input, 20 pieces, 19,533 note onsets.

## Columns in results.csv

- `mean_error_A`, `mean_error_B`: mean error of each follower, in beats
- `error_correlation`: **test 1**. 1 = both are wrong on the same notes. 0 = no link.
- `perfect_switch_error`: **test 2**. Mean error if we always pick the better follower.
- `both_ok`, `only_A_ok`, `only_B_ok`, `both_wrong`: share of notes within 0.1 beat
- `worst_1pct_share_A`, `worst_1pct_share_B`: share of the total error that comes from the worst 1% of notes

## Good to know

- The script checks its mean errors against the official `metrics.json` and stops if they differ.
- This is a cleaned version of the script we used on 21 December. The calculation is the same.
  It was written with AI help, so it falls under the AI statement in our report.
- To make the predictions yourself, use the command from Furi's report in the `matchmaker_benchmark` repository.
  It writes the `wp_*.tsv` files:
  `python matchmaker_eval/run_references.py --input-type midi --fold valid --only dixon arzt hmm pthmm dannenberg --jobs 1 --no-leaderboard`
- The code of our MIDI follower is not in this package. It is in pull request #47 of that repository.
- PTHMM is 0.0236 here and 0.0253 in Furi's report, because here all 20 pieces finished (Furi's run had a disk error on one).
- Dixon is 0.1178 here and 0.1005 in Furi's report, because we count all 20 pieces, also the one it lost.
