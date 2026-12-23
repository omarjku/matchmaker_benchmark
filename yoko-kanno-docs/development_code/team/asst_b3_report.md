# Round 3 tracker — no held-out gain

**Keep the v3 tracker.** Slowing the tempo update improved all three tuning
sets, but pooled error on the 154 held-out recordings rose **0.45%**.
The tracker also lost ground on held-out repeated notes. The submission is unchanged.

## Frozen comparison

The only parameter change was `tempo_alpha` from **0.22 to 0.12** in
`asst_b3_tracker.py`. This gives the latest log-tempo estimate less weight
after a match. Both arms used the same SI-HMM kernel, initial-state guard
and unmodified v3 `asst_c_online.Report2Online` at 50 Hz with 120 ms latency,
lead 0.105 s and cap 0.40 s. The 04:28 instruction supersedes the older
reporter settings in the handoff.

Mean absolute error in score beats, pooled over ground-truth points.
Lower is better. W/T/L counts recordings with lower/equal/higher error.

| Set | Recordings | Points | v3 | Candidate | Relative change | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| Tune · valid | 20 | 19,533 | 0.021973 | 0.021890 | −0.38% | 4/13/3 |
| Tune · A | 146 | 248,481 | 0.058051 | 0.056657 | −2.40% | 66/28/52 |
| Tune · new even | 54 | 21,105 | 0.212027 | 0.204493 | −3.55% | 12/37/5 |
| Held out · B | 122 | 160,887 | 0.030747 | 0.031076 | +1.07% | 28/53/41 |
| Held out · new odd | 32 | 23,877 | 0.092969 | 0.092107 | −0.93% | 6/20/6 |
| **Held out · pooled** | **154** | **184,764** | **0.038788** | **0.038963** | **+0.45%** | **34/73/47** |

## What failed

- **Weak attacks.** Boosting the odds of quiet opening pitches and recently
  struck keys recovered a missed repeat in a controlled example. A 4× opening
  boost with a 3× repeat boost raised validation error to 0.022434 and A to
  0.058524. A 1.5× repeat boost still hurt validation. Neither went to holdout.
- **Chord handling.** Lowering `chord_decay` to 0.65 helped A but hurt
  validation (0.022346). Reducing `p_hit` to 0.40 hurt all three tuning sets.
  Only the slower tempo update on its own improved all three tuning sets.
- **Uneven benefits.** The frozen change improved validation Chopin op. 38
  from 0.163366 to 0.153465 and A's 17 op. 25 no. 1 performances from
  0.067704 to 0.064464. On new even, three Beethoven 17-1 performances
  accounted for 157.79 of the 159.02 beats saved. `kraisler__05` worsened
  from 1.490828 to 1.574948. On new odd, one Schubert 894-2 performance
  saved 28 beats, exceeding the entire set's net saving of 20.60 beats.
- **Repeated notes.** We counted a target if its score event shared at
  least one pitch with the immediately preceding event, including partial
  chord overlap. This measures reporting error at those targets, not onset
  recall. On B it rose from 0.059545 to 0.062045 and on new odd it fell
  from 0.156338 to 0.155570. Across all 12,371 held-out repeat targets it
  rose from **0.080772 to 0.082555**. A quiet repeat after two stretched
  intervals is fixed in the regression test, but the result did not generalize.

## Protocol and checks

- Used the existing dev-only inventories, exclusions and seeded composition
  split for A/B, and CRC32 parity of the normalized composition name for
  new even/odd. With `LABELFIX=1`, added the frozen `label_offsets.json` shifts
  to reference times only (16 A, 23 B). No sealed or synthetic test data
  or course evaluation fold was loaded.
- Regenerated the one missing raw validation activation array (op. 38 p20)
  in memory from validation audio with `solution_build/piano_cnn.py`.
  This reproduced v3's 0.1634 on that recording and 0.0220 overall.
  No shared cache, split, submission or other team file was changed.
- The standalone tracker reproduced both arms' error sums exactly on all
  220 tuning recordings. Froze the code before the single paired B/odd run
  and verified file checksums afterward. No further tuning. One process,
  inherited nice +15, peak RSS below 400 MiB.
- All four tests passed, including truncating and replacing future activation
  frames for both raw tracker indices and live reported beats. The checks
  cover the activation-to-report path at the specified live clock.

From `experiments/`, run the tests and tuning replay with a private Numba cache.
The one-shot `--held-out` run has already been used.

```sh
export LABELFIX=1 NUMBA_CACHE_DIR="$(mktemp -d)"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 10 ../.venv-bench/bin/python -B team/asst_b3_tests.py
nice -n 10 ../.venv-bench/bin/python -B team/asst_b3_eval.py > <scratch>/asst_b3_tune.csv
tail -5 <scratch>/asst_b3_tune.csv
```
