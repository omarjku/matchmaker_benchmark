# SI-HMM peer review and 146 ms replay

**Fold B improved by 7.6%, from 0.16349 to 0.15103 beats.** The candidate won on 108 of 122 recordings. Both named outliers have strong evidence of a fixed audio–annotation time offset. I kept both in the results with their original labels.

## Frozen comparison

Mean absolute beat error pooled over the cached GT events, using `fastpred.eval_path` and the last report at or before each query. Accuracy is the fraction within 0.1 beat. The baseline is `asst_c2_final.track_piece` plus `ceil_cap_hold` with defaults. Both methods use the requested frame availability of `f / 50 + 0.146` seconds.

| Set | Pieces | Events | Assistant C | Candidate | Reduction | Accuracy, Assistant C → candidate | Wins / ties / losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Valid | 20 | 19,533 | 0.033889 | 0.026279 | 22.5% | 90.79% → 92.35% | 17 / 2 / 1 |
| Dev A | 146 | 248,481 | 0.121332 | 0.109484 | 9.8% | 79.50% → 81.15% | 140 / 1 / 5 |
| Dev B | 122 | 160,887 | 0.163487 | 0.151035 | 7.6% | 76.03% → 76.85% | 108 / 3 / 11 |

On B, errors over one beat contributed 0.04112 → 0.03166 to the pooled mean. That accounts for about three quarters of the gain. On the 107 B recordings outside Assistant C's original external cache, the mean fell from 0.16516 to 0.15291. The corresponding 123 A recordings went from 0.11259 to 0.10054.

I used `dev.dev_sets()` unchanged, including its eight exclusions. I checked filenames against the split **before** loading either matcher cache or validation. No sealed test recording was loaded. The split helper reads both dev folds to apply the frozen filter. Only valid and A entered tuning. I froze one combined candidate and evaluated it once on B alongside the baseline. B is a check on this change. Some B recordings had already informed Assistant C's development.

## Two apparent tracking failures

The evidence points to **mismatched time origins**. For each GT event I averaged the raw onset activations of the pitches in the annotated score chord. I searched ±2 seconds in 20 ms steps, omitting edge events without full coverage. The offset was chosen on the first half of each piece without using either tracker's path. Each quarter independently peaked at the same offset. Negative means the audio occurs earlier than the annotation.

| Recording | Whole-piece Assistant C → candidate | Audio minus GT | Second-half pitch support, original → shifted | Second-half Assistant C error, original → shifted |
|---|---:|---:|---:|---:|
| Fugue_bwv_885__SINKEV06 | 1.72794 → 1.72257 | −0.96 s | 0.062 → 0.957 | 1.68948 → 0.00848 |
| Piano_Sonatas_7-4__LeeS05M | 1.32382 → 1.24767 | −0.50 s | 0.039 → 0.866 | 1.30731 → 0.04480 |

Only the diagnostic query times moved. The already computed Assistant C paths stayed fixed. The first matched notes in the source `.match` files occur at 919/960 and 480/960 seconds, consistent with those offsets. This identifies a clock mismatch but does not establish which preprocessing step introduced it. The sonata still has some residual tracking error. On A the same check found −0.50 s for Fugue 870 / LeeE01M and zero for Scherzo 31 / ChenW04M. A fixed time shift produces a variable beat error as tempo changes, so the existing narrow-IQR beat filter can miss it. Audit audio cuts against MIDI origins before rebuilding labels. Keep time corrections out of the follower.

## Adversarial review

- **The Viterbi recurrence is causal on activations.** It reads the current row, previous evidence and state, and the known score. I found no GT reads, test selection, performer branches or piece-specific constants in the tracker. The fallback reads `heard` and the final DP timestamp for allocation. The loaders themselves accept arbitrary keys. The original verifier checks dev membership after loading, tests only raw indices for causality, and returns accuracy and worst pieces for plain `ceil_cap` alongside the held score (`verify_asst_c2.py:41–42`).
- **The batch reporter can leak future audio.** `track_piece` retains only changes, then `vpred.state:9` stops one second after the last change. A later attack determines whether the clock keeps updating during a rest. In a six-second replay, adding an attack available at 5.146 s changed the step-held value at 4.000 s from 2.3 to 2.1 beats. This is a real counterexample, though extending the original clock changed no scored values on valid or A. The live per-hop reporter has its own clock.
- **Startup conflates silence with event zero.** The old hold advances at 0.226 s even in silence. Also, `fastpred.eval_path` uses the first output before its timestamp, which can backfill a frame-zero skip into times before 146 ms. I reproduced this synthetically. No such skip occurred on valid or A. The new path starts at time zero with the first score beat and waits for a real match.
- **State zero is normalized twice.** `asst_c2_final.py:186,418–432` starts the active range at zero and subtracts the best score both separately and inside the loop. This over-penalizes restarting after a false attack. The candidate uses the existing `solution_build/si_online.py` kernel and excludes zero from the active range during startup. The kernel can then process the remaining frames in one chunk.
- **Timing boundaries matter.** The event timestamps at `asst_c2_final.py:447` implement the requested convention correctly. But `0.12 - 0.04 < 0.08` in floating point, so the repeat guard rejects a four-frame repeat at frames 2 and 6 while accepting frames 0 and 4. Placing the threshold between three and four frames fixes that. The binary fallback's inverse `ceil` delayed 27 of 608 attacks by a frame on the missing Chopin op. 38 cache. The candidate searches actual availability timestamps and uses the recorded frame count.
- **Clock scope.** The centered 4096-sample window plus five hops needs 6,458 samples at 44.1 kHz, about 146.44 ms of physical look-ahead. The harness rounds to 146 ms. The live stream processes the eighth hop for frame zero, at 160 ms of received audio, and stamps it 120 ms because the first hop primes the stream and the next has timestamp zero. These results do not establish an improvement on the live runner.

## What helped and what failed

`asst_b2_tracker.py` projects the trailing three-second tempo by elapsed time plus 130 ms, capped at 400 ms. It reports the nearest score onset, with a minimum of the next onset after a confirmed match and a clamp at score end. This avoids leaping over a rest as soon as the projection crosses a short note. It uses integer 10 ms ticks throughout the input. The SI-HMM uses a slightly lower pitch prior (0.075) and a stronger fast-transition penalty (5.0).

On the original raw indices the new reporter alone scored 0.02729 / 0.11213 on valid / A. Most of the gain came from reporting. With the new tracker, keeping an 80 ms hold when tempo was unavailable scored 0.02652 / 0.11003. A 300 ms cap with that hold hurt valid (0.02749). Smoothing phase across attacks also hurt in the initial reporting trials. I discarded those variants before B.

The only valid regression was the binary fallback, Chopin op. 38 (0.1980 → 0.2277). The three largest B regressions were performances of Impromptu D.899 no. 3, led by ZhangW07M (0.04848 → 0.05718). Immediate next-onset reporting favors this delayed onset metric and can put a displayed cursor ahead during long rests. The reported accuracy counts cached GT events. Matchmaker collapses consecutive identical score beats, so these are not all individual chord notes.

## Reproduction and checks

From `experiments/` with the benchmark environment, run the last line only for a frozen holdout evaluation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
nice -n 10 ../.venv-bench/bin/python -B team/asst_b2_tests.py
nice -n 10 ../.venv-bench/bin/python -B team/asst_b2_eval.py
nice -n 10 ../.venv-bench/bin/python -B team/asst_b2_eval.py --fold-b
```

Each replay used a single process at verified inherited nice +10. Peak RSS was 312 MB for valid/A and 271 MB for B. All nine synthetic regressions and six existing project tests passed. On four real valid/A recordings, truncation and future scrambling preserved both report times and beats at all 16 cutoffs. The frozen tracker SHA-256 begins `821ad6c1ccbd2018`. No shared tracker, submission, label or split was edited.
