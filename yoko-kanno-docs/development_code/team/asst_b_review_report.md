# Frozen v4 audio submission review

The one-piece validation smoke test passed (1/1 tracked). No tuning, eval-fold run, or submission edits.

## Submission findings

1. **One onset produces no alignment.** `solution.py:74–81` inherits Matchmaker’s starting index of 0 and stop condition (`matchmaker/base.py:63,97–100,141`). With a single onset, even a chord, the follower exits before reading the queue. Three queued observations produced a `(2, 0)` path, rejected by `matchmaker_eval/run_submission.py:256–258`. Override `is_still_following()` to return `len(self.on) == 1 or super().is_still_following()` so a single onset is reported until stream end.

2. **Empty scores have no valid initial position.** `solution.py:77,96,102` accepts zero onsets. The normal loop returns an empty path, and calling the follower directly raises `IndexError` on the first observation. Reject an empty `self.on` immediately after `score_events(part)` with a clear `ValueError` explaining that the score needs at least one onset.

3. **Numba writes into the submission.** `si_online.py:65` enables disk caching. Both `.nbi` and `.nbc` files for this line already exist under the submission’s `__pycache__`. The smoke run reproduced both writes in a redirected cache. Use `@nb.njit` without `cache=True` to avoid generating these artifacts in the submission.

4. **The bundled weights lack a license link.** `metadata.yaml:13–17` and `piano_cnn.py:1,8` name the model license but omit its text or URL. The [madmom model notice](https://github.com/CPJKU/madmom_models/blob/master/LICENSE) and [CC BY-NC-SA 4.0 §3(a)](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en#s3a) require this when sharing the weights. Scope Apache-2.0 to the code and add the model source, license URL, and a note that the weights were repackaged as `piano_cnn.npz` to `external_data`.

## Benchmark boundary

**Audio of one hop or less** (882 samples at 44.1 kHz) produced no observations even with two score onsets. `matchmaker/io/audio.py:218–223` withholds the first block, so `matchmaker_eval/run_submission.py:256–258` rejects the empty path. If these clips must be supported, pad them to two hops in the input harness. Two silent hops produced one position. Twelve silent hops at both 44.1 and 48 kHz produced 11 finite positions.

No submission-side future-audio read, cross-piece state leak, or missing CI dependency found. The CNN waits for its input frames and returns the stream timestamp. Matchmaker creates fresh processor and follower instances per piece.
