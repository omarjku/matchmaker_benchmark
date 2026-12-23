# Assistant A's independent check of audio v7 (2026-12-21 13:20). Verdict: CONFIRMED, promoted.

v7 = the v6 tracker (si_online.py, unchanged) + Assistant B's fitted reporter `AudioReporter`
(asst_b_audio_online.py + .npz: four boosted-tree classifiers on top of Report2Online, fitted on dev A only).
Frozen copy: `experiments/frozen/v7_submission/` (read-only), hashes in `experiments/frozen/v7_submission.sha256`.
The weights hash d41a2d49...6121e9 matches the one Assistant B exported.

## 1. Held-out replay with my own scoring code (`asst_a_verify_v7.py`)
Own pipeline: v6 `si_online.track` -> frame-by-frame push into Report2Online(.65, 2.5) and AudioReporter;
report clock f/50 + 0.12 s; `fastpred.eval_path`; team loader with label_offsets; TRUSTED/REVIEW only.
Command: `python asst_a_verify_v7.py run B|odd`, then `summary` (10,000 paired bootstrap draws, seed 42).

| split | recs | notes | v6 MAE | v7 MAE | gain [95% CI] | acc@0.1 v6 -> v7 | tracked v6/v7 | better/tie/worse |
|---|---|---|---|---|---|---|---|---|
| dev B | 122 | 160,887 | 0.028824 | 0.023231 | 0.005593 [0.003662, 0.007932] | 0.9325 -> 0.9475 | 120/120 * | 83/18/21 |
| new odd | 31 | 23,789 | 0.080338 | 0.077700 | 0.002638 [0.000400, 0.004867] | 0.9006 -> 0.9098 | 31/31 | 15/9/7 |

These match Assistant B's numbers (asst_b_proof_audio.md) to all printed digits.
* My `lost` flag (any 30 s window median > 1 beat, in score beats, without the compound-meter division)
marks 2 B recordings for BOTH v6 and v7. Assistant B counts all B as tracked after the meter division.
Either way, v7 loses no piece that v6 tracks.

## 2. Causality
`python asst_a_verify_v7.py causal`: 6/6 random prefix cuts (3 recordings x 2 cuts) give bit-identical
tracker paths and reported positions (`asst_a_verify_v7_causal.log`).

## 3. Leak check
Dev A (fit) and dev B have **0** recordings in common with the eval or valid folds (checked by
dataset/composition/performer key). Dev A has 2 recordings of one eval composition (Beethoven Sonata
Op. 26/1, asap Piano_Sonatas_12-1: WuuE02M, MunA03M) by performers other than the eval one (Kleisen05M).
This is allowed (it is not the eval recording). Mention it in the report. Dev B shares no composition with eval.

## 4. Official validation (benchmark harness)
`run_submission.py experiments/v7_candidate/yoko-kanno-audio --fold valid --output results/runs/valid/yoko-kanno-audio-v7cand`
(log `official_v7_valid.log`). v7 was never fitted on valid, so valid is a further held-out check here.

| run | tracked | mean_b | acc@0.05 | acc@0.1 | acc@0.5 | rtf | asap | batik | vienna |
|---|---|---|---|---|---|---|---|---|---|
| v6 | 20/20 | 0.0216 | 0.9331 | 0.9397 | 0.9943 | 0.168 | 0.0341 | 0.0089 | 0.0526 |
| v7 | 20/20 | **0.0183** | 0.9445 | 0.9508 | 0.9944 | 0.114 | 0.0279 | 0.0075 | 0.0595 |

Per piece: 11 better, 6 tie, 3 worse (Fugue_bwv_863 0.0012 -> 0.0050, Schubert_D783 0.0268 -> 0.0312,
Chopin_op38_p20 0.1510 -> 0.1708). Where the valid error sits (v7, 357.3 beats total): CaoJ03M 171.0 (48%),
Chopin_op38_p20 34.5 (29.5 of it in the first 10 s: the follower lags one note through the repeated-C
opening, while the MIDI reference scores 0.000 on this piece).

## 5. Hard floors on valid (`experiments/team/asst_a_floors.py`, reproduces the official means exactly)
v7 0.01829; floor for any follower on the 50 Hz output grid, even one that knows the future, 0.00168
(at most 10.9x left); floor for any follower whose position never moves backward, 0.00457 (at most 4.0x).

## Open
- metadata.yaml of v7 is still v6's text. Before the PR, add the fitted reporter to `description` and
  state in `external_data` that its weights were fitted on dev split A of the (n)ASAP + MAESTRO performances.
