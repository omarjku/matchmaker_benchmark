# NID report: note-identity reporter on the v2 MIDI follower (2026-12-21)

**Result.** v3 = v2 follower + NID reporter. It lowers mean error on every split and loses no piece:

| split | role | tracked | v2 mean | v3 mean | gain |
|---|---|---|---|---|---|
| valid, official pipeline | sanity | 20/20 | 0.00604 | 0.00556 | −8% |
| dev_A | tune | 146/146 | 0.01334 | 0.01107 | −17% |
| dev_B | held-out | 122/122 | 0.00689 | 0.00568 | −17.5% (95% CI excludes 0) |
| new_odd_fixed | held-out | 21/21 | 0.06448 | 0.06280 | −2.6% (95% CI includes 0) |

Frozen at `experiments/midi/yoko-kanno-midi-v3/` (sha256 in `experiments/midi/yoko-kanno-midi-v3.sha256`,
read-only). The pipeline causality check prints `CAUSAL 6/6`.
v3 does **not** get below the monotone floor with v2 (valid 0.00556 vs 0.00443). It closes 30–38% of
the gap between the follower and the monotone floor.

## Method (`nid.py`, about 40 lines, pure Python)

The follower (v2, `si_midi_online.py`, byte-identical) keeps its state and its stop rule. For each
note-on (pitch p, time t, follower onset k), the reporter outputs the beat of the onset that this
note's pitch belongs to:
1. If p is in the current chord S_k, report k.
2. If not, take the nearest onset whose chord holds p in a slot not yet claimed. Search order is
   k+1, k−1, k+2, …, up to k+F forward and k−W backward; forward wins ties. A backward onset must
   have been current or claimed at most `dt_max` s ago. Report that onset and claim the slot.
3. If no onset matches, report k (extra or wrong note).

Frozen params: `W=8, F=4, dt_max=1.0, order=1`.

Why this works: extra and wrong notes have no GT annotation, so they cost nothing however they are
reported. A note that is in the GT has its pitch in its GT chord, so a pitch match near the follower
state is usually right.

## Step 1: where the error is (pre-v2 follower: si_midi_v2 with rec 0.30/0.15)

| | valid (19 TR) | dev_A (146) |
|---|---|---|
| follower mean | 0.00626 | 0.01569 |
| error on backward GT (GT beat < follower beat) | 0.00360 (57%) | 0.00402 (26%) |
| … with the pitch in an earlier chord, ≤4 onsets back | 60% of backward | 75% |
| … with the pitch in an earlier chord, ≤12 onsets back | 96% | 94% |
| oracle pitch reporter, backward only, W=4 / W=12 | 0.00423 / 0.00293 | 0.01286 / 0.01221 |

**CaoJ03M** (`cao_check.py`, v2 follower): 85.7 beats in total, of which 62.2 are on backward GT.
46.2 of those 62.2 (74%) have the pitch **also in the follower's current chord**. That is the match
file oscillating across chords that share pitches near t = 238.7 s, so no causal pitch rule can
recover it. NID recovers 12.5 beats there (85.7 → 73.2).

**Most of the gain is forward, not backward.** The follower often lags 1–4 onsets behind chords that
are already being played. On the pre-v2 follower, backward-only attribution gave valid
0.00626 → 0.00610 and dev_A 0.01569 → 0.01536. Adding forward attribution gave 0.00470 and 0.01079.
On v2, forward-only (W=0) reaches dev_A 0.01205, and adding backward W=8 brings it to 0.01107.

## Tuning (`sweep_v2base.txt`, 42 configs, v2 follower)

- Tune sets: dev_A and new_even_fixed, plus the stress suite: 12 conditions × 19 TRUSTED/REVIEW pieces
  (the BAD Mozart K331 p13 is excluded), 228 trials.
- valid was printed only as a sanity check.
- Choice rule: lowest dev_A mean, with tracking not worse on dev_A, new_even_fixed or stress.
- Grid: order {forward-first, nearest} × F {2..6} × W {0, 2, 4, 8}, plus dt_max {0.5, 1, 2}.
  Nearest-first beat forward-first everywhere. F=4 was best on dev_A; F≥5 helps new_even but hurts
  dev_A and valid.
- Options tried and dropped (all lost): repeated-pitch fallback, median over same-time notes, ties
  going backward, nearest by beat distance.

## Results (`final_eval.txt`; paired per-recording bootstrap, 5000 resamples, gain = v2 − v3)

| split | role | v2 tracked / mean / acc@0.1 | v3 tracked / mean / acc@0.1 | gain [95% CI] | closes of v2→mono gap |
|---|---|---|---|---|---|
| valid (19 TR) | sanity | 19/19 0.00605 0.9896 | 19/19 0.00557 0.9916 | +0.00048 [−0.00069, +0.00200] (8.0%) | 30% |
| dev_A | tune | 146/146 0.01334 0.9804 | 146/146 0.01107 0.9855 | +0.00227 [+0.00169, +0.00287] (17.0%) | 38% |
| new_even_fixed | tune | 21/23 0.13335 0.9247 | 21/23 0.13031 0.9300 | +0.00304 [+0.00024, +0.00563] (2.3%) | 4% |
| **dev_B** | **held-out, run once** | 122/122 0.00689 0.9919 | 122/122 0.00568 0.9940 | **+0.00121 [+0.00069, +0.00175] (17.5%)** | 34% |
| **new_odd_fixed** | **held-out, run once** | 21/21 0.06448 0.9548 | 21/21 0.06280 0.9576 | +0.00168 [−0.00101, +0.00445] (2.6%) | 9% |

On the official pipeline, valid (all 20, `run_submission.py --fold valid`; runs in `runs/valid_v{2,3}`)
gives v2 20/20 0.00604 and v3 20/20 0.00556. This matches the harness.
- `asst_a_floors.py`: grid floor 0.00012, monotone floor 0.00443.
- actual/monotone falls from 1.36× to 1.26×.

Floors (grid / monotone) for the other splits: dev_A 0.00067 / 0.00741, dev_B 0.00023 / 0.00333,
new_even 0.00175 / 0.05347, new_odd 0.00146 / 0.04553. On new_even and new_odd, error is dominated by
lost segments, so the reporter can do little there.

Pre-v2 follower, for reference: the same layer took valid 0.00626 to 0.00470 against a monotone floor
of 0.00447, which closes 88% of the gap. v2 lags less, so less is left for the reporter to fix.

**Stress** (`final_eval_stress.txt`): 19/19 tracked in all 12 conditions, for both v2 and v3.
- Gains in 10 conditions. The CI excludes 0 in each of them:
  - clean, pause, tempo 0.8× and tempo 1.25×: about −11%;
  - drop 5% and insert 5%: −10% and −8%;
  - trill: −11%;
  - skip 2 s / 4 s / 6 s: −4% / −2% / −1%.
- Neutral on repeat_4_8s: +0.00008, CI includes 0.
- Slightly worse on wrong_pitch_5pct: +0.00079, CI [−0.00268, +0.00109] includes 0. Wrong keys there
  stay in the GT, and some match a nearby chord.

## Causality

- `causal_check.py` (harness, v2 + final NID): 48 random prefixes of 8 valid pieces give 51,511
  outputs identical to the full run. Streaming one note-on at a time through `midi_hmm_step` +
  `NidReporter.step`, as `solution.py` does, matches the batch output bit for bit on 3 pieces.
- `team/asst_a_causal_check.py` on the frozen v3 through the real Matchmaker pipeline:
  **CAUSAL 6/6** (`causal_check_pipeline_v3.txt`).
- By construction, output i reads only (p, t, k) of note-ons ≤ i plus the reporter's own claim and
  time tables. It never writes to the follower.

## Rules kept

- The eval fold, `SEALED/` and `sealed*` were never touched. The official run used `--fold valid` only.
- Labels: TRUSTED/REVIEW only.
- dev_B and new_odd_fixed were run once, for the frozen config.
- `experiments/midi/` was only read (Assistant D's code). The only new item there is the `yoko-kanno-midi-v3/`
  folder plus its sha256 file, as the lead asked.
