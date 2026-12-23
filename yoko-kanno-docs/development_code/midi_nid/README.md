# midi_nid: note-identity (NID) reporter for the MIDI score follower

A causal output layer on top of any MIDI follower whose state is a score-onset index.
The follower runs unchanged. For each note-on, the layer reports the beat of the score chord that
this note's pitch belongs to:

1. If pitch p is in the follower's current chord S_k, report onset k.
2. If not, take the nearest onset in k+1..k+F or k-1..k-W (order k+1, k-1, k+2, ...; forward wins
   ties) whose chord holds p in a slot not yet claimed. A backward onset must have been current
   or claimed at most `dt_max` seconds ago. Report that onset and claim the slot.
3. If no onset matches, report onset k.

Frozen params: `W=8, F=4, dt_max=1.0, order=1` (`nid.NID_PARAMS`).
Results, CIs and causality checks are in `NID_REPORT.md`.

## Drop-in use

```python
from nid import NidReporter
rep = NidReporter(on, s_lo, s_hi)          # same score arrays as si_midi_online.score_bitmasks(part)
# per note-on (pitch p, time t), after the follower step returned onset index k:
beat = rep.step(p, t, k)                    # report this; keep the follower's k for everything else
```

Batch form: `nid_report(p_arr, t_arr, ks, on, s_lo, s_hi, **NID_PARAMS)` gives one beat per note-on.

## Plugging into solution.py

Already done: `experiments/midi/yoko-kanno-midi-v3/`, which is v2 plus NID (frozen, sha256 in
`experiments/midi/yoko-kanno-midi-v3.sha256`). The diff against v2's `solution.py`:
- `__init__`: `self.nid = NidReporter(self.on, self.s_lo, self.s_hi)` and `self.b = float(self.on[0])`.
- `step`: after each `midi_hmm_step`, call `self.b = self.nid.step(p, t, k)` for every pitch in the
  step, in order. `current_index` still comes from the follower's k, so the stop rule is unchanged.
- `get_current_position`: return `self.b`.

The method name is `yoko-kanno-midi-v3`. `si_midi_online.py` is byte-identical to v2.

## Files

| file | role |
|---|---|
| `nid.py` | the reporter (`python nid.py` runs its self-check) |
| `harness.py` | loads TRUSTED/REVIEW splits and the stress suite, runs the frozen v2 follower, evaluates via `eval_midi.eval_piece` |
| `analyze.py` | step 1: backward-GT error and pitch-oracle bound (on the pre-v2 follower) |
| `diag.py` | gains and losses by category for one config |
| `sweep.py` | tuning grid; `sweep_v2base.txt` is the run on v2 that chose the config |
| `eval_final.py` | follower vs follower+NID: tracked, mean, acc@0.1, floors, paired bootstrap CI (`final_eval.txt`) |
| `causal_check.py` | prefix runs and one-note-at-a-time streaming, compared with batch output |
| `cao_check.py` | how much of CaoJ03M's backward GT any pitch rule can recover |
| `runs/valid_v{2,3}` | official `run_submission.py --fold valid` runs of v2 and v3 |

The `sweep*.txt` logs before `sweep_v2base.txt` use the pre-v2 follower (si_midi_v2 + rec 0.30/0.15).
Some of them also test options that lost and were removed: `rep_back`, `group_median`, `rep`, and
orders 2 and 3.
