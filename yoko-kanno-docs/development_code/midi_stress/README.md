# MIDI Stress Suite (`experiments/midi_stress/`)

Reproducible, loadable MIDI score-following robustness benchmark constructed strictly from **TUNE** data (`valid` + `dev_A`; **zero** held-out `dev_B`/`new_odd`, `eval`, or `sealed*` pieces), with fixed seed `20261221`.

## Base Pieces (20 TUNE pieces)
- **`valid` (8 pieces):** 4 ASAP (`Prelude_bwv_862`, `Prelude_bwv_891`, `Fugue_bwv_858`, `Transcendental_Etudes_10`), 2 Batik (`kv282_3`, `kv283_3`), 2 Vienna (`Chopin_op10_no3_p07`, `Mozart_K331_1st-mov_p13`).
- **`dev_A` (12 pieces):** 12 unique compositions across all 7 `dev_A` composers (2 Bach, 2 Beethoven, 3 Chopin, 1 Haydn, 2 Liszt, 1 Mozart, 1 Schubert).

## Perturbations (12 conditions × 20 pieces = 240 trials)
All MIDI files are written losslessly on an exact `2000 ticks/sec` (`tpb=960`, `tempo=480000`) grid with GT timestamps snapped to exact `float64` `midi_messages_from_performance` event times (`0` lagging notes).

| Condition | Perturbation | Consistent GT Transform |
|---|---|---|
| `clean` | Unperturbed control on exact 2000 ticks/s grid | Exact float64 clock alignment |
| `skip_2s` | Forward skip excising `2.0 s` near ~35–48% of piece | Drop GT inside `[t0, t0+2)`, shift `>= t0+2` left by `-2.0 s` |
| `skip_4s` | Forward skip excising `4.0 s` near ~35–48% of piece | Drop GT inside `[t0, t0+4)`, shift `>= t0+4` left by `-4.0 s` |
| `skip_6s` | Forward skip excising `6.0 s` near ~35–48% of piece | Drop GT inside `[t0, t0+6)`, shift `>= t0+6` left by `-6.0 s` |
| `repeat_4_8s` | Unwritten backward repeat of `4.0–8.0 s` near ~40–60% | Duplicate GT block `[t0-L, t0)` into `[t0, t0+L)`, shift `>= t0` right by `+L` |
| `wrong_pitch_5pct` | 5% of note-ons shifted by `±1` or `±2` semitones | GT unchanged (pianist played at that beat with wrong key) |
| `drop_5pct` | 5% of note-ons dropped uniformly at random | Drop GT timestamps with 0 surviving notes within 2 ms (exact `.match` semantics) |
| `insert_5pct` | +5% extra notes inserted at random non-GT times (`±1..12` st) | GT unchanged |
| `trill_tremolo` | 2 unwritten ornaments/piece (1 trill `±1..2` st at ~30%, 1 tremolo `±3..12` st at ~65%), `0.5–1.5 s` each at 12–15 notes/s | Anchor GT stays fixed; downstream notes + GT shifted right if ornament exceeds next-onset gap |
| `tempo_08x` | 0.8× tempo scaling (`t -> 1.25 t`), score BPM unchanged | `gt_t -> 1.25 * gt_t` |
| `tempo_125x` | 1.25× tempo scaling (`t -> 0.80 t`), score BPM unchanged | `gt_t -> 0.80 * gt_t` |
| `pause_3_5s` | Unplanned `3.0–5.0 s` silence pause near ~40–55% | Downstream notes + GT shifted right by `+pause_s` |

## Layout & Loading

```
experiments/midi_stress/
  manifest.json             # full metadata, seed, trial paths, perturbation params
  loader.py                 # one-line Python loader for eval_midi / Matchmaker
  build_stress.py           # reproducible generator (seed=20261221)
  run_stress.py             # runner for si_midi + 10 Matchmaker reference methods
  midi/<cond>/<key>.mid     # perturbed performance MIDI files
  gt/<cond>/<key>.npz       # gt_t, gt_b, factors
  meter/<key>.json          # static score meter maps for check_tracking(0.1)
  cache/<cond>_cache.npz    # Assistant D eval_midi.py / build_cache.py format
  cache/<cond>_meta.json    # Assistant D eval_midi.py / build_cache.py format
  runs/<method>.jsonl       # evaluation results
```

### Quick Load for `si_midi` / `eval_midi.py`
```python
import sys
sys.path.insert(0, "experiments/midi")
sys.path.insert(0, "experiments/midi_stress")
import eval_midi as EM, si_midi as SM, loader as SL

cfg = dict(SM.PARAMS, allow_sub_skip=0)
for cond in SL.CONDITIONS:
    s, rows = EM.run_items(SL.load_condition(cond), params=cfg)
    print(f"{cond:18s}: {s['tracked']:2d}/{s['n']:2d}  mean_b={s['mean_b']:.4f}  acc01={s['acc01']:.4f}")
```
