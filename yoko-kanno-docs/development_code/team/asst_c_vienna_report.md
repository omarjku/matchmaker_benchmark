# Vienna Diagnosis & DEV Proxy Yardstick (Frozen v3, No Eval Data, No Tuning)

> **Compliance:** No method parameters or code were changed. Diagnosis uses ONLY the 4 `valid` Vienna recordings. The proxy yardstick (`team/vienna_proxy.json`) uses **DEV pools only** (`dev_A`, `dev_B`, `new_even`, `new_odd`, unflagged `synth_dev`); `valid`, sealed test splits (`split.json`, `split_new.json`, synth test), eval fold, all Vienna compositions (including unflagged `synth__asap__Etudes_op_10_3__SunMeiting08`), and amateur `jiang2023` are strictly excluded.

---

## 1. Diagnosis of Frozen `v3` on the 4 Valid Vienna Pieces

**Method:** `asst_b2_tracker.track` (`LAT = 0.12 s`) + `asst_c_predict.report2` (`100 Hz`; live `50 Hz` `Report2Online` and `v2` `C.report(0.10, 0.30)` give identical numbers on all 4 pieces).
**Cache note:** `experiments/amt/madmom_L5/act/vienna__Chopin_op38__Chopin_op38_p20.npz` is missing on disk; using the binary `heard` fallback inflates `op38_p20` to `0.1856`. Computing fresh activations with `solution_build/piano_cnn.py` reproduces all 4 official `v3` runner scores (`results/runs/valid/yoko-kanno-audio-v3/metrics.json`) to 4 decimals.

| Valid Vienna Piece | GT pts | `v3` `mean_b` | `v3` `@0.1` | `perfect_ks` + `report2` | `perfect_ks` `@0.1` | Tracking gap (`trk%`) | `sum(\|err\|)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vienna__Chopin_op10_no3__..._p07` | 162 | **0.0000** | 1.0000 | 0.0000 | 1.0000 | +0.0000 (0.0%) | 0.0 b |
| `vienna__Mozart_K331_1st-mov__..._p13` | 180 | **0.0056** | 0.9944 | 0.0056 | 0.9944 | +0.0000 (0.0%) | 1.0 b |
| `vienna__Schubert_D783_no15__..._p12` | 112 | **0.0268** | 0.9643 | 0.0268 | 0.9464 | +0.0000 (0.0%*) | 3.0 b |
| `vienna__Chopin_op38__..._p20` | 202 | **0.1634** | 0.9158 | 0.0198 | 0.9604 | +0.1436 (**87.9%**) | 33.0 b |
| **POOLED (4 valid Vienna)** | **656** | **0.0564** | **0.9665** | **0.0122** | **0.9771** | **+0.0442 (78.4%)** | **37.0 b** |

*\*Schubert's aggregate gap is 0.0000 only by cancellation: `v3` has `2.0 b` of real tracking errors + `1.0 b` latency floor, while `perfect_ks` has `3.0 b` latency floor (6 fast pickups × `0.5 b`, 4 of which `v3` avoids because the CNN peaks ~10–20 ms early).*

### Exact Root-Cause Breakdown of All `37.0 b` of `v3` Error

- **Reporter vs Tracker:** `report2` on `perfect_ks` matches the best `ceiling.py` grid on every piece (`0.0122 b` pooled, zero pause/fermata overshoot). **78.4% of pooled error (`87.9%` on `op38_p20`) is tracker error.**
- **`Chopin_op38_p20` — `33.0 / 37.0 b` (`89.2%` of all Vienna valid error):**
  1. **Start *pianissimo* miss + repeated-pitch 6/8 phase lock-in (`25.0 b`, `idx 1..11`, `67.6%` of all Vienna error):** Opening `k=0` (`C4+C5`, `t=0.00s`, MIDI vel `[10, 19]`, pedal `124`, `rms=-11.6 dB`) yields CNN peak `act=[0.09, 0.01]`, so the tracker misses `k=0` and starts on `i=1` (`t=0.42s`) as `k=0`. Because `op38` opens with 7 identical `C4+C5` chords in alternating 6/8 (`db=1, 2, 1, 2`), being 1 event out of phase aligns the short `0.40 s` (`db=1`) step at `i=3` (`f=71`, clean `act=0.997`) against a score `db=2.0` transition; `lam_fast=5.0` rejects the `0.997` onset, widening lag to `-2..-3` events until the first new melody pitch (`E5`, `k=11`, `t=5.76 s`).
  2. **End rolled-chord -> repeated-note coda overshoot (`7.0 b`, `idx 197..200`, `18.9%` of all Vienna error):** `k=196` is an 8-note F-major chord (`F1..A4`) rolled slowly over **`3.92 s`** (`110.56–114.48 s`), followed by 5 soft repeated single `A4` notes (`k=197..201`, vel `21..43`, `rms=-11.3 dB`). Entering `k=196` on `F1`, the tracker accrues overdue `stay_decay` across 6 intermediate arpeggio notes; when `k=196`'s own top note `A4` arrives at `114.48 s`, it jumps **`196 -> 198`** (`0.91 s` BEFORE `k=197` at `115.39 s`), staying `+1..+2 b` ahead to the end.
  3. **Middle 185 notes (`idx 12..196`, 109 s):** **Zero tracking errors**; only 2 fast `db=0.50` pickups (`idx 139, 157`, `dt=0.11–0.12 s <= LAT`, `1.0 b`, identical in `perfect_ks`).
- **`Schubert_D783_no15_p12` — `3.0 / 37.0 b` (`8.1%`):**
  - `2.0 b` tracking error on repeated-pitch chords: `i=69` missed after `i=67/68` repeated pitches masked its bass (`act=0.001–0.079`, pedal `101`, causing `-1.0 b` at `i=70`); `i=110` (`D#3,C#4,G4,A#4`) repeats 3/4 pitches of `i=109` (`C#4,G4,A#4`) with `D#3` masked (`act=0.010`), causing a **backward bounce `110 -> 109`** and `-1.0 b` on the final chord `i=111`.
  - `1.0 b` irreducible latency floor (`i=75, 102`: `db=0.50`, `dt=0.08–0.09 s < LAT`, same in `perfect_ks`).
- **`Mozart_K331_1st-mov_p13` — `1.0 / 37.0 b` (`2.7%`):** Single GT-order artifact (`i=167`, `gt_b` steps `200 -> 201 -> 200 -> 201` in `18 ms`; identical in `perfect_ks`). Zero tracking/reporting errors despite `45.2%` repeated-pitch overlap and `88.9%` pedal.
- **`Chopin_op10_no3_p07` — `0.0 / 37.0 b`:** Perfect (`162/162`) due to steady slow `db=0.25` pulse (`min dt=0.263 s >> LAT`, `9.9%` pitch overlap), though heavy pedal (`97.5%`) and soft-moderate dynamics (`med vel=49`) remain relevant traits for other eval pianists.
- **Ornaments:** Zero MusicXML grace/ornament tags in the 4 scores, but short written dotted/16th pickups (`dt=0.08–0.14 s`) account for all non-artifact prediction-floor errors (`7.0/8.0 b` of `perfect_ks`).

---

## 2. DEV-Only Vienna-Proxy Yardstick (`team/vienna_proxy.json` & `team/vienna_proxy_eval.py`)

- **Method-independent construction:** Scanned 629 clean DEV recordings (`dev_A`: 146, `dev_B`: 122, `new_even` ex-`jiang2023`: 24, `new_odd` ex-`jiang2023`: 21, unflagged `synth_dev` ex-`Etudes_op_10_3`: 316) using **only** score pitch/beat geometry, monotonic GT timing (with frozen tracker-free `team/label_offsets.json`), and tracker-free raw CNN expected-pitch activation at GT frames. **No tracker or reporter was run during selection.**
- **Size & hygiene:** **120 non-overlapping segments** (`3,500` GT points) across **100 unique DEV recordings** and **56 compositions** (capped at `<=2` segs/comp/trait, `<=4` globally; zero real/synth `(comp, perf)` duplicates). Pool split: **`real_heldout` 46** (`dev_B` 28 + `new_odd` 18), **`synth_dev` 44** (`upright_kw` 22, `salamander` 9, `ydp` 8, `musescore` 5; `dixon_studio` 17, `jack_lyons_hall` 15, `york_liveroom` 12), **`real_tune` 30** (`dev_A` 18 + `new_even` 12).
- **6 traits (20 segments each):** `rep_same_pitch` (high consecutive pitch overlap + exact/subset chord repeats, slow-moderate pace), `soft_rep_opening` (piece starts `e0=0..25` with soft or repeated opening), `soft_pp_pedal` (interior soft/pedal-masked dips in expected-pitch activation), `fermata_coda` (10 `coda_end` piece endings + 10 `fermata_pause` long pauses/rolled-chord transitions), `fast_pickup_ornament` (short `0.025–0.14 s` pickups adjacent to `>=0.25 s` notes), and `lyrical_cantabile` (slow expressive polyphonic `op10_no3`/`K331` regression guard).
- **Scorer (`team/vienna_proxy_eval.py`):** Runs any `(track, report)` pair on full pieces (preserving realistic causal state), slices exact segment GT, asserts DEV-only hygiene & `label_offsets.json` parity, and optionally computes `ceiling.perfect_ks`. Runs in **~5.5 s** (`2` workers, `92 MB` RSS).

```bash
# Score frozen v3 (100 Hz) with ceiling split:
nice -n 10 ../.venv-bench/bin/python team/vienna_proxy_eval.py --ceiling
# Score a custom tracker on strictly held-out roles (dev_B + new_odd + synth_dev):
nice -n 10 ../.venv-bench/bin/python team/vienna_proxy_eval.py \
  --track my_mod:track --report asst_c_predict:report2 --roles real_heldout synth_dev --ceiling
```

---

## 3. Frozen `v3` Baseline on `team/vienna_proxy.json` (`LAT = 0.12 s`)

| Group | Segs | GT pts | `v3` `mean_b` | `v3` `@0.1` | `v3` `@0.5` | Seg med | `pk` (`report2`) | Gap (`trk%`) | `v2` `mean_b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL POOLED** | **120** | **3,500** | **0.0979** | **0.901** | **0.957** | **0.0183** | **0.0236** | **+0.0742 (75.8%)** | 0.0995 |
| *Trait-macro mean* | *6×20* | *3,500* | ***0.1010*** | *—* | *—* | *—* | *0.0231* | *+0.0779 (77.1%)* | *0.1024* |
| *Live `v3` (`50 Hz`)* | *120* | *3,500* | *0.0980* | *0.899* | *0.957* | *0.0183* | *0.0245* | *+0.0735 (75.0%)* | *—* |
| `rep_same_pitch` | 20 | 600 | **0.0626** | 0.927 | 0.970 | 0.0250 | 0.0186 | +0.0440 (**70.2%**) | 0.0650 |
| `soft_rep_opening` | 20 | 500 | **0.0768** | 0.900 | 0.948 | 0.0333 | 0.0073 | +0.0694 (**90.5%**) | 0.0768 |
| `soft_pp_pedal` | 20 | 600 | **0.2374** | 0.760 | 0.890 | 0.1417 | 0.0163 | +0.2211 (**93.2%**) | 0.2411 |
| `fermata_coda` | 20 | 500 | **0.1577** | 0.942 | 0.962 | 0.0000 | 0.0089 | +0.1487 (**94.3%**) | 0.1528 |
| ↳ `coda_end` / `fermata_pause` | 10/10 | 250/250 | 0.1635 / 0.1518 | .928 / .956 | .944 / .980 | .000 / .005 | .0040 / .0138 | 97.5% / 90.9% | .1622 / .1435 |
| `fast_pickup_ornament` | 20 | 600 | **0.0470** | 0.895 | 0.980 | 0.0187 | 0.0763 | -0.0293 (-62.4%) | 0.0545 |
| `lyrical_cantabile` (guard) | 20 | 700 | **0.0245** | 0.974 | 0.986 | 0.0000 | 0.0113 | +0.0132 (53.8%) | 0.0245 |
| `real_heldout` (`dev_B`+`new_odd`) | 46 | 1,340 | **0.0215** | 0.958 | 0.995 | 0.0000 | 0.0220 | -0.0005 (-2.3%) | 0.0236 |
| `real_tune` (`dev_A`+`new_even`) | 30 | 875 | **0.1365** | 0.877 | 0.934 | 0.0514 | 0.0317 | +0.1048 (76.8%) | 0.1402 |
| `synth_dev` (unflagged) | 44 | 1,285 | **0.1512** | 0.858 | 0.933 | 0.0550 | 0.0198 | +0.1313 (**86.9%**) | 0.1510 |
| **Held-out roles (`real_heldout`+`synth_dev`)** | **90** | **2,625** | **0.0850** | **0.909** | **0.965** | **0.0133** | **0.0210** | **+0.0640 (75.3%)** | — |

**Key alignment check:** Without using `v3` errors during selection, the DEV yardstick reproduces the Vienna valid error structure closely: overall tracking share **`75.8%`** (`75.3%` held-out roles) vs **`78.4%`** on valid Vienna; tracker-dominated gaps (`70%–97%`) on `soft_pp_pedal`, `fermata_coda`, `soft_rep_opening`, and `rep_same_pitch`; zero tracking gap on `fast_pickup_ornament` (pure latency floor); and a clean **`0.0245`** (`@0.1=0.974`, median `0.0000`) `lyrical_cantabile` regression guard. All inspected top failures (`vp_069`, `vp_053`, `vp_076`, `vp_059`, `vp_060`, `vp_010`) enter the segment tracked (`pre5 <= 0.10 b`, `pk <= 0.05 b`) and reproduce the exact Vienna failure modes (coda/fermata forward jump, *pp* stall, repeated-pitch shift).
