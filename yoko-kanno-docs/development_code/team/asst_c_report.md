# Error Analysis & Causal Fix Report — Assistant C

**Headline result (validation, 20 pieces, official pooled beat MAE):**
- **Baseline (`fastpred.current`, `lead=0.15`, no cap):** `0.1172` (`acc@0.1 = 73.3%`, 20/20 tracked)
- **Assistant C fix ([asst_c_pred.py](file://<project>/experiments/team/asst_c_pred.py), `lead=0.146`, zero newly tuned parameters):** **`0.0765`** (**-34.7%**, `acc@0.1 = 82.1%`, 20/20 tracked, all 30 s window medians `<= 0.25` beats)
- **Target (leaderboard #43):** `0.101` — beaten by **`0.0245` beats** (`-24.3%`) on validation, with improvements on **19/20 pieces** and all three datasets (ASAP `0.1386 -> 0.1014`, Batik `0.0820 -> 0.0482`, Vienna `0.3807 -> 0.1891`).

---

## 1. Error Analysis of the Current Method (`0.1172`)

### 1.1 High-level dataset & error profile

Across the 20 cached validation pieces (`N = 19,533` ground-truth notes, total absolute error `2,288.7` beats):

| Dataset | Pieces | Notes (`%`) | Mean MAE | Share of total error | Overshoot (`pred > gt_b`) share | Late (`pred < gt_b`) share |
|---|---:|---:|---:|---:|---:|---:|
| **ASAP** | 10 | 8,670 (44.4%) | 0.1386 | **52.5%** | 58.5% | 41.5% |
| **Batik** | 6 | 10,207 (52.3%) | 0.0820 | **36.6%** | **77.1%** | 22.9% |
| **Vienna** | 4 | 656 (3.4%) | 0.3807 | **10.9%** | 18.4% | **81.6%** |
| **All** | **20** | **19,533 (100%)** | **0.1172** | **100.0%** | **61.0%** | **39.0%** |

Two structural facts jump out immediately before any fine-grained breakdown:
1. **61.0% of all error is positive overshoot** (`67.9%` of all notes). Measuring the actual matched event lag `median(t_ev - gt_t)` per piece reveals that in **17 of 20 pieces**, madmom + Dannenberg's effective lag is **`0.114–0.127 s`** (not `0.146 s`, because madmom fires ~25 ms early on percussive attacks). Only Vienna has longer acoustic/attack lag (`0.136–0.154 s`). Using `lead = 0.15 s` without a cap therefore injects ~30 ms of systematic overshoot on almost every steady note in Batik and ASAP.
2. **A hidden denominator bug in `fastpred.predict` drives Vienna's late errors:**
   ```python
   while t_ev[k0] < t - WINDOW and k0 < j:
       k0 += 1
   dt = t - t_ev[k0]
   tempo = min(max((b_ev[j] - b_ev[k0]) / dt, 0.0), 8.0) if dt > 0.5 else 0.0
   ```
   The numerator `b_ev[j] - b_ev[k0]` measures beats elapsed only up to `t_change` (the last event), **not** up to current time `t`, yet it divides by `dt = t - t_ev[k0]`. During any sustained note or rest (`t > t_change`), `k0` keeps advancing while `j` is frozen, **diluting `tempo` toward zero** on every long note and collapsing it to `0.00` during pauses `>= 2.5–3.0 s`! When the next note finally lands, `k0` has caught up to `j`, so `dt` is tiny and a single beat jump spikes `tempo` to `4–8 beats/s`, causing violent post-pause overshoots.

### 1.2 Mutually exclusive 8-cause error decomposition

Each of the 19,533 GT notes was assigned to a single primary cause using score metadata (`dashboard/data/*.json`), raw matcher path `(t_ev, b_ev)`, `heard` notes, and internal state of `fastpred.current` (priority order: start of piece -> long rests -> ornaments/trills/grace notes -> matcher jumps/wrong matches -> chord-induced disturbances -> wrong tempo after performer tempo changes -> residual overshoot between onsets -> residual late steps at onsets):

| Cause | ALL share | Mean err (bucket) | Notes (`N`) | ASAP share | Batik share | Vienna share |
|---|---:|---:|---:|---:|---:|---:|
| **Overshoot between onsets** | **33.7%** | 0.069 | 11,235 | 20.9% | **60.5%** | 5.7% |
| **Late steps at onsets** | **16.8%** | 0.082 | 4,669 | 15.3% | 12.1% | **39.5%** |
| **Matcher jumps / wrong matches** | **14.8%** | 0.934 | 363 | **20.3%** | 5.5% | **19.5%** |
| **Ornaments / trills / grace notes** | **10.3%** | 0.177 | 1,328 | 13.4% | 8.5% | 1.3% |
| **Chords** | **10.0%** | 0.227 | 1,011 | 12.7% | 7.1% | 6.7% |
| **Wrong tempo after tempo changes** | **7.9%** | 0.231 | 778 | 11.6% | 1.9% | 9.7% |
| **Long rests** | **4.9%** | 1.348 | 83 | 4.7% | 3.3% | 11.2% |
| **Start of piece** | **1.6%** | 0.560 | 66 | 1.0% | 1.0% | 6.5% |
| **Total** | **100.0%** | **0.1172** | **19,533** | **100.0%** (`1,201.8 b`) | **100.0%** (`837.2 b`) | **100.0%** (`249.8 b`) |

**Key sub-diagnostics & cause interactions:**
- **Inside *Overshoot between onsets* (`33.7%`):** `23.8%` of total dataset error (`47.7%` of Batik!) is pure excess lead `(0.15 - lag_piece) * tempo`, and `9.9%` is uncapped extrapolation overshooting during slight performer hesitations/rubato.
- **Inside *Late steps at onsets* (`16.8%`):** `6.6%` of total error (**`30.7%` of Vienna**) is directly caused by the **`t - t_ev[k0]` tempo-window dilution bug** on normal sustained notes (and `11.0%` overall / **`56.1%` of Vienna** when also counting dilution inside long rests and tempo changes). The remaining `10.2%` is genuine step-hold / onset-jitter lag.
- **Matcher jumps (`14.8%`) × Ornaments (`10.3%`) × Chords (`10.0%`):** These three interact upstream in Dannenberg:
  - In `asap__Prelude_bwv_873__Lisiecki13M` (`0.337` MAE, 4th worst piece, `9.4%` of all error), `61.3%` of error has `|anchor_err| > 0.5` beats because rapid baroque trills produce extra `heard` notes that Dannenberg interpolates (`20.4%` non-onset `b_ev`) and accidentally matches to upcoming pitches 2–4 beats early (e.g., `t=75.3–77.7 s`, beats `165–171`).
  - Across all 20 pieces, MAE climbs steeply with chord size: single notes `0.105`, 2-note `0.097`, 3-note `0.142`, 4-note `0.197`, `>=5`-note `0.312`. Dense repeated or rolled chords trigger backward oscillations in `b_ev` (e.g., 98 backward moves in Liszt Etude 3, 35 in Chopin Op. 38) that reset `t_change` and contaminate the tempo window. Note that our `Chords` bucket (`10.0%`) only counts notes with an actual chord-induced disturbance (spread/rolled GT chord, backward `b_ev` oscillation, or non-onset interpolation on chords of size `>=3`), not every chord note indiscriminately.

---

## 2. Deep Dive into the 3 Worst Pieces

*(Each inspected via audio in `dashboard/audio/`, unfolded score in `dashboard/data/`, and raw `t_ev`/`b_ev` traces.)*

### 2.1 Worst #1: `vienna__Mozart_K331_1st-mov__Mozart_K331_1st-mov_p13` (`0.652` MAE, 180 notes, 5.1% of total error)
- **What is in the audio & score:** Mozart's *Andante grazioso* theme in 6/8 (6 eighth-note beats/bar, slow ~1.4 beats/s, A–A–B–B structure with long 2.2–3.0 s phrase breaths at `t=32.7->35.6 s`, `t=68.3->71.1 s`, and `t=110.0->112.2 s`). Every second measure has a quarter-note + eighth-note rhythm (`db = 2.0, 1.0`), leaving a steady **1.25–1.50 s gap** between onsets while the chord sustains.
- **Why baseline fails catastrophically (`56.3%` late steps, `21.0%` long rests, `16.0%` matcher jumps):**
  1. **Recurring tempo-dilution collapse on every 2-beat bar:** At `t=10.04 s` (`gt_b=14.00`, 1.30 s after `gt_b=12.00`), the matcher anchor is perfect (`b_ev=12.00` at `t_change=8.866 s`), and the true event-rate tempo over `[8.126, 8.866]` is `1.00 / 0.740 = 1.35 beats/s`. Because `fastpred.current` divides `1.00` by `t - t_ev[k0] = 10.04 - 8.126 = 1.91 s`, estimated tempo collapses to **`0.52 beats/s`**, predicting `12.69` (`-1.31` beats). This exact `-1.31` to `-1.41` failure repeats ~25 times throughout the piece!
  2. **Phrase-breath collapse + rebound spike:** At the end of Section A (`t=32.75 s`, beat 44), Dannenberg briefly slips backward (`44 -> 42.02`), holding during the 3.03 s breath (`tempo = 0.00 -> -5.98` beats at beat 48). When beat 48 arrives (`42.0 -> 48.0`), the 6-beat jump over `dt = 0.87 s` spikes `tempo` to **`6.89 beats/s`** (~5× true tempo), causing `+5.12, +1.65, +2.04` beat overshoots on the next three onsets. A second cadence pause at `t=68.5–72.2 s` (`b=92` stuck for 3 beats -> `-4.0, -5.0, -5.5`, then `+1.05, +1.01`) accounts for another huge chunk.
  3. **Higher effective lag (`0.154 s`)** than ASAP/Batik (`~0.120 s`), adding mild residual lateness.

### 2.2 Worst #2: `vienna__Chopin_op38__Chopin_op38_p20` (`0.524` MAE, 202 notes, 4.6% of total error)
- **What is in the audio & score:** Chopin Ballade No. 2 in F major, opening *Andantino* in 6/8 (`1.0, 2.0` rocking siciliana pattern of dense 4–5 note chords), beginning *sotto voce / pp* on bare repeated C octaves `[60, 72]`, and ending with a hushed, dying-away 4.85 s pause (`t=110.5->115.4 s`).
- **Why baseline fails (`27.5%` matcher jumps, `20.8%` late steps, `14.6%` tempo changes, `12.5%` start of piece, `12.4%` chords):**
  1. **Quiet opening missed by madmom (`t=0.00–3.69 s`):** The soft bare C octaves (`b = -4, -3, -1, 0, 2, 3, 5`) are below madmom's onset threshold at `t=0.00`; the first event does not appear until `t=0.566 s` (`b=-4`), putting the matcher 1–3 beats behind for the entire first 4 seconds (`-1.0, -3.0, -2.52, -1.68, -2.08, -1.36, -1.60`) until the fuller F-major chord enters at beat 8 (`t=4.34 s`).
  2. **Identical repeating chords confuse Dannenberg:** Consecutive beats share identical pitch sets (e.g., `[53, 60, 65, 69]` at beats 51, 53, 56; `[53, 60, 67, 70]` at beats 57–62; `[41, 48, 57, 65]` around beats 215–231), producing **35 backward jumps** in 202 notes (e.g., `51 -> 50 -> 51` at `t=21–22 s` giving `-2.02, -2.50, -1.76`; `216 -> 218` early at `t=86.8 s` giving `+2.07`; `228 -> 225` backward at `t=92.6 s` giving `-4.22`).
  3. **Tempo-window dilution on every `db = 2.0` quarter note & final pause:** Exactly as in K.331, every 0.65–1.0 s sustained chord dilutes tempo (`-0.5` to `-1.5` beats), and the 4.85 s pause at `t=115.4 s` zeroes tempo (`-1.0, -1.0`).

### 2.3 Worst #3: `asap__Transcendental_Etudes_3__Huang14M` (`0.343` MAE, 576 notes, 8.6% of total error)
- **What is in the audio & score:** Liszt *Paysage* (*Poco adagio*, 6/8) — lush, heavily pedaled romantic chords (5–6 notes per beat in the climax `t=114–159 s`), rocking bass-chord accompaniment, expressive rubato, and a slow dying-away coda (`t=237–250 s`, 2.6–3.0 s gaps between chords).
- **Why baseline fails (`28.2%` matcher jumps, `24.7%` chords, `19.4%` tempo changes, `12.2%` late steps, `7.0%` long rests):**
  1. **Heavy sustain pedal + repeating chord figures -> 98 backward jumps & 14.7% non-onset interpolations:** In the opening (`t=5–11 s`) and middle sections (`t=51–55 s`, `t=115–118 s`, `t=149–158 s`), smeared attacks and repeated chord voicings cause Dannenberg to leap `+1` beat ahead and snap back (`5.69: 10.0` before `9.0`, `53.11: 114.0` before `113.0`, `53.85: 116.0` before `115.0`) or drop `-2` to `-3` beats behind (`149.91: 340.0` at `gt_b=344.0`, `116.67: 263.0` at `gt_b=267.0`).
  2. **Rubato & opening hesitation:** The rolled opening F-major chord (`t=0.83->2.06 s`, 1.23 s hold) zeroes tempo on beat 1 (`-1.00`) and drags the opening phrase (`-0.68, -0.52, -0.38`), while wide tempo swings throughout the piece lag behind the 3 s trailing window.
  3. **Dying-away coda (`t=237–250 s`):** A 2.59 s pause at `b=567->571` zeroes tempo (`-4.00, -5.00`), then jumps `567->572`, spiking `tempo` to `4.00 beats/s` vs true `1.50 beats/s` (`+2.36, +1.73, +1.02, +2.10`).

---

## 3. Causal Fix: Onset-Horizon Extrapolation ([asst_c_pred.py](file://<project>/experiments/team/asst_c_pred.py))

### 3.1 Why the biggest cause (`overshoot`, 33.7%) and `tempo dilution` are one coupled problem

In `fastpred.py`, capping extrapolation at the next score onset (`cap=True: min(p, next_onset(b_cur))`) was turned **off** because it broke fast passages: on Batik 16th-note runs (`IOI ~ 0.10 s < lag ~ 0.12 s`), there are **1–2 notes in flight** inside madmom's latency buffer, so capping at `b_next` froze the follower behind (`Batik 0.082 -> 0.156`, pooled `0.1172 -> 0.1551`). Turning `cap` off fixed Batik, but left extrapolation completely unbounded — producing **33.7% overshoot** overall (`60.5%` on Batik) and forcing `predict_sweep` to rely on the `t - t_ev[k0]` dilution bug as an accidental brake!

### 3.2 First-principles derivation (strictly causal, zero newly tuned parameters)

Let `lead = 0.146 s` (madmom piano CNN's known physical look-ahead latency `LATENCY`). At wall-clock tick `t`, using **only** events with `t_ev <= t` and the static score `onsets`:

1. **Event-rate tempo (no silence dilution):** Update `tempo` **only when `b_ev` changes**, using the actual event span `dt = t_change - t_ev[k0]` (not `t - t_ev[k0]`):
   $$\text{tempo} = \text{clip}\!\left(\frac{b_{\text{ev}}[j] - b_{\text{ev}}[k_0]}{t_{\text{change}} - t_{\text{ev}}[k_0]},\; 0,\; 8\right) \quad \text{if } t_{\text{change}} - t_{\text{ev}}[k_0] > 0.5$$
   and hold the last valid tempo across sustained notes and rests instead of decaying it to zero.
2. **Causal onset-horizon cap:** Let `b_cur = b_ev[j]` and `b_next = first score onset > b_cur`. Because `b_next` has **not yet arrived** from madmom at wall-clock time `t`, the earliest possible acoustic time `b_next` could have been played (absent a missed note) is `t - lead`. Therefore, any score onset occurring at wall-clock time `t` must lie at or before the **blind-window horizon** `b_next + tempo * lead`:
   $$b_{\text{cap}} = \max\{\, o \in \text{onsets} : o \le b_{\text{next}} + \text{tempo} \cdot \text{lead} \,\}, \qquad p(t) = \min\!\big(b_{\text{cur}} + \text{tempo}\cdot(\text{lead} + t - t_{\text{change}}),\; b_{\text{cap}}\big)$$
   - **On slow/medium notes, rubato, ritardandos, and rests** (`(b_next2 - b_next) / tempo > lead`): no further score onset lies inside the blind window, so `b_cap == b_next` automatically. The predictor advances cleanly at true tempo to `b_next` and **parks on `b_next`** — zero overshoot, and exact `0.000` beat error when `b_next` arrives!
   - **On fast passages** (`IOI <= lead`, e.g., Batik 16th-note runs): `b_next2` (or `b_next3`) lies inside `b_next + tempo * lead`, so `b_cap` automatically advances to bridge in-flight notes without clipping.

### 3.3 Validation results & 2×2 ablation (vs `0.1172` and #43's `0.101`)

| Variant | Pooled MAE | `acc@0.1` | ASAP | Batik | Vienna | Worst 3 pieces |
|---|---:|---:|---:|---:|---:|---|
| Baseline (`fastpred.current`, `lead=0.15`, diluted, no cap) | **0.1172** | 73.3% | 0.1386 | 0.0820 | 0.3807 | 0.652, 0.524, 0.343 |
| Naive `cap=True` (`min(p, b_next)`, `lead=0.15`, diluted) | 0.1551 | 56.1% | 0.1403 | 0.1560 | 0.3371 | 0.575, 0.470, 0.317 |
| Event-rate tempo only (`lead=0.146`, no cap) | 0.1186 | 72.5% | 0.1425 | 0.0872 | 0.2909 | 0.496, 0.387, 0.333 |
| Onset-horizon cap only (`lead=0.146`, old diluted tempo) | 0.0931 | 79.1% | 0.1198 | 0.0544 | 0.3413 | 0.581, 0.475, 0.277 |
| Onset-horizon cap only (`lead=0.150`, old diluted tempo) | 0.0911 | 79.0% | 0.1166 | 0.0536 | 0.3379 | 0.578, 0.470, 0.274 |
| **Assistant C fix: onset-horizon + event-rate (`lead=0.146`)** | **0.0765** | **82.1%** | **0.1014** | **0.0482** | **0.1891** | **0.328, 0.230, 0.226** |
| *(Same with baseline's exact `lead=0.150`)* | *0.0760* | *81.5%* | *0.0998* | *0.0487* | *0.1873* | *0.325, 0.228, 0.226* |

- **Before vs After error totals:** Total abs error drops from **`2,288.7 -> 1,494.8` beats** (`-34.7%`). Overshoot error is more than halved (`1,395.3 -> 675.8` beats), exact onset hits (`|err| < 0.005` beats) jump from **`5.4% -> 56.0%`**, and `20/20` pieces remain tracked with every 30 s windowed median error `<= 0.25` beats.
- **Per-piece results (19/20 improved, 1 tied at `+0.001`):**
  - `vienna__Mozart_K331`: **`0.652 -> 0.226`** (`-65.3%`, acc `20.6% -> 67.8%`)
  - `vienna__Chopin_op38`: **`0.524 -> 0.328`** (`-37.4%`, acc `16.3% -> 59.4%`)
  - `asap__Transcendental_Etudes_3`: **`0.343 -> 0.225`** (`-34.4%`, acc `28.5% -> 60.9%`)
  - `asap__Prelude_bwv_873`: **`0.337 -> 0.230`** (`-31.8%`, acc `48.5% -> 77.2%`)
  - `asap__Piano_Sonatas_5-1`: **`0.221 -> 0.148`** (`-33.0%`, acc `45.1% -> 65.1%`)
  - `batik__kv283_3`: **`0.142 -> 0.084`** (`-40.8%`, acc `52.8% -> 80.1%`)
  - Only piece without gain: `asap__Transcendental_Etudes_10` (`0.136 -> 0.137`, `+0.001`), where missed notes during fast virtuosic runs briefly hold `p` at `b_cap` until the next matched note arrives.

### 3.4 Causality verification & latency-shift robustness (for the 40 unseen external pieces)

- **Strict causality check** (`check_causality()` in [asst_c_pred.py](file://<project>/experiments/team/asst_c_pred.py)): strips `gt_*` completely and randomly mutates all future `b_ev[t_ev > t_cut]` at `t_cut = 20%, 50%, 80%` — outputs for `t <= t_cut` are **bit-for-bit identical**.
- **Sensitivity to `lead`:** Smooth, broad basin around `0.146 s` (`0.130 -> 0.0851`, `0.140 -> 0.0782`, `0.146 -> 0.0765`, `0.150 -> 0.0760`, `0.160 -> 0.0785`, `0.170 -> 0.0839`). Using `0.146 s` directly from madmom's known physical delay avoids any parameter fitting to the 20 pieces.
- **Latency-perturbation stress test** (shifting `t_ev` by `-30 ms` to `+30 ms` to simulate unseen pianos/acoustics/recording setups):

| Event time shift | Baseline (`0.15`) | Assistant C fix (`0.146`) |
|---:|---:|---:|
| `-30 ms` | 0.1587 | **0.0993** |
| `-20 ms` | 0.1434 | **0.0890** |
| `-10 ms` | 0.1286 | **0.0802** |
| `0 ms` | 0.1172 | **0.0765** |
| `+10 ms` | 0.1105 | **0.0787** |
| `+20 ms` | 0.1104 | **0.0872** |
| `+30 ms` | 0.1172 | **0.1022** |

Our fix beats the baseline at **every** shift from `-30 ms` to `+30 ms` and stays symmetric (`0.0993` vs `0.1022` at the extremes).

---

## 4. Candid Peer Notes & Where Remaining Error Lives

1. **Continuous-time vs onset-evaluated tradeoff (honest caveat):** Evaluated on a uniform 50 ms continuous grid against linearly interpolated `gt_b(t)`, `asst_c_pred` dramatically improves slow/expressive pieces (`Mozart K.331: 0.533 -> 0.298`, `Chopin Op. 38: 0.460 -> 0.388`, `Liszt Etude 3: 0.346 -> 0.287`, `Bach BWV 873: 0.340 -> 0.302`) while slightly increasing mid-interval continuous MAE on steady Batik pieces (`kv280_1: 0.081 -> 0.103`, `kv283_3: 0.156 -> 0.212`), because parking ~25 ms early on `b_next` shifts mid-note position forward slightly. This is strictly causal and aligned with the official benchmark metric (step-hold at true onsets), and still improves `acc@0.1` on every Batik piece (`78.3% -> 87.4%`), but worth noting openly for the final paper/report.
2. **Do not over-invest further in the extrapolator yet:** After our fix (`0.0765`), overshoot and dilution are largely solved. What remains (`1,495` beats, worst pieces Chopin Op. 38 `0.328`, Bach BWV 873 `0.230`, Mozart K.331 `0.226`, Liszt Etude 3 `0.225`) is dominated by **upstream Dannenberg/madmom errors**:
   - Backward/forward matcher jumps on trills (Bach BWV 873) and repeated dense chords (Chopin Op. 38, Liszt Etude 3).
   - Missed quiet opening onsets (Chopin Op. 38 `0–4 s`) and missed fast notes (`Transcendental_Etudes_10`).
   - Post-rest tempo spikes when a matcher jump coincides with a phrase pause (Mozart K.331 `t=35.8 s`, Liszt Etude 3 `t=241 s`) — a small robust tempo estimator (e.g., median of recent IOIs or jump rejection) could cleanly shave another chunk off those tail spikes without hurting generalization.
3. **Recommended next step for Assistant A:** Validate [asst_c_pred.py](file://<project>/experiments/team/asst_c_pred.py) (`lead=0.146`) on the 40 unseen external performances right away to confirm that the `~35%` gain transfers cleanly out-of-distribution.
