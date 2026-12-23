# Robustness Report for Frozen Submission v3 (DEV Data Only)

> **Scope & Compliance Notice:** This is a diagnostic robustness report for the course paper. **No parameters were tuned or changed.** All measurements use **DEV data only** (`352` **SYNTHETIC DEV** renders and `20` stratified real recordings from **DEV fold B**). **Zero sealed test recordings and zero benchmark eval-fold recordings were touched.**

- **Author:** Assistant C (peer engineer)
- **Frozen candidate (`v3`):** `asst_b2_tracker.track` (`LAT = 0.12 s`, `pi_prior = 0.075`, `lam_fast = 5.0`, `min_rep_dt = 3.5/50`) + `asst_c_online.Report2Online` (live 50 Hz frame-by-frame causal reporter; official validation `mean_b = 0.0220`, `acc@0.1 = 0.938`, `20/20` tracked).
- **Previous reporter (`v2`):** Same tracker `asst_b2_tracker.track` (`LAT = 0.12 s`) + `asst_b2_tracker.report(lead=0.10, cap=0.30)`. Reported at both live **50 Hz** cadence (matching `solution_v2.py`) and **100 Hz** cadence (exact match to `team/asst_c_synth_eval_report.md`).
- **Artifacts:** `experiments/team/asst_c_robust.py`, `experiments/team/asst_c_robust_results.json`, `experiments/team/asst_c_robust_report.md`.
- **Execution:** `nice -n 10 ../.venv-bench/bin/python team/asst_c_robust.py` — Part 1 (`2` workers, `32.5 s`), Part 2 (`piano_cnn.py` strictly `1` process at a time, `602.1 s`), total `634.7 s`, peak RSS **`1,291.3 MB`** (`< 3 GB` cap).

---

## Executive Summary

1. **Synthetic DEV (352 renders, 4 pianos × 3 OpenAIR rooms, SYNTHETIC):** Frozen `v3` (`Report2Online`, 50 Hz) reduces pooled mean beat error from **`0.0696` → `0.0611`** (**`-12.2%`**) vs live 50 Hz `v2` (and **`-6.7%`** vs 100 Hz `v2`'s `0.0655`; **`-10.8%`** when both run at 100 Hz, `0.0655 → 0.0584`), lifting `acc@0.1` from **`0.839` → `0.867`** (**`+2.8 pp`**) and winning **308 / 352 (87.5%)** pieces. It improves over `v2` on **every piano (4/4)**, **every room (3/3)**, and **every piano × room cell (12/12)**, with the largest absolute gain on the hardest instrument (`upright_kw`: `0.1023 → 0.0889`, `acc@0.1` `+4.1 pp`). Tracked share is **349 / 352 (99.1%)** for both reporters; all 3 tracking failures occur on Beethoven's *Tempest* Sonata (`Piano_Sonatas_17-1`).
2. **Audio Stress on 20 DEV Fold B Pieces (re-running `piano_cnn.py` on modified 44.1 kHz audio):**
   - **Clean sanity check:** Fresh pure-numpy CNN (`mean_b = 0.0391`, `acc@0.1 = 0.9167`, `20/20` tracked) matches cached madmom activations (`mean_b = 0.0391`, `acc@0.1 = 0.9166`) to 4 decimals.
   - **Resilient conditions (all 20/20 tracked):** `pause_3s` (`0.0397`, `+0.0006b`), `snr30` (`0.0451`), pitch-preserving `stretch_0.9x` (`0.0453`) and `stretch_1.1x` (`0.0543`), `snr20` (`0.0635`), and `skip_2s` (`0.0708`, median re-lock `1.33 s`, max `5.99 s`).
   - **Degrading / breaking conditions:** `snr10` degrades error **6.35×** (`0.2482` pooled, `0.1188` on tracked pieces, `17/20 = 85.0%` tracked) specifically in wide-dynamic-range *pianissimo* passages; literal **resampling** (`resample_0.9x` / `resample_1.1x`) collapses completely (**`0/20` tracked**, `348.30` / `388.50` beats) because resampling shifts pitch by `-1.82` / `+1.65` semitones rather than merely changing tempo.

---

## 1. Synthetic DEV Robustness: `v3` vs Previous Reporter (`v2`)

All numbers in Section 1 are **SYNTHETIC** (`352` DEV recordings, `526,562` GT points, `LAT = 0.12 s`). Tracking status in Part 1 uses `verify_tracking.check_tracking` (30 s onset-wise sliding window median `<= 1.0` denominator-note beat). Cross-check: `v2 (100 Hz)` reproduces `team/asst_c_synth_eval_report.md` (`0.0655` overall, `0.855` `acc@0.1`, exact match on every piano and room).

### 1.1 Overall (SYNTHETIC DEV)

| Subset (SYNTHETIC DEV) | `n` | GT pts | `v2` (50 Hz) | `v2` (100 Hz) | `v3` (50 Hz, live) | `Δ` vs `v2` (50 Hz) | `v2`→`v3` `acc@0.1` (50 Hz) | `v2`→`v3` piece med | Tracked `v2`/`v3` | `v3` wins vs `v2` (50 Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL SYNTHETIC DEV** | **352** | **526,562** | **0.0696** | **0.0655** | **0.0611** | **-0.0085 (-12.2%)** | **0.839 → 0.867 (+2.8 pp)** | **0.0459 → 0.0383** | **349 / 349 (99.1%)** | **308 / 352 (87.5%)** |
| Excl. `Nedayvoda01` | 351 | 525,126 | 0.0658 | 0.0617 | **0.0573** | -0.0085 (-12.9%) | 0.840 → **0.868** (+2.8 pp) | 0.0459 → **0.0381** | 349 / 349 (99.4%) | 308 / 351 (87.7%) |

*(At matched 100 Hz reporting cadence, `asst_c_predict.report2` reaches `0.0584` pooled / `0.878` `acc@0.1`, `-10.8%` vs `v2` 100 Hz `0.0655`. All tables below report the exact live 50 Hz `Report2Online` frozen candidate `v3`.)*

### 1.2 Per Piano (SYNTHETIC DEV)

| Piano (SYNTHETIC DEV) | `n` | GT pts | `v2` (50 Hz) | `v2` (100 Hz) | `v3` (50 Hz) | `Δ` vs `v2` (50 Hz) | `v3` ex-`Nedayvoda01` | `v2`→`v3` `acc@0.1` (50 Hz) | Piece med `v2`→`v3` | Tracked `v3` | `v3` wins (50 Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `salamander_grand` | 92 | 143,931 | 0.0575 | 0.0543 | **0.0508** | -0.0067 (-11.7%) | 0.0508 | 0.864 → **0.886** (+2.2 pp) | 0.0413 → **0.0351** | 91/92 (98.9%) | 79/92 (85.9%) |
| `musescore_grand` | 81 | 129,343 | 0.0590 | 0.0558 | **0.0524** | -0.0066 (-11.2%) | 0.0524 | 0.857 → **0.880** (+2.3 pp) | 0.0423 → **0.0358** | 81/81 (100%) | 76/81 (93.8%) |
| `ydp_grand` | 88 | 123,591 | 0.0603 | 0.0570 | **0.0530** | -0.0073 (-12.1%) | 0.0530 | 0.844 → **0.871** (+2.7 pp) | 0.0445 → **0.0357** | 87/88 (98.9%) | 74/88 (84.1%) |
| `upright_kw` | 91 | 129,697 | 0.1023 | 0.0956 | **0.0889** | -0.0134 (-13.1%) | 0.0737 | 0.789 → **0.831** (+4.1 pp) | 0.0704 → **0.0601** | 90/91 (98.9%) | 79/91 (86.8%) |

- **Takeaway:** All three grand pianos cluster tightly (`0.0508–0.0530` beats, `87.1%–88.6%` `acc@0.1`). `upright_kw` benefits the most from `v3` (`-0.0134b`, `+4.1 pp` `acc@0.1`, solving much of the late-snapping regression noted in `asst_c_synth_eval_report.md` via metrical slowness + skip-adaptive horizon), yet remains **+75% worse overall** (`+45%` ex-`Nedayvoda01`) than `salamander_grand` because its softer hammer attack peaks ~8 ms later in the CNN.

### 1.3 Per Room (SYNTHETIC DEV)

| Room IR (SYNTHETIC DEV) | `n` | GT pts | `v2` (50 Hz) | `v2` (100 Hz) | `v3` (50 Hz) | `Δ` vs `v2` (50 Hz) | `v3` ex-`Nedayvoda01` | `v2`→`v3` `acc@0.1` (50 Hz) | Piece med `v2`→`v3` | Tracked `v3` | `v3` wins (50 Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `york_liveroom` | 126 | 184,560 | 0.0537 | 0.0497 | **0.0460** | -0.0077 (-14.3%) | 0.0460 | 0.856 → **0.884** (+2.7 pp) | 0.0382 → **0.0333** | 126/126 (100%) | 108/126 (85.7%) |
| `jack_lyons_hall` | 121 | 184,815 | 0.0709 | 0.0667 | **0.0620** | -0.0089 (-12.6%) | 0.0620 | 0.829 → **0.858** (+2.9 pp) | 0.0430 → **0.0358** | 120/121 (99.2%) | 107/121 (88.4%) |
| `dixon_studio` | 105 | 157,187 | 0.0867 | 0.0825 | **0.0777** | -0.0090 (-10.4%) | 0.0651 | 0.832 → **0.860** (+2.8 pp) | 0.0614 → **0.0526** | 103/105 (98.1%) | 93/105 (88.6%) |

- **Takeaway:** Room difficulty remains strictly monotonic (`york_liveroom` `0.0460` < `jack_lyons_hall` `0.0620` < `dixon_studio` `0.0777`, or `0.0651` ex-`Nedayvoda01`), a **+42% to +69%** penalty moving from the driest room to the more reverberant studio/hall acoustics. `v3` cuts error uniformly by **`-10.4%` to `-14.3%`** and boosts `acc@0.1` by **`+2.7` to `+2.9 pp`** across all three rooms.

### 1.4 Piano × Room Matrix (SYNTHETIC DEV)

`v3` improves pooled beat error and `acc@0.1` in **all 12 / 12 cells** (SYNTHETIC):

| Piano × Room (SYNTHETIC DEV) | `n` | `v2` (50 Hz) | `v3` (50 Hz) | `Δ` (50 Hz) | `v2`→`v3` `acc@0.1` | Tracked `v3` | `v3` wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `musescore_grand` × `york_liveroom` | 35 | 0.0452 | **0.0398** | -0.0054 | 0.872 → **0.892** | 35/35 | 31/35 |
| `musescore_grand` × `dixon_studio` | 22 | 0.0631 | **0.0573** | -0.0058 | 0.857 → **0.880** | 22/22 | 21/22 |
| `musescore_grand` × `jack_lyons_hall` | 24 | 0.0751 | **0.0660** | -0.0091 | 0.835 → **0.864** | 24/24 | 24/24 |
| `salamander_grand` × `york_liveroom` | 33 | 0.0523 | **0.0449** | -0.0073 | 0.870 → **0.893** | 33/33 | 27/33 |
| `salamander_grand` × `dixon_studio` | 25 | 0.0590 | **0.0531** | -0.0058 | 0.854 → **0.875** | 25/25 | 21/25 |
| `salamander_grand` × `jack_lyons_hall` | 34 | 0.0610 | **0.0540** | -0.0069 | 0.867 → **0.888** | 33/34 | 31/34 |
| `ydp_grand` × `york_liveroom` | 25 | 0.0474 | **0.0421** | -0.0053 | 0.857 → **0.880** | 25/25 | 19/25 |
| `ydp_grand` × `jack_lyons_hall` | 31 | 0.0493 | **0.0418** | -0.0075 | 0.842 → **0.875** | 31/31 | 26/31 |
| `ydp_grand` × `dixon_studio` | 32 | 0.0805 | **0.0719** | -0.0086 | 0.835 → **0.860** | 31/32 | 29/32 |
| `upright_kw` × `york_liveroom` | 33 | 0.0690 | **0.0568** | -0.0122 | 0.825 → **0.867** | 33/33 | 31/33 |
| `upright_kw` × `jack_lyons_hall` | 32 | 0.1011 | **0.0886** | -0.0125 | 0.761 → **0.798** | 32/32 | 26/32 |
| `upright_kw` × `dixon_studio` | 26 | 0.1496 | **0.1333** | -0.0164 | 0.776 → **0.822** | 25/26 | 22/26 |

---

## 2. Audio Stress Evaluation on 20 DEV Fold B Pieces

### 2.1 Protocol & Piece Set

- **Selection (DEV fold B only):** Deterministic stratified sample (`seed = 2026`) of **20 distinct compositions** from `dev_sets()` fold B (`5,150.8 s` = `85.8 min` total audio, `25,634` GT points after applying the frozen tracker-free `team/label_offsets.json` clock fix to the 4 shifted pieces):
  - **Bach (6):** `Fugue_bwv_848__Lou01M`, `Fugue_bwv_868__GonzalezJ05M`, `Fugue_bwv_887__LiYZ01M` (6/8), `Prelude_bwv_870__MaximovI01M`, `Prelude_bwv_875__CaoJ01M`, `Prelude_bwv_884__LiA01M`
  - **Beethoven (5):** `Piano_Sonatas_4-1__SirajA02M` (6/8), `Piano_Sonatas_7-4__LeeS05M`, `Piano_Sonatas_24-1__DeTurck06M`, `Piano_Sonatas_26-1__Sham03M`, `Piano_Sonatas_32-1__HouY04M`
  - **Chopin (4):** `Etudes_op_10_1__SunY03M`, `Etudes_op_10_5__LiC02M`, `Etudes_op_25_10__Guo02M`, `Scherzos_39__Arciglione13M`
  - **Schubert (3):** `Impromptu_op.90_D.899_3__LEE_K04M`, `Moment_musical_no_3__Tetzloff09M`, `Piano_Sonatas_894-2__Yeletskiy08M`
  - **Haydn (1):** `Keyboard_Sonatas_50-1__Shi07M`
  - **Debussy (1):** `Images_Book_1_1_Reflets_dans_lEau__ParkJH13M`
- **Pipeline:** Stereo audio downmixed to mono and resampled to `44.1 kHz` when source WAV is `48 kHz`; each modified waveform is passed through the exact pure-numpy CNN (`experiments/solution_build/piano_cnn.py`, 4096-sample Hann window, 882-sample / 20 ms hop, 5-frame edge padding) followed by `asst_b2_tracker.track` (`LAT = 0.12 s`) and `asst_c_online.Report2Online` (50 Hz).
- **Metrics:** Pooled mean absolute beat error (`mean_b`, score denominator-note beats), `acc@0.1`, `acc@0.5`, and official `tracked share` via `verify_tracking.check_tracking` (30 s onset-wise sliding-window median `<= 1.0` musical beat using `musical_beat_factors(gt_b, score_meter_map(part))` from each piece's unfolded MusicXML).
- **Perturbation definitions:**
  - `snr30 / snr20 / snr10`: Pinkish room-tone noise (`0.75 × LP@500Hz + 0.25 × white`, `HP@40Hz`, same spectral profile as `render_synth.py`) scaled to exact realized SNR over the active GT performance span `[gt_t.min(), gt_t.max()]`.
  - `pause_3s`: `3.0 s` silence inserted at the piece midpoint with `5 ms` half-cosine edge tapers (preventing artificial DC clicks); GT times `>= t0` shifted `+3.0 s`.
  - `resample_0.9x / resample_1.1x`: Literal polyphase resampling (`resample_poly` `10/9` and `10/11`), GT times scaled by `1/0.9` and `1/1.1` (changes both playback speed and pitch by **`-1.82`** / **`+1.65` semitones**).
  - `stretch_0.9x / stretch_1.1x`: Pitch-preserving phase-vocoder time-stretch (`librosa.effects.time_stretch` in zero-drift 20 s overlapped chunks), GT times scaled by `1/0.9` and `1/1.1` (control isolating pure `±10%` tempo change).
  - `skip_2s`: `2.0 s` deleted at the piece midpoint with `5 ms` edge tapers; GT notes inside the cut removed (`215` notes across 20 pieces) and remaining tail GT times shifted `-2.0 s`.

### 2.2 Condition Summary (20 DEV Fold B Pieces, Frozen `v3`, Pure-Numpy CNN)

| Condition | GT pts | `mean_b` (all) | `mean_b` (tracked) | Piece med | `acc@0.1` | `acc@0.5` | Tracked share | Median `max_dev` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`clean` (fresh numpy CNN)** | **25,634** | **0.0391** | **0.0391** | **0.0133** | **0.9167** | **0.9893** | **20 / 20 (100.0%)** | **0.0000** |
| *`clean` (cached madmom parity)* | *25,634* | *0.0391* | *0.0391* | *—* | *0.9166* | *—* | *—* | *—* |
| `snr30` (+30 dB room noise) | 25,634 | 0.0451 *(1.15×)* | 0.0451 | 0.0158 | 0.9089 | 0.9862 | **20 / 20 (100.0%)** | 0.0000 |
| `snr20` (+20 dB room noise) | 25,634 | 0.0635 *(1.62×)* | 0.0635 | 0.0239 | 0.8975 | 0.9782 | **20 / 20 (100.0%)** | 0.0000 |
| **`snr10` (+10 dB room noise)** | **25,634** | **0.2482** *(6.35×)* | **0.1188** | **0.0719** | **0.8314** | **0.9322** | **17 / 20 (85.0%)** | **0.0000** |
| `pause_3s` (3 s mid-piece silence) | 25,634 | 0.0397 *(1.02×)* | 0.0397 | 0.0151 | 0.9154 | 0.9891 | **20 / 20 (100.0%)** | 0.0000 |
| **`resample_0.9x` (speed + -1.82 st)** | **25,634** | **348.2983** | *N/A* | **156.9366** | **0.0067** | **0.0286** | **0 / 20 (0.0%)** | **310.7917** |
| **`resample_1.1x` (speed + +1.65 st)** | **25,634** | **388.5049** | *N/A* | **176.7081** | **0.0014** | **0.0048** | **0 / 20 (0.0%)** | **336.9077** |
| `stretch_0.9x` (pitch-preserving 0.9×) | 25,634 | 0.0453 *(1.16×)* | 0.0453 | 0.0156 | 0.9127 | 0.9842 | **20 / 20 (100.0%)** | 0.0000 |
| `stretch_1.1x` (pitch-preserving 1.1×) | 25,634 | 0.0543 *(1.39×)* | 0.0543 | 0.0180 | 0.8925 | 0.9828 | **20 / 20 (100.0%)** | 0.0000 |
| `skip_2s` (2 s mid-piece cut) | 25,419 | 0.0708 *(1.81×)* | 0.0708 | 0.0493 | 0.9070 | 0.9836 | **20 / 20 (100.0%)** | 0.0000 |

### 2.3 Key Stress-Test Observations

- **Pause (`pause_3s`) is essentially solved:** `mean_b` rises by just `+0.0006` beats (`0.0391 → 0.0397`, `acc@0.1` `-0.13 pp`, `20/20` tracked). `Report2Online`'s diluted 3 s tempo window + age-decayed geometric tempo + causal censoring horizon prevent runaway extrapolation during silence. Only 6/20 pieces advance at all during the 3 s gap (at most `dk = 3` events / `4.0` beats on `Piano_Sonatas_7-4__LeeS05M`, which re-locks immediately on resumption; `post10s_mae = 0.180b`, overall `0.0129 → 0.0165`).
- **Tempo scaling vs resampling cleanly separates tempo robustness from pitch invariance:** Pure `±10%` tempo scaling (`stretch_0.9x` / `stretch_1.1x`) stays **20/20 tracked** with modest error increases (`0.0453` and `0.0543`; `1.1×` is slightly harder because the fixed 120 ms listening latency spans 10% more score beats). By contrast, literal resampling (`resample_0.9x` / `resample_1.1x`) fails on **20/20 pieces** because it transposes the audio by nearly two semitones.
- **2 s cut (`skip_2s`) always re-locks, but with a multi-second transient:** All **20/20** pieces remain tracked and recover to `<= 0.5b` for 5 consecutive notes in a median of **`1.33 s`** (`p90 = 2.22 s`, max **`5.99 s`** on `Piano_Sonatas_4-1__SirajA02M`, where the 2 s cut skips 12 score events / 12.0 beats, pushing `post30s_mae` to `1.012b` and piece `mean_b` from `0.0668 → 0.1449`). Pooled error rises `1.81×` (`0.0391 → 0.0708`) almost entirely during this catch-up window.
- **Room noise degrades sharply between 20 dB and 10 dB:** `30 dB` (`0.0451`) and `20 dB` (`0.0635`) stay `20/20` tracked, whereas `10 dB` jumps to `0.2482` and loses tracking on **3/20** pieces — all three wide-dynamic-range Romantic/Impressionist works (`Scherzos_39`, `Reflets_dans_lEau`, `Piano_Sonatas_32-1`), while all 6 Bach pieces and Haydn 50-1 stay at `0.001–0.021` beats.

---

## 3. Three Clearest Weaknesses of Submission `v3`

### 1. Zero pitch / tuning invariance (catastrophic failure under detuned or resampled audio)
- **Mechanism:** `piano_cnn.py` maps fixed 44.1 kHz log-frequency filterbank bands directly to 88 A440 equal-tempered keys, and `asst_b2_tracker.track` (`si_online.py`) matches exact integer MIDI pitch indices with no pitch-tolerance kernel or online tuning offset estimation. Any global pitch shift beyond a fraction of a semitone (tape-speed error, Baroque A415 tuning = `-1.01` semitones, or badly out-of-tune practice piano) removes emission support from the expected score pitches and derails the Viterbi path completely (`0/20` tracked under `resample_0.9x` and `resample_1.1x`, `mean_b = 348.3` / `388.5` beats), even though pure `±10%` tempo scaling tracks `20/20` (`0.0453` / `0.0543` beats).
- **Concrete example:** `asap__Fugue_bwv_848__Lou01M` (DEV fold B). On clean audio, `v3` achieves `mean_b = 0.0027`, `acc@0.1 = 0.9915` (`tracked`), and the CNN's mean peak onset probability on the score-expected MIDI pitch is **`0.978`**. Under `resample_0.9x` (`-1.82` semitones), mean onset probability on the expected pitch collapses to **`0.009`** while the key two semitones lower (`p - 2`) fires at **`0.881`**; tracking fails immediately (`mean_b = 1.9955`, `acc@0.1 = 0.0533`, `max_dev = 3.75b`), whereas pitch-preserving `stretch_0.9x` stays at `mean_b = 0.0036`, `acc@0.1 = 0.9879` (`tracked`).

### 2. Low-SNR noise collapse in *pianissimo* / wide-dynamic-range passages
- **Mechanism:** The onset CNN operates on absolute `log10(1 + mag)` filterbank magnitudes with fixed batch-normalization statistics trained on clean Disklavier audio (MAPS) and no adaptive gain control or noise-floor tracking. When ambient room noise is added at `10 dB` global SNR, loud passages remain legible (uniformly voiced Bach/Haydn pieces stay `<= 0.021b`), but quiet *pp* sections that sit 8–20 dB below the piece RMS drop near or below `0 dB` local SNR; CNN onset activations fall below the SI-HMM's emission threshold, causing the Viterbi path to stall and accumulate multi-beat lag (`17/20` tracked, pooled `mean_b` jumps `6.35×` from `0.0391 → 0.2482`).
- **Concrete example:** `asap__Scherzos_39__Arciglione13M` (DEV fold B). Clean `v3` tracks the piece (`mean_b = 0.1751`, `acc@0.1 = 0.724`, `max_dev = 0.50b`). At `snr10`, pooled error explodes to **`1.2823` beats** (`acc@0.1 = 0.587`, `tracked = False`, `186 / 1,881` windows failed). In the worst 30 s window (`[343.8 s, 373.8 s]`, median error **`8.00` beats**), the quiet passage has a **local SNR of `+1.6 dB`** (vs `+10.0 dB` global), halving mean GT-frame peak CNN onset probability from **`0.702` → `0.341`** (globally `0.883 → 0.649`) and stalling the tracker. The same failure mode causes the other two `snr10` tracking losses (`Images_Book_1_1_Reflets_dans_lEau__ParkJH13M`: `0.0534 → 0.6165`, `max_dev = 2.50b`; `Piano_Sonatas_32-1__HouY04M`: `0.0222 → 0.2083`, `max_dev = 1.88b`).

### 3. Soft-hammer timbre and reverberant rooms compounded by abrupt texture/tempo transitions
- **Mechanism:** Because `piano_cnn.py` was trained on close-miked grand pianos (MAPS) and `v3`'s reporting lead (`0.105 s`) assumes crisp grand-piano attack timing, softer-attack upright pianos (whose madmom onsets peak ~8 ms later) and reverberant rooms smear onset peaks and reduce emission contrast. In passages with abrupt tempo/texture switches (rolled *Largo* arpeggios into *Allegro* runs), weakened onset peaks cause the tracker to lag by multiple events without triggering fast recovery. Across the 352 synthetic DEV renders, `upright_kw` (`0.0889` pooled, `acc@0.1 = 0.831`) is **+75% worse** than `salamander_grand` (`0.0508`, `acc@0.1 = 0.886`), and `dixon_studio` (`0.0777`) is **+69% worse** than `york_liveroom` (`0.0460`), compounding to **`0.1333`** in `upright_kw × dixon_studio` (**3.3× worse** than `musescore_grand × york_liveroom` at `0.0398`). All **3 / 352** synthetic tracking failures occur on Beethoven's *Tempest* Sonata (`Piano_Sonatas_17-1`).
- **Concrete example:** `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` (`upright_kw` + `dixon_studio`, SYNTHETIC DEV). `v3` loses tracking (`mean_b = 1.445`, `acc@0.1 = 0.668`, `bias = -1.370b`), with its worst 30 s window at `[121.3 s, 151.3 s]` reaching a median lag of **`16.17` beats** (`11 / 1,240` windows failed; `v2` fails identically at `1.442b`, confirming this is a listening/tracking bottleneck rather than a reporting error).

---

## 4. Reproducibility & Verification Checklist

- **Command:** `nice -n 10 ../.venv-bench/bin/python team/asst_c_robust.py`
- **DEV-only assertions enforced in code:** Part 1 asserts `split == "dev"` and `audio_type == "SYNTHESIZED"` for all 352 keys; Part 2 asserts zero overlap between `dev_sets()` fold B and `split.json["test"]` (101 sealed test keys).
- **Resource compliance:** `2` workers for Part 1 (no CNN), `1` process for `piano_cnn.py` in Part 2, `nice +10`, peak RSS **`1,291.3 MB`** (`< 3 GB`).
- **No tuning performed:** `asst_b2_tracker.py`, `asst_c_online.py`, `si_online.py`, `piano_cnn.py`, and `solution.py` were not modified.
