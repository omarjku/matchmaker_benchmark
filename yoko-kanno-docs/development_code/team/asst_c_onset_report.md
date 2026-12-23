# Soft / Pedal-Masked Onset Cue Investigation (`team/asst_c_onset_report.md`)

**Author:** Assistant C (peer engineer)  
**Verdict:** **NO GAIN — keep submission v4 (`vtrack2` / `team/asst_c_vtrack2.py`) unchanged.**  
**Deliverables:** Frozen candidate [`team/asst_c_onset.py`](asst_c_onset.py) (SHA256 `ff77539c4d9d9bea47da2a3ec0060b62a65937642356c9ecbafe6950ff807ac5`) and this report.  
**Protocol & compliance:** Baseline fixed to v4 (`team/asst_c_vtrack2.py` + `asst_c_predict.report2`, `LAT = 0.12 s`, `LABELFIX = 1`). All diagnosis, feature engineering, and ablations were performed strictly on **TUNE** splits (`ProxyTune` 50 segs = 30 `real_tune` + 20 `synth_tune`, `dev A` 146 pcs, `new even` 54 pcs, `synth_tune` 167 pcs = 367 pcs / 516,412 GT pts). **HELD-OUT** (`ProxyHeldout` 70 segs, `dev B` 122 pcs, `new odd` 32 pcs, `synth_heldout` 184 pcs) was evaluated **once** on the single frozen candidate that passed TUNE; the 4 Vienna `valid` pieces were never used for tuning and appear only as a final side note. Submission folder untouched; all runs used `<= 2` workers, `nice -n 10`, `< 3 GB` RAM (parent peak RSS `507.7 MB` on full 706-piece verification).

---

## Executive Summary

1. **The onset-CNN ceiling is real (TUNE Oracle test):** Injecting an oracle `0.30` cue exclusively on CNN-missed GT onsets (`act_win < 0.15`) drops `ProxyTune` `0.0845 → 0.0555` (`-34.3%`), `soft_pp_pedal` `0.1648 → 0.0675` (`-59.0%`), and `ALL 367 TUNE` `0.0579 → 0.0517` (`-10.7%`, `228/73` W/L).
2. **All cheap causal 50 Hz STFT cues FAIL on TUNE (did not qualify for held-out):** We tested per-pitch harmonic log-energy rise (`log(1+E)` and `log(eps+E)`), 144-band `piano_cnn` filterbank SuperFlux (fixed & causal adaptive-gain), complex-domain phase+magnitude flux (`CD`, `RCD`, `NCD`), 2048-bin SuperFlux, and 2048-bin local tonal-peak contrast.
   - Raw 144-band SuperFlux (`A1`) appeared to cut `ProxyTune` `soft_pp_pedal` `0.1648 → 0.1356`, **but 79.4% (`54,964 / 69,188`) of all real-recording firings came from sub-80 Hz filterbank bins (`43–75 Hz`) reacting to sustain-pedal thumps and room rumble**, regressing `dev A` (`0.0535 → 0.0536`, `12/21` W/L, `1/5` folds) and `new even` (`2/5` W/L).
   - Removing sub-80 Hz rumble (`>= 80 Hz`, `p >= 12`) eliminated the `dev A` regression (`0.0535 → 0.0534`), **but erased the `soft_pp_pedal` gain (`0.1648 → 0.1648`)**, yielded `0.00%` pooled TUNE gain (`0.0579 → 0.0579`), and still regressed `new even` (`0.2057 → 0.2060`, `0/3`–`0/4` W/L).
   - **Physical root causes:** (a) 2048-bin STFT flux achieves only **`0.7%` recall at `1%` same-frame non-target-pitch FPR** on CNN-missed notes (`AUC_ms_sf = 0.657–0.725`), because harmonics and broadband attack energy overwhelm soft masked notes; (b) the 4096-sample (`93 ms`) Hann window peaks **1–2 frames (`20–40 ms`) later** than the CNN onset (`+1: 36%, +2: 24%` vs CNN `0: 46%, +1: 32%`), causing post-onset double-triggers unless suppressed by a `~140 ms` CNN refractory window; (c) on pedal-masked repeated soft chords (e.g., `vp_060` `b=429` `[31, 35]` re-struck *pp* 320 ms under sustain), decaying sustain beating (`sf_all = 1.40`) physically masks the *pp* re-attack (`sf_all = 0.98`) in both STFT magnitude and phase.
3. **Best causal cue tested — `piano_cnn` `frame`-head (`h0`) onset rise (`team/asst_c_onset.py`) — passes formal guards on one-shot held-out, but gives NO meaningful gain (and zero gain on `soft_pp_pedal`):**
   - `piano_cnn.py:network()` already computes head `h0` (`frame`) alongside `h1` (`onset`) at zero extra model/FFT cost (`0.0091 ms/frame` online fusion, `33.1x` faster than the `0.3 ms/frame` budget, `0.0` online-vs-batch diff, `60/60` strict causality checks passed).
   - It had 11x higher same-frame pitch specificity (`R_ms@1%sf = 7.7%`), exact zero-frame timing alignment (`0: 49%`), and improved all 4 TUNE splits (`ProxyTune -0.81%`, `dev A -0.28%`, `synth_tune -0.12%`, `new even -0.24%`, `77/42` W/L).
   - **One-shot HELD-OUT result:** Formal guards passed (`dev B: 0.029458 → 0.029446`, `new odd: 0.090321 → 0.090311`, `> 1b: 4 → 4`), **but `ProxyHeldout` ticked slightly worse (`0.0668 → 0.0673`, `+0.74%`, `0/1/69`), `soft_pp_pedal` did not improve (`0.2068 → 0.2085`; HO `0.2348 → 0.2376`), `dev B` and `new odd` deltas were noise (`-0.00001 b`, `12/18` and `2/2` W/L), `synth_heldout` moved only `-0.0002 b` (`-0.25%`, `39/38` W/L), and all 4 Vienna `valid` pieces were identical (`0.0526 → 0.0526`)**.
   - **Conclusion:** **No gain.** Cheap causal STFT cues and `h0`-rise fusion cannot materially break the onset-CNN ceiling on soft pedal-masked chords without hurting real recordings. Keep submission v4 as-is.

---

## 1. TUNE-Only Physical Diagnosis & Discriminability Benchmark

### A. Audio-to-STFT Alignment Verification
Running `solution_build/piano_cnn.py`'s exact 50 Hz STFT (`FRAME=4096`, `HOP=882`, `SR=44100`, `Hann` window, `resample_poly` for 48 kHz files) matched the cached `notes_L5/act` and `synth_L5/act` onset activations at **exact frame offset 0** (`mae(0) = 0.00001` vs `mae(±1) = 0.003–0.009` on both 44.1 kHz and 48 kHz TUNE pieces; `frame` head `h0` matched to `mae = 0.00008–0.00026`, within `float16` cache quantization).

### B. Cue Discriminability on `ProxyTune` (50 segs, 3,977 GT notes, 505 CNN-missed `< 0.05`, 195 `soft_pp_pedal` missed)

| Cue (all strictly causal, from `piano_cnn` 50 Hz STFT / `network()`) | Peak lag vs GT (`0 / +1 / +2`) | `AUC_all` vs non-onset | `AUC_ms` (`<0.05`) | `AUC_sppM` (`s_pp <0.05`) | `AUC_ms_sf` (same-frame non-pitch) | `R_ms@1%o` (non-onset FPR) | `R_spp@1%o` | `R_ms@1%sf` (same-frame FPR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Reference: CNN `onset` (`h1`)* | *0.46 / 0.32 / 0.05* | — | — | — | — | — | — | — |
| `dspec` (144-band `log10(1+mag@fb)` diff, med-sub, `h=1..3`) | 0.32 / 0.31 / 0.18 | 0.9643 | 0.8950 | 0.8886 | 0.6696 | 0.184 | 0.118 | — |
| `dspec_agc` (+ causal EMA level gain) | — | 0.9550 | 0.8927 | 0.8924 | 0.6744 | 0.198 | 0.128 | — |
| `superflux` (144-band 3-bin freq-max diff, med-sub, `h=1..3`) | — | **0.9730** | **0.9201** | **0.8969** | 0.6821 | 0.315 | 0.195 | — |
| `cd` (complex-domain phase+mag deviation from `rfft`) | — | 0.9400 | 0.8338 | 0.8299 | 0.7463 | 0.048 | 0.021 | — |
| `rcd` (rectified complex domain) | — | 0.9601 | 0.8837 | 0.8780 | 0.7383 | 0.083 | 0.041 | — |
| `ncd` (normalized phase-reset ratio) | — | 0.8182 | 0.6520 | 0.6226 | 0.6196 | 0.038 | 0.015 | — |
| `stft2048_sf` (2048-bin SuperFlux `>= 75 Hz`, `h=1..3`) | — | 0.9725 | 0.9130 | 0.8829 | 0.6571 | **0.355** | 0.224 | **0.007** |
| `stft2048_tonal` (2048-bin SuperFlux minus 15-bin local mean) | 0.17 / 0.36 / 0.24 | 0.9503 | 0.8713 | 0.8512 | 0.7245 | 0.193 | 0.160 | **0.007** |
| **`frm_l1` (`piano_cnn` `h0` frame-head 1-frame rise)** | **0.49 / 0.19 / 0.07** | 0.9563 | 0.8482 | 0.8215 | **0.7627** | 0.302 | 0.301 | **0.075** |
| **`frm_l2max` (`h0` minus `max(t-1..t-2)`)** | — | 0.9412 | 0.8029 | 0.7725 | 0.7066 | 0.295 | **0.308** | **0.077** |
| **`frm_l4max` (`h0` minus `max(t-1..t-4)`)** | **0.49 / 0.22 / 0.07** | 0.9192 | 0.7522 | 0.7415 | 0.6415 | 0.266 | 0.288 | **0.068** |

**Key physical finding:** While STFT SuperFlux separates onset frames from non-onset frames well (`AUC_ms = 0.920`), it has **nearly zero same-frame pitch specificity (`R_ms@1%sf = 0.007`)** and **1–2 frames of window lag**. By contrast, `piano_cnn`'s already-computed `frame` head (`h0`) has **11x higher same-frame pitch specificity (`0.077`)**, **higher `soft_pp_pedal` recall (`0.308` vs `0.195–0.224`)**, and **zero lag (`0: 0.49`)**.

---

## 2. Full 367-Piece TUNE Ablation Ladder (Oracle vs STFT vs `h0` Frame-Rise)

*(Strictly TUNE splits only: `ProxyTune` 50 segs / `s_pp` 8 segs, `dev A` 146 pcs, `synth_tune` 167 pcs, `new even` 54 pcs, `ALL 367 TUNE` = 516,412 GT pts; `LAT = 0.12 s`, `LABELFIX = 1`, `vtrack2` + `report2`.)*

| Candidate (TUNE-only) | `PxT` | `s_pp` (8) | `dev A` (146) | `dev A` W/L (`f5`, mRg, `>1b`) | `synT` (167) | `synT` W/L (`f5`, mRg, `>1b`) | `newE` (54) W/L (`>1b`) | `ALL 367` W/L (`>1b`) |
|---|---:|---:|---:|---|---:|---|---|---|
| **0. `vtrack2` baseline (v4)** | **0.0845** | **0.1648** | **0.0535** | — (`0`) | **0.0498** | — (`0`) | **0.2057** (`2`) | **0.0579** (`2`) |
| *Oracle ceiling (`c=0.30` on GT `<0.15`)* | *0.0555* | *0.0675* | *0.0473* | *95/23 (5/5, +0.013, 0)* | *0.0443* | *110/45 (5/5, +0.011, 0)* | *0.1903 23/5 (2)* | *0.0517 228/73 (2)* |
| *Oracle ceiling (`c=0.60` on GT `<0.40`)* | *0.0495* | *0.0477* | *0.0458* | *92/28 (5/5, +0.012, 0)* | *0.0437* | *114/43 (5/5, +0.010, 0)* | *0.1865 23/6 (2)* | *0.0506 229/77 (2)* |
| **STFT `A1`**: 144-band SuperFlux (`oct=0.4, agc=3.5, R=7`, all bins) | 0.0784 | 0.1356 | 0.0536 | 12/21 (1/5, +0.014, 0) | 0.0496 | 27/11 (5/5, +0.007, 0) | 0.2053 2/5 (2) | 0.0579 41/37 (2) |
| **STFT `C1`**: same without octave discount (`oct=0.0`) | 0.0844 | 0.1356 | 0.0538 | 13/36 (2/5, +0.014, 0) | 0.0497 | 29/27 (4/5, +0.007, 0) | 0.2079 0/12 (2) | 0.0581 42/75 (2) |
| **STFT `C3`**: same without adaptive gain (`agc=1.0`) | 0.0846 | 0.1648 | 0.0534 | 4/6 (1/5, +0.001, 0) | 0.0498 | 6/5 (2/5, +0.001, 0) | 0.2057 1/0 (2) | 0.0579 11/11 (2) |
| **STFT `R1`**: rumble-free (`>=80 Hz, p>=12, t=0.06, m=0.30`) | 0.0832 | 0.1648 | 0.0536 | 14/17 (2/5, +0.014, 0) | 0.0497 | 25/16 (4/5, +0.005, 0) | 0.2061 2/7 (2) | 0.0580 41/40 (2) |
| **STFT `R6`**: rumble-free (`>=80 Hz, p>=12, m=0.25, agc=2.5`) | 0.0832 | 0.1648 | 0.0534 | 15/7 (3/5, +0.002, 0) | 0.0497 | 21/12 (4/5, +0.002, 0) | 0.2060 0/4 (2) | 0.0579 36/23 (2) |
| **STFT `R10`**: rumble-free (`>=80 Hz, p>=16, m=0.25, agc=2.5`) | 0.0832 | 0.1648 | 0.0534 | 12/6 (3/5, +0.002, 0) | 0.0497 | 21/11 (5/5, +0.002, 0) | 0.2060 0/3 (2) | 0.0579 33/20 (2) |
| **STFT `R7`**: rumble-free harmonic geo-mean (`sqrt(h1*h2)`) | 0.0846 | 0.1648 | 0.0535 | 8/11 (2/5, +0.014, 0) | 0.0497 | 17/7 (5/5, +0.007, 0) | 0.2060 0/4 (2) | 0.0579 25/22 (2) |
| **`h0` `H1`**: frame-head rise (`K=2, r=2, t=0.15, m=0.30, mf=0.25`) | 0.0822 | 0.1648 | 0.0533 | 45/40 (3/5, +0.005, 0) | 0.0496 | 62/30 (5/5, +0.001, 0) | 0.2051 6/7 (2) | 0.0577 113/77 (2) |
| **`h0` `H4`**: flicker-safe (`K=5, r=5, t=0.15, m=0.30, mf=0.25`) | 0.0838 | 0.1648 | 0.0533 | 44/26 (4/5, +0.005, 0) | 0.0496 | 56/23 (5/5, +0.001, 0) | 0.2054 3/9 (2) | 0.0578 103/58 (2) |
| **`h0` `H7` (Frozen `asst_c_onset.py`)**: `K=4, r=5, t=0.20, m=0.30, mf=0.30` | **0.0838** | 0.1648 | **0.0533** | **33/20 (4/5, +0.003, 0)** | **0.0497** | **41/18 (3/5, +0.002, 0)** | **0.2053 3/4 (2)** | **0.0578 77/42 (2)** |

### Why STFT SuperFlux Failed on Real Recordings (`dev A` + `new even`)
- **Sub-80 Hz rumble explosion:** Counting cue firings across 40 real `dev A` recordings under `A1` revealed **`54,964 / 69,188` (`79.4%`)** occurred in `p[0..11]` (`A0–G#1`), where `piano_cnn`'s filterbank starts at `43.07 Hz` (`fb[0]`) and maps `p[6..9]` onto the same low-frequency bin. Sustain-pedal thumps and concert-hall rumble during pauses fired `p[6..9]` simultaneously (e.g., `Scherzos_31__Jussow11M` jumped 7 beats ahead during a pause at `t=13.04s`, `0.00 → 10.00 b`; `CarelessLove-07` `0.0000 → 0.0213`).
- **Rumble removal removes the gain:** Zeroing `fb[0..3]` (`< 80 Hz`) and restricting to resolved pitches `p >= 12` (`R6`, `R10`) dropped `dev A` max regression from `+0.014` to `+0.002`, **but wiped out the `soft_pp_pedal` gain (`0.1648 → 0.1648`)**, yielded `0.00%` pooled TUNE gain (`0.0579 → 0.0579`), and still regressed `new even` (`0.2057 → 0.2060`, `0/3`–`0/4` W/L).
- **Why `H7` was chosen for the one-shot held-out check:** `H7` (`team/asst_c_onset.py`) was the single cleanest candidate on TUNE — improving all 4 TUNE splits simultaneously with tiny max regressions (`+0.0032` on `dev A`, `+0.0016` on `synth_tune`, `+0.0116` on `new even`), `0.0091 ms/frame` online overhead, and zero extra FFT/model flops.

---

## 3. Verified One-Shot Held-Out & Guard Results (`v4` vs `asst_c_onset.py`)

### A. All 706 Dev Pieces, Guards, and Count of Pieces `> 1 beat` (`LAT = 0.12 s`, `LABELFIX = 1`, `report2`)

| Dev Set | Role | Pcs | GT pts | `v4` MAE | `asst_c_onset` MAE | Δ | `@0.1` (`v4 → ON`) | W / L / T | Max Reg | `> 1b` (`v4 → ON`) | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dev fold A` | TUNE | 146 | 248,481 | 0.0535 | 0.0533 | -0.28% | 0.8869 → 0.8870 | 33 / 20 / 93 | +0.0032 | 0 → 0 | — |
| `synth_tune` | TUNE | 167 | 246,826 | 0.0498 | 0.0497 | -0.12% | 0.8876 → 0.8876 | 41 / 18 / 108 | +0.0016 | 0 → 0 | — |
| `new even` | TUNE | 54 | 21,105 | 0.2057 | 0.2053 | -0.24% | 0.8570 → 0.8570 | 3 / 4 / 47 | +0.0116 | 2 → 2 | — |
| **`dev fold B`** | **GUARD / HO** | **122** | **160,887** | **0.0295** | **0.0294** | **-0.04%** | **0.9312 → 0.9311** | **12 / 18 / 92** | **+0.0028** | **0 → 0** | **PASS (noise)** |
| **`new odd`** | **GUARD / HO** | **32** | **23,877** | **0.0903** | **0.0903** | **-0.01%** | **0.8985 → 0.8986** | **2 / 2 / 28** | **+0.0114** | **1 → 1** | **PASS (noise)** |
| `new dev` (all) | ALL NEW | 86 | 44,982 | 0.1445 | 0.1442 | -0.16% | 0.8790 → 0.8791 | 5 / 6 / 75 | +0.0116 | 3 → 3 | — |
| **`synth_heldout`** | **HELD-OUT** | **184** | **279,120** | **0.0590** | **0.0588** | **-0.25%** | **0.8736 → 0.8736** | **39 / 38 / 107** | **+0.0085** | **1 → 1** | — |
| ↳ `synth_HO` ex-`Neday` | HELD-OUT | 183 | 277,684 | 0.0531 | 0.0530 | -0.23% | 0.8744 → 0.8745 | 38 / 38 / 107 | +0.0085 | 0 → 0 | — |
| `synth dev` (351) | ALL SYN | 351 | 525,946 | 0.0547 | 0.0546 | -0.19% | 0.8801 → 0.8802 | 80 / 56 / 215 | +0.0085 | 1 → 1 | — |
| `synth dev` (352) | ALL SYN | 352 | 526,562 | 0.0546 | 0.0545 | -0.20% | 0.8802 → 0.8803 | 81 / 56 / 215 | +0.0085 | 1 → 1 | — |
| **ALL DEV POOLED** | **ALL** | **706** | **980,912** | **0.0543** | **0.0542** | **-0.20%** | **0.8902 → 0.8903** | **131 / 100 / 475** | **+0.0116** | **4 → 4** | **PASS (no gain)** |

- **Exact guard floats:** `dev B`: `0.029458 → 0.029446` (`-0.000012 b`); `new odd`: `0.090321 → 0.090311` (`-0.000010 b`).
- **Pieces `> 1 beat` (`4 → 4`):** `jiang2023__SheWoreAYellowRibbon-10` (`4.0000 → 4.0000`), `kraisler__05` (`1.7390 → 1.6627`), `jiang2023__OverTheWaves-08` (`1.4318 → 1.4318`), `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` (`1.1941 → 1.1895`).
- **Pieces `> 2x` worse than v4 AND `> 0.3 b`:** `0 / 706`.

### B. Vienna-Proxy 120 Segments (`team/vienna_proxy.json`, 3,500 GT pts)

| Bucket | Role | Segs | Pts | `v4` MAE | `asst_c_onset` MAE | Δ | `@0.1` (`v4 → ON`) | W / L / T |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `real_tune` | TUNE | 30 | 875 | 0.0962 | 0.0950 | -1.19% | 0.8903 → 0.8914 | 1 / 0 / 29 |
| `synth_tune` | TUNE | 20 | 595 | 0.0672 | 0.0672 | +0.00% | 0.9092 → 0.9092 | 0 / 0 / 20 |
| **Proxy TUNE** | **TUNE** | **50** | **1,470** | **0.0845** | **0.0838** | **-0.81%** | **0.8980 → 0.8986** | **1 / 0 / 49** |
| `real_heldout` | HELD-OUT | 46 | 1,340 | 0.0234 | 0.0234 | +0.00% | 0.9575 → 0.9575 | 0 / 0 / 46 |
| `synth_heldout` | HELD-OUT | 24 | 690 | 0.1511 | 0.1525 | +0.96% | 0.8377 → 0.8391 | 0 / 1 / 23 |
| **Proxy HELD-OUT** | **HELD-OUT** | **70** | **2,030** | **0.0668** | **0.0673** | **+0.74%** | **0.9167 → 0.9172** | **0 / 1 / 69** |
| **ALL PROXY (100 Hz)** | **ALL** | **120** | **3,500** | **0.0742** | **0.0742** | **+0.00%** | **0.9089 → 0.9094** | **1 / 1 / 118** |
| *ALL PROXY (50 Hz `Report2Online`)* | *ALL* | *120* | *3,500* | *0.0744* | *0.0743* | *-0.13%* | — | — |

**Per-trait breakdown (`v4 → asst_c_onset`):**
- **`soft_pp_pedal` (target):** TUNE `0.1648 → 0.1648` (`0/0/8`), HELD-OUT `0.2348 → 0.2376` (`0/1/11`), ALL 20 `0.2068 → 0.2085` (**`+0.81%`, no gain**).
- `soft_rep_opening`: TUNE `0.1011 → 0.0944` (`1/0/5`), HELD-OUT `0.0512 → 0.0512` (`0/0/14`), ALL 20 `0.0662 → 0.0642` (`-3.02%`).
- `fermata_coda` (`0.0443`), `rep_same_pitch` (`0.0622`), `fast_pickup_ornament` (`0.0460`), `lyrical_cantabile` (`0.0221`): all `0.00%` (`0/0/20` each).

---

## 4. Causality, Online Parity, Speed & Edge-Case Verification

- **Online vs batch parity:** `FrameRiseFuser.push` (1 frame at a time) matches `asst_c_onset.fuse` **bit-for-bit (`max_diff = 0.0`)** on `5 / 5` full pieces (`55,733` frames).
- **Online runtime:** **`0.0091 ms/frame`** (`33.1x` under the `0.3000 ms/frame` budget; zero extra FFT or CNN flops).
- **Strict causality (prefix truncation + future scrambling of both `act` and `frm` + joint `report2`):** `12` diverse pieces × `5` cut points (`10%, 25%, 50%, 75%, 90%`) = **`60 / 60` PASSED, `0` mismatches**.
- **Edge cases (`T = 0, 1, 2`, all-zero):** PASSED.

---

## 5. Final Side Note: 4 Vienna `valid` Pieces (Never Used for Tuning)

Evaluated once on frozen `team/asst_c_onset.py` (cached `madmom_L5/act` for 3 pieces; `solution_build/piano_cnn.py:network()` for `Chopin_op38_p20`):

| Valid Vienna Piece | GT pts | `v4` MAE | `asst_c_onset` MAE | `@0.1` (`v4 → ON`) |
|---|---:|---:|---:|---:|
| `vienna__Chopin_op10_no3__..._p07` | 162 | 0.0000 | 0.0000 | 1.0000 → 1.0000 |
| `vienna__Mozart_K331_1st-mov__..._p13` | 180 | 0.0056 | 0.0056 | 0.9944 → 0.9944 |
| `vienna__Schubert_D783_no15__..._p12` | 112 | 0.0268 | 0.0268 | 0.9643 → 0.9643 |
| `vienna__Chopin_op38__..._p20` | 202 | 0.1510 | 0.1510 | 0.9208 → 0.9208 |
| **POOLED (4 valid Vienna)** | **656** | **0.0526** | **0.0526** | **0.9680 → 0.9680** |

---

## Recommendation

**NO GAIN — do not merge; keep submission v4 (`vtrack2`) untouched.**  
Although `asst_c_onset.py` (`h0` frame-head rise) is clean, strictly causal, fast (`0.0091 ms/frame`), and formally passes all guards (`dev B 0.029446 <= 0.0295`, `new odd 0.090311 <= 0.0903`, `>1b: 4 → 4`), its held-out deltas on real data are indistinguishable from zero (`-0.01%` to `-0.04%`, `12/18` W/L on `dev B`, `ProxyHeldout +0.74%`, Vienna `valid` identical) and it does not improve `soft_pp_pedal`. All pure 50 Hz STFT cues (log-energy rise, SuperFlux, complex-domain flux, 2048-bin tonal contrast) failed TUNE due to poor same-frame polyphonic pitch specificity (`0.7%` recall @ `1%` FPR), 93 ms window lag, and sub-80 Hz pedal-thump/room-rumble false positives. Breaking the remaining `soft_pp_pedal` ceiling requires a stronger acoustic onset detector (trained specifically on soft/pedaled piano), not a hand-crafted causal STFT or `h0`-rise cue on top of the frozen CNN.
