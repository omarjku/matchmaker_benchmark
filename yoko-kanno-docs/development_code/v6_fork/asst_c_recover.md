# v6 Fork Recovery Tracker Report (`v6_fork/asst_c_recover.py`)

**Author:** Assistant C (peer engineer)  
**Deliverables:** `v6_fork/asst_c_recover.py` (drop-in replacement for `team/asst_c_vtrack2.py` / `si_online.py`, identical `track(act, on, pitches, offsets)` and strictly causal frame-by-frame `new_state` + `si_hmm_step` API) and this report.  
**Baseline (`v5`):** `team/asst_c_vtrack2.py` + `team/asst_c_retune.py` (`report2_v4` at 100 Hz; `Report2OnlineV4` at live 50 Hz, `w_geom=0.65, geom_tau=2.5`), `LAT = 0.12 s`, `LABELFIX = 1`.  
**Protocol & Compliance:** Tuned strictly on **TUNE roles** (`dev A` 146, `new even` 54, `synth_tune` 167, and a 36-piece TUNE-only stress suite built from `dev A` + `synth_tune`). **HELD-OUT splits** (`dev B` 122, `new odd` 32, `synth_heldout` 184, `valid` 20, and the 20-piece `dev B` stress suite from `team/asst_c_robust.py`) were evaluated **once** after freezing `v6_fork/asst_c_recover.py`. `SEALED/` and the submission folder were never touched or read. All runs used `<= 2` workers (1 process for `piano_cnn.py`), `nice -n 10`, `< 3 GB` RAM.

---

## Executive Summary

- **Zero false jumps across all 726 clean dev pieces (`valid` 20 + `dev A` 146 + `dev B` 122 + `new dev` 86 + `synth dev` 352).**
- **All held-out guards PASSED:**
  - `dev B` (122 pcs, Guard `<= 0.0288`): **`0.0286`** (100 Hz) / **`0.0288`** (50 Hz live) — **`+0.00%`**, 0 jumps (bit-for-bit identical to `v5`).
  - `new odd` (32 pcs, Guard: no extra piece `> 1 beat`): **`0.0905 -> 0.0855` (`-5.50%`)** at 100 Hz (`0.0903 -> 0.0853` at 50 Hz), `1 -> 1` piece `> 1b`. The **only** clean jump across all 726 pieces rescued a real 50-second unmarked repeat in held-out `cc__Schubert__Piano_Sonatas__894-2__KimSY16` (**`0.1239 -> 0.0325`**, `-73.8%`, `max 26.50 -> 12.50 b`).
  - `new dev` overall (86 pcs): **`0.1440 -> 0.1414` (`-1.83%`)**, `3 -> 3` pieces `> 1b`.
  - `valid` (20 pcs): **`0.0220 -> 0.0220` (`+0.00%`)**, `0 -> 0` pieces `> 1b`.
  - `synth_heldout` (184 pcs): **`0.0574 -> 0.0574` (`+0.00%`)**, `1 -> 1` piece `> 1b`.
- **Dramatic held-out recovery gains on `dev fold B` stress (exact 20 pieces from `team/asst_c_robust.py`, live 50 Hz `Report2OnlineV4`, official 30 s `check_tracking`):**
  - **Pause & short-skip safety (0 regressions):** `pause_3s` (`0.037`, `20/20`), `pause_8s` (`0.037`, `20/20`), `skip_2s` (`0.071`, `20/20`) are bit-for-bit identical to `v5` with 0 false jumps.
  - **End-to-end 44.1 kHz audio → `piano_cnn.py` → `asst_c_recover`:**
    - `skip_25s`: MAE **`39.384 -> 2.232` (`-94.3%`)**, official tracked **`6/20 (30%) -> 19/20 (95%)` (+65 pp)**, permanently lost **`8/20 -> 0/20`**, median re-lock **`17.0 s -> 4.6 s`**.
    - `rep_15s`: MAE **`1.951 -> 1.095` (`-43.8%`)**, official tracked **`0/20 (0%) -> 14/20 (70%)` (+70 pp)**, median re-lock **`18.0 s -> 4.9 s`**.
  - **Cached-activation 15-condition held-out stress (`dev B`, 20 pcs):** `skip_45s` **`84.413 -> 4.652` (`-94.5%`)**, tracked **`6/20 -> 15/20`**, lost `16/20 -> 4/20`; `rep_35s` **`9.415 -> 3.139` (`-66.7%`)**, tracked **`0/20 -> 14/20`**, re-lock **`41.2 s -> 5.3 s`**; `start_20s` **`9.140 -> 0.994` (`-89.1%`)**, tracked **`13/20 -> 19/20`**, lost `2/20 -> 0/20`; `blk_15s` **`3.410 -> 2.131` (`-37.5%`)**, lost `1/20 -> 0/20`.
- **Verification & overhead:** Strict causality **`50/50`** (incl. jump trials), exact 1-frame-at-a-time parity **`4/4`**, edge cases **`5/5`**, tracker-only speed across 53.85 h audio **`RTF = 0.00019`** (`1.21x` vs `v5`'s `0.00015`).

---

## 1. Diagnosis: Why `vtrack2` Cannot Recover Once Lost (and What Causes the 3 `new dev` `> 1b` Pieces)

### A. Structural Blind Spot in `team/asst_c_vtrack2.py`
In `vtrack2`, state `0` (start) can only spawn hypotheses into `k <= max_skip + 1` (first 17 events) and is pruned to `-INF` once the piece gets underway (`dp[0] < -160`). Thereafter, the Viterbi recurrence is strictly forward-local (`j in [k - 17, k - 1]`) over existing finite states within `[act_lo, act_hi + 17]`. Consequently, whenever the true score position `k_true` leaves the surviving beam — due to a large forward skip (`> 15–20 s`), an unmarked backward repeat/restart once prior states decay below `-160`, a long acoustic blackout/dropout, or a mid-piece start — `dp[k_true]` is `-INF` and **no hypothesis can ever be born at `k_true` again**. Even on `rep_15s` / `rep_35s`, `vtrack2` cannot jump backward and sits frozen waiting 15–40 s for the pianist to replay back up to the stranded position (failing the 30 s tracking window on `20/20` pieces).

### B. Audit of the 3 `new dev` Pieces with `mean > 1 beat`
Diagnostic inspection of the TUNE `new even` pieces (and post-hoc audit of `new odd` after freezing) shows none of these 3 is an unrecovered mid-piece derailment:

| Split | Piece | `v5` MAE | `rec` MAE | Root Cause |
|---|---|---:|---:|---|
| `new even` | `jiang2023__SheWoreAYellowRibbon-10` | 4.0000 | 4.0000 | Tracks at `0.00 b` through `t = 45.9 s` (`b = 92/126`); audio ends at `48.1 s` while 26 unplayed GT notes sit at `t = 48.1 s` (truncated recording). |
| `new even` | `kraisler__05` | 1.7421 | 1.7421 | Repeating 2-chord opening ostinato (`ev 0..19`); overshoots `~15–20` events (`< local_r = 25`), naturally re-locks at `t = 13 s` when melody enters. |
| `new odd` | `jiang2023__OverTheWaves-08` | 1.4318 | 1.4318 | Short (`M = 88`) amateur recording; tracks end-to-end (`k = 0 -> 87`, `med = 1.0 b`) with local lag and a brief stall on the final 10 notes. |

---

## 2. Algorithm Design (`v6_fork/asst_c_recover.py`)

`v6_fork/asst_c_recover.py` preserves `vtrack2` 100% identically during normal tracking and adds a strictly causal, event-driven relocalisation layer inside `si_hmm_step`:

1. **Causal Acoustic Onset Ring Buffer (`B_MAX = 20`, ~11 KB state):**
   - Whenever rising-edge activation peaks (`max_rf >= buf_thr = 0.42`), the frame is pushed into a circular buffer (`buf_rf[20, 88]`, `buf_t[20]`, `buf_bval[22]`), merging multi-frame chord peaks within `<= merge_frames = 2` frames (`40 ms`) via elementwise max.
   - Each slot records `buf_bval`, the cumulative main-tracker Viterbi log-likelihood gain (`b_val`, clamped to `[-10, 20]`) earned since the previous acoustic onset.
   - **Pause invariance:** Silence pushes zero acoustic onsets, so `pause_3s`, `pause_8s`, and fermatas never degrade recent fit or trigger searches.
2. **Low-Overhead Lost-State Trigger (`overdue` + `main_gain` gate):**
   - Checked at most every `check_stride = 2` acoustic onsets (after `jump_cooldown = 12` onsets since any prior jump).
   - **Overdue guard (`overdue_cap_s = 6.0` s):** When already locked (`best_state > 0`, `n_steps >= 3`), does not trigger while `t_now - t_ent[best_state] < min(next_db / v_est, 6.0)`. Protects long held chords and un-notated cadenza runs (e.g., Waldstein / Barcarolle codas) where the next score event is not yet due.
   - **Poor-fit gate (`trig_w = 10`, `trig_max_gain = 10.0`):** Triggers only when the main tracker's net Viterbi gain over the last 10 acoustic onsets drops to `<= 10.0` (vs `~30–45` when tracking normally).
3. **Full-Score Smith-Waterman Mini-Viterbi (`_reloc_search`):**
   - Aligns the last `reloc_w = 16` buffered acoustic onsets across the entire score `[0, M - 1]` (`reloc_radius = 0`) using the tracker's exact Bayesian LLR emission + `unexp_pen`, score skip costs (`reloc_max_skip = 5`), tempo-consistency penalty (`reloc_t_lam = 2.5`, `reloc_t_cap = 3.0`), insertion penalty (`reloc_ins_pen = 2.2`), and fresh Smith-Waterman suffix starts (so pre-skip onsets in the buffer do not block rapid post-skip lock).
   - Tracks **distinct matched pitches** along each hypothesis via a 128-bit bitmask (`rplo`, `rphi`, `uint64`) and **matched time span** (`rt - rt0`), with a mild tie-breaking log-distance prior (`reloc_dist_alpha = 0.4 * log(1 + |m - k_cur|/50)`).
4. **GLRT Acceptance + 2-Step Trajectory Confirmation + Local Seeding:**
   - A candidate `bk` (requiring match on one of the last 2 onsets and `|bk - k_cur| > local_r = 25` if locked) must satisfy:
     - Absolute fit: `braw >= 24.0`, `n_matches >= 7`, `distinct_pitches >= 5` (rejects trills & single-pitch repeated accompaniment such as Schubert D.899/1 triplets), `span >= 1.0 s`.
     - Clear improvement over local region & main tracker: `braw - max(s_local, max(0, gain_16)) >= 14.0`.
     - Uniqueness against competing peaks (`|m - bk| > excl_r = 15`): `braw - s_second >= 6.0`.
   - **2-step confirmation (`confirm_min_dt = 0.7 s`, `confirm_max_dt = 6.0 s`):** Two consecutive qualifying checks separated by `>= 0.7 s` must advance consistently along the same trajectory (`0 < bk - cand_k <= 4 * dev + 8`). Rejects brief ornament/cadenza bursts while adding `< 1 s` to true recovery.
   - **Jump & seed:** Clears stale active states and seeds `[bk - 8, bk + 8]` from the mini-Viterbi's final row (carrying relative scores, timestamps, and estimated tempo `rv[m]`).

---

## 3. TUNE-Only Ablation & Selection (Zero Held-Out Touched)

Evaluated strictly on **367 clean TUNE pieces** (`dev A` 146 + `new even` 54 + `synth_tune` 167) and a **540-trial TUNE stress suite** (`24 dev A + 12 synth_tune` pieces × `15` conditions, `432` non-pause perturbation trials):

| Config (TUNE-only) | Clean `dev A` | Clean `new even` | Clean `synth_tune` | Clean Jumps (/367) | Stress Lost (/432) | Stress `>1b` (/432) | `skip_12s` | `skip_25s` | `skip_45s` | `blk_15s` | `rep_15s` | `rep_35s` | `start_20s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_v5` (`vtrack2`) | 0.0527 | 0.2046 | 0.0485 | 0 | 43 | 191 | 2.70 | 24.43 | 53.69 | 6.89 | 1.43 | 7.85 | 48.82 |
| `C1_v3base` (`str=3, ml=15, dt=0.8`) | 0.0527 | 0.2046 | 0.0485 | **0** | **3*** | 119 | 0.47 | 1.71 | 3.83 | 1.66 | 0.98 | 2.41 | 1.27 |
| `C2_fast` (`tw=8, ml=13, dt=0.5`) | 0.0540 | 0.2046 | 0.0485 | 2 | 3* | 107 | 0.42 | 1.43 | 3.33 | 1.57 | 0.64 | 1.58 | 6.35 |
| `C3_sens` (`min_p=4, ml=12, dt=0.6`) | 0.0538 | 0.2046 | 0.0485 | 2 | 3* | 107 | 0.43 | 1.44 | 3.52 | 1.58 | 0.87 | 1.61 | 6.35 |
| `C4_w20` (`tw=8, w=20, dt=0.5`) | 0.0527 | 0.2046 | 0.0485 | 0 | 3* | 114 | 0.44 | 1.49 | 3.58 | 1.58 | 0.91 | 1.66 | 6.36 |
| **`C1_ml14_s2` (FROZEN `asst_c_recover`)** | **0.0527** | **0.2046** | **0.0485** | **0** | **3*** | **104** | **0.44** | **1.62** | **3.61** | **1.61** | **0.72** | **1.71** | **1.27** |

*\*All 3 remaining TUNE losses occur on `skip_45s` of ~100 s pieces where only 4.6–6.0 s (9–27 notes) remain after the 45 s cut (`ZhaoK01M`, `YangY02M`) or sparse un-notated arpeggio coda (`LeeN03M`, 22 GT notes left). Lowering `confirm_min_dt` to `0.5–0.6 s` caused 2 false coda jumps on `Piano_Sonatas_21-1__TongB03M` and 1 wrong-repeat jump on `start_20s` `Toccata_repeat__Zhdanov06`; keeping `trig_w=10, margin_second=6.0, confirm_min_dt=0.7` (`C1_ml14_s2`) eliminated all false jumps while improving every stress condition monotonically.*

---

## 4. ONE-SHOT Held-Out & Full Dev Evaluation (Frozen `v6_fork/asst_c_recover.py`)

### A. All 726 Clean Dev Pieces (`v5` vs `asst_c_recover`, `report2_v4` 100 Hz & live 50 Hz `Report2OnlineV4`)

| Split | Role | Pieces | GT pts | `v5` (100 Hz) | `rec` (100 Hz) | Rel. Δ | `v5 → rec` (50 Hz) | `v5 → rec` `@0.1` | `> 1b` (`v5 → rec`) | Jumps | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `valid` | HELD-OUT | 20 | 16,321 | 0.0220 | **0.0220** | +0.00% | 0.0217 → **0.0217** | 0.9391 → 0.9391 | 0 → 0 | 0 | PASS |
| `dev A` | TUNE | 146 | 248,481 | 0.0527 | **0.0527** | +0.00% | 0.0535 → **0.0535** | 0.8891 → 0.8891 | 0 → 0 | 0 | — |
| **`dev B`** | **GUARD / HO** | **122** | **160,887** | **0.0286** | **0.0286** | **+0.00%** | **0.0288 → 0.0288** | **0.9329 → 0.9329** | **0 → 0** | **0** | **PASS (`<=0.0288`)** |
| `new even` | TUNE | 54 | 21,105 | 0.2046 | **0.2046** | +0.00% | 0.2061 → **0.2061** | 0.8591 → 0.8591 | 2 → 2 | 0 | — |
| **`new odd`** | **GUARD / HO** | **32** | **23,877** | **0.0905** | **0.0855** | **-5.50%** | **0.0903 → 0.0853** | **0.8984 → 0.8987** | **1 → 1** | **1** | **PASS (no extra `>1b`)** |
| `new dev` | ALL NEW | 86 | 44,982 | 0.1440 | **0.1414** | **-1.83%** | 0.1446 → **0.1420** | 0.8800 → 0.8801 | 3 → 3 | 1 | PASS |
| `synth_tune` | TUNE | 167 | 246,826 | 0.0485 | **0.0485** | +0.00% | 0.0502 → **0.0502** | 0.8920 → 0.8920 | 0 → 0 | 0 | — |
| `synth_heldout` | HELD-OUT | 184 | 279,120 | 0.0574 | **0.0574** | +0.00% | 0.0596 → **0.0596** | 0.8794 → 0.8794 | 1 → 1 | 0 | PASS |
| `synth_all` | ALL SYNTH | 352 | 526,562 | 0.0532 | **0.0532** | +0.00% | 0.0552 → **0.0552** | 0.8854 → 0.8854 | 1 → 1 | 0 | PASS |

**Real-world unmarked-repeat rescue on held-out `new odd` (`cc__Schubert__Piano_Sonatas__894-2__KimSY16`):** At `t ≈ 75 s` (`b = 87`, `k = 121`), the pianist plays an unmarked ~50-second repeat back to `b = 38` (`k = 55`). `v5` cannot jump backward, stalls at `k = 127` for 30 s, and drifts ahead to `k = 181` (`max = 26.50 b`). `asst_c_recover` detects the mismatch and jumps cleanly to `k = 55` at `t = 83.86 s`, tracking the entire repeat note-for-note (`56 -> 66 -> 73 -> 81 -> 91 -> 100 -> 108 -> 116`) and reducing MAE by **`-73.8%`** (`0.1239 -> 0.0325`).

### B. Held-Out `dev fold B` Stress Suite (Exact 20 Pieces from `team/asst_c_robust.py`, Live 50 Hz `Report2OnlineV4`)

#### End-to-End 44.1 kHz Audio → `piano_cnn.py` → Tracker (1 process, peak RSS 1,615 MB)

| Audio Stress (`dev B`, 20 pcs) | `v5` MAE | **`rec` MAE** | Rel. Δ | Official Tracked (`v5 → rec`) | Tail Lost (`v5 → rec`) | Med Re-lock (`v5 → rec`) | Jumps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pause_3s` (`asst_c_robust.py`) | 0.037 | **0.037** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 0.1 s → **0.1 s** | 0 |
| `skip_2s` (`asst_c_robust.py`) | 0.071 | **0.071** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 1.4 s → **1.4 s** | 0 |
| `skip_25s` (audio cut) | 39.384 | **2.232** | **-94.3%** | 6/20 (30%) → **19/20 (95%)** | 8/20 → **0/20** | 17.0 s → **4.6 s** | 18 |
| `rep_15s` (audio repeat) | 1.951 | **1.095** | **-43.8%** | 0/20 (0%) → **14/20 (70%)** | 0/20 → **0/20** | 18.0 s → **4.9 s** | 14 |

#### Cached-Activation 15-Condition Recovery Matrix (`dev B`, same 20 pieces)

| Condition (`dev B`, 20 pcs) | `v5` MAE | **`rec` MAE** | Rel. Δ | Official Tracked (`v5 → rec`) | Tail Lost (`v5 → rec`) | Med Re-lock (`v5 → rec`) | Jumps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 0.037 | **0.037** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 1.0 s → **1.0 s** | 0 |
| `pause_3s` | 0.037 | **0.037** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 0.1 s → **0.1 s** | 0 |
| `pause_8s` | 0.037 | **0.037** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 0.1 s → **0.1 s** | 0 |
| `skip_2s` | 0.072 | **0.072** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 1.6 s → **1.6 s** | 0 |
| `skip_5s` | 0.223 | **0.193** | **-13.5%** | 20/20 → **20/20** | 0/20 → **0/20** | 3.7 s → **3.0 s** | 5 |
| `skip_12s` | 1.807 | **0.930** | **-48.5%** | 18/20 → **18/20** | 1/20 → **0/20** | 8.9 s → **3.8 s** | 15 |
| `skip_25s` | 39.209 | **2.324** | **-94.1%** | 5/20 → **18/20** | 8/20 → **0/20** | 16.8 s → **4.6 s** | 18 |
| `skip_45s` | 84.413 | **4.652** | **-94.5%** | 6/20 → **15/20** | 16/20 → **4/20** | 64.7 s → **6.3 s** | 18 |
| `blk_6s` | 0.398 | **0.353** | **-11.4%** | 20/20 → **20/20** | 0/20 → **0/20** | 3.1 s → **2.8 s** | 6 |
| `blk_15s` | 3.410 | **2.131** | **-37.5%** | 0/20 → 0/20* | 1/20 → **0/20** | 10.1 s → **5.1 s** | 15 |
| `rep_5s` | 0.317 | **0.284** | **-10.4%** | 20/20 → **20/20** | 0/20 → **0/20** | 6.3 s → **6.3 s** | 3 |
| `rep_15s` | 1.933 | **1.099** | **-43.2%** | 0/20 → **14/20** | 0/20 → **0/20** | 18.1 s → **4.9 s** | 14 |
| `rep_35s` | 9.415 | **3.139** | **-66.7%** | 0/20 → **14/20** | 0/20 → **0/20** | 41.2 s → **5.3 s** | 16 |
| `noise_6s` | 0.201 | **0.201** | +0.0% | 20/20 → **20/20** | 0/20 → **0/20** | 1.1 s → **1.1 s** | 0 |
| `start_20s` | 9.140 | **0.994** | **-89.1%** | 13/20 → **19/20** | 2/20 → **0/20** | 11.1 s → **5.1 s** | 11 |

*\*On `blk_15s`, the 15 s zero-activation blackout itself spans half of a 30 s window, so no causal system can pass the 30 s median during the blackout; `asst_c_recover` halves post-blackout re-lock (`10.1 s -> 5.1 s`) and eliminates permanent loss (`1/20 -> 0/20`).*

---

## 5. Verification: Causality, Online Parity, Edge Cases, Speed & Memory

- **Strict causality (prefix truncation + future scrambling, 6 clean + 4 jump-inducing `skip_25s` pieces × 5 cut points):** **`50/50 PASSED`**, 0 mismatches.
- **Exact 1-frame-at-a-time (`si_online` style) vs batch `track()` parity (2 clean + 2 jump-inducing pieces):** **`4/4 PASSED`**, bit-for-bit identical.
- **Edge cases (empty `act`, all-zero `act`, empty score, 1-event score, 1-frame `act`):** **`5/5 PASSED`**.
- **Runtime & memory:** Across **53.85 hours** of audio (all 726 dev pieces), tracker-only compute is **`36.04 s`** (`RTF = 0.00019`, `1.21x` vs `v5`'s `29.82 s` / `RTF = 0.00015`, `< 0.02%` of real time). Peak RSS: **`848.2 MB`** on full 726-piece verification, **`1,615.4 MB`** on end-to-end `piano_cnn.py` audio stress (`< 3 GB` cap).
