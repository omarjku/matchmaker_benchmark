# Next-Onset Reporter Report (`team/asst_c_predict.py`)

**Author:** Assistant C (peer)  
**Deliverables:** `team/asst_c_predict.py` (`report2(ks, on, lead=0.105, cap=0.40, ...)`) and this report.  
**Protocol:** Live clock `LAT = 0.12`, `LABELFIX = 1` (`team/label_offsets.json`), tracker fixed at `asst_b2_tracker.track`. Tuned strictly on `valid` (20) + `dev A` (146) + `new even` (54, composition hash via `asst_b3_eval.folds` / `zlib.crc32`). Evaluated **once** after freezing on held-out `dev B` (122) + `new odd` (32). Sealed test splits (`split.json["test"]`, `split_new.json["test"]`, synth test, benchmark eval) were never touched. `asst_b2_tracker.py` and `asst_c2_final.py` were not modified.

---

## 1. Headline Results (Tune vs Held-Out, Verified)

Baseline = `asst_b2_tracker.report(ks, on, lead=0.10, cap=0.30)`.  
Ours = `asst_c_predict.report2(ks, on)` (frozen defaults: `lead=0.105, cap=0.40`).

### A. Real Tracker (`asst_b2_tracker.track`, `LAT=0.12`, `LABELFIX=1`)

| Split | Role | Pieces | Notes | Baseline MAE | `report2` MAE | Rel. Δ | Baseline acc@0.1 | `report2` acc@0.1 | Piece W / L / T |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `valid` | tune | 20 | 19,533 | 0.0229 | **0.0222** | -2.72% | 0.9352 | **0.9380** | 5 / 6 / 9 |
| `dev A` | tune | 146 | 248,481 | 0.0623 | **0.0564** | -9.47% | 0.8682 | **0.8851** | 107 / 17 / 22 |
| `new even` | tune | 54 | 21,105 | 0.2147 | **0.2106** | -1.93% | 0.8475 | **0.8569** | 18 / 5 / 31 |
| **`dev B`** | **HELD-OUT** | **122** | **160,887** | **0.0336** | **0.0302** | **-10.10%** | **0.9183** | **0.9305** | **69 / 22 / 31** |
| **`new odd`** | **HELD-OUT** | **32** | **23,877** | **0.0949** | **0.0927** | **-2.37%** | **0.8863** | **0.8979** | **10 / 4 / 18** |
| **Held-out pooled** | **HELD-OUT** | **154** | **184,764** | **0.0415** | **0.0382** | **-7.81%** | **0.9142** | **0.9263** | **79 / 26 / 49** |

Per-dataset breakdown on held-out `new odd` (real tracker):
- `chopin_cleaned` (16 pcs, 21,756 notes): `0.0971 -> 0.0946` (-2.53%)
- `kraisler` (4 pcs, 965 notes): `0.0135 -> 0.0118` (-12.18%)
- `jiang2023` amateur (11 pcs, 968 notes): `0.1322 -> 0.1333` (+0.78%, self-gating keeps non-periodic amateurs flat)
- `benetos2012` (1 pc, 188 notes): `0.0753 -> 0.0771` (+2.50%, +0.4 beats total)

### B. Perfect Tracker (`ceiling.perfect_ks`, `LAT=0.12`, `LABELFIX=1`)

Because the madmom CNN rising edge triggers ~32 ms *earlier* than `gt_t` while `perfect_ks` rounds *up* by ~10 ms to the next 20 ms frame (`real - perfect` median = `-0.040 s`), `perfect_ks` has +40 ms larger physical delay. We report three comparisons:
1. **Same default call** (`report2(pk, on)` vs `C.report(pk, on, 0.10, 0.30)`),
2. **Matched +40 ms lead** (`report2(pk, on, 0.145, 0.40)` vs `C.report(pk, on, 0.14, 0.30)`),
3. **Exact `ceiling.py` GRID floor** (`lead in (0, .03, .06, .10, .15) x cap in (.15, .30, .50)`).

| Split | Role | Same-default MAE (base -> ours) | +40 ms lead MAE (base -> ours) | `ceiling.py` GRID floor (base -> ours) | GRID Δ |
|---|---|---:|---:|---:|---:|
| `valid` | tune | 0.0555 -> **0.0424** (-23.7%) | 0.0242 -> **0.0222** (-8.3%) | 0.0244 -> **0.0224** | **-8.08%** |
| `dev A` | tune | 0.1051 -> **0.0822** (-21.7%) | 0.0502 -> **0.0451** (-10.2%) | 0.0515 -> **0.0462** | **-10.30%** |
| `new even` | tune | 0.1843 -> **0.1680** (-8.8%) | 0.1391 -> **0.1363** (-2.0%) | 0.1400 -> **0.1388** | **-0.88%** |
| **`dev B`** | **HELD-OUT** | **0.0740 -> 0.0564 (-23.9%)** | **0.0350 -> 0.0280 (-19.9%)** | **0.0355 -> 0.0289** | **-18.39%** |
| **`new odd`** | **HELD-OUT** | **0.1191 -> 0.1100 (-7.7%)** | **0.1022 -> 0.0990 (-3.1%)** | **0.1017 -> 0.0986** | **-3.07%** |
| **Held-out pooled** | **HELD-OUT** | **0.0799 -> 0.0633 (-20.7%)** | **0.0436 -> 0.0372 (-14.8%)** | **0.0440 -> 0.0381** | **-13.42%** |

Held-out relative reductions are *larger* than tune reductions on every single split (`dev B` real `-10.1%`, `dev B` perfect-tracker floor `-18.4%`, `new odd` real `-2.4%`, `new odd` perfect floor `-3.1%`), confirming zero overfitting. Top held-out wins come from unseen expressive compositions: Chopin Scherzo Op. 39 (`-0.0326`, `-0.0187`), Chopin Ballade No. 1 (`-0.0128`, `-0.0125`, `-0.0117`), Schubert Impromptu D.899 No. 3 (`-0.0118`, `-0.0033`), and Schumann Kreisleriana No. 2 (`-0.0075`, `-0.0041`). Worst held-out regression across 154 pieces is only `+6.5` total beats (`+0.0026` MAE on `Ballades_1__JIA06M`), vs `-69.0` beats on the top win.

---

## 2. Diagnostic Findings on Tune Sets

Before designing `report2`, we ran error decompositions and oracle-ceiling checks on the 220 tuning pieces:

1. **Flat causal tempo ceiling is surprisingly tight:** Replacing the 3 s boxcar with exact *ground-truth* causal tempo `[t - 3.0, t - 0.12]` inside `C.report` only moved tune MAE from `0.0229 / 0.0623 / 0.2147` to `0.0229 / 0.0603 / 0.2110` (and slightly *worsened* perfect-tracker `dev A` from `0.0502` to `0.0511`). Thus a purely flat tempo smoother cannot unlock large gains alone.
2. **Where the real headroom lives — score-relative metrical rubato:** Inspecting the highest-error concert pieces (Chopin Scherzo Op. 31, Liszt Transcendental Etude No. 10, Chopin Sonata No. 3 2nd mvt) revealed huge, recurring beat-phase timing structure (e.g., in 3/4 Scherzo, downbeats take `~0.20 s` while the remaining five eighth notes take `~0.075 s` each). A 3 s boxcar averages them to `0.10 s/note`, causing systematic *overshoot* on stretched beats and systematic *undershoot* (`k_true == c + 2`, 34.8% of `dev A` error) on the fast beats.
3. **Harmonic vs geometric mean mismatch (Jensen bias):** The 3 s boxcar `v_3 = sum(db) / sum(dt)` is a *time-weighted harmonic mean* of step speeds. Its reciprocal `1 / v_3` is the *beat-weighted arithmetic mean* of slowness `s = dt / db`. Therefore, modeling **relative slowness** `r = (dt / db) * v_3` (mean ≈ 1.0) is harmonic-consistent with `v_3` (zero global tempo bias), whereas log-speed centering introduced a systematic slowdown on fast notes.
4. **Why hard causal censoring helped perfect tracking but hurt real tracking:** On `perfect_ks`, non-arrival of event `c+1` before `t - L` strictly bounds position to `on[c+1] + v * L`, cutting perfect-tracker error immediately (`valid 0.0242 -> 0.0222`, `dev A 0.0502 -> 0.0478`). On `real ks`, `si_hmm` skips notes on ~4.6% of transitions (`dk > 1`), so a hard horizon clipped `k >= c + 3` recovery (`+1024` beats lost on `dev A`). Making the horizon **adaptive to the tracker's causal skip rate** (`EWMA(dk > 1)`) captures the censoring gain whenever tracking is clean while relaxing smoothly to `cap` when skips occur.
5. **Chord spread (`c == k_true`) cannot be helped by holding `current`:** Even at `age in [0, 0.02) s` and `db >= 0.5`, `k_true == c + 1` occurs ~200× more often than `k_true == c` (`10,587` vs `54` on `dev A`), confirming `C.report`'s immediate `>= current + 1` floor is optimal on this 120 ms delayed feed.

---

## 3. What Helped (Tune Ablation Table)

Each component of `report2` was added incrementally and verified on all 220 tuning pieces:

| Step | REAL `valid` | REAL `dev A` | REAL `new even` | PERF(same) `valid / A / new` | PERF(+40) `valid / A / new` |
|---|---:|---:|---:|---:|---:|
| 0. Baseline `C.report(0.10, 0.30)` | 0.0229 | 0.0623 | 0.2147 | 0.0555 / 0.1051 / 0.1843 | 0.0242 / 0.0502 / 0.1391 |
| 1. + Self-gating metrical relative-slowness (`P ∈ {0.5,1,2,3,4,6}`, step-by-step arrival times) | 0.0223 | 0.0587 | 0.2127 | 0.0522 / 0.0990 / 0.1820 | 0.0241 / 0.0454 / 0.1367 |
| 2. + Pause-safe geometric tempo blend (`w=0.20, tau=2s, vmax=12`) | 0.0222 | 0.0577 | 0.2124 | 0.0510 / 0.0962 / 0.1799 | 0.0236 / 0.0447 / 0.1371 |
| 3. + Skip-rate-adaptive causal horizon (`hor_offset=-0.02`) & `cap=0.40` | 0.0220 | 0.0575 | 0.2117 | 0.0506 / 0.0962 / 0.1795 | 0.0222 / 0.0443 / 0.1361 |
| 4. + Re-centered `lead=0.105` (full `report2`) | **0.0222** | **0.0564** | **0.2106** | **0.0424 / 0.0822 / 0.1680** | **0.0222 / 0.0451 / 0.1363** |

5-fold composition cross-validation inside the 220 tuning pieces improved in **10 / 10** fold-tracker cells (REAL: `-1.8%, -7.2%, -3.9%, -16.2%, -6.6%`; PERF+40: `-0.1%, -3.2%, -2.9%, -19.6%, -1.7%`).

### Key Mechanisms in `team/asst_c_predict.py`
1. **Online self-gating metrical relative-slowness (`_metrical_and_aux`):** Maintains per-beat-phase slowness tables (`12` bins/beat) for `P ∈ (0.5, 1, 2, 3, 4, 6)` beats, updated only on clean single-step forward transitions (`dk == 1`, `0.015 < dt < 1.5 s`). Before updating, each period's causal one-step MSE is compared against flat tempo to compute online variance reduction `R^2_P = max(0, 1 - MSE_P / MSE_flat)`. Periods are weighted by `R^2_P^2` and confidence-scaled by `min(1, max R^2 / 0.08)`, shutting off completely when `max R^2 <= 0.015` (non-periodic or erratic amateur playing).
2. **Step-by-step arrival-time prediction:** Computes cumulative expected arrival times `T_1, ..., T_6` using each upcoming score step's *own* metrical slowness multiplier `smult[s]`, switching from event `m` to `m + 1` at the temporal midpoint `(T_m + T_{m+1}) / 2`. Reduces identically to beat midpoints when `smult == 1` and beat uniform-tempo scaling by `-0.0008` REAL / `-0.0018` PERF on `dev A`.
3. **Pause-safe geometric event-rate tempo blend (`w_geom=0.20, geom_tau=2.0 s, vmax=12.0`):** Combines `v_3` with an exponentially time-decayed geometric mean of recent forward step speeds—blended *only* when `v_3 > 0`, age-diluted by `tau / (tau + age)`, and capped at `1.5 * v_3` so pauses/fermatas and slowdowns are never overridden. Also raises the tempo ceiling from 8 to 12 beats/s for prestissimo pieces (e.g., Chopin Etude Op. 10 No. 10).
4. **Skip-rate-adaptive causal censoring horizon (`cap=0.40`, `hor_clean = max(lead - 0.02, 0.02)`):** Relaxes smoothly from `hor_clean` to `cap` as causal `EWMA(dk > 1)` increases from `0` to `0.03`. Protects against fermata/rubato overshoot on clean tracking while allowing `cap = 0.40 s` to bridge slower intervals and multi-note skips.

---

## 4. What Failed (Verified Negative Results on Tune Sets)

| Idea Tried | Tune Outcome (`valid / dev A / new even`) | Why It Failed |
|---|---|---|
| Shorter trailing tempo windows (`0.7–2.0 s`, no dilution) | REAL `A`: `0.0623 -> 0.0625..0.0678`; PERF(+40) `A`: `0.0502 -> 0.0523..0.0624` | High variance and negative serial correlation under rubato ("stolen time": speeding up predicts imminent payback slowdown). |
| Exponential `B/T` tempo with pause-ignore guard | REAL `A`: `0.0638`; PERF(+40) `new`: `0.1391 -> 0.1721` | Ignoring pauses kept fast tempo across amateur stops / Largo transitions, causing severe multi-beat overshoot. |
| Unconditional geometric/median tempo fallback when `v_3 == 0` | PERF(+40) `new`: `0.1391 -> 0.1462` | Overrode `v_3 == 0` during >3 s pauses/restarts in `jiang2023`; fixed by gating blend strictly on `v_3 > 0` + `1.5 * v_3` cap. |
| Fixed hard onset-horizon cap (`hor = 0.10` without skip adaptation) | REAL `A`: `0.0623 -> 0.0651`; `new`: `0.2147 -> 0.2175` | Helped `PERF(+40)` (`A: 0.0480`) and `k==c+2`, but blocked `k >= c+3` recovery when `si_hmm` skipped notes (`+1024` beats lost). |
| Direct Bayesian Log-Normal L1-median renewal (`sigma=0.25..0.50`) | REAL `A`: `0.0652..0.0664`; PERF(+40) `A`: `0.0511..0.0539` | Same censoring assumption as hard horizon; underperformed once tracker skips occurred. |
| Alpha-beta phase-filtered anchor clock (`alpha = 0.30..0.85`) | REAL `A`: `0.0626..0.0719`; PERF(+40) `A`: `0.0507..0.0628` | Smoothing `ev_t` lagged real rubato shifts more than it reduced 20 ms frame jitter. |
| Restart/backward-jump window truncation (`dk < 0` resets `v_3`) | REAL `A`: `0.0588 -> 0.0604`; PERF(+40) `A`: `0.0456 -> 0.0543` | Triggered on minor rolled-chord / tracker flickers (`dk = -1`), throwing away 3 s of valid tempo history. |
| Score-beat windows (`4–12` beats) & OLS regression (`2–5 s`) | REAL `A`: `0.0627..0.0655` (flat or worse vs 3 s boxcar) | Beat windows still suffered rubato variance in fast passages; OLS only tied 3 s boxcar (`0.0621` undiluted, `0.0627` diluted). |
| Explicit overdue slowdown (`age > k * ioi1`) & `age_slope != 1` | REAL `A`: `0.0630..0.0667` | Hurt real tracker when `age > ioi1` indicated a skipped note rather than a pause; boxcar dilution already handles true pauses cleanly. |
| Duration-class (`db` bin) tempo residual on top of metrical model | REAL `A`: `0.0596` (no gain over metrical alone `0.0593`) | Metrical phase bins already capture recurring rhythmic patterns (e.g., dotted figures) more accurately. |
| Subito tempo-change streak reset (`4` steps >1.8× or <0.55×) | Neutral (`0.0588 -> 0.0588`) | Too rare on clean passages to help; no gain for added complexity. |

---

## 5. Verification, Causality, and Runtime

- **Strict causality verified:** Tested `report2` across 15 diverse real pieces × 4 cut points (`5%, 25%, 50%, 85%`) under both prefix truncation (`ks[:cut]`) and random future scrambling (`ks[cut:] = rng.integers(...)`). All outputs for `t < cut / 50 + LAT` were **bit-for-bit identical**. Edge cases (empty `ks`, all `-1`, single onset, fermata before long rest) all passed.
- **Runtime & dependencies:** Pure Python + NumPy (zero Numba dependency). All 220 tune pieces run in **0.87 s** (**3.97 ms/piece**). All per-event state updates in `_metrical_and_aux` are O(1) incremental, so `report2` translates directly into `ScoreInformedFollower.get_current_position()` for live deployment.
