# Follow-Up Tracker Report: Derailment-Safe Vienna Tracker (`team/asst_c_vtrack2.py`)

**Author:** Assistant C (peer engineer)  
**Deliverables:** `team/asst_c_vtrack2.py` (`track(act, on, pitches, offsets)`, frame-by-frame `si_hmm_step` / `new_state`) and this report.  
**Protocol:** Same as `team/ASST_C_VTRACK.md`: live clock `LAT = 0.12 s`, `LABELFIX = 1` (`team/label_offsets.json`), reporter fixed to `asst_c_predict.report2` (`100 Hz`; also cross-checked at `50 Hz` with `asst_c_online.Report2Online`).  
- **TUNE splits:** Vienna-proxy `real_tune` (`30` segs) + `synth_tune` (`20` segs), full `dev fold A` (`146` pcs), full `synth_tune` (`167` pcs, `zlib.crc32(comp.encode()) % 2 == 0`, excl. `Etudes_op_10_3`), plus a 216-trial synthetic recovery stress suite built strictly from TUNE pieces (`18` `dev A` + `18` `synth_tune`).
- **HELD-OUT & GUARDS:** Vienna-proxy `real_heldout` (`46` segs) + `synth_heldout` (`24` segs), full `dev fold B` (`122` pcs, **Guard** `<= 0.0302`), full `new odd` (`32` pcs, **Guard** `<= 0.0927`), full `synth_heldout` (`184` pcs).
- **Compliance:** `team/asst_b2_tracker.py`, `team/asst_c2_final.py`, `team/asst_c_vtrack.py`, and `solution_build/si_online.py` were **not edited**. The 4 Vienna `valid` pieces were **never used for tuning** and appear only as a final side note. All runs used `<= 2` workers, `nice -n 10`, `< 3 GB` RAM (peak RSS `92 MB` on `vienna_proxy_eval.py`, `617 MB` on full 706-piece + chunked CNN verification).

---

## 1. Root-Cause Diagnosis: Why `asst_c_vtrack.py` Derailed on `Nedayvoda01`

### A. Exact Verified Numbers & Full Dev Scan (`vtrack > 2x v3 AND > 0.3 beats`)
Note on baseline magnitude: on `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` (`upright_kw` + `dixon_studio`), `v3` itself already incurs **`1.4398` beats** MAE (`@0.1 = 0.6776`, `med = 0.0000`, `max = 67.33 b`, due to a 10 s mid-piece stall), while pooled `synth_heldout` MAE is `0.0645` (`0.0584` on all 352 synth dev). `asst_c_vtrack` turned that recoverable stall into a permanent derailment: **`1.4398 -> 126.2644` beats** (`+124.8246 b`, **`87.7x`** worse, `@0.1 = 0.3092`, `med = 42.0 b`, `max = 469.67 b`).

Scanning **all 706 dev pieces** (`dev A` 146, `dev B` 122, `new dev` 86, `synth dev` 352) for any piece where `mean_b > 2 * v3_mean_b` **AND** `mean_b > 0.3` beats:
- **`vtrack` (`asst_c_vtrack.py`):** **1 / 706** pieces flagged — `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` (`1.4398 -> 126.2644`, `87.7x`).
- **`vtrack2` (`asst_c_vtrack2.py`):** **0 / 706** pieces flagged.

### B. Single-Factor & Leave-One-Out Ablation on `Nedayvoda01`

| Variant on `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` | `mean_b` | `@0.1` | `med_b` | `max_b` | Outcome |
|---|---:|---:|---:|---:|---|
| `v3` baseline (`asst_b2_tracker` / `si_online`) | 1.4398 | 0.6776 | 0.0000 | 67.33 | Stalls 10 s, recovers |
| `v3 + pi_prior=0.05` (C1a alone) | 0.8646 | 0.7291 | 0.0000 | 26.67 | Recovers faster |
| `v3 + p_hit=0.45` (C1b alone) | **117.3803** | 0.3099 | 34.1667 | 469.00 | **DERAILS** |
| `v3 + pi_prior=0.05, p_hit=0.45` (C1 together) | 0.9556 | 0.7256 | 0.0000 | 27.67 | Recovers faster |
| `v3 + edge_stay` (C2 alone, `vtrack` kernel + `v3` params) | **126.5230** | 0.3078 | 42.0000 | 469.67 | **DERAILS** |
| `v3 + pause_cap=1.5` (C3 alone) | 1.4385 | 0.6776 | 0.0000 | 67.00 | Same as `v3` |
| `v3 + lam_fast=5.5` (C4 alone) | **115.7201** | 0.3092 | 34.8333 | 385.50 | **DERAILS** |
| `vtrack` full (C1 + C2 + C3 + C4) | **126.2644** | 0.3092 | 42.0000 | 469.67 | **DERAILS** |
| `vtrack` LOO `-C1b` (`p_hit=0.55`) | 1.0561 | 0.7173 | 0.0000 | 33.00 | Recovers |
| `vtrack` LOO `-C2` (no `edge_stay`) | 1.0463 | 0.7159 | 0.0000 | 28.67 | Recovers |
| `vtrack` LOO `-C3` (`pause_cap=4.0`) | **124.9070** | 0.3078 | 42.0000 | 469.67 | **DERAILS** |
| `vtrack` LOO `-C4` (`lam_fast=5.0`) | 1.1577 | 0.7173 | 0.0000 | 33.67 | Recovers |
| **`vtrack + win_fwd=120` (and `vtrack2`)** | **1.1941** | **0.7152** | **0.0000** | **34.33** | **Recovers (beats `v3` -17.1%)** |

### C. Exact Physical & Algorithmic Mechanism (Knife-Edge `win_fwd = 100` Truncation Cliff)
Frame-by-frame tracing of `t = 138..160 s` explains why **three separate changes** (`p_hit=0.45`, `edge_stay`, `lam_fast=5.5`) each independently flipped `Nedayvoda01` from `~1.1 b` to `~126 b`:

1. **Largo → Subito Allegro (`t = 140.5 -> 141.0 s`):** Beethoven's *Tempest* development jumps abruptly from Largo (`k = 681..695`, `v_est = 0.99 b/s`) into a 4.5x faster Allegro (`4.5 b/s`) with soft `upright_kw` onsets (`med_max_act = 0.318`, `29% < 0.05`). Because `v_est` adapts slowly (`max_vstep = 0.8`, `tempo_alpha = 0.22` → max `1.19x`/step), the true Allegro path initially pays `lam_fast * lr^2` and falls behind `best_state` (`dp@gt = -34.5` in `v3`, `-25.7` in `vtrack` at `t = 143.5 s`).
2. **True path climbs rapidly back toward `dp = 0` — then hits the `k_hi = best_state + 100` wall:**
   - At **`t = 149.0 s`** (`gt_k = 804`): **`vtrack`'s true hypothesis is actually 8.9 log-likelihood points STRONGER than `v3`'s** (`dp@gt = -2.8` vs `v3`'s `-11.7`!) — literally one clean note away from re-locking!
   - However, `vtrack`'s `best_state` sits at `706` (`k_hi = 707 + 100 = 807`), whereas `v3`'s harsher multi-frame `stay_decay` had nudged `best_state` forward to `719` (`k_hi = 820`, barely surviving `gap = +98` at `t = 150.0 s` by **2 events**!).
   - At **`t = 149.5 -> 150.0 s`**: `gt_k` advances from `810` to `818 > k_hi = 807`. Because the DP loop clamps `k_hi = best_state + win_fwd` (`100`), **`k > 807` is never evaluated, amputating a live `-2.8` hypothesis to `-INF`**!
3. **Compounding factor in `vtrack`:** Global leading-edge `prev_loud` (`max_rf >= 0.5`) stays `1` across back-to-back fast notes on different pitches (suppressing 22/96 new-pitch loud edges during `Nedayvoda01` `141..155 s`), slowing `best_state` drift just enough to cross the `100`-event cliff. Even `v3` was only 2–4 events away from the exact same cliff!

---

## 2. Design of `vtrack2` (`team/asst_c_vtrack2.py`) & TUNE-Only Validation

Rather than reverting any of the four Vienna improvements from `asst_c_vtrack.py`, `vtrack2` fixes the underlying **Viterbi search-truncation and beam-pruning defects** directly:

1. **Bidirectional frontier-following search window (`max_win_back = 200`, `max_win_fwd = 400`):**
   ```python
   k_lo = best_state - win_back
   k_hi = best_state + win_fwd
   if best_state > 0:
       if act_lo > 0 and act_lo < k_lo:
           k_lo = act_lo
       if k_lo < best_state - max_win_back:
           k_lo = best_state - max_win_back
       f_hi = act_hi + max_skip + 1
       if f_hi > k_hi:
           k_hi = f_hi
       if k_hi > best_state + max_win_fwd:
           k_hi = best_state + max_win_fwd
   ```
   - Uses existing active trellis bounds (`act_lo`, `act_hi` in `st[1:3]`) — zero extra state.
   - **Bit-for-bit identical** on normal frames (`act_hi + max_skip + 1 <= best_state + 100`), so it carries zero false-jump risk and zero compute overhead during normal tracking, while preventing `win_fwd = 100` from amputating an already-alive recovering frontier hypothesis.
2. **Deeper Viterbi beam survival (`max_neg_dp = -160.0` vs `-80.0`):**
   - Prevents premature pruning of the true trajectory during extended dropouts, skips, or extreme subito-tempo transitions (`exp(-160)` cannot cause spurious jumps on clean passages because overtaking `best_state` still requires ~35–40 consecutive matching notes).

### TUNE-Only Clean & 216-Trial Hard Stress Ablation (`ProxyTune` + `dev A` + `new even` + `synth_tune`)
To test tracking-rate robustness without touching held-out data, we built a **216-trial TUNE Stress Suite** (`18` `dev A` + `18` `synth_tune` pieces × `6` perturbations: `4 s / 6 s / 8 s` audio blackouts, `4 s / 6 s` instant forward jumps, and `0.30x` global attenuation). A trial is **lost (`L`)** if the post-perturbation tail median error (last 30% of GT) exceeds `1.0` beat.

| Candidate (TUNE-only) | Clean `PxT` | Clean `dev A` | Clean `synT` | Stress `TOT_L` (/216) | Stress `>1b` (/216) | **`L_vs_v3`** (lost that `v3` kept) | `blk6s` | `blk8s` | `jump6s` | `q30_all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3` (`asst_b2_tracker`) | 0.1106 | 0.0564 | 0.0516 | 15 | 31 | 0 | 1L/7 | 6L/10 | 2L/4 | 6L/10 |
| `vtrack` (`asst_c_vtrack`) | 0.0845 | 0.0535 | 0.0498 | 15 | 28 | **5** | 2L/7 | 9L/12 | 3L/6 | 1L/3 |
| `+ frontier window` (`max_neg_dp=-80`) | 0.0845 | 0.0535 | 0.0498 | 9 | 26 | 1 | 1L/7 | 5L/10 | 2L/6 | 1L/3 |
| `+ frontier + max_neg_dp=-120` | 0.0845 | 0.0535 | 0.0498 | 3 | 24 | **0** | 0L/6 | 2L/10 | 0L/5 | 1L/3 |
| **`+ frontier + max_neg_dp=-160` (`vtrack2`)** | **0.0845** | **0.0535** | **0.0498** | **1** | **23** | **0** | **0L/6** | **0L/10** | **0L/4** | **1L/3** |

Every single component contributes monotonically on TUNE stress recovery: `vtrack` lost **5** stress trials that `v3` kept (`L_vs_v3 = 5`, reproducing the `Nedayvoda01` failure mode purely on TUNE data); `vtrack2` cuts total permanent derailments **15x** (`15 -> 1`, **0 losses** on `4/6/8 s` blackouts and `4/6 s` forward jumps, **1 loss** vs `v3`'s **6** on `0.30x` global attenuation, and **`L_vs_v3 = 0`**) while preserving 100% of `vtrack`'s clean TUNE gains (`5/5` composition CV folds on both `dev A` and `synth_tune`).

### Honest Guard-Rejection Disclosure (What We Dropped)
We initially tested adding a 2-parameter deep-stall `stay_decay` escalation heuristic (`stay_deep_overdue = 3.0`, `stay_deep_min_s = 1.0`), which slightly improved clean `dev A` (`0.0535 -> 0.0533`, cutting *Feux Follets* `Park03M` regression `+0.074 -> +0.024`). However, on the held-out guard check it **failed the `new odd` guard** (`0.0961 > 0.0927`, regressing `+0.0743` on a slow lyrical Schubert *Andante*, `cc__Schubert__Piano_Sonatas__894-2__KimSY16`, where `> 1.0 s` pauses re-enabled per-frame `stay_decay` hammering). We therefore rejected that 2-parameter heuristic and froze the strictly simpler, zero-heuristic `frontier + max_neg_dp = -160` model as `team/asst_c_vtrack2.py`.

---

## 3. Verified Headline Results: `v3` vs `vtrack` vs `vtrack2` (`LAT = 0.12 s`, `LABELFIX = 1`, `report2`)

### A. Vienna-Proxy DEV Yardstick (`team/vienna_proxy.json`, 120 segs, 3,500 GT pts)

| Bucket | Role | Segs | GT pts | `v3` | `vtrack` | `vtrack2` | Δ% (`v2` vs `v3`) | `@0.1` (`v3/vt/v2`) | `pk` floor | W/L/T (`v2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_tune` (`dev_A`+`new_even`) | TUNE | 30 | 875 | 0.1365 | 0.0962 | **0.0962** | **-29.5%** | 0.877 / 0.890 / **0.890** | 0.0317 | 10 / 3 / 17 |
| `synth_tune` (`crc32(comp)%2==0`) | TUNE | 20 | 595 | 0.0727 | 0.0672 | **0.0672** | **-7.5%** | 0.901 / 0.909 / **0.909** | 0.0180 | 4 / 0 / 16 |
| **Proxy TUNE pooled** | **TUNE** | **50** | **1,470** | **0.1106** | **0.0845** | **0.0845** | **-23.7%** | **0.886 / 0.898 / 0.898** | **0.0261** | **14 / 3 / 33** |
| `real_heldout` (`dev_B`+`new_odd`) | HELD-OUT | 46 | 1,340 | 0.0215 | 0.0234 | 0.0234 | +8.7%* | 0.957 / 0.957 / 0.957 | 0.0220 | 4 / 4 / 38 |
| `synth_heldout` (`crc32(comp)%2==1`) | HELD-OUT | 24 | 690 | 0.2188 | 0.1511 | **0.1511** | **-31.0%** | 0.820 / 0.838 / **0.838** | 0.0214 | 9 / 1 / 14 |
| **Proxy HELD-OUT pooled** | **HELD-OUT** | **70** | **2,030** | **0.0886** | **0.0668** | **0.0668** | **-24.6%** | **0.911 / 0.917 / 0.917** | **0.0218** | **13 / 5 / 52** |
| **ALL PROXY (100 Hz `report2`)** | **ALL** | **120** | **3,500** | **0.0979** | **0.0742** | **0.0742** | **-24.2%** | **0.901 / 0.909 / 0.909** | **0.0236** | **27 / 8 / 85** |
| *ALL PROXY (50 Hz `Report2Online`)* | *ALL* | *120* | *3,500* | *0.0980* | *0.0744* | ***0.0744*** | ***-24.1%*** | *0.899 / 0.908 / **0.908*** | *0.0245* | *26 / 7 / 87* |

*\*`real_heldout` is already at the `perfect_ks` floor (`0.0220`, `trk_gap = +0.0014`, `med = 0.0000`). Per-trait on all 120 segments (all 6/6 traits improved, 100% identical to `vtrack`): `fermata_coda` `0.1577 -> 0.0443` (**-71.9%**, HO **-81.3%**), `soft_rep_opening` `0.0768 -> 0.0662` (**-13.8%**), `soft_pp_pedal` `0.2374 -> 0.2068` (**-12.9%**, HO **-16.3%**), `lyrical_cantabile` `0.0245 -> 0.0221` (**-9.5%**, HO **-23.8%**), `fast_pickup_ornament` `0.0470 -> 0.0460` (**-2.0%**), `rep_same_pitch` `0.0626 -> 0.0622` (**-0.7%**).*

### B. All Dev Sets, Held-Out Guards, and Count of Pieces `> 1 beat` (`v3` / `vtrack` / `vtrack2`)

*(Piece W/L/T uses tie band `|Δ| <= 1e-4` beats.)*

| Dev Set | Role | Pieces | GT pts | `v3` MAE | `vtrack` MAE | `vtrack2` MAE | Rel. Δ (`v2` vs `v3`) | `v3 → v2` `@0.1` | W / L / T (`v2`) | Max Reg (`v2`) | **Pieces `> 1b` (`v3 / vt / v2`)** | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dev fold A` | TUNE | 146 | 248,481 | 0.0564 | 0.0535 | **0.0535** | **-5.2%** | 0.8851 → **0.8869** | 83 / 42 / 21 | +0.0736 | **0 / 0 / 0** | — |
| `synth_tune` | TUNE | 167 | 246,826 | 0.0516 | 0.0498 | **0.0498** | **-3.5%** | 0.8851 → **0.8876** | 100 / 49 / 18 | +0.0059 | **0 / 0 / 0** | — |
| `new even` | TUNE | 54 | 21,105 | 0.2106 | 0.2057 | **0.2057** | **-2.3%** | 0.8569 → **0.8570** | 11 / 12 / 31 | +0.2482 | **2 / 2 / 2** | — |
| **`dev fold B`** | **GUARD / HO** | **122** | **160,887** | **0.0302** | **0.0295** | **0.0295** | **-2.4%** | **0.9305 → 0.9312** | **53 / 34 / 35** | **+0.0088** | **0 / 0 / 0** | **PASS** |
| **`new odd`** | **GUARD / HO** | **32** | **23,877** | **0.0927** | **0.0903** | **0.0903** | **-2.5%** | **0.8979 → 0.8985** | **10 / 7 / 15** | +0.1364 | **1 / 1 / 1** | **PASS** |
| `new dev` (all) | ALL NEW | 86 | 44,982 | 0.1480 | 0.1445 | **0.1445** | **-2.4%** | 0.8787 → **0.8790** | 21 / 19 / 46 | +0.2482 | **3 / 3 / 3** | — |
| **`synth_heldout` (all 184)** | **HELD-OUT** | **184** | **279,120** | **0.0645** | 0.7024 | **0.0590** | **-8.6%** | **0.8706 → 0.8736** | **120 / 44 / 20** | **+0.0079** | **1 / 1 / 1** | — |
| ↳ `synth_heldout` ex-`Nedayvoda01` | HELD-OUT | 183 | 277,684 | 0.0574 | 0.0531 | **0.0531** | **-7.5%** | 0.8716 → **0.8744** | 119 / 44 / 20 | +0.0079 | **0 / 0 / 0** | — |
| `synth dev` (351 ex-`op10_3`) | ALL SYNTH | 351 | 525,946 | 0.0584 | 0.3961 | **0.0547** | **-6.5%** | 0.8774 → **0.8801** | 220 / 93 / 38 | +0.0079 | **1 / 1 / 1** | — |
| `synth dev` (all 352) | ALL SYNTH | 352 | 526,562 | 0.0584 | 0.3957 | **0.0546** | **-6.5%** | 0.8775 → **0.8802** | 220 / 94 / 38 | +0.0079 | **1 / 1 / 1** | — |
| **ALL DEV POOLED** | **ALL** | **706** | **980,912** | **0.0574** | 0.2374 | **0.0543** | **-5.3%** | **0.8882 → 0.8902** | **377 / 189 / 140** | +0.2482 | **4 / 4 / 4** | **ALL PASS** |

**Per-dataset breakdown on held-out `new odd` (32 pcs):** `chopin_cleaned` (`16` pcs, `21,756` pts): `0.0946 -> 0.0913` (**-3.4%**); `kraisler` (`4` pcs): `0.0118 -> 0.0125`; `jiang2023` (`11` pcs): `0.1333 -> 0.1457`; `benetos2012` (`1` pc): `0.0771 -> 0.0876`.

### C. Every Piece with `> 1 beat` MAE Across All 706 Dev Pieces (`v3` / `vtrack` / `vtrack2`)

| Split | Piece | `v3` MAE | `vtrack` MAE | `vtrack2` MAE | `@0.1` (`v3 / vt / v2`) | Notes |
|---|---|---:|---:|---:|---:|---|
| `new_even` | `jiang2023__SheWoreAYellowRibbon-10` | 3.9670 | 4.0000 | 4.0000 | 0.764 / 0.745 / 0.745 | Amateur miss/restart (`>1b` in all 3) |
| `new_even` | `kraisler__05` | 1.4908 | 1.7390 | 1.7390 | 0.528 / 0.522 / 0.522 | `>1b` in all 3 (`1.17x`, not `>2x`) |
| `synth_heldout` | `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` | 1.4398 | **126.2644** | **1.1941** | 0.678 / 0.309 / **0.715** | **Fixed (`-17.1%` vs `v3`, `max 67.3 -> 34.3 b`)** |
| `new_odd` | `jiang2023__OverTheWaves-08` | 1.2955 | 1.4318 | 1.4318 | 0.477 / 0.477 / 0.477 | Amateur (`1.11x`, not `>2x`) |

Every piece `v3` keeps (`<= 1 beat`), `vtrack2` also keeps (`702 / 702`, zero regressions `> 0.074` beats among tracked pieces), and on `Nedayvoda01` `vtrack2` recovers cleanly to **`1.1941` beats** (`-17.1%` better than `v3`, `+3.8 pp` higher `@0.1`, half of `v3`'s max error).

---

## 4. Causality, Frame-by-Frame `si_online` Parity, and Runtime Verification

- **Strict causality (prefix truncation + future scrambling + joint `report2`):** 12 diverse real & synth pieces × 5 cut points (`10%, 25%, 50%, 75%, 90%`) = **60 / 60 PASSED, 0 mismatches**.
- **Exact frame-by-frame equivalence (`si_online` style):** Calling `asst_c_vtrack2.si_hmm_step(act[f:f+1], f, ...)` strictly 1 frame at a time matches `asst_c_vtrack2.track` **bit-for-bit** across **3 / 3** full pieces.
- **Edge cases:** Empty `act`, all-zero `act`, empty score, and 1-frame `act` = **4 / 4 PASSED**.
- **Runtime & memory:** `vienna_proxy_eval.py --track asst_c_vtrack2:track --report v3 --ceiling --workers 2` completes in **5.92 s**, peak RSS **92 MB** (full 706-piece 3-tracker verification completed in `70.7 s`, parent max RSS `617 MB`).

---

## 5. Final Side Note: 4 Vienna `valid` Pieces (Never Used for Tuning)

Evaluated **once** after freezing `team/asst_c_vtrack2.py` (cached L5 activations for 3 pieces; chunked `solution_build/piano_cnn.py` on `dashboard/audio/vienna__Chopin_op38__Chopin_op38_p20.mp3` for `Chopin_op38_p20`):

| Valid Vienna Piece | GT pts | `v3` `mean_b` | `vtrack` `mean_b` | `vtrack2` `mean_b` | `pk` (`report2`) | `v3 → v2` `@0.1` |
|---|---:|---:|---:|---:|---:|---:|
| `vienna__Chopin_op10_no3__..._p07` | 162 | 0.0000 | 0.0000 | **0.0000** | 0.0000 | 1.0000 → **1.0000** |
| `vienna__Mozart_K331_1st-mov__..._p13` | 180 | 0.0056 | 0.0056 | **0.0056** | 0.0056 | 0.9944 → **0.9944** |
| `vienna__Schubert_D783_no15__..._p12` | 112 | 0.0268 | 0.0268 | **0.0268** | 0.0268 | 0.9643 → **0.9643** |
| `vienna__Chopin_op38__..._p20` | 202 | 0.1708 | 0.1559 | **0.1559** | 0.0198 | 0.9208 → **0.9257** |
| **POOLED (4 valid Vienna)** | **656** | **0.0587** | **0.0541** | **0.0541 (-7.8%)** | **0.0122** | **0.9680 → 0.9695** |

`vtrack2` preserves `vtrack`'s exact Vienna `valid` gains (0 regressions on the 3 near-ceiling pieces, `-8.7%` on `Chopin_op38_p20`) with zero derailment risk.
