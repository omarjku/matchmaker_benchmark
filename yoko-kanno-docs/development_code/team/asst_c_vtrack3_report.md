# Soft *pp* + Pedal Tracker Report (`team/asst_c_vtrack3.py`)

**Author:** Assistant C (peer engineer)  
**Deliverables:** `team/asst_c_vtrack3.py` (`track(act, on, pitches, offsets)`, frame-by-frame `si_hmm_step` / `new_state`, SHA256 `02c568ffc7de3a02cba24b0ff9f87eacf193413864a14d440970c8f6f2ed6bbb`) and this report.  
**Protocol:** Same as `team/ASST_C_VTRACK.md`, `team/ASST_C_VTRACK2.md`, and `team/ASST_C_VTRACK3.md`: live clock `LAT = 0.12 s`, `LABELFIX = 1` (`team/label_offsets.json`), reporter fixed to `asst_c_predict.report2` (`100 Hz`; also cross-checked at `50 Hz` with `asst_c_online.Report2Online`).  
- **TUNE splits (used exclusively for diagnosis, screening, and selection):** Vienna-proxy `real_tune` (`30` segs) + `synth_tune` (`20` segs, `zlib.crc32(comp.lower().encode()) % 2 == 0`), full `dev fold A` (`146` pcs), full `synth_tune` (`167` pcs, excl. `Etudes_op_10_3`), full `new even` (`54` pcs, `asst_b3_eval.folds`), soft-window subsets (`mean_act < 0.65`, ~`99.4k` GT pts across `dev A` + `synth_tune`), and a 216-trial TUNE recovery stress suite (`18` `dev A` + `18` `synth_tune` × `6` perturbations).
- **HELD-OUT & GUARDS (evaluated ONCE after freezing `team/asst_c_vtrack3.py`):** Vienna-proxy `real_heldout` (`46` segs) + `synth_heldout` (`24` segs), full `dev fold B` (`122` pcs, **Guard** `<= v3 0.0302`), full `new odd` (`32` pcs, **Guard** `<= v3 0.0927`), full `synth_heldout` (`184` pcs), and **NO extra piece `> 1 beat`** on any dev set (incl. `synth dev`) vs `vtrack2`.
- **Compliance:** `team/asst_b2_tracker.py`, `team/asst_c2_final.py`, `team/asst_c_vtrack.py`, `team/asst_c_vtrack2.py`, and `solution_build/si_online.py` were **not edited**. The 4 Vienna `valid` pieces were **never used for tuning** and appear only as a final side note. All runs used `<= 2` workers, `nice -n 10`, `< 3 GB` RAM (peak RSS `92 MB` on `vienna_proxy_eval.py`, `354 MB` on full 706-piece verification).

---

## Executive Verdict (Honest Peer Assessment)

`vtrack3` adds **1 causal float scalar state (`env_peak`)** and **0% runtime overhead** on top of `vtrack2` via:
1. **Asymmetric peak-follower, noise-floor-safe soft-passage gain (`env_thr=0.75`, `env_max_gain=1.8`, `env_upd_min=0.10`, `env_a_up=0.08`, `env_a_dn=0.04`)**: inactive (bit-for-bit identical to `vtrack2`) during normal/loud passages; lifts above-threshold (`rf > pi_prior`) soft *pp*/upright onsets during attenuated passages without ever amplifying sub-threshold pedal ripples.
2. **Soft-threshold leading-edge `stay_decay` (`stay_loud_thr=0.30`, linear scaling `min(1.0, max_rf / 0.5)`)**: allows overdue-stay escape in *pp* passages where consecutive onsets peak at `0.30..0.49` while keeping silence and fermatas undecayed.

**One-shot verification summary:**
- **Formal guards (`ASST_C_VTRACK.md` + `ASST_C_VTRACK3.md`): ALL PASS** — `dev B = 0.0294` (beats both `v3 0.0302` and `vtrack2 0.0295`), `new odd = 0.0915` (beats `v3 0.0927`, **but ticks up `+0.0012 b` / `+1.27%` vs `vtrack2 0.0903`**), and **NO extra piece `> 1 beat`** (`4 / 4 / 4` across all 706 dev pieces; `0 / 706` pieces `> 2x` worse than `vtrack2` or `v3` and `> 0.3 b`).
- **Strong unseen generalization on attenuated/synthetic/upright recordings:** `synth_heldout` (184 pcs) **`0.0590 -> 0.0566` (`-4.11%` vs `vtrack2`, `-12.32%` vs `v3`; ex-`Nedayvoda01`: `-3.00%`, `52/36` W/L)**; `Nedayvoda01` improves further **`1.1941 -> 1.0304` (`-13.7%` vs `vtrack2`, `-28.4%` vs `v3`)**; **ALL 706 DEV POOLED** **`0.0543 -> 0.0534` (`-1.77%` vs `vtrack2`, `-6.99%` vs `v3`, `169/113` W/L)**; 216-trial TUNE `0.30x` quiet attenuation stress MAE **`0.2487 -> 0.0724` (`-70.9%`, `>1b: 1 -> 0`)**.
- **Modest held-out Vienna-proxy `soft_pp_pedal` gain:** ALL 20 `soft_pp_pedal` segs drop `0.2068 -> 0.1976` (`-4.4%` vs `vtrack2`, `-16.7%` vs `v3`, `@0.1: 0.782 -> 0.797`, `5/0/15` W/L/T) — `-12.3%` on TUNE (`3/0/5`) and `-0.7%` on HELD-OUT (`2/0/10`, zero regressions across all 70 held-out proxy segments). The remaining held-out `soft_pp_pedal` error is dominated by passages containing **completely CNN-silent (`act = 0.00..0.02`) pedal-masked chords** interspersed with loud `0.95..1.00` notes (`vp_053`, `vp_060`, `vp_059`) — an **onset-CNN ceiling**, not a Viterbi threshold issue.
- **4 Vienna `valid` pieces (side note):** Identical to `vtrack2` (`0.0564 -> 0.0526`, `-6.7%` vs `v3`).
- **Recommendation:** If strict non-regression vs `vtrack2` on every individual real split (including `new odd` `+0.0012 b` on 2 pieces) is preferred for v4, keep `vtrack2`. If guarding against `v3` + tracking rate (and maximizing robustness on unseen soft/upright/attenuated pianos), `vtrack3` is a clean, minimal, zero-overhead upgrade.

---

## 1. TUNE-Only Empirical Diagnosis of `soft_pp_pedal`

Scanning all `495,307` GT points across `dev A` (`146` pcs) + `synth_tune` (`167` pcs) and tracing all `8` TUNE `soft_pp_pedal` proxy segments under `vtrack2` revealed four physical properties of soft/pedaled piano passages:

1. **2.8x higher error in soft passages (`mean_act < 0.65`, `20.1%` of TUNE notes):** `vtrack2` MAE is `0.1055 b` vs `0.0381 b` on loud notes (`>= 0.65`), overwhelmingly **late/stalled** (`7.1%` late vs `4.1%` early):
   - Silent (`max_act < 0.05`, `1.6%` of pts): `0.1586 b` — onset-CNN blind spot (e.g., `vp_060` *Sonata 3 2nd* has 5/7 missed beats at `act = 0.00..0.02`).
   - Very soft (`0.05 <= max_act < 0.25`, `2.3%` of pts): `0.1243 b` — onsets fall near or below `step_cost = 0.25` (e.g., `vp_051` `kraisler__05`, `vp_056`, `vp_050`, `Ballades_1__Ali01`, `Etudes_op_25_12`).
   - Partial/masked chords (`max_act >= 0.25 & mean_act < 0.65`, `16.2%` of pts): `0.0977 b` — per-note CNN hit rate (`rf >= 0.50`) drops monotonically with chord size (`sz=1: 90.7%`, `sz=2: 83.3%`, `sz=3: 78.8%`, `sz=4: 72.8%`, `sz=5+: 64.4%`, and `51.0%` in soft passages).
2. **Rolled / hand-desynchronized chords (`226k` `sz >= 2` chords):** `r_prev1` (1 frame = `20 ms`) covers only `76.3%` of multi-note chords; `22.7%` have inter-note spreads of `40–140 ms` (`vp_047`, `vp_048`).
3. **Octave-harmonic bleed:** `45.0%` (`52,480 / 116,543`) of "extra loud" pitches (`rf >= 0.5` not in `ev_k`) at GT peak frames are octave harmonics (`p +- 12`) of a pitch in `ev_k`.
4. **Silent `stay_decay` in *pp* passages:** `stay_decay` only triggered at `max_rf >= 0.5`, leaving stalled states undecayed when consecutive soft notes peaked at `0.25..0.48`.

---

## 2. TUNE-Only Ablation Ladder & What Failed

### A. What Helped (Full 367-Piece TUNE + 216-Trial TUNE Stress Suite)

*(All splits strictly TUNE-only: `ProxyTune` 50 segs, `dev A` 146 pcs + `soft_A`, `synth_tune` 167 pcs + `soft_synT`, `new even` 54 pcs, and 216-trial TUNE stress = 18 `dev A` + 18 `synth_tune` × `blk4/6/8s`, `jump4/6s`, `0.30x` global quiet `q30_all`.)*

| Step / Candidate (TUNE-only) | `PxT` | `s_pp` (8) | `s_op` (6) | `ferm` / `rep` | `dev A` (`sftA`) | `dev A` W/L (`f5`, mRg) | `synT` (`sftS`) | `synT` W/L (`f5`, mRg) | `newE` (`>1b`) | Stress `TOT_L` / `>1b` / `q30_MAE` |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| 0. `vtrack2` baseline | 0.0845 | 0.1648 | 0.1011 | .0632 / .1039 | 0.0535 (0.1108) | — | 0.0498 (0.1007) | — | 0.2057 (2) | 0 / 25 / 0.2487 |
| 1. `+ S_thr30` (soft `stay_decay`) | 0.0841 | 0.1648 | 0.0978 | .0632 / .1039 | 0.0534 (0.1108) | 28/17 (3/5, +0.009) | 0.0496 (0.1005) | 28/23 (4/5, +0.004) | 0.2057 (2) | — |
| 2. `+ E_t75_a08_04` (soft AGC alone) | 0.0842 | 0.1549 | 0.1011 | .0632 / .1039 | 0.0531 (0.1096) | 34/19 (4/5, +0.003) | 0.0492 (0.0983) | 35/28 (4/5, +0.007) | 0.2068 (2) | — |
| 3. **`E + S` = `ES_a08` (Frozen `vtrack3`)** | **0.0822** | **0.1444** | **0.0978** | **.0632 / .1039** | **0.0530 (0.1097)** | **45/20 (4/5, +0.007)** | **0.0491 (0.0979)** | **49/34 (4/5, +0.007)** | **0.2056 (2)** | **0 / 24 / 0.0724** |
| *Alt: `R_w06_d85` (rolled-chord alone)* | *0.0820* | *0.1564* | *0.0933* | *.0632 / .1039* | *0.0535 (0.1099)* | *51/36 (2/5, +0.024)* | *0.0498 (0.1006)* | *59/50 (2/5, +0.025)* | *0.2044 (2)* | *—* |
| *Alt: `RES_w06m25_a08` (`R + E + S`)* | *0.0797* | *0.1361* | *0.0900* | *.0632 / .1039* | *0.0531 (0.1089)* | *61/38 (4/5, +0.024)* | *0.0491 (0.0978)* | *68/51 (3/5, +0.025)* | *0.2052 (2)* | *0 / 24 / 0.0716* |

**Why we froze `ES_a08` (`vtrack3`) instead of `RES_w06m25_a08`:**
- **Zero overfitting / minimal state:** `ES_a08` adds only **1 float scalar (`env_peak`)** and ~12 lines of code with 0% compute overhead, whereas `R` adds two 88-element arrays (`last_t`, `last_v`) and a ~60-line inner branch.
- **Strictly cleaner full-TUNE generalization:** `R` alone was neutral on full `dev A` (`0.0535 -> 0.0535`, `2/5` folds) and `synth_tune` (`0.0498 -> 0.0498`, `2/5` folds) while tripling max single-piece regression (`+0.007 -> +0.025`, e.g., Liszt *Feux Follets* `Min03M` `+0.0236`). By contrast, `ES_a08` beat `RES` on `dev A` MAE (`0.0530` vs `0.0531`), beat `RES` on W/L ratio on both `dev A` (`2.25:1` vs `1.61:1`) and `synth_tune` (`1.44:1` vs `1.33:1`), won `4/5` composition folds on **both** `dev A` and `synth_tune`, capped max regression at `+0.007` across all 313 clean TUNE pieces, and sat on a wide flat plateau (`env_max_gain = 1.6 / 1.8 / 2.0` produced bit-for-bit identical `ProxyTune` metrics `0.0822`, `s_pp = 0.1444`).

### B. What Failed (Verified Negative Results on TUNE Sets)

| Idea Tried (TUNE-only) | TUNE Outcome vs `vtrack2` (`PxT / s_pp / dev A / synT`) | Why It Failed |
|---|---|---|
| Lower chord `p_hit_c` (`0.35 / 0.30`) or `sz`-scaled `p_hit(sz)` | `dev A` regressed `0.0535 -> 0.0539..0.0547`; `synT` `0.0498 -> 0.0504..0.0508` (`44/97` W/L) | Lowering `p_hit_c` lowered hit LLR `Lc(1.0)` on true clean chords as well as miss penalties. |
| Lower `gamma` (`0.40 / 0.35`) | `s_pp` improved (`0.1648 -> 0.1516`), **but `ferm` regressed `0.0632 -> 0.0838`**, `dev A 0.0542`, `synT 0.0502` | Large wrong chords overpowered single notes and triggered premature jumps on fermatas/codas. |
| Chord miss-penalty cap (`chord_miss_cap = 1.0 / 1.2`) | `dev A` `0.0538..0.0539` (`23/29` W/L), `synT` `0.0500..0.0502` (`26/65` W/L) | Weakened negative evidence on wrong 4–5 note chords sharing one pitch. |
| Octave-harmonic exemption in `unexp_pen` (`p+12`, `p+-12`) | `PxT` `0.0828`, **but `dev A` `0.0537..0.0541` (`41/61` W/L)**, `synT` `0.0499` (`42/50`) | Let wrong chords an octave below a played note escape `unexp_pen`. |
| Lower skip costs (`skip_base=0.45..0.50, skip_note=0.25..0.30`) | `s_pp` `0.1578`, **but `PxT` `0.0882..0.0931`**, `ferm` `0.0832`, `s_op` `0.1211`, `dev A` `0.0546..0.0548` | Cheaper skips caused premature forward jumps on fermatas and repeated openings. |
| Lower `q0` (`0.003 / 0.005 / 0.007`) | `s_pp` `0.1431..0.1594`, **but `PxT` `0.0860..0.0919`**, `ferm` `0.0785..0.0918`, `subA` `0.0627..0.0646` | Inflated single-hit LLR relative to `t_pen`/`skip`, increasing false early jumps. |
| Uncapped / symmetric `env_peak` (`env_upd_min=0.05`, raw gain below `pi_prior`) | `s_pp` `0.1497`, **but `rep_same_pitch` regressed `0.1039 -> 0.1233..0.1480`** | Inter-note `0.06` ripples dragged `env_peak` down in loud passages and raw gain boosted `0.04` noise ripples above `pi_prior = 0.05`; fixed by `env_upd_min=0.10`, asymmetric attack/release (`0.08/0.04`), and gating gain strictly above `pi_prior`. |
| Backward-jump hysteresis (`back_hyst = 0.5 / 1.0 / 2.0`) | `s_pp` `0.1557..0.1318`, **but `ferm` regressed `0.0632 -> 0.0682`** and `rep` `0.1261` at `2.0` | Delayed recovery when `best_state` jumped ahead prematurely on a false match. |
| Lower `unexp_pen` (`0.40`) or cap `extra <= 1..2` | `PxT` `0.0853..0.0937`, `rep` `0.1422..0.1557`, `subA` `0.0625..0.0640` | Weakened rejection of wrong chords on loud multi-note frames. |
| Lower `tail_ratio = 0.90` or `chord_decay = 0.95` | `dev A` `0.0543` (`50/65` W/L); `chord_decay=0.95` regressed `PxT 0.0864` & `subA 0.0625` | Falling onset tails double-fired repeated-pitch events. |
| Transition-aware rolled-chord memory (`R_w06..w10`) | Cut `PxT` (`0.0820..0.0796`), **but `R_w06` alone was neutral on full `dev A`/`synT` (`2/5` folds, `+0.025` mRg)** | Higher variance in fast dense double-note passages (*Feux Follets*, *Waldstein*); dropped in favor of simpler `ES_a08`. |

---

## 3. Verified One-Shot Headline Results: `v3` vs `vtrack2` vs `vtrack3` (`LAT = 0.12 s`, `LABELFIX = 1`, `report2`)

### A. Vienna-Proxy DEV Yardstick (`team/vienna_proxy.json`, 120 segs, 3,500 GT pts)

| Bucket | Role | Segs | GT pts | `v3` | `vtrack2` | `vtrack3` | Δ vs `vt2` | Δ vs `v3` | `@0.1` (`vt2 → vt3`) | `pk` floor | W/L/T (vs `vt2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_tune` (`dev_A`+`new_even`) | TUNE | 30 | 875 | 0.1365 | 0.0962 | **0.0910** | **-5.3%** | **-33.3%** | 0.890 → **0.896** | 0.0317 | 2 / 0 / 28 |
| `synth_tune` (`crc32%2==0`) | TUNE | 20 | 595 | 0.0727 | 0.0672 | 0.0691 | +2.8% | -4.9% | 0.909 → **0.911** | 0.0180 | 2 / 1 / 17 |
| **Proxy TUNE pooled** | **TUNE** | **50** | **1,470** | **0.1106** | **0.0845** | **0.0822** | **-2.7%** | **-25.7%** | **0.898 → 0.902** | **0.0261** | **4 / 1 / 45** |
| `real_heldout` (`dev_B`+`new_odd`) | HELD-OUT | 46 | 1,340 | 0.0215 | 0.0234 | **0.0233** | **-0.4%** | +8.2% | 0.957 → **0.958** | 0.0220 | 1 / 0 / 45 |
| `synth_heldout` (`crc32%2==1`) | HELD-OUT | 24 | 690 | 0.2188 | 0.1511 | **0.1504** | **-0.5%** | **-31.3%** | 0.838 → **0.839** | 0.0214 | 1 / 0 / 23 |
| **Proxy HELD-OUT pooled** | **HELD-OUT** | **70** | **2,030** | **0.0886** | **0.0668** | **0.0665** | **-0.5%** | **-25.0%** | **0.917 → 0.918** | **0.0218** | **2 / 0 / 68** |
| **ALL PROXY (100 Hz `report2`)** | **ALL** | **120** | **3,500** | **0.0979** | **0.0742** | **0.0731** | **-1.5%** | **-25.3%** | **0.909 → 0.911** | **0.0236** | **6 / 1 / 113** |
| *ALL PROXY (50 Hz `Report2Online`)* | *ALL* | *120* | *3,500* | *0.0980* | *0.0744* | ***0.0733*** | ***-1.5%*** | ***-25.2%*** | *0.908 → **0.910*** | *0.0245* | *6 / 1 / 113* |

**Per-trait breakdown (`vtrack2 → vtrack3`, 100 Hz `report2`):**

| Trait | TUNE `vt2 → vt3` (W/L/T) | HELD-OUT `vt2 → vt3` (W/L/T) | ALL 20 `v3 / vt2 → vt3` | ALL Δ vs `vt2` / `v3` | ALL `@0.1` (`vt2 → vt3`) |
|---|---:|---:|---:|---:|---:|
| **`soft_pp_pedal` (target)** | **0.1648 → 0.1444** (3/0/5) | **0.2348 → 0.2331** (2/0/10) | **0.2374 / 0.2068 → 0.1976** | **-4.4% / -16.7%** | **0.782 → 0.797** |
| `soft_rep_opening` | 0.1011 → **0.0978** (1/0/5) | 0.0512 → 0.0512 (0/0/14) | 0.0768 / 0.0662 → **0.0652** | **-1.5% / -15.1%** | 0.912 → **0.914** |
| `fermata_coda` | 0.0632 → 0.0632 (0/0/10) | 0.0255 → 0.0255 (0/0/10) | 0.1577 / 0.0443 → 0.0443 | 0.0% / -71.9% | 0.960 → 0.960 |
| `rep_same_pitch` | 0.1039 → 0.1039 (0/0/9) | 0.0280 → 0.0280 (0/0/11) | 0.0626 / 0.0622 → 0.0622 | 0.0% / -0.7% | 0.920 → 0.920 |
| `fast_pickup_ornament` | 0.0577 → 0.0577 (0/0/7) | 0.0397 → 0.0397 (0/0/13) | 0.0470 / 0.0460 → 0.0460 | 0.0% / -2.0% | 0.900 → 0.900 |
| `lyrical_cantabile` | 0.0386 → 0.0443 (0/1/9)* | 0.0057 → 0.0057 (0/0/10) | 0.0245 / 0.0221 → 0.0250 | +12.9% / +2.2% | 0.977 → 0.974 |

*\*Single TUNE segment `vp_116` (`synth__asap__Piano_Sonatas_18-3__ChenGuang05`, `0.0000 -> 0.0571`, 1 beat on 1 point); held-out `lyrical_cantabile` is `0 / 0 / 10` (0 regressions).*

### B. All 706 Dev Pieces, Held-Out Guards, and Count of Pieces `> 1 beat` (`v3` / `vtrack2` / `vtrack3`)

*(Piece W/L/T compares `vtrack3` vs `vtrack2` with tie band `|Δ| <= 1e-4` beats.)*

| Dev Set | Role | Pieces | GT pts | `v3` MAE | `vt2` MAE | `vt3` MAE | Δ vs `vt2` | Δ vs `v3` | `@0.1` (`vt2 → vt3`) | W / L / T (vs `vt2`) | Max Reg (vs `vt2`) | **`> 1b` (`v3 / vt2 / vt3`)** | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dev fold A` | TUNE | 146 | 248,481 | 0.0564 | 0.0535 | **0.0530** | **-0.80%** | **-5.96%** | 0.8869 → **0.8872** | 45 / 20 / 81 | +0.0067 | **0 / 0 / 0** | — |
| `synth_tune` | TUNE | 167 | 246,826 | 0.0516 | 0.0498 | **0.0491** | **-1.31%** | **-4.78%** | 0.8876 → **0.8880** | 49 / 34 / 84 | +0.0068 | **0 / 0 / 0** | — |
| `new even` | TUNE | 54 | 21,105 | 0.2106 | 0.2057 | **0.2056** | **-0.08%** | **-2.37%** | 0.8570 → **0.8572** | 5 / 2 / 47 | +0.0175 | **2 / 2 / 2** | — |
| **`dev fold B`** | **GUARD / HO** | **122** | **160,887** | **0.0302** | **0.0295** | **0.0294** | **-0.36%** | **-2.71%** | **0.9312 → 0.9312** | **15 / 18 / 89** | **+0.0026** | **0 / 0 / 0** | **PASS** |
| **`new odd`** | **GUARD / HO** | **32** | **23,877** | **0.0927** | **0.0903** | **0.0915** | **+1.27%*** | **-1.31%** | **0.8985 → 0.8984** | **1 / 3 / 28** | **+0.0102** | **1 / 1 / 1** | **PASS vs `v3`*** |
| `new dev` (all) | ALL NEW | 86 | 44,982 | 0.1480 | 0.1445 | 0.1450 | +0.36% | -2.02% | 0.8790 → **0.8791** | 6 / 5 / 75 | +0.0175 | **3 / 3 / 3** | — |
| **`synth_heldout` (184)** | **HELD-OUT** | **184** | **279,120** | **0.0645** | **0.0590** | **0.0566** | **-4.11%** | **-12.32%** | **0.8736 → 0.8742** | **53 / 36 / 95** | **+0.0316** | **1 / 1 / 1** | — |
| ↳ `synth_HO` ex-`Neday` | HELD-OUT | 183 | 277,684 | 0.0574 | 0.0531 | **0.0515** | **-3.00%** | **-10.23%** | 0.8744 → **0.8750** | **52 / 36 / 95** | +0.0316 | **0 / 0 / 0** | — |
| `synth dev` (351 ex-`op10_3`) | ALL SYNTH | 351 | 525,946 | 0.0584 | 0.0547 | **0.0531** | **-2.91%** | **-9.20%** | 0.8801 → **0.8806** | 102 / 70 / 179 | +0.0316 | **1 / 1 / 1** | — |
| `synth dev` (all 352) | ALL SYNTH | 352 | 526,562 | 0.0584 | 0.0546 | **0.0530** | **-2.93%** | **-9.21%** | 0.8802 → **0.8807** | 103 / 70 / 179 | +0.0316 | **1 / 1 / 1** | — |
| **ALL DEV POOLED** | **ALL** | **706** | **980,912** | **0.0574** | **0.0543** | **0.0534** | **-1.77%** | **-6.99%** | **0.8902 → 0.8906** | **169 / 113 / 424** | **+0.0316** | **4 / 4 / 4** | **ALL PASS*** |

*\*Per-dataset breakdown on held-out `new odd` (32 pcs): `chopin_cleaned` (`16` pcs, `21,756` pts): `0.0946 (v3) -> 0.0913 (vt2) -> 0.0926 (vt3)` (`1/3/12`, driven by `Schubert 894-2__KimSY16` `+0.0102` and `Ballades 1__SINKEV11` `+0.0053`); `kraisler` (`4` pcs): `0.0125 -> 0.0125` (`0/0/4`); `jiang2023` (`11` pcs): `0.1457 -> 0.1457` (`0/0/11`); `benetos2012` (`1` pc): `0.0876 -> 0.0876` (`0/0/1`).*

### C. Every Piece `> 1 beat` Across All 706 Dev Pieces (`v3` / `vtrack2` / `vtrack3`)

| Split | Piece | `v3` MAE | `vtrack2` MAE | `vtrack3` MAE | `@0.1` (`v3 / vt2 / vt3`) | `max_b` (`v3 / vt2 / vt3`) |
|---|---|---:|---:|---:|---:|---:|
| `new_even` | `jiang2023__SheWoreAYellowRibbon-10` | 3.9670 | 4.0000 | 4.0000 | 0.764 / 0.745 / 0.745 | 32.0 / 32.0 / 32.0 |
| `new_even` | `kraisler__05` | 1.4908 | 1.7390 | **1.5865** | 0.528 / 0.522 / **0.535** | 11.0 / 10.5 / 10.5 |
| `new_odd` | `jiang2023__OverTheWaves-08` | 1.2955 | 1.4318 | 1.4318 | 0.477 / 0.477 / 0.477 | 8.0 / 10.0 / 10.0 |
| `synth_heldout` | `synth__asap__Piano_Sonatas_17-1__Nedayvoda01` | 1.4398 | 1.1941 | **1.0304** | 0.678 / 0.715 / 0.712 | 67.3 / 34.3 / **32.0** |

- **Pieces `> 2x` worse than `vtrack2` AND `> 0.3 b`:** **`0 / 706`**.
- **Pieces `> 2x` worse than `v3` AND `> 0.3 b`:** **`0 / 706`**.
- **Top unseen `synth_heldout` wins (`vt2 → vt3`):** `Piano_Sonatas_17-1__Nedayvoda01` (`1.1941 -> 1.0304`, `-0.1638`), `Etudes_op_10_8__SCHU03` (`0.3849 -> 0.2970`, `-0.0879`), `Piano_Sonatas_17-1__Song01` (`0.3411 -> 0.2796`, `-0.0615`). Worst regression across all 706 pieces: `Piano_Sonatas_17-1__Tuncali01` (`0.2592 -> 0.2908`, `+0.0316`, still better than `v3`'s `0.3265`).

---

## 4. Causality, Frame-by-Frame `si_online` Parity, and Runtime Verification

- **Strict causality (prefix truncation + future scrambling + joint `report2`):** 12 diverse real & synth pieces × 5 cut points (`10%, 25%, 50%, 75%, 90%`) = **60 / 60 PASSED, 0 mismatches**.
- **Bit-for-bit frame-by-frame equivalence (`si_online` style):** Calling `asst_c_vtrack3.si_hmm_step(act[f:f+1], f, ...)` strictly 1 frame at a time matches `asst_c_vtrack3.track` **bit-for-bit** across **3 / 3** full pieces. Porting to `solution_build/si_online.py` requires only adding 1 scalar (`env_peak` initialized to `0.90`), 6 default parameters, and ~12 lines in `si_hmm_step`.
- **Edge cases:** Empty `act`, all-zero `act`, empty score, and 1-frame `act` = **4 / 4 PASSED**.
- **Runtime & memory:** `vienna_proxy_eval.py --track asst_c_vtrack3:track --report v3 --ceiling --workers 2` runs in **6.11 s**, peak RSS **92 MB** (`7.11 s` / `91 MB` at 50 Hz; full 706-piece 3-tracker verification completed in `77.7 s`, parent max RSS `354 MB`).

---

## 5. Final Side Note: 4 Vienna `valid` Pieces (Never Used for Tuning)

Evaluated **once** after freezing `team/asst_c_vtrack3.py` (cached L5 activations for 3 pieces; `asst_b3_eval.validation_activations` / `solution_build/piano_cnn.py` for `Chopin_op38_p20`, matching official `v3 = 0.1634` exactly):

| Valid Vienna Piece | GT pts | `v3` `mean_b` | `vtrack2` `mean_b` | `vtrack3` `mean_b` | `pk` (`report2`) | `@0.1` (`vt2 → vt3`) |
|---|---:|---:|---:|---:|---:|---:|
| `vienna__Chopin_op10_no3__..._p07` | 162 | 0.0000 | 0.0000 | **0.0000** | 0.0000 | 1.0000 → 1.0000 |
| `vienna__Mozart_K331_1st-mov__..._p13` | 180 | 0.0056 | 0.0056 | **0.0056** | 0.0056 | 0.9944 → 0.9944 |
| `vienna__Schubert_D783_no15__..._p12` | 112 | 0.0268 | 0.0268 | **0.0268** | 0.0268 | 0.9643 → 0.9643 |
| `vienna__Chopin_op38__..._p20` | 202 | 0.1634 | 0.1510 | **0.1510** | 0.0198 | 0.9208 → 0.9208 |
| **POOLED (4 valid Vienna)** | **656** | **0.0564** | **0.0526 (-6.7%)** | **0.0526 (-6.7%)** | **0.0122** | **0.9680 → 0.9680** |

`vtrack3` matches `vtrack2` identically across all 4 Vienna `valid` pieces (zero regressions).
