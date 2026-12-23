# Track A — Causal MIDI Score Follower (`ASST_D_MIDI.md`)

> Living report (updated as each step finishes). Every number names the command/log file it came from.
> Tune roles only during development: `valid` (20), `dev_A` (146), `new_even_fixed` (23 TRUSTED/REVIEW).
> Held-out roles (`dev_B` 122, `new_odd_fixed` 21): untouched until ONE frozen candidate is evaluated once.
> Benchmark `eval` fold, `SEALED/`, and `experiments/sealed2/`: NEVER touched.

## 1. Benchmark & References (Official `valid`, 20 pieces)

Source: `code/matchmaker_benchmark/results/runs/valid/*-midi/metrics.json` and `experiments/midi/runs/valid_*/metrics.json`.

| Method | Tracked | `mean_b` | `median_b` | `acc@0.05` | `acc@0.1` | `acc@0.5` | `rtf` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yoko-kanno-midi-v1` (untuned) | 20/20 | 0.0079 | 0.0000 | 0.9887 | 0.9889 | 0.9957 | 0.0006 |
| `dannenberg-midi` | 20/20 | 0.0085 | 0.0000 | 0.9858 | 0.9875 | 0.9955 | 0.0003 |
| `SLT_OLTW-midi` | 20/20 | 0.0201 | 0.0000 | 0.9770 | 0.9802 | 0.9905 | 0.0058 |
| `OTM-midi` | 20/20 | 0.0211 | 0.0000 | 0.9645 | 0.9669 | 0.9884 | 0.0035 |
| `hmm-midi` | 20/20 | 0.0231 | 0.0000 | 0.9794 | 0.9799 | 0.9895 | 0.0157 |
| `pthmm-midi` | 20/20 | 0.0236 | 0.0000 | 0.9793 | 0.9798 | 0.9894 | 0.0069 |
| `outerhmm-midi` | 20/20 | 0.0317 | 0.0000 | 0.9606 | 0.9653 | 0.9851 | 0.0166 |
| `arzt-midi` | 20/20 | 0.0367 | 0.0000 | 0.9487 | 0.9548 | 0.9827 | 0.0003 |
| `SL_OLTW-midi` | 19/20 | 0.0715 | 0.0000 | 0.9197 | 0.9206 | 0.9650 | 0.0021 |
| `dixon-midi` | 19/20 | 0.1178 | 0.0000 | 0.8730 | 0.8756 | 0.9481 | 0.0011 |
| `OPTM-midi` | 19/20 | 1.3776 | 0.0000 | 0.9414 | 0.9416 | 0.9545 | 0.0049 |
| `valid_v0_raw` (audio port) | 19/20 | 0.0221 | 0.0000 | 0.9679 | 0.9686 | 0.9874 | 0.0006 |
| `valid_v0_repv6` (+1 lead) | 0/20 | 0.4156 | 0.2500 | 0.0190 | 0.0238 | 0.8675 | 0.0010 |

Harness parity (`eval_midi.py` vs official `test_submission` on `valid_v1`): exact `20/20`, `0.00788` (from `from_asst_d.md` 12:47).

## 2. Oracle & Monotonic Floors (Tune Splits)

Source: `logs/diagnose_v2.txt` + oracle check snippet + Assistant A's `experiments/team/asst_a_floors.py` (on official valid wp/gt).

| Split | GT onsets | `coll_last` (exact-t floor) | `unmatched_t` (>1ms) | `rev_notes` (GT reversals) | `mono_L1` floor |
|---|---:|---:|---:|---:|---:|
| `valid` | 19,533 | 0.00004 | 1 | 271 (1.39%, gap 0.00554) | 0.00436 (official wp grid: 0.00448; grid floor: 0.00017) |
| `dev_A` | 248,481 | 0.00039 | 0 | 5,345 (2.15%, gap 0.00995) | 0.00713 |
| `new_even` (snap_1ms) | 18,535 | 0.00175 | 43 | 1,375 (7.42%, gap 0.10983) | 0.05347 |

*(To be updated on `new_even_fixed` and held-out splits after freezing.)*

## 3. Data Clock Bug Found & Fixed

- Old `new_even` / `new_odd` caches had ~46.3% / 47.3% of GT timestamps 1-30 us before exact mido float64 MIDI note-on times (plus `pretty_midi` 220-tpb merge rounding in `benetos2012`), causing `searchsorted(side='right')` to lag one event.
- Verified in `logs/diagnose_v2.txt`: `valid` 0/19,533 micro-lags, `dev_A` 0/248,481 micro-lags, old `new_even` 8,596/18,535 (46.38%).
- Assistant C fixed `build_midi_dev.py` and generated `cache/new_even_fixed_cache.npz` and `cache/new_odd_fixed_cache.npz` (`to_asst_d.md` 13:18, 100.00% exact0, 0 neg<=1ms).

## 4. Tune Ablations & Findings

### 4a. Early v1 / v2 sweeps (`from_asst_d.md` 12:53-12:59, `sweep_tune.py`, `sweep_v2.py`)
- `allow_sub_skip=0`: `valid` 0.00788 -> 0.00647 (-17.9%, 20/20), `dev_A` 0.03262 -> 0.01983 (-39.2%, 144/146).
- Around `sub_skip=0`: `chord_age_pen=0` (val 0.00621, devA 0.01879), `tempo_alpha=0.12` (val 0.00630, devA 0.01816), `c_extra_rep=0.10` (val 0.00614, devA 145/146 0.01986), `c_extra=0.85-1.10` (val 0.00610, newE 21/23 0.13769).

### 4b. Structural v2 sweep (`logs/sweep_struct_v2.txt`, `new_even` via `snap_1ms`)
- Base (`sub_skip=0`): `val 20/20 0.00647 | devA 144/146 0.01983 (a1=0.9783) | newE 20/23 0.13981 | j=0`
- Recent-pitch trill/tremolo absorption:
  - `rec_win=0.30, c_rec=0.15`: `val 20/20 0.00625 | devA 145/146 0.01569 (-20.9%, a1=0.9780) | newE 20/23 0.14176`
  - `rec_win=0.45, c_rec=0.15`: `val 20/20 0.00625 | devA 145/146 0.01631 | newE 20/23 0.14223`
  - `rec_win=0.45, c_rec=0.05`: `val 20/20 0.00631 | devA 145/146 0.01653 | newE 20/23 0.14264`
  - `rec_win=0.45, c_rec=0.15, rsk=0.5`: `val 0.00651 | devA 145/146 0.01799 | newE 20/23 0.14417`
  - `rec_win=0.45, c_rec=0.15, rsk=1.5`: `val 0.00662 | devA 144/146 0.01927 | newE 19/23 0.14619`
  - `rec_win=0.45, c_rec=0.15, nonchord`: `val 0.00660 | devA 145/146 0.01776 | newE 20/23 0.14119`
  - `rec_alt=1, win=0.35, cnt=0.8, c=.1`: `val 20/20 0.00635 | devA 145/146 0.01563 | newE 20/23 0.14146`
  - `rec_alt=1, win=0.45, cnt=1.0, c=.1`: `val 20/20 0.00615 | devA 145/146 0.01580 | newE 20/23 0.14161`
  - `rec_alt=1, win=0.45, rsk=1.0`: `val 0.00626 | devA 144/146 0.01712 | newE 20/23 0.14394`
- Score-neighbor trill (`trill_nbr=2.5/4.0`): NO GAIN (devA 143/146 0.02584 / 0.02567).
- Beat-span skip penalty (`skip_beat_pen=0.15/0.40/0.80`): mild help at 0.40 (`val 0.00631, devA 144/146 0.01811, newE 0.14226`).
- `fast_cap_beat_add=1.0/2.5`: minor devA (`0.01906`/`0.01941`), neutral val/newE.
- `v_dir_adapt=1`: minor devA (`0.01914`), neutral/worse val (`0.00651`/`0.00666`).
- Forward `logsumexp`: `beta=2.0` (`val 0.00647, devA 143/146 0.01950 a1=0.9789, newE 21/23 0.13986`); `beta=1.0/0.7` lost more devA pieces (`143/146`, `140/146`).
- Posterior median (`report_mode=1`): NO GAIN (`beta=1.0` worse on val/devA; `beta=2.0` neutral).

### 4c. Lost-Piece Root-Cause Diagnosis (`logs/diagnose_v2.txt`, `logs/inspect_hard_cases.txt`)
All lost pieces on `dev_A` (1/146 with rec) and `new_even` (3/23) are **Beethoven Piano Sonata Op. 31 No. 2 "Tempest" 1st mov (`17-1`)**:
- `dev_A` `Richardson02M`: worst window `[132.5, 162.5]s`, `max_dev=0.6667b` (`zero=61, neg_067=50, neg_1=4, pos=0`). Root causes observed at `t=152.326..155.204`:
  1. Coming out of the Largo recitative (`dt=8.8s`), stale slow `v_est` hit `fast_cap=2.5` even on `n_sk=0` (single-step exact pitch match `k=696->697`), freezing the tracker since `match_gain + c_extra = 1.65 < 2.5`.
  2. In the alternating `[54,57] / [61]` triplet tremolo, skipping 1 beat caused fresh melody/bass pitches (`p=73, 72, 33, 37, 42, 70`) to be discarded (`c_extra=0.65`) rather than jumping 1-2 repeated tremolo events (`skip_base + 2*skip_note = 1.40`).
- `new_even` `Giesbrecht02`: `max_dev=0.6667b` (`zero=30, neg=37, pos=1`), same `-0.667` tremolo slip pattern.
- `new_even` `Rizikov02` & `Lee02`: `chopin_cleaned` GT contains large non-monotone jumps in the Largo recitative (e.g. `Rizikov02`: `373.0 @ 159.4s -> 395.0 @ 168.9s -> 390.0 @ 177.8s -> 398.0 @ 186.3s` with only 7 GT onsets in 30s).
- `new_even` `ChowK03` (`Beethoven 29-2`): `mean_b=0.484`, `mono_L1=0.219`; trace at `t=41.39..42.87` shows tracker matches exact score events while `chopin_cleaned` GT jumps between repeated measures (`138 -> 146 -> 147 -> 139 -> 147 -> 149 -> 143.333`).
- `valid`: #1 worst `CaoJ03M` (86.5 / 120.1 = **72.0%** of all error on `valid`) and #2 `Lisiecki13M` (12.5 / 120.1 = **10.4%**); driven by out-of-order/delayed voice notes (e.g. `CaoJ03M` `p=58` at `t=3.115` labeled `3.500` after `p=61` at `3.091` labeled `3.833`).

### 4d. `si_midi_v3.py` Principled Structural Ablation (`logs/sweep_v3.txt`, `new_even_fixed`)
| Config | `valid` (20) | `dev_A` (146) | `acc@0.1` (`dev_A`) | `new_even_fixed` (23) | Lost (`dev_A` / `new_even`) |
|---|---:|---:|---:|---:|---|
| Base (`sub_skip=0`) | 20/20 `0.00647` | 144/146 `0.01983` | 0.9783 | 20/23 `0.13914` | Teo06M, Richardson02M / Giesbrecht02, Lee02, Rizikov02 |
| `fast_cap_0=1.5` | 20/20 `0.00637` | 144/146 `0.01964` | 0.9790 | 20/23 `0.13658` | Teo06M, Richardson02M / 3 |
| `pause_reset_dt=2.0` | 20/20 `0.00647` | 144/146 `0.02071` | 0.9787 | 21/23 `0.13711` | Teo06M, Richardson02M / Lee02, Rizikov02 |
| `fresh_win=1.0, c_extra_fresh=1.2` | 20/20 `0.00627` | 145/146 `0.01663` | 0.9806 | 21/23 `0.13633` | Richardson02M / Lee02, Rizikov02 |
| `fresh_win=1.5, c_extra_fresh=1.5` | 20/20 `0.00641` | **146/146** `0.01766` | 0.9803 | 21/23 `0.13503` | **none** / Lee02, Rizikov02 |
| `fresh_win=1.5, c_extra_fresh=2.2` | 20/20 `0.00649` | **146/146** `0.01666` | **0.9806** | 21/23 `0.13217` | **none** / Lee02, Rizikov02 |
| `fresh_win=1.5, match_bonus=1.0` | 20/20 `0.00645` | **146/146** `0.01734` | 0.9805 | 21/23 `0.13457` | **none** / Lee02, Rizikov02 |
| `skip_rec=0.5, ns=0.3, bs=1.0` | 20/20 `0.00636` | 145/146 `0.02078` | 0.9794 | 21/23 `0.13662` | Teo06M / Lee02, Rizikov02 |
| `ost_lb=2, ns=0.3, bs=1.0` | 20/20 `0.00653` | 145/146 `0.02263` | 0.9787 | 21/23 `0.13705` | Teo06M / Lee02, Rizikov02 |
| `rec_win=0.30, c_extra_rec=0.15` | 20/20 `0.00625` | 145/146 `0.01569` | 0.9780 | 20/23 `0.14109` | Richardson02M / 3 |
| `c_extra_rep=0.10` | 20/20 `0.00614` | 145/146 `0.01986` | 0.9777 | 20/23 `0.14167` | Richardson02M / 3 |
| `chord_age_pen=0.0` | 20/20 `0.00621` | 144/146 `0.01879` | 0.9783 | 20/23 `0.13961` | 2 / 3 |
| `tempo_alpha=0.12` | 20/20 `0.00630` | 144/146 `0.01816` | 0.9785 | 20/23 `0.14010` | 2 / 3 |

### 4e. Combination & Interaction Sweep (`logs/sweep_combo_v3.txt`)
25/26 `fresh+rec` combinations achieved **20/20 `valid`**, **146/146 `dev_A`**, and **21/23 `new_even_fixed`** (wide, flat plateau). Key rows:
- `C: fresh(1.5,2.2)+rec(0.30,0.15)`: `val 20/20 0.00624 | devA 146/146 0.01372 (a1=0.9799) | newE 21/23 0.13378`
- `E1: C+age0+ta.12`: `val 20/20 0.00604 (a1=0.9894) | devA 146/146 0.01384 | newE 21/23 0.13453`
- **`E2: E1+skrec(0.5,ns=0.3)`**: `val 20/20 0.00604 (a1=0.9897) | devA 146/146 0.01334 (a1=0.9804) | newE 21/23 0.13335`
- **`E6: E1+fc0=1.5+rep.15+skrec(0.5,ns=0.5)`**: `val 20/20 0.00594 (a1=0.9899) | devA 146/146 0.01399 (a1=0.9803) | newE 21/23 0.13362`
- `E8: D3+age0+ta.12+pr2.0+fc0=1.5`: NO GAIN (`devA 145/146 0.01715`, lost `Mizumoto02M` — `pause_reset_dt=2.0` hurt Ballade 4).

### 4f. Proof of `chopin_cleaned` GT Auto-Alignment Artifacts (`new_even_fixed`)
Checked exact `midi_p` in `score(gt_b)` (100% pitch match because `chopin_cleaned` matched notes to score pitches), yet:
- `Rizikov02` (`17-1` Largo recitative): `t=159.448 p=74 -> 373.0`, `t=168.921 p=54 -> 395.0` (actually rolled diminished-7th arpeggio into `378.0`), `t=177.791 p=78 -> 390.0` (-5b jump), `t=186.318 p=37 -> 398.0` (+8b jump); 27 jumps < -1b, 16 > +4b.
- `Lee02` (`17-1` Largo recitative): `t=156.600 p=78 -> 382.0`, then rolled arpeggio `p=37,42,54,61 -> 398,399,395,395.333`, then `t=165.141 p=70 -> 387.0`; 54 jumps < -1b, 10 > +4b.
- `Giesbrecht02` (`17-1`): genuinely skipped 1 tremolo cycle between `395.667` and `396.667` (`p=33` at `153.173`, `p=37` at `153.377`, `p=42` at `153.746`); RESCUED by `fresh`, `pause_reset_dt=2.0`, and `skip_rec`.
- `ChowK03` (`29-2`): 46 jumps < -1b, 10 > +4b across repeated measures (`138 -> 146 -> 147 -> 139 -> 147 -> 149 -> 143.333`).

### 4g. Assistant C 240-Trial MIDI Stress Suite (`logs/eval_stress_v3.txt`, TUNE-only)
20 base pieces (8 `valid` + 12 `dev_A`), 12 conditions (240 trials total; 220 perturbed).

| Config | `clean` | `skip_2s` | `skip_4s` | `skip_6s` | `repeat_4_8s` | `wrong_5%` | `drop_5%` | `ins_5%` | `trill` | `0.8x` | `1.25x` | `pause` | Perturbed Tracked / Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`sub_skip=0`) | 20/20 `0.0262` | 20/20 `0.0706` | 20/20 `0.1720` (5j) | 20/20 `0.2864` (10j) | 20/20 `0.2241` (5j) | 19/20 `0.0459` | 19/20 `0.0322` | 20/20 `0.0288` | 20/20 `0.0270` | 19/20 `0.0310` | 20/20 `0.0273` | 20/20 `0.0262` | 217/220 `0.08822` |
| `A: fresh(1.5,2.2)` | 20/20 `0.0235` | 20/20 `0.0499` | 20/20 `0.1310` (1j) | 20/20 `0.2565` (7j) | 20/20 `0.2394` (5j) | 20/20 `0.0460` | 20/20 `0.0293` | 20/20 `0.0270` | 20/20 `0.0259` | 20/20 `0.0244` | 20/20 `0.0257` | 20/20 `0.0235` | **220/220** `0.07994` |
| `B: rec(0.30,0.15)` | 20/20 `0.0165` | 20/20 `0.0644` | 20/20 `0.1712` (7j) | 20/20 `0.2871` (10j) | 20/20 `0.2342` (6j) | 20/20 `0.0364` | 20/20 `0.0205` | 20/20 `0.0184` | 20/20 `0.0169` | 20/20 `0.0168` | 20/20 `0.0169` | 20/20 `0.0165` | **220/220** `0.08166` |
| **`E2`** | 20/20 **`0.0147`** | 20/20 **`0.0400`** | 20/20 **`0.1192`** (1j) | 20/20 **`0.2429`** (7j) | 20/20 `0.2490` (6j) | 20/20 **`0.0357`** | 20/20 **`0.0182`** | 20/20 **`0.0173`** | 20/20 **`0.0152`** | 20/20 **`0.0148`** | 20/20 `0.0157` | 20/20 **`0.0147`** | **220/220 `0.07128`** (-19.2%) |
| `E6` | 20/20 `0.0152` | 20/20 `0.0424` | 20/20 `0.1252` (1j) | 20/20 `0.2483` (7j) | 20/20 `0.2478` (6j) | 20/20 `0.0358` | 20/20 `0.0187` | 20/20 `0.0178` | 20/20 `0.0157` | 20/20 `0.0152` | 20/20 **`0.0155`** | 20/20 `0.0152` | **220/220** `0.07263` |

`E2` achieves **240/240** tracked across all conditions (vs `237/240` base; base lost `Jin05M` on `wrong_pitch_5pct`, `drop_5pct`, and `tempo_08x`).

### 4h. Error Decomposition & Tracking Margin of `E2` (`logs/decomp_v3.txt`)
- Tracking margin: `valid` **20/20** even at `@0.05b` and `@0.03b`; `dev_A` **146/146** even at `@0.05b` and `@0.03b`; `new_even_fixed` **21/23** even at `@0.05b` and `@0.03b`.
- `valid` (`mean_b = 0.00604`, `sum_ae = 118.1`, `mono_L1 = 0.00436`, gap `0.00169`):
  - `gt_reversal` 50.0 (42.4%), `trill_rep_ctx` 26.3 (22.2%), `lost_segment` 23.7 (20.0%), `wrong_id_large` 11.0 (9.3%, 9 onsets), `wrong_id_small` 5.2 (4.4%, 19 onsets), `start_of_piece` 1.0 (0.8%), `extra_unmatched` 0.5 (0.4%), `collision_floor` 0.4 (0.3%).
  - `CaoJ03M` accounts for 85.7/118.1 (72.6%) and `Lisiecki13M` 12.0/118.1 (10.2%).
- `dev_A` (`mean_b = 0.01334`, `sum_ae = 3315.8`, `mono_L1 = 0.00713`, gap `0.00621`):
  - `trill_rep_ctx` 1200.0 (36.2%), `gt_reversal` 727.0 (21.9%), `lost_segment` 653.3 (19.7%), `wrong_id_large` 526.4 (15.9%), `wrong_id_small` 147.8 (4.5%), `collision_floor` 51.3 (1.5%), `start_of_piece` 10.0 (0.3%), `extra_unmatched` 0.0 (0.0%).
  - Top pieces: `Ballades_4__Mizumoto02M` 143.6 (RH/LH 1-beat polyrhythmic hand asynchrony; GT alternates back and forth), `Etudes_5__Park03M` 108.2 (rapid chromatic double-note pattern), `17-1__Richardson02M` 93.7 (tremolo slip), `Impromptu_op.90_D.899_1__Teo06M` 86.3 (RH/LH 1-beat asynchrony).
- `new_even_fixed` (`mean_b = 0.13335`, `sum_ae = 2471.7`, `mono_L1 = 0.05347`, gap `0.07988`):
  - `lost_segment` 1785.8 (72.3%), `gt_reversal` 242.0 (9.8%), `trill_rep_ctx` 225.5 (9.1%), `wrong_id_large` 187.9 (7.6%), `collision_floor` 20.5 (0.8%), `wrong_id_small` 6.8 (0.3%), `start_of_piece` 3.2 (0.1%).
  - Top 3 pieces are `17-1` (`Rizikov02` 749.8, `Lee02` 567.8, `Giesbrecht02` 346.2) + `29-2` (`ChowK03` 384.3) = 82.9% of all error.

## 5. Frozen Candidate (`yoko-kanno-midi-v2`, E2) & Verification

- Folder: `experiments/midi/yoko-kanno-midi-v2/` (self-contained, imports only from its own directory, `chmod -R a-w`).
- Files & SHA-256 (`experiments/midi/yoko-kanno-midi-v2.sha256`):
  - `metadata.yaml`: `96bdebfb153d544fc52df834a3f7f65f9580e8352032b0a9ae28a0574f5890da`
  - `requirements.txt`: `29ca05478e04de721812942acde97ee17e03dbf90f2b3076da87bc7d4e8574e4`
  - `si_midi_online.py`: `44899aa74c58bda30d57e40783afadcac2af9a90d74cfdc1148e42bbd8d7502d`
  - `solution.py`: `842ae2780650653630cf89935c06bb95248285c786ddfcb8e6eb3551c5c46768`
- Baked-in E2 overrides over `si_midi` v1 defaults: `allow_sub_skip=0`, `fresh_win=1.5`, `c_extra_fresh=2.2`, `recent_rep_win=0.30`, `c_extra_rec=0.15`, `chord_age_pen=0.0`, `tempo_alpha=0.12`, `skip_rec_win=0.5`, `skip_rec_note_scale=0.3`.
- Checks: no parent-module leak (`si_midi` not imported), bit-exact parity vs `si_midi_v3` E2 (5/5 `dev_A` sample pieces), strict 1-event-at-a-time causality parity, zero AI tokens, `validate_submission.py --smoke` PASS (1/1, zero review flags, `median_b=0.00b`, `max_dev=0.000b`).
- Note on partial refinement sweep (`logs/sweep_e2_refine.txt`, stopped when instructed to freeze): all 8 completed neighbor configs around E2 stayed within `val 0.00597–0.00620 (20/20)`, `devA 0.01317–0.01363 (146/146)`, `newE_fixed 0.13203–0.13362 (21/23)` — confirming a wide, flat plateau.

## 6. One-Shot Held-Out Evaluation (`logs/heldout_e2.txt`, `logs/heldout_e2.json`)

Evaluated ONCE using untouched `si_midi.py` (`v1`) vs frozen read-only `yoko-kanno-midi-v2/si_midi_online.py` (`E2`). Bootstrap: 10,000 resamples, seed=42, gain = `mean_b(v1) - mean_b(E2)` (positive = E2 better).

| Split | Clock lag | Model | Tracked | `mean_b` | `acc@0.05` | `acc@0.1` | `acc@0.5` | Jumps | `rtf` | Per-rec 95% CI (`v1 - E2`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dev_B` (122) | 0/160,887 | `v1` | 122/122 | 0.00788 | 0.9919 | 0.9920 | 0.9959 | 0 | 0.00008 | — |
| `dev_B` (122) | 0/160,887 | **`E2`** | **122/122** | **0.00689** | 0.9917 | 0.9919 | **0.9964** | 0 | 0.00011 | **`+0.00099 [+0.00036, +0.00179]` (+12.6%)** |
| `new_odd_fixed` (21) | 14/22,909 | `v1` | 21/21 | 0.06633 | 0.9532 | 0.9536 | 0.9725 | 1 | 0.00006 | — |
| `new_odd_fixed` (21) | 14/22,909 | **`E2`** | **21/21** | **0.06448** | **0.9541** | **0.9548** | **0.9743** | 1 | 0.00008 | **`+0.00185 [+0.00087, +0.00321]` (+2.8%)** |

Additional bootstrap diagnostics (`logs/heldout_e2.txt`):
- `dev_B`: rec-avg gain `+0.00079 [+0.00034, +0.00133]`; comp-clustered gain `+0.00099 [+0.00029, +0.00174]`; `acc@0.1` (`E2 - v1`) `-0.00009 [-0.00061, +0.00045]`.
- `new_odd_fixed`: rec-avg gain `+0.00327 [+0.00115, +0.00626]`; comp-clustered gain `+0.00185 [+0.00057, +0.00377]`; `acc@0.1` (`E2 - v1`) **`+0.00118 [+0.00015, +0.00240]`**.
- Note: `new_odd_fixed` had 14/22,909 (0.06%) GT timestamps within `(0, 1 ms]` before a MIDI note-on (distinct from the fixed 47.3% float32 lag).

