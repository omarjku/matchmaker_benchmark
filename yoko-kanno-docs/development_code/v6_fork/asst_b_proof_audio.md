# Track C · Audio v6 proof and reporter experiment

**A new reporter improves both held-out point estimates with no tracking losses. The MAX stop rule remains open.** Mean absolute beat error drops 19.4% on B and 3.3% on odd. Both paired recording intervals exclude zero. With composition clustering, only B clears zero. Assistant A should independently verify the frozen candidate before promotion. Submission files are unchanged.

## Held-out results

Each interval is a 95% percentile bootstrap over complete recordings, paired across methods, 10,000 draws per split, NumPy seed 42. Each draw pools absolute error and hits over all sampled notes. Accuracy counts error ≤0.1 beat. Every row tracks every eligible recording, with a degenerate bootstrap interval [100%, 100%] on this sample.

| Split | Tracker + reporter | MAE [95% CI] | Accuracy [95% CI] | Worst 30 s median |
|---|---|---|---|---:|
| B | v6 + v6 | .028824 [.022691, .035365] | .932530 [.920536, .944041] | .250 |
| B | GT + v6 | .062271 [.051816, .072937] | .811601 [.791094, .832797] | .500 |
| B | GT + fitted | .023618 [.019083, .028228] | .930659 [.918074, .942903] | .147 |
| B | v6 + fitted audio | **.023231** [.018553, .028009] | **.947472** [.938444, .956243] | .147 |
| odd | v6 + v6 | .080338 [.029752, .140198] | .900626 [.866472, .940228] | .083 |
| odd | GT + v6 | .110778 [.042913, .191136] | .826853 [.773260, .896021] | .500 |
| odd | GT + fitted | .091422 [.034483, .158700] | .877002 [.835789, .925229] | .500 |
| odd | v6 + fitted audio | **.077700** [.027859, .136449] | **.909790** [.874597, .949060] | .000 |

| Paired difference | B [95% CI] | odd [95% CI] |
|---|---|---|
| Tracking, v6 − GT/v6 | −.033446 [−.038626, −.028236] | −.030440 [−.053309, −.010064] |
| Reporting, GT/v6 − GT/fitted | +.038653 [.031676, .045791] | +.019357 [.006337, .033728] |
| v6 − GT/fitted | +.005206 [.002533, .008249] | −.011083 [−.019806, −.002841] |
| **v6 − fitted audio** | **+.005593 [.003662, .007932]** | **+.002638 [.000418, .004879]** |
| Fitted audio − GT/fitted | −.000387 [−.002192, .001614] | −.013721 [−.024056, −.004386] |
| Accuracy gain, percentage points | +1.494 [1.129, 1.922] | +.916 [.327, 1.524] |

B improves/ties/regresses on 83/18/21 recordings, odd on 15/9/7. Resampling whole composition groups using split keys gives gain intervals **[.002374, .009768]** on B (34 groups) and **[−.000093, .005148]** on odd (16 groups). These account for shared scores. Cross-corpus repertoire can overlap.

## Protocol

- Audited before loading audio or GT. Team split code in `asst_b3_eval.folds`, label offsets from `label_offsets.json` applied once. TRUSTED/REVIEW only. A has 146 recordings and 248,481 labels. B has 122 and 160,887. Odd has 31 and 23,789 after dropping BAD `jiang2023__OverTheWaves-08`. All 153 held-out rows are TRUSTED. No valid data needed. No eval or sealed run.
- Cached L5 onset vectors, score events, exact `si_online.track` and `Report2Online(w_geom=.65, geom_tau=2.5)` from `code/matchmaker_benchmark/submissions/yoko-kanno-audio-v6`. Same 50 Hz clock as Assistant A’s dev verification. Report at frame f/50 + .120 s using information through frame f. Lookahead is included once. Last report at or before each corrected GT onset, initial score beat before the first report per fastpred, including one negative corrected B time. This is a dev replay in score beat units, without benchmark compound-meter division. Audio fails for a median >1 in any onset-anchored forward 30 s window through the first reaching the final onset. Division by meter factors ≥1 cannot create losses here.
- GT tracker emits the last GT event at or before f/50, including jumps back, highest beat for exact time ties, −1 before onset. Match nearest score onset, zero labels farther than .0001 beat. The reporter sees only that frame history and score. This intervention changes event timing as well as identity. V6 always projects at least one step after a match. Its calibration can benefit from CNN anticipation, and the latest GT note can be an out-of-order chord or anomalous label. A negative tracking gap does **not** show superhuman tracking. GT + fitted is an empirical comparator, never a guaranteed lower bound.

## Attack and verification

The largest positive gap is reporting. Estimate how many score events to advance, conditional on being queried at an onset. Four histogram gradient boosted classifiers estimate whether the step exceeds 0, 1, 2, 3. Count thresholds passed, keeping larger v6 advances when all four pass. Features use age, v6 projection, score intervals and chord sizes, past event deltas and speeds over 1–16 transitions, and implied arrival times. No future performance, GT tempo, actual query time within a frame, or distance to the next played note is supplied. GT times select training targets and scoring rows only. The audio version fits on actual A paths and adds CNN activation strength for nearby chords over trailing frame offsets 0, 1–2 and 3–6. The tracker stays fixed.

A-only selection holds out every fourth sorted composition (55 recordings), tests probability cutoffs .40 to .60 by .05 and refits on all A. GT/v6 .097773 → .040025 at .40, real v6 .047846 → .040434 at .50. One frozen pass per candidate per held-out split. Subsequent diagnostics use saved predictions.

- `asst_b_audio_online.py` and `asst_b_audio_online.npz` implement the frozen real-audio reporter using NumPy and Numba. With v6 on the import path construct `AudioReporter(on, pitches, offsets)`, call `push(int(k), features)` for every non-None activation including pre-lock frames, and read `position()` each frame. It initializes to the first score beat. Preserve the v6 tracker state. This candidate implements the scored beat only.
- Streaming output exactly matched batched predictions on 78,097/78,097 frames of five A recordings. Reporter-only RTF .00258–.00316 including the v6 projection. Full raw-audio runtime and official validation remain unverified.
- Replay driver `asst_b_audio_sweep.py` uses .venv-bench (scikit-learn 1.10.0 for fitting). Modes in order were `prepare`, `fit`, `proof`, `attack`, `test`, `export`, `diagnose`, `sensitivity`. One process, inherited nice 15, one numerical thread, in-process 2.5 GB RSS watchdog. Sandbox denied checking the separate system guard. Local cache `<scratch>/cpa-audio` contains saved predictions. Use diagnose and sensitivity for cached analysis. Do not rerun held-out selection. Exported weights SHA-256 `d41a2d49a1a623a8b0745517c254a4c8e59e3c6fee79892b7de76dff986121e9`.

## Residuals and decision

For a fixed 50 Hz output grid, even a clairvoyant prediction must share one value across all annotations in each frame. Summing deviations from each frame’s median gives a hard MAE floor of **.001396 B, .014750 odd**. This explains only part of the residual. The indistinguishability argument in LAG_BOUND applies over min(D,L) until the delayed performance also plays the note, assuming no intervening changes. It provides no positive interval for D=0 and does not by itself bound mean error sampled only at played onsets. No causal saturation claim follows.

All 153 track. Errors ≥1 beat decline from 1,039 to 962 on B and 556 to 554 on odd. At 95.79 s in Arciglione13M the tracker is at 500 while delayed GT is 503, reporting 500.5 against 504. By contrast SINKEV11 at 464.97 s has labels 1325 → 1312 → 1325.5 within 95 ms, and KaiRuiR04 at 116.63 s has 184 → 192 → 184.5 within 152 ms. Such reversals warrant review. They do not prove corruption.

The following mutually exclusive signatures are assigned in order at each annotation. They describe the v6 tracker state shared by both real reporters. Values are sums of absolute beat errors, before → after.

| Code | Signature | B | odd |
|---|---|---:|---:|
| C | Same output frame has labels spanning >.1 beat | 246.77 → 243.57 | 434.66 → 434.15 |
| X | Label lies >.1 beat outside both immediate neighbors | 500.69 → 494.27 | 858.39 → 849.41 |
| L | Tracker behind last available GT event | 778.39 → 683.05 | 119.39 → 113.67 |
| A | Tracker ahead of last available GT event | 964.63 → 852.81 | 255.73 → 228.70 |
| H | Match agrees, target same or earlier | 4.00 → 3.92 | 17.75 → 17.31 |
| M | Match agrees, target ≥2 events ahead | 1319.74 → 772.04 | 125.77 → 96.91 |
| S | Match agrees, target one event ahead | 823.21 → 687.92 | 99.47 → 108.25 |

M accounts for 547.70 of 899.85 beats saved on B. C and X together account for 67.7% of odd baseline error. Keeping all pieces but excluding C and X annotations as a sensitivity check still gives gains of .005609 [.003656, .007996] and .002408 [.000586, .004138]. No labels were removed from the primary comparison.

**Stop rule fails.** V6 tracking and reporting intervals exclude zero, the delay bound leaves unexplained error, and the new gain resets the five-idea plateau. The two fitted rows use different evidence and fits, so their difference cannot certify closure under a shared reporter. No lost pieces need repair on these splits.

## Per-recording audit

Ordered by total v6 absolute error. Four error columns are MAEs. Slashes compare v6 with fitted audio. Main gives the largest contributor to total error, peak time identifies the first worst v6 onset, and ≥1 counts large errors. A dash means no error.

### B

| Recording | Audit | N | v6 | GT/v6 | GT/fit | Audio/fit | Worst 30 s v6/fit | Peak v6/fit | ≥1 v6/fit | Main v6/fit | Peak v6 time and class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `asap__Scherzos_39__Arciglione13M` | TRUSTED | 2112 | 0.15388 | 0.22917 | 0.08724 | 0.09742 | 0.25/0.0 | 3.5/3.5 | 83/70 | M/L | 95.79 s L |
| `asap__Scherzos_39__Bult-ItoS05M` | TRUSTED | 2114 | 0.11353 | 0.20494 | 0.06067 | 0.05617 | 0.0/0.0 | 3.0/2.5 | 41/32 | M/M | 10.17 s M |
| `asap__Ballades_1__Mo07M` | TRUSTED | 2514 | 0.08380 | 0.14181 | 0.07322 | 0.06506 | 0.147/0.0 | 3.0/2.5 | 50/48 | M/M | 501.33 s L |
| `asap__Ballades_1__Sladek04M` | TRUSTED | 2521 | 0.07592 | 0.14581 | 0.06559 | 0.06195 | 0.0/0.0 | 2.0/4.38 | 51/43 | M/M | 289.47 s C |
| `asap__Ballades_1__BuiJL04M` | TRUSTED | 2521 | 0.06861 | 0.13906 | 0.06453 | 0.05329 | 0.147/0.0 | 3.0/3.0 | 29/28 | M/M | 143.83 s X |
| `asap__Ballades_1__JIA06M` | TRUSTED | 2510 | 0.06791 | 0.13263 | 0.06463 | 0.05773 | 0.148/0.147 | 2.0/4.38 | 41/38 | M/S | 154.37 s L |
| `asap__Ballades_1__Zhou06M` | TRUSTED | 2483 | 0.06587 | 0.12588 | 0.05134 | 0.05341 | 0.0/0.0 | 4.54/4.21 | 33/29 | S/S | 485.73 s L |
| `asap__Ballades_1__Richardson13M` | TRUSTED | 2504 | 0.06279 | 0.12549 | 0.05078 | 0.04772 | 0.0/0.0 | 2.5/2.5 | 41/37 | M/M | 301.64 s L |
| `asap__Ballades_1__KimSuyeon04M` | TRUSTED | 2494 | 0.06153 | 0.15516 | 0.06037 | 0.04471 | 0.0/0.0 | 2.0/2.0 | 26/26 | M/S | 348.92 s X |
| `asap__Piano_Sonatas_4-1__Chon03M` | TRUSTED | 2111 | 0.07126 | 0.13125 | 0.04463 | 0.06415 | 0.0/0.0 | 3.0/3.0 | 97/88 | A/A | 141.77 s A |
| `asap__Piano_Sonatas_4-1__SirajA02M` | TRUSTED | 2122 | 0.06799 | 0.10758 | 0.04992 | 0.05884 | 0.0/0.0 | 3.0/3.0 | 83/73 | A/A | 285.58 s X |
| `asap__Piano_Sonatas_4-1__LeeE02M` | TRUSTED | 2126 | 0.06666 | 0.09512 | 0.04136 | 0.06441 | 0.0/0.0 | 4.0/4.0 | 85/86 | L/L | 285.67 s X |
| `asap__Piano_Sonatas_26-1__HuNY02M` | TRUSTED | 1697 | 0.07942 | 0.13388 | 0.05056 | 0.06209 | 0.0/0.0 | 4.0/4.0 | 28/28 | M/A | 113.09 s L |
| `asap__Piano_Sonatas_32-1__Jussow06M` | TRUSTED | 2642 | 0.04710 | 0.05948 | 0.01830 | 0.04606 | 0.0/0.0 | 4.17/5.0 | 26/26 | L/L | 234.41 s L |
| `asap__Piano_Sonatas_26-1__Sham03M` | TRUSTED | 1690 | 0.06501 | 0.11207 | 0.03308 | 0.05371 | 0.0/0.0 | 4.5/4.5 | 30/24 | A/A | 126.29 s A |
| `asap__Images_Book_1_1_Reflets_dans_lEau__Kleisen11M` | TRUSTED | 1209 | 0.08759 | 0.09809 | 0.07624 | 0.07833 | 0.125/0.082 | 5.0/5.0 | 19/20 | L/L | 281.20 s L |
| `asap__Piano_Sonatas_4-1__LiA04M` | TRUSTED | 2128 | 0.04508 | 0.11949 | 0.02608 | 0.03383 | 0.0/0.0 | 3.0/3.0 | 62/43 | A/A | 274.65 s A |
| `asap__Impromptu_op.90_D.899_3__Woo10M` | TRUSTED | 2010 | 0.04298 | 0.05297 | 0.04448 | 0.03780 | 0.0/0.0 | 2.0/2.0 | 4/3 | S/S | 84.06 s X |
| `asap__Piano_Sonatas_26-1__Zhdanov05M` | TRUSTED | 1691 | 0.05108 | 0.10028 | 0.02975 | 0.04901 | 0.0/0.0 | 4.0/4.0 | 26/27 | A/A | 111.81 s A |
| `asap__Piano_Sonatas_26-1__Kim02M` | TRUSTED | 1363 | 0.05970 | 0.13123 | 0.03402 | 0.05053 | 0.0/0.0 | 4.0/4.5 | 18/18 | A/A | 108.82 s A |
| `asap__Images_Book_1_1_Reflets_dans_lEau__ParkJH13M` | TRUSTED | 1252 | 0.05219 | 0.07325 | 0.05102 | 0.04702 | 0.0/0.0 | 4.0/4.0 | 8/9 | M/M | 297.28 s M |
| `asap__Impromptu_op.90_D.899_3__Mizumoto07M` | TRUSTED | 2002 | 0.03212 | 0.05650 | 0.04079 | 0.02919 | 0.0/0.0 | 1.17/1.17 | 2/2 | S/S | 9.18 s X |
| `asap__Piano_Sonatas_32-1__HouY04M` | TRUSTED | 2651 | 0.02335 | 0.05851 | 0.01702 | 0.01670 | 0.0/0.0 | 2.0/1.88 | 9/6 | A/A | 512.23 s A |
| `asap__Piano_Sonatas_32-1__DupreeF03M` | TRUSTED | 2645 | 0.02042 | 0.05534 | 0.01089 | 0.01653 | 0.125/0.125 | 2.5/2.5 | 8/8 | L/L | 110.23 s L |
| `asap__Piano_Sonatas_28-1__KyykhynenT06M` | TRUSTED | 463 | 0.10799 | 0.11015 | 0.11015 | 0.11015 | 0.0/0.0 | 6.0/6.0 | 19/20 | X/X | 185.12 s X |
| `asap__Impromptu_op.90_D.899_3__ZhaoK10M` | TRUSTED | 2036 | 0.02344 | 0.04000 | 0.02605 | 0.02295 | 0.0/0.0 | 1.5/1.5 | 2/2 | X/X | 32.05 s X |
| `asap__Etudes_op_25_10__Guo02M` | TRUSTED | 963 | 0.04803 | 0.07433 | 0.05097 | 0.04569 | 0.0/0.0 | 2.0/2.0 | 8/8 | X/X | 16.62 s X |
| `asap__Impromptu_op.90_D.899_3__Hou06M` | TRUSTED | 2042 | 0.02148 | 0.04306 | 0.03582 | 0.02009 | 0.0/0.0 | 2.0/2.0 | 2/2 | S/S | 91.15 s X |
| `asap__Etudes_op_10_1__YeF03M` | TRUSTED | 1238 | 0.03453 | 0.11410 | 0.02504 | 0.02827 | 0.0/0.0 | 0.5/0.5 | 0/0 | M/S | 22.31 s M |
| `asap__Impromptu_op.90_D.899_3__LEE_K04M` | TRUSTED | 2049 | 0.02036 | 0.03576 | 0.02688 | 0.01969 | 0.0/0.0 | 1.0/1.0 | 1/1 | S/S | 214.80 s L |
| `asap__Impromptu_op.90_D.899_3__ZhangW07M` | TRUSTED | 2053 | 0.01984 | 0.04874 | 0.04112 | 0.01856 | 0.0/0.0 | 1.0/1.0 | 1/1 | S/S | 287.89 s X |
| `asap__Etudes_op_10_5__LiC02M` | TRUSTED | 971 | 0.03948 | 0.07913 | 0.02497 | 0.02884 | 0.0/0.0 | 0.5/0.5 | 0/0 | M/A | 35.51 s A |
| `asap__Piano_Sonatas_7-1__Wang02M` | TRUSTED | 1974 | 0.01845 | 0.05015 | 0.00996 | 0.01380 | 0.0/0.0 | 1.75/1.75 | 5/5 | M/X | 42.75 s X |
| `asap__Piano_Sonatas_28-1__WangY04M` | TRUSTED | 452 | 0.07965 | 0.05973 | 0.05973 | 0.07965 | 0.0/0.0 | 3.0/3.0 | 17/18 | X/X | 184.13 s C |
| `asap__Etudes_op_10_1__ChenW03M` | TRUSTED | 1237 | 0.02829 | 0.10550 | 0.02142 | 0.02102 | 0.0/0.0 | 0.75/0.75 | 0/0 | S/S | 23.32 s L |
| `asap__Etudes_op_10_1__SunY03M` | TRUSTED | 1239 | 0.02643 | 0.10936 | 0.02320 | 0.01917 | 0.0/0.0 | 0.75/0.75 | 0/0 | M/S | 12.39 s C |
| `asap__Impromptu_op.90_D.899_3__LeeSH08M` | TRUSTED | 2045 | 0.01589 | 0.02434 | 0.02287 | 0.01215 | 0.0/0.0 | 1.0/1.0 | 1/1 | S/L | 147.39 s L |
| `asap__Piano_Sonatas_7-1__Hebert01M` | TRUSTED | 1970 | 0.01637 | 0.05343 | 0.01129 | 0.01371 | 0.0/0.0 | 1.25/1.25 | 4/4 | A/A | 45.30 s X |
| `asap__Etudes_op_10_1__LuM02M` | TRUSTED | 1230 | 0.02480 | 0.10102 | 0.02073 | 0.01829 | 0.0/0.0 | 0.75/0.75 | 0/0 | M/S | 12.30 s X |
| `asap__Piano_Sonatas_7-1__WangY01M` | TRUSTED | 1962 | 0.01533 | 0.05441 | 0.01589 | 0.01168 | 0.0/0.0 | 1.5/1.5 | 4/4 | M/M | 47.84 s X |
| `asap__Etudes_op_10_1__MunA07M` | TRUSTED | 1231 | 0.02437 | 0.10398 | 0.01929 | 0.01828 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 16.78 s L |
| `asap__Impromptu_op.90_D.899_3__Kociuban10M` | TRUSTED | 2045 | 0.01395 | 0.01640 | 0.01621 | 0.01224 | 0.0/0.0 | 1.33/1.33 | 1/1 | L/L | 134.90 s X |
| `asap__Impromptu_op.90_D.899_3__WuuE10M` | TRUSTED | 2049 | 0.01366 | 0.02886 | 0.02476 | 0.01155 | 0.0/0.0 | 1.5/1.5 | 1/1 | S/S | 114.81 s X |
| `asap__Piano_Sonatas_24-1__Lisiecki05M` | TRUSTED | 2352 | 0.01181 | 0.05469 | 0.00860 | 0.00757 | 0.0/0.0 | 2.5/2.0 | 4/4 | M/L | 28.02 s L |
| `asap__Keyboard_Sonatas_50-1__KARYAG06M` | TRUSTED | 2070 | 0.01324 | 0.04599 | 0.01039 | 0.01196 | 0.0/0.0 | 4.0/2.0 | 6/8 | A/A | 200.38 s A |
| `asap__Etudes_op_10_1__LiYZ02M` | TRUSTED | 1240 | 0.02056 | 0.09536 | 0.01270 | 0.01331 | 0.0/0.0 | 0.5/0.5 | 0/0 | M/A | 65.48 s S |
| `asap__Keyboard_Sonatas_50-1__HamSY02M` | TRUSTED | 2062 | 0.01214 | 0.04490 | 0.00689 | 0.00954 | 0.0/0.0 | 4.0/2.5 | 4/5 | A/A | 205.48 s A |
| `asap__Etudes_op_25_10__Ozel05M` | TRUSTED | 939 | 0.02662 | 0.04748 | 0.03434 | 0.02449 | 0.0/0.0 | 2.0/2.0 | 4/4 | X/X | 19.61 s X |
| `asap__Etudes_op_10_1__YuP02M` | TRUSTED | 1240 | 0.01976 | 0.09738 | 0.01673 | 0.01552 | 0.0/0.0 | 0.25/0.25 | 0/0 | S/S | 1.34 s M |
| `asap__Etudes_op_10_5__ZhangW03M` | TRUSTED | 984 | 0.02464 | 0.06953 | 0.02210 | 0.01736 | 0.0/0.0 | 1.0/1.0 | 1/1 | M/S | 52.33 s X |
| `asap__Etudes_op_10_1__KaiRuiR03M` | TRUSTED | 1241 | 0.01934 | 0.09065 | 0.01088 | 0.01249 | 0.0/0.0 | 0.5/0.5 | 0/0 | S/S | 21.72 s L |
| `asap__Etudes_op_10_5__LiA03M` | TRUSTED | 976 | 0.02365 | 0.06720 | 0.01921 | 0.01708 | 0.0/0.0 | 1.0/2.0 | 1/1 | M/M | 69.34 s X |
| `asap__Impromptu_op.90_D.899_3__Ko08M` | TRUSTED | 2038 | 0.01118 | 0.01941 | 0.01614 | 0.01113 | 0.0/0.0 | 0.33/0.33 | 0/0 | S/S | 225.01 s X |
| `asap__Piano_Sonatas_27-2__GiacomelliN05M` | TRUSTED | 2151 | 0.00996 | 0.01569 | 0.01193 | 0.00690 | 0.0/0.0 | 0.75/0.75 | 0/0 | S/X | 192.75 s L |
| `asap__Piano_Sonatas_7-4__LeeS05M` | TRUSTED | 1171 | 0.01790 | 0.05576 | 0.01231 | 0.01327 | 0.0/0.0 | 4.0/2.0 | 3/1 | A/S | 202.47 s A |
| `asap__Keyboard_Sonatas_50-1__Huang05M` | TRUSTED | 2065 | 0.01007 | 0.02444 | 0.00510 | 0.00797 | 0.0/0.0 | 4.0/1.25 | 5/5 | A/A | 216.72 s A |
| `asap__Impromptu_op.90_D.899_3__JeonH06M` | TRUSTED | 2033 | 0.01022 | 0.01591 | 0.01772 | 0.00821 | 0.0/0.0 | 0.5/0.5 | 0/0 | S/S | 231.88 s L |
| `asap__Moment_Musical_no_1__MunA10M` | TRUSTED | 1049 | 0.01962 | 0.01918 | 0.01648 | 0.02042 | 0.0/0.0 | 1.0/1.0 | 2/2 | A/A | 242.48 s A |
| `asap__Piano_Sonatas_7-1__ZhangE02M` | TRUSTED | 1967 | 0.01025 | 0.05376 | 0.00780 | 0.00809 | 0.0/0.0 | 1.0/1.25 | 1/1 | M/A | 45.61 s X |
| `asap__Piano_Sonatas_894-2__Yeletskiy08M` | TRUSTED | 1386 | 0.01371 | 0.02615 | 0.01714 | 0.00902 | 0.0/0.0 | 3.5/3.5 | 3/2 | S/L | 399.72 s L |
| `asap__Piano_Sonatas_7-1__LeeS02M` | TRUSTED | 1969 | 0.00961 | 0.04541 | 0.00821 | 0.00770 | 0.0/0.0 | 1.25/1.25 | 3/3 | M/A | 46.53 s C |
| `asap__Piano_Sonatas_24-1__Cui06M` | TRUSTED | 1556 | 0.01190 | 0.05050 | 0.00697 | 0.01035 | 0.0/0.0 | 1.0/1.0 | 3/3 | L/L | 23.12 s L |
| `asap__Piano_Sonatas_24-1__DeTurck06M` | TRUSTED | 1566 | 0.01072 | 0.05871 | 0.01598 | 0.00768 | 0.0/0.0 | 2.0/2.0 | 4/4 | X/X | 43.94 s X |
| `asap__Piano_Sonatas_17-2__USHIKI05M` | TRUSTED | 895 | 0.01778 | 0.01750 | 0.00894 | 0.01443 | 0.0/0.0 | 1.25/1.0 | 1/1 | A/A | 37.12 s A |
| `asap__Keyboard_Sonatas_50-1__YoungS02M` | TRUSTED | 2071 | 0.00765 | 0.04523 | 0.01020 | 0.00664 | 0.0/0.0 | 2.0/2.0 | 1/2 | M/C | 83.78 s C |
| `asap__Etudes_op_25_10__WangA03M` | TRUSTED | 924 | 0.01569 | 0.04239 | 0.01948 | 0.01353 | 0.0/0.0 | 1.67/1.67 | 2/2 | S/X | 219.86 s X |
| `asap__Piano_Sonatas_894-2__CHEN11M` | TRUSTED | 1293 | 0.00851 | 0.01005 | 0.01373 | 0.00754 | 0.0/0.0 | 2.75/2.75 | 1/1 | C/C | 359.54 s C |
| `asap__Piano_Sonatas_894-2__Lee10M` | TRUSTED | 1294 | 0.00850 | 0.01179 | 0.00869 | 0.00638 | 0.0/0.0 | 1.0/1.0 | 4/3 | A/A | 23.78 s M |
| `asap__Keyboard_Sonatas_50-1__JeonH03M` | TRUSTED | 2064 | 0.00527 | 0.03276 | 0.00484 | 0.00527 | 0.0/0.0 | 2.75/2.75 | 1/3 | M/A | 282.36 s A |
| `asap__Keyboard_Sonatas_50-1__GalantM02M` | TRUSTED | 2065 | 0.00515 | 0.02944 | 0.00484 | 0.00617 | 0.0/0.0 | 1.33/1.33 | 2/3 | A/A | 101.39 s X |
| `asap__Piano_Sonatas_24-1__Lou02M` | TRUSTED | 1178 | 0.00898 | 0.05619 | 0.00809 | 0.00511 | 0.0/0.0 | 1.38/1.25 | 3/2 | S/A | 14.11 s A |
| `asap__Piano_Sonatas_7-4__Larionova04M` | TRUSTED | 1175 | 0.00779 | 0.04804 | 0.00804 | 0.00503 | 0.0/0.0 | 0.5/0.5 | 0/0 | M/S | 156.19 s L |
| `asap__Keyboard_Sonatas_50-1__Shi07M` | TRUSTED | 2064 | 0.00428 | 0.03365 | 0.00408 | 0.00363 | 0.0/0.0 | 2.0/2.0 | 3/3 | A/A | 84.04 s C |
| `asap__Piano_Sonatas_7-1__Larionova04M` | TRUSTED | 1971 | 0.00431 | 0.04693 | 0.00372 | 0.00279 | 0.0/0.0 | 0.75/0.5 | 0/0 | L/S | 45.36 s L |
| `asap__Piano_Sonatas_894-2__SINKEV12M` | TRUSTED | 1290 | 0.00368 | 0.00814 | 0.00465 | 0.00446 | 0.0/0.0 | 0.5/1.0 | 0/2 | A/A | 23.07 s L |
| `asap__Fugue_bwv_885__Guo01M` | TRUSTED | 885 | 0.00494 | 0.00876 | 0.00240 | 0.00636 | 0.0/0.0 | 1.0/1.5 | 1/2 | A/S | 23.24 s X |
| `asap__Prelude_bwv_880__WangA04M` | TRUSTED | 866 | 0.00462 | 0.00606 | 0.00548 | 0.00433 | 0.0/0.0 | 1.0/1.0 | 1/1 | C/C | 136.06 s C |
| `asap__Fugue_bwv_885__JeonH01M` | TRUSTED | 889 | 0.00436 | 0.00872 | 0.00478 | 0.00605 | 0.0/0.0 | 2.0/2.0 | 1/2 | C/C | 125.33 s C |
| `asap__Fugue_bwv_848__LeeSH01M` | TRUSTED | 831 | 0.00391 | 0.00692 | 0.00602 | 0.00391 | 0.0/0.0 | 1.25/1.25 | 1/1 | C/C | 65.96 s C |
| `asap__Piano_Sonatas_28-1__KimHJ02M` | TRUSTED | 441 | 0.00680 | 0.00227 | 0.00227 | 0.01134 | 0.0/0.0 | 1.0/1.0 | 3/5 | L/S | 1.42 s A |
| `asap__Prelude_bwv_875__Ahfat01M` | TRUSTED | 722 | 0.00364 | 0.02770 | 0.00519 | 0.00277 | 0.0/0.0 | 0.25/0.25 | 0/0 | S/S | 8.61 s S |
| `asap__Fugue_bwv_848__Lou01M` | TRUSTED | 826 | 0.00303 | 0.02512 | 0.00424 | 0.00333 | 0.0/0.0 | 0.5/0.5 | 0/0 | X/A | 0.31 s A |
| `asap__Prelude_bwv_889__ZhangW02M` | TRUSTED | 599 | 0.00396 | 0.01899 | 0.00605 | 0.00230 | 0.0/0.0 | 0.38/0.25 | 0/0 | M/M | 95.15 s M |
| `asap__Fugue_bwv_848__Mizumoto03M` | TRUSTED | 829 | 0.00271 | 0.01357 | 0.00452 | 0.00241 | 0.0/0.0 | 1.0/1.0 | 1/1 | C/C | 46.57 s C |
| `asap__Prelude_bwv_857__Lisiecki04M` | TRUSTED | 343 | 0.00656 | 0.00474 | 0.00510 | 0.00656 | 0.0/0.0 | 0.5/0.5 | 0/0 | X/X | 40.57 s A |
| `asap__Moment_musical_no_3__Tetzloff09M` | TRUSTED | 385 | 0.00519 | 0.03377 | 0.02468 | 0.00714 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 39.31 s A |
| `asap__Prelude_bwv_857__Bult-ItoS02M` | TRUSTED | 343 | 0.00583 | 0.00255 | 0.00364 | 0.00583 | 0.0/0.0 | 0.75/0.75 | 0/0 | X/X | 43.95 s X |
| `asap__Fugue_bwv_848__Denisova06M` | TRUSTED | 829 | 0.00211 | 0.02925 | 0.00302 | 0.00181 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 42.53 s A |
| `asap__Fugue_bwv_848__Zhou01M` | TRUSTED | 829 | 0.00211 | 0.00452 | 0.00030 | 0.00211 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 0.37 s A |
| `asap__Prelude_bwv_857__ToA01M` | TRUSTED | 342 | 0.00512 | 0.00402 | 0.00402 | 0.00512 | 0.0/0.0 | 0.75/0.75 | 0/0 | X/X | 54.88 s X |
| `asap__Prelude_bwv_889__YangY02M` | TRUSTED | 599 | 0.00271 | 0.01795 | 0.00313 | 0.00167 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 61.59 s M |
| `asap__Fugue_bwv_848__Lee01M` | TRUSTED | 829 | 0.00181 | 0.01357 | 0.00332 | 0.00181 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/M | 0.35 s A |
| `asap__Fugue_bwv_857__Lisiecki04M` | TRUSTED | 762 | 0.00197 | 0.00066 | 0.00066 | 0.00230 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 103.35 s C |
| `asap__Prelude_bwv_857__YuP01M` | TRUSTED | 343 | 0.00437 | 0.00364 | 0.00437 | 0.00437 | 0.0/0.0 | 0.75/0.75 | 0/0 | X/X | 50.13 s X |
| `asap__Prelude_bwv_867__HuNY01M` | TRUSTED | 270 | 0.00556 | 0.00556 | 0.00556 | 0.00556 | 0.0/0.0 | 1.0/1.0 | 1/1 | C/C | 137.67 s C |
| `asap__Prelude_bwv_880__LeungR01M` | TRUSTED | 862 | 0.00174 | 0.00174 | 0.00203 | 0.00174 | 0.0/0.0 | 1.5/1.5 | 1/1 | X/X | 30.69 s X |
| `asap__Fugue_bwv_857__YuP01M` | TRUSTED | 760 | 0.00164 | 0.00000 | 0.00000 | 0.00197 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 21.17 s A |
| `asap__Fugue_bwv_885__SINKEV06` | TRUSTED | 884 | 0.00141 | 0.01131 | 0.00141 | 0.00311 | 0.0/0.0 | 0.5/1.5 | 0/1 | A/S | 8.13 s A |
| `asap__Prelude_bwv_889__Wang01M` | TRUSTED | 599 | 0.00209 | 0.00856 | 0.00313 | 0.00188 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 81.71 s M |
| `asap__Fugue_bwv_857__Bult-ItoS02M` | TRUSTED | 760 | 0.00132 | 0.00066 | 0.00033 | 0.00099 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 19.12 s A |
| `asap__Fugue_bwv_887__LiYZ01M` | TRUSTED | 892 | 0.00112 | 0.00000 | 0.00000 | 0.00112 | 0.0/0.0 | 1.0/1.0 | 1/1 | A/A | 148.48 s A |
| `asap__Prelude_bwv_857__Lan01M` | TRUSTED | 342 | 0.00292 | 0.00402 | 0.00475 | 0.00365 | 0.0/0.0 | 0.25/0.38 | 0/0 | A/A | 16.09 s A |
| `asap__Prelude_bwv_875__CaoJ01M` | TRUSTED | 721 | 0.00121 | 0.02115 | 0.00364 | 0.00173 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/S | 30.93 s A |
| `asap__Prelude_bwv_889__Giesbrecht01M` | TRUSTED | 600 | 0.00146 | 0.00833 | 0.00229 | 0.00146 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 108.65 s M |
| `asap__Fugue_bwv_848__Lin04M` | TRUSTED | 828 | 0.00091 | 0.02204 | 0.00211 | 0.00151 | 0.0/0.0 | 0.5/0.75 | 0/0 | A/A | 0.32 s A |
| `asap__Fugue_bwv_857__WangA01M` | TRUSTED | 760 | 0.00099 | 0.00000 | 0.00000 | 0.00099 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 21.12 s A |
| `asap__Prelude_bwv_875__HONG04M` | TRUSTED | 722 | 0.00104 | 0.02995 | 0.00139 | 0.00139 | 0.0/0.0 | 0.25/0.25 | 0/0 | S/A | 5.70 s A |
| `asap__Prelude_bwv_889__LiuY01M` | TRUSTED | 602 | 0.00125 | 0.01059 | 0.00187 | 0.00042 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 125.88 s M |
| `asap__Fugue_bwv_857__ToA01M` | TRUSTED | 760 | 0.00066 | 0.00000 | 0.00000 | 0.00066 | 0.0/0.0 | 0.5/0.5 | 0/0 | A/A | 21.97 s A |
| `asap__Prelude_bwv_884__LiA01M` | TRUSTED | 560 | 0.00089 | 0.03304 | 0.00179 | 0.00045 | 0.0/0.0 | 0.25/0.25 | 0/0 | A/A | 1.44 s M |
| `asap__Prelude_bwv_889__MunA01M` | TRUSTED | 602 | 0.00062 | 0.01599 | 0.00125 | 0.00042 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 124.94 s M |
| `asap__Fugue_bwv_848__MiyashitaM01M` | TRUSTED | 827 | 0.00030 | 0.00393 | 0.00000 | 0.00030 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 109.92 s M |
| `asap__Fugue_bwv_848__SunY01M` | TRUSTED | 828 | 0.00030 | 0.00694 | 0.00091 | 0.00060 | 0.0/0.0 | 0.25/0.25 | 0/0 | S/M | 83.62 s S |
| `asap__Fugue_bwv_868__GonzalezJ05M` | TRUSTED | 466 | 0.00054 | 0.00000 | 0.00000 | 0.00000 | 0.0/0.0 | 0.25/0.0 | 0/0 | L/– | 23.63 s L |
| `asap__Fugue_bwv_885__Huang04M` | TRUSTED | 884 | 0.00028 | 0.00000 | 0.00014 | 0.00057 | 0.0/0.0 | 0.25/0.25 | 0/0 | A/A | 137.81 s A |
| `asap__Prelude_bwv_846__Shi05M` | TRUSTED | 544 | 0.00046 | 0.00046 | 0.00092 | 0.00000 | 0.0/0.0 | 0.25/0.0 | 0/0 | M/– | 128.89 s M |
| `asap__Prelude_bwv_864__SunD01M` | TRUSTED | 371 | 0.00067 | 0.00067 | 0.00135 | 0.00135 | 0.0/0.0 | 0.25/0.25 | 0/0 | M/M | 31.00 s M |
| `asap__Prelude_bwv_870__LeeE01M` | TRUSTED | 548 | 0.00046 | 0.00479 | 0.00091 | 0.00023 | 0.0/0.0 | 0.12/0.12 | 0/0 | M/M | 3.86 s M |
| `asap__Prelude_bwv_857__WangA01M` | TRUSTED | 341 | 0.00000 | 0.00000 | 0.00073 | 0.00073 | 0.0/0.0 | 0.0/0.25 | 0/0 | –/S | – |
| `asap__Prelude_bwv_867__Sham01M` | TRUSTED | 266 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.0/0.0 | 0.0/0.0 | 0/0 | –/– | – |
| `asap__Prelude_bwv_870__ChenW01M` | TRUSTED | 548 | 0.00000 | 0.00502 | 0.00091 | 0.00046 | 0.0/0.0 | 0.0/0.25 | 0/0 | –/S | – |
| `asap__Prelude_bwv_870__MaximovI01M` | TRUSTED | 548 | 0.00000 | 0.00593 | 0.00137 | 0.00000 | 0.0/0.0 | 0.0/0.0 | 0/0 | –/– | – |

### odd

| Recording | Audit | N | v6 | GT/v6 | GT/fit | Audio/fit | Worst 30 s v6/fit | Peak v6/fit | ≥1 v6/fit | Main v6/fit | Peak v6 time and class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `cc__Chopin__Ballades__1__SINKEV11` | TRUSTED | 2532 | 0.31588 | 0.44347 | 0.36369 | 0.30600 | 0.0/0.0 | 13.0/13.0 | 225/223 | X/X | 464.97 s X |
| `cc__Liszt__Hungarian_Rhapsodies__6__KaiRuiR04` | TRUSTED | 2048 | 0.20965 | 0.23933 | 0.22105 | 0.21076 | 0.083/0.0 | 8.0/8.0 | 167/171 | C/C | 116.63 s X |
| `cc__Schubert__Impromptu_op.90_D.899__3__Sham06` | TRUSTED | 2041 | 0.06372 | 0.10890 | 0.08247 | 0.06595 | 0.0/0.0 | 6.67/6.67 | 10/10 | X/X | 16.65 s X |
| `cc__Schumann__Kreisleriana__2__Yarden09` | TRUSTED | 1594 | 0.08004 | 0.12731 | 0.09320 | 0.07147 | 0.0/0.0 | 6.0/6.0 | 40/40 | X/X | 406.76 s X |
| `cc__Schumann__Kreisleriana__2__ParkJH05` | TRUSTED | 1588 | 0.06979 | 0.12208 | 0.08645 | 0.06271 | 0.0/0.0 | 3.5/3.5 | 33/33 | X/X | 87.28 s C |
| `cc__Beethoven__Piano_Sonatas__11-4__MaximovI06` | TRUSTED | 1957 | 0.02582 | 0.05795 | 0.03396 | 0.02436 | 0.0/0.0 | 5.62/5.62 | 11/11 | X/X | 223.71 s X |
| `cc__Schubert__Piano_Sonatas__894-2_no_repeat__HouY09` | TRUSTED | 1311 | 0.03452 | 0.05359 | 0.05168 | 0.03261 | 0.0/0.0 | 9.0/9.0 | 9/8 | X/X | 321.62 s X |
| `cc__Schubert__Impromptu_op.90_D.899__3__Fab08` | TRUSTED | 2070 | 0.02115 | 0.04315 | 0.03439 | 0.01968 | 0.0/0.0 | 2.0/2.0 | 12/12 | X/X | 332.51 s X |
| `cc__Schubert__Piano_Sonatas__894-2__KimSY16` | TRUSTED | 1299 | 0.03214 | 0.02194 | 0.02463 | 0.02906 | 0.0/0.0 | 12.5/12.5 | 10/9 | L/L | 115.33 s L |
| `cc__Bach__Italian_concerto__KyykhynenT03` | TRUSTED | 747 | 0.03539 | 0.01949 | 0.01874 | 0.02979 | 0.0/0.0 | 1.75/1.62 | 8/7 | X/X | 152.81 s X |
| `cc__Bach__Italian_concerto__TanakaM03` | TRUSTED | 742 | 0.03024 | 0.03698 | 0.03555 | 0.02931 | 0.0/0.0 | 3.38/3.38 | 7/7 | X/X | 204.14 s X |
| `cc__Bach__Italian_concerto__LeeN07` | TRUSTED | 746 | 0.02287 | 0.01709 | 0.01525 | 0.01768 | 0.0/0.0 | 1.5/1.38 | 3/1 | A/A | 261.97 s X |
| `benetos2012__Disklavier_01_G1_A2` | TRUSTED | 188 | 0.08070 | 0.03933 | 0.06314 | 0.11599 | 0.0/0.0 | 2.02/2.02 | 6/6 | A/M | 30.95 s M |
| `cc__Schubert__Piano_Sonatas__894-2_no_repeat__BianF14` | TRUSTED | 1297 | 0.00925 | 0.01176 | 0.01002 | 0.00482 | 0.0/0.0 | 1.5/1.5 | 3/1 | A/C | 130.32 s A |
| `cc__Beethoven__Piano_Sonatas__26-2__Zhdanov05` | TRUSTED | 453 | 0.01959 | 0.02380 | 0.02263 | 0.01814 | 0.0/0.0 | 0.75/0.75 | 0/0 | X/X | 166.15 s C |
| `jiang2023__OverTheWaves-02` | TRUSTED | 88 | 0.07955 | 0.00000 | 0.00000 | 0.09091 | 0.0/0.0 | 4.0/4.0 | 4/5 | L/L | 22.21 s L |
| `kraisler__09` | TRUSTED | 328 | 0.01423 | 0.01982 | 0.02185 | 0.01499 | 0.0/0.0 | 0.5/0.5 | 0/0 | M/M | 8.38 s M |
| `kraisler__02` | TRUSTED | 215 | 0.02054 | 0.01667 | 0.01473 | 0.01667 | 0.0/0.0 | 0.5/0.5 | 0/0 | M/M | 42.91 s M |
| `jiang2023__OverTheWaves-04` | TRUSTED | 88 | 0.03409 | 0.00000 | 0.00000 | 0.02273 | 0.0/0.0 | 2.0/1.0 | 2/2 | A/L | 29.58 s A |
| `cc__Bach__Fugue__bwv_857__Lan01` | TRUSTED | 760 | 0.00296 | 0.00000 | 0.00000 | 0.00296 | 0.0/0.0 | 0.75/0.75 | 0/0 | A/A | 19.16 s A |
| `cc__Bach__Prelude__bwv_883__Herbert02` | TRUSTED | 571 | 0.00336 | 0.00350 | 0.00438 | 0.00306 | 0.0/0.0 | 0.75/0.75 | 0/0 | X/X | 35.71 s X |
| `jiang2023__OverTheWaves-01` | TRUSTED | 88 | 0.01136 | 0.00000 | 0.01136 | 0.01136 | 0.0/0.0 | 1.0/1.0 | 1/1 | L/L | 43.50 s L |
| `jiang2023__OverTheWaves-03` | TRUSTED | 88 | 0.01136 | 0.00000 | 0.01136 | 0.02273 | 0.0/0.0 | 1.0/1.0 | 1/2 | L/L | 26.91 s L |
| `jiang2023__OverTheWaves-05` | TRUSTED | 88 | 0.01136 | 0.00000 | 0.01136 | 0.01136 | 0.0/0.0 | 1.0/1.0 | 1/1 | L/L | 48.78 s L |
| `jiang2023__OverTheWaves-07` | TRUSTED | 88 | 0.01136 | 0.00000 | 0.01136 | 0.01136 | 0.0/0.0 | 1.0/1.0 | 1/1 | A/A | 38.35 s A |
| `jiang2023__OverTheWaves-11` | TRUSTED | 88 | 0.01136 | 0.00000 | 0.01136 | 0.01136 | 0.0/0.0 | 1.0/1.0 | 1/1 | L/L | 35.71 s L |
| `kraisler__15` | TRUSTED | 237 | 0.00422 | 0.00211 | 0.00422 | 0.00422 | 0.0/0.0 | 0.5/0.5 | 0/0 | X/X | 27.70 s A |
| `kraisler__18` | TRUSTED | 185 | 0.00541 | 0.00541 | 0.01081 | 0.00541 | 0.0/0.0 | 1.0/1.0 | 1/1 | M/M | 60.21 s M |
| `jiang2023__OverTheWaves-06` | TRUSTED | 88 | 0.00000 | 0.00000 | 0.00000 | 0.01136 | 0.0/0.0 | 0.0/1.0 | 0/1 | –/S | – |
| `jiang2023__OverTheWaves-09` | TRUSTED | 88 | 0.00000 | 0.00000 | 0.01136 | 0.00000 | 0.0/0.0 | 0.0/0.0 | 0/0 | –/– | – |
| `jiang2023__OverTheWaves-10` | TRUSTED | 88 | 0.00000 | 0.00000 | 0.01136 | 0.00000 | 0.0/0.0 | 0.0/0.0 | 0/0 | –/– | – |

