# Team results, 19 Dec 2026

## Update 07:40 - submission v5: reporter re-tuned for the v4 tracker (Assistant C, team/asst_c_retune.py)
w_geom 0.20 -> 0.65, geom_tau 2.0 -> 2.5 (tune roles only, nested CV). Assistant A check (team/verify_retune.py):
dev A -1.5%, dev B 0.0295 -> 0.0286 (-2.8%), new dev -0.3%, valid -0.2%, no extra piece > 1 beat.
Official valid: **mean_b 0.0216, acc@0.1 0.940, 20/20, rtf 0.097** (asap 0.0341, batik 0.0089, vienna 0.0526).
Backup of v4b: experiments/solution_build/submission_v4b/.

## Update 07:15 - Assistant C onset cue (STFT flux / CNN frame-head rise): no gain, not merged
Best cue: dev B -0.04%, new odd -0.01% (noise), proxy held-out +0.7%. Flux has 0.7% recall on CNN-missed notes.

## Update 06:30 - Assistant B review fixes (v4b, current submission)
Fixed: one-onset score stop, empty-score ValueError, numba cache=True removed (no files written into the submission),
weights license URL + source in metadata.yaml, stray .asst_a-flow/.swarm moved out. Official valid unchanged:
mean_b 0.0217, acc@0.1 0.939, 20/20, rtf 0.095. Pre-fix copy: experiments/solution_build/submission_v4_prefix/.
Report figures: reports/figures/fig1-6 + reports/REPORT_FACTS.md (Assistant C; Assistant A spot-checked fig2, fig4, dev B shift count 23).

## Update 06:20 - Assistant C vtrack3 (soft pp + pedal): NOT merged
vs vtrack2: dev B 0.0295 -> 0.0294, new odd 0.0903 -> 0.0915 (worse), synth held-out -4%, Vienna valid identical.
Remaining soft-pedal error is an onset-CNN ceiling (pedal-masked chords give activation ~0). Keep v4.

## Update 05:45 - submission v4: Assistant C's vtrack2 tracker (team/asst_c_vtrack2.py -> submission si_online.py)
Changes (tuned on dev tune roles only): pi_prior .05, p_hit .45, lam_fast 5.5, pause_cap 1.5, leading-edge stay decay,
frontier window + max_neg_dp -160 (stops the synth Tempest loss of vtrack v1). Assistant A verified (team/verify_vtrack2.py):
dev A -5.2%, dev B -2.4%, new dev -2.4%, valid -1%, no extra piece > 1 beat anywhere. Vienna-proxy held-out -24%.
Official runner, validation: **mean_b 0.0217 (v3 0.0220), acc@0.1 0.939, 20/20, rtf 0.088; vienna 0.0526 (0.0564),
asap 0.0344 (0.0341), batik 0.0090 (0.0094)**. Backups: experiments/solution_build/solution_v3.py, si_online_v3.py.
Assistant B round 3 (slower tempo update): no held-out gain, not merged.

## Update 03:45 - submission v3: Assistant C's next-onset reporter (team/asst_c_predict.py, live form team/asst_c_online.py)
Assistant A verified: held-out dev B 0.0336 -> 0.0302, new-data odd half -2%, causal (prefix test), live form bit-exact on
every frame (3 dev pieces, max diff 0.0), ~1 us/frame. Official runner, validation:
**mean_b 0.0220 (v2 0.0234), acc@0.1b 0.938 (0.932), tracked 20/20, rtf 0.111**. Previous: experiments/solution_build/solution_v2.py.

## Update 02:25 - error decomposition and LABEL FIX (team/ceiling.py, offset_check.py, label_offsets.py)
Old oracle (oracle_curve.py) was invalid: current valid 0.0229 is below it. New test: perfect tracker (GT note -> event)
with the same reporter, best reporter grid per set. 39 dev recordings (all ASAP fugues/sonatas) have a constant
audio-vs-label clock offset (-0.5 s, two at -1 s); found identically by a tracker-informed shift search and by a
tracker-free audio-evidence estimate. They held 97% of the dev "tracking gap". With labels fixed (tracker-free rule):
| set | current | perfect tracker |
| valid 20 | 0.0229 | 0.0244 |
| dev A 146 | 0.0623 | 0.0515 |  (real gap: Etudes op25_1 x4, Sonata 17-1, Impromptu D899_1)
| dev B 122 | **0.0336** | 0.0355 |
| new dev 86 | 0.1511 | 0.1197 |  (amateurs: timing hard to predict)
Apply the same tracker-free label rule to the sealed test labels before scoring (decided before seeing test results).

## Update 02:30 - generalization check on NEW dev data (no method tuned on it)
team/newdata_eval.py, 86 recordings (894-4 and Sonata_3/3rd excluded: broken GT), 120 ms clock:
| set | Assistant C baseline | current submission |
| ALL 86 | 0.1861 | **0.1511** (acc@0.1 0.868) |
| jiang2023 amateur (41) | 0.2458 | 0.1762 |
| chopin_cleaned (32) | 0.1867 | 0.1531 |
| kraisler (10) | 0.1281 | 0.1108 |
| benetos2012 (3) | 0.0469 | 0.0475 |
Colab (Pro, High-RAM 8 cores) reran GT for 65 recordings: 57 identical, 8 differ -> parangonar AutomaticNoteMatcher
is not deterministic (random sampling); those labels are less reliable.

## Update 01:20 - Assistant B review merged into the submission
Assistant B: tracker params (pi_prior 0.075, lam_fast 5, min_rep_dt 3.5 frames), startup fix, nearest-onset reporter.
Harness at live 120 ms, lead/cap tuned on A: A 0.1132 -> 0.1045, held-out B 0.1502 -> 0.1458 (team/asst_b120.py).
Official runner, validation: **mean_b 0.0234, tracked 20/20, acc@0.1b 0.932, rtf 0.145**. Smoke test passes.
Previous solution saved at experiments/solution_build/solution_v1.py. Not pushed or submitted.

## Update 23:30 - official validation after re-tuning reporting for the live 120 ms delay (tuned on dev fold A only)
LEAD 0.065, H_CAP 0.15: **mean_b 0.0284, tracked 20/20, acc@0.1b 0.924, rtf 0.194** (official runner).
Caveat: Assistant C's tracker parameters were chosen on valid + 34 ext pieces, so validation is not fully held out.
Held-out estimates: dev fold B 0.150 (harness, 120 ms); sealed test still unrun.

## Update 23:15 - REAL submission, OFFICIAL runner (validation fold, audio)
submissions/yoko-kanno-audio (numpy onset CNN + Assistant C's SI-HMM made frame-by-frame + next-onset reporting):
**mean_b 0.0451, tracked 20/20, acc@0.1b 0.895, rtf 0.147** (results/runs/valid/yoko-kanno-audio/metrics.json).
Harness predicted 0.034; live is worse (delay convention differs: 120 ms live vs 146 ms simulated, lead not re-tuned).
numpy CNN = madmom to 2e-6; frame-by-frame tracker = whole-piece tracker exactly. Not pushed or submitted.

## Update 22:55 - large dev pool (268 clean recordings, composition folds; sealed test untouched)

| Method | Valid (20) | Dev fold A | Dev fold B |
|---|---|---|---|
| Our start (linear prediction) | 0.117 | 0.283 | 0.263 |
| next-onset reporting | 0.073 | 0.247 | 0.229 |
| arbiter + cap (Assistant A) | 0.064 | 0.235 | 0.219 |
| arbiter + Assistant B alpha-beta | 0.062 | 0.222 | 0.216 |
| **Assistant C SI-HMM tracker on raw activations + held-chord reporting** | **0.034** | **0.121** (0.113 on 123 pieces Assistant C never saw) | **0.164** (0.165 on 107 unseen-by-Assistant C) |

SI-HMM verified by Assistant A: causal (scrambling future activations leaves all earlier outputs identical), numbers reproduced.
Cross-validated grid for the arbiter showed no tuning gap (tune A -> test B 0.219, tune B -> test A 0.231).

# Earlier (34-piece set) (official pooled metric, beats; lower is better)

| Method | Valid (20) | Unseen clean (34) |
|---|---|---|
| Built-in baseline arzt_tempo | 0.360 (18/20 tracked) | 37.8 (21/34 tracked) |
| Leaderboard #43 (reported) | 0.101 | - |
| Our start: madmom + DP + linear prediction | 0.117 | 0.280 |
| + next-onset reporting (Assistant A; Assistant C same idea 0.0765; Assistant B alpha-beta 0.063 / 0.250) | 0.073 | 0.248 |
| + evidence arbiter DP vs HMM (team/evid.py) | 0.072 | 0.199 |
| + 0.25 s extrapolation cap (team/vpred.ceil_cap) | **0.064** | **0.184** |

Fixed config: evid.merged(J=2, W=8, delta=0.5, m=0.1) -> vpred.ceil_cap(lead=0.09, margin=0.03, H=0.25).
Split-half check on unseen (tune on one half, test the other): -34% on half B, +5% on half A; about -16% overall.

## Limits (measured, team/oracle_curve.py and vpred.wait_next)
Perfect notes, best rule: delay 10 ms -> 0.033 / 0.052; 46 ms -> 0.024 / 0.041; 146 ms -> 0.044 / 0.075.
Floor exists because every chord note is scored and pianists spread chords over 10-40 ms.
So 0.010 is not reachable on this metric. Remaining gap to the floor = listening (transcription + matcher) errors.

## Tried, did not help
Regression tempo (worse); jump gate on DP path (worse/unstable); blind DP/HMM switch (fixes Impromptu, breaks Scherzo 39);
score-informed listening on full-look-ahead activations (0.186, cascades fixed but no delay gain); HMM alone (0.152 / 0.426).

## Not verified
Runs in fastpred harness (same metric as the official runner, checked at 0.1172). Not yet a solution.py:
needs dannenberg + pthmm inside one follower.

## Sealed Test Results (2026-12-20 08:15) — FROZEN method vs Previous method (`team/sealed_run.py`)
Frozen method: `asst_b2_tracker.track` (LAT 0.12 s) + `asst_c_online.Report2Online` (fed frame by frame, 50 Hz).  
Previous method: `asst_b2_tracker.track` + `asst_b2_tracker.report(lead=0.10, cap=0.30)` (LAT 0.12 s).  
Label offsets: pre-registered tracker-free `team/label_offsets_test.json`. Tracked = official 30 s window median <= 1.0 musical beat.

| Set / Dataset | n | Notes | Prev mean_b | **Frozen mean_b** | Rel Δ | Prev acc@0.1 | **Frozen acc@0.1** | Prev tracked | **Frozen tracked** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **split.json test (real, nASAP)** | 101 | 133,939 | 6.1373 | **0.5721** | -90.7% | 0.839 | **0.854** | 94/101 (93.1%) | **94/101 (93.1%)** |
| **split_new.json test (real, ALL)** | 90 | 48,807 | 0.3832 | **0.4633** | +20.9% | 0.809 | **0.816** | 86/90 (95.6%) | **86/90 (95.6%)** |
| `chopin_cleaned` | 34 | 43,550 | 0.4035 | 0.5073 | +25.7% | 0.795 | 0.801 | 31/34 (91.2%) | 31/34 (91.2%) |
| `jiang2023` | 42 | 2,600 | 0.3438 | 0.1277 | -62.9% | 0.962 | 0.962 | 41/42 (97.6%) | 41/42 (97.6%) |
| `kraisler` | 10 | 1,957 | 0.0843 | 0.0689 | -18.3% | 0.880 | 0.899 | 10/10 (100.0%) | 10/10 (100.0%) |
| `benetos2012` | 4 | 700 | 0.1002 | 0.0758 | -24.4% | 0.913 | 0.937 | 4/4 (100.0%) | 4/4 (100.0%) |
| **ALL REAL SEALED (split + split_new)** | 191 | 182,746 | 4.6005 | **0.5431** | -88.2% | 0.831 | **0.844** | 180/191 (94.2%) | **180/191 (94.2%)** |
| **synth test (SYNTHESIZED, ALL)** | 66 | 125,481 | 7.5182 | **0.7062** | -90.6% | 0.763 | **0.789** | 56/66 (84.8%) | **58/66 (87.9%)** |
| `synth robust_alignment=1` | 61 | 117,654 | 7.1769 | 0.6729 | -90.6% | 0.758 | 0.785 | 52/61 (85.2%) | 54/61 (88.5%) |
| `synth_musescore_grand` | 18 | 26,761 | 4.5804 | 1.2062 | -73.7% | 0.771 | 0.791 | 14/18 (77.8%) | 14/18 (77.8%) |
| `synth_salamander_grand` | 19 | 39,757 | 19.8401 | 0.6370 | -96.8% | 0.751 | 0.778 | 16/19 (84.2%) | 18/19 (94.7%) |
| `synth_upright_kw` | 15 | 26,139 | 0.8987 | 0.8859 | -1.4% | 0.738 | 0.765 | 14/15 (93.3%) | 13/15 (86.7%) |
| `synth_ydp_grand` | 14 | 32,824 | 0.2601 | 0.2394 | -8.0% | 0.790 | 0.820 | 12/14 (85.7%) | 13/14 (92.9%) |
