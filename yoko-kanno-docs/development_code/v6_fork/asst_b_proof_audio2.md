# Track C · v7 audio limits and follow-up

**Recommendation.** Keep the frozen v8 package in `../v8_candidate/yoko-kanno-audio/` for the official valid check. The new reporter uses recent harmonic energy, a chord comparison and a short repeated-note startup rule. It keeps all 299 eligible dev recordings tracked. B improves .023231 → .018597, odd .077700 → .074551. Both paired gains survive composition clustering. Smoke passes at RTF .1796. See `bash asst_b_v8_run.sh finalci` → `asst_b_v8_finalci.log` and `bash asst_b_v8_smoke.sh` → `asst_b_v8_smoke_metrics.json`. A separate ordinal alternative is documented below. The global limit is unproved.

**Clock caveat.** The final reporter uses only data already supplied by Matchmaker. The delivered chunk ends 40 ms after the emitted benchmark timestamp. The report includes a separate stamp-limited spectral experiment. Neither the timestamp oracle nor GT-tracker replay is a mathematical lower bound.

## Reproduction

Baseline is the frozen v7 path and reporter. Run commands from experiments/v6_fork with P set to the absolute path of .venv-bench/bin/python and OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS and NUMEXPR_NUM_THREADS set to 1. Jobs run serially at nice 15. The sweep imports an RSS watchdog. The raw prefix script reports peak RSS separately. No eval or sealed scoring here. The earlier audio2 run left A features only. The first command resumes from that cache.

- `nice -n 15 "$P" -u asst_b_audio2.py fit >asst_b_audio3_fit.log 2>&1` selects on the same every-fourth-composition subset of A as v7, then fits on A. The imported sweep also executes its A-only pk fit in this mode. Its first “A check” lines refer to that separate fit.
- Same eligible keys, labels and clock as asst_b_proof_audio.md. A report for CNN centre f is available at f/50 + .120. The stream calls the processor on the first hop without enqueuing, then stamps the second hop at zero (matchmaker/io/audio.py, _process_feature). The eighth hop completes the first CNN result (solution.py, PianoOnsetProcessor). The five future spectra are included in this timestamp. This is a benchmark clock, distinct from physical input end time.

## What can be bounded

With one unrestricted beat per fixed report cell, deviations from that cell's median minimize absolute loss, even given every future label. Before reporting starts we fix the initial score beat. That gives a lower bound for this grid and these labels and an upper bound on the possible gain. A fitted predictor given the next GT timestamp after the frame centre is only a comparator. Its error includes model and tracker mistakes. Knowledge of the next time does not identify the next beat or subsequent attacks.

The two-prefix proof in LAG_BOUND.md requires the truths still to differ. For an isolated delayed attack the guaranteed interval lasts min(D,L), zero for D=0. At an onset-only evaluation the delayed performance need not be sampled in that interval at all. Also the CNN sees audio beyond its centre. No positive lower bound on pooled onset MAE follows from that argument.

## Reporter experiment

The A-only causal model in `asst_b_audio3_fit.log` selects 130 iterations and threshold .50, with MAE .030192 on the 55-recording composition holdout. The v7 reference there was .040434 (earlier `asst_b_audio_sweep.py attack`, recorded in `asst_b_proof_audio.md`). In addition to v7 inputs, this uses rises over 40 ms in log harmonic energy from 60 ms Hann windows ending no later than the report stamp. Four chord templates start at the current estimate. Five ordinal decisions allow stepping back one event. The oracle adds time to the first strictly subsequent GT attack relative to the CNN centre. Calibration and training use A only. Held-out data previously seen in the v7 study are diagnostic replication sets, not fresh blind tests.

Commands for the following diagnostics, in execution order, with logs relative to this report:

- `nice -n 15 "$P" -u asst_b_audio2.py score >asst_b_audio3_score.log 2>&1` saves one pair of predictions per held-out recording under <scratch>/cpa-audio/followup/*.pred.npz.
- `bash asst_b_audio3_run.sh build latency diagnostics intervals` invokes the A streaming check in asst_b_v8_build.py, then the three named modes of asst_b_audio3.py. Logs are asst_b_audio3_{build,latency,diagnostics,intervals}.log. The diagnostics write asst_b_audio3_B.csv and asst_b_audio3_odd.csv plus temporary *.diag.npz. The scripts assert replay times and labels equal freshly loaded corrected arrays and exclude quarantine. Statistics are paired, pooled over notes, with percentile intervals from 10,000 multinomial draws seeded 42, by recording and separately by split composition key. All values below come from the intervals log unless indicated.

Streaming check from `bash asst_b_audio3_run.sh build` → `asst_b_audio3_build.log`. Five A recordings, 78,097 frames, zero output mismatches against batched trees. The maximum absolute feature discrepancy was 1.20e-7 or less from float32 reductions. An initial bit-exact assertion on intermediate features was therefore replaced by a 1e-5 tolerance. The output assertion still requires exact equality. Flux plus reporter RTF .0051–.0064. Dev flux uses each recording's native sampling rate (examples at 44.1 and 48 kHz), whereas Matchmaker feeds 44.1 kHz. The dev experiment does not guarantee bit-exact raw benchmark results.

## Latency design

At each artificial delay recompute the last available report frame, leaving the CNN and Viterbi paths unchanged. Compare unchanged v7 decisions with an A-only refit of the same four ordinal classifiers for each delay. The latter avoids attributing overshoot from a mismatched lead to detector quality. Both are counterfactual, since the original CNN evidence would be unavailable. A separate GTv7 experiment replaces the tracker index with the last corrected GT event through the CNN centre, keeping v7 weights and actual CNN features. It changes event timing and ignores uncertainty, so its signed difference cannot bound tracking quality.

## Next registered comparison

The stream hands the processor a hop ending 40 ms after its nominal benchmark stamp. The stamp-limited spectral reporter uses only samples ending by the stamp. A second version will include the last two energy rises already in that input buffer, without waiting, changing the clock or touching a subsequent hop. Its physical wall-clock interpretation differs from zero-latency prediction at the nominal timestamp. Select it on A before the one held-out check. Keep its results separate.

## Held-out evidence for v7

Source for these tables and all five decisions is `bash asst_b_audio3_run.sh intervals` → `asst_b_audio3_intervals.log`, using the two saved CSVs. B has 122 recordings, 34 compositions and 160,887 onsets. Odd has 31 recordings, 16 compositions and 23,789 onsets. Positive gain means lower error than v7. For the requested **oracle minus v7** convention, negate the gains and reverse each interval. For the fitted timestamp model this gives −.006014 on B and −.004636 on odd.

| Split | Comparator | MAE | Gain vs v7 | Paired 95% recordings | Paired 95% compositions |
|---|---|---:|---:|---|---|
| B | v7 | .023231 | — | — | — |
| B | causal flux | .019617 | .003614 | [.002746, .004499] | [.001894, .005644] |
| B | flux + next GT time | .017218 | .006014 | [.004511, .007616] | [.002968, .009531] |
| B | GT tracker + v7 | .034932 | −.011701 | [−.015243, −.008253] | [−.018697, −.005175] |
| B | grid optimum | .001396 | .021835 | [.017428, .026339] | [.013041, .031312] |
| odd | v7 | .077700 | — | — | — |
| odd | causal flux | .074986 | .002715 | [.001109, .004031] | [.000877, .004244] |
| odd | flux + next GT time | .073064 | .004636 | [.002316, .006762] | [.002052, .006809] |
| odd | GT tracker + v7 | .098809 | −.021109 | [−.039722, −.005947] | [−.042029, −.004562] |
| odd | grid optimum | .014750 | .062951 | [.024779, .111344] | [.025121, .117887] |

Timing information alone, comparing the two flux fits, saves .002400 on B (recording [.001614,.003235], cluster [.000907,.003992]) and .001921 on odd ([.001031,.002941], [.000798,.003136]). The grid row alone gives the maximum possible gain for arbitrary clairvoyant reporting under the stated constraints. Accuracy within .1 beat improves .94747 → .95883 on B and .90979 → .92219 on odd with causal flux. All four practical or diagnostic reporters above track all recordings.

| Split | Artificial L, ms | Unchanged v7 MAE | Refit MAE | Refit gain, recording CI | Refit gain, composition CI |
|---|---:|---:|---:|---|---|
| B | 120 | .023231 | .023231 | — | — |
| B | 80 | .057776 | .018677 | [.003370,.005794] | [.002211,.007445] |
| B | 40 | .180770 | .016397 | [.005079,.008687] | [.003303,.010992] |
| B | 0 | .364860 | .010746 | [.009938,.015140] | [.007376,.018277] |
| odd | 120 | .077700 | .077700 | — | — |
| odd | 80 | .098678 | .074142 | [.001456,.005668] | [.001384,.005927] |
| odd | 40 | .174435 | .072987 | [.002265,.007068] | [.001873,.007449] |
| odd | 0 | .312311 | .066715 | [.006215,.015496] | [.005926,.016087] |

Unchanged v7 at zero artificial delay loses four B recordings. No refit loses any. Earlier evidence can help with appropriate recalibration, but even artificial zero delay leaves substantial error. Fixed-model intervals are in the same log.

### Residual signatures

Priority is table order. Each cell gives v7 absolute error mass in beats → causal flux mass. The intervals refer to v7 mass divided by **all** onsets in that split, in beats per onset. Full recording and composition intervals including H/M/S are in the same log.

| Signature | B mass | B recording / composition 95% | odd mass | odd recording / composition 95% |
|---|---|---|---|---|
| C, cell beat span >.1 | 243.57 → 241.53 | [.00103,.00205] / [.00065,.00272] | 434.15 → 431.94 | [.00272,.03776] / [.00238,.04083] |
| X, outside both adjacent labels by >.1 | 494.27 → 486.53 | [.00229,.00389] / [.00156,.00484] | 849.41 → 852.86 | [.01352,.06323] / [.01332,.06729] |
| L, tracker behind centre GT | 683.05 → 660.93 | [.00290,.00583] / [.00219,.00652] | 113.67 → 109.40 | [.00192,.00800] / [.00198,.00835] |
| A, tracker ahead of centre GT | 852.81 → 758.65 | [.00387,.00692] / [.00253,.00885] | 228.70 → 217.07 | [.00234,.02190] / [.00221,.02351] |
| H, agrees, target no later | 3.92 → 3.92 | | 17.31 → 16.23 | |
| M, agrees, target multiple steps on | 772.04 → 575.76 | | 96.91 → 74.03 | |
| S, agrees, target one step on | 687.92 → 428.86 | | 108.25 → 82.30 | |

The largest remaining B contributions include A and L. C and X dominate odd. Reversals can be real asynchronies, score mismatch or label issues. None were dropped.

### MAX decision for v7

1. **Delay explanation fails.** The proof does not cover onset-only sampling and both grid floors are far below observed error.
2. **Tracking equality fails.** Both paired GTv7 differences exclude zero in the opposite direction. Feeding clean GT transitions to the audio-calibrated reporter changes its input distribution, especially on A and M. It does not show perfect tracking.
3. **Reporter equality fails.** Causal flux improves both splits beyond both intervals.
4. **No held-out losses.** Worst v7 onset-anchored 30 s medians are .1475 and zero under the prior protocol through the first window reaching the end. This is sample-specific.
5. **Plateau fails.** The reporter gain resets the count. Older failures cannot establish a plateau for the new model.

## Delivered-hop check

Commands `bash asst_b_v8_run.sh livefit` → `asst_b_v8_livefit.log`, then `bash asst_b_v8_run.sh opening floors vienna` → `asst_b_v8_{opening,floors,vienna}.log`. The latter diagnostics use eligible valid data or saved held-out labels only. The latest-hop model appends the two newest rises to the original seven, with separate global maximum, global mean, and four score-chord maxima per hop. The A holdout selected 130 iterations and .45 threshold, MAE .027727. This is a causal stream processor, without an extra wait. Its effective audio horizon extends beyond the nominal stamp, like the baseline CNN input, so it should not be presented as an at-stamp physical prediction.

From `asst_b_v8_floors.log`, using asst_a_floors.monotone_floor on report cells, the additional nondecreasing constraint gives .003519 B and .044558 odd. These floors do not bind our reporter, whose onset-sampled predictions move backward 328 and 45 times respectively for v7. From `asst_b_v8_vienna.log`, the three TRUSTED Vienna valid recordings pool to .070378 v6, .079832 v7, .078782 flux and .067227 delivered-hop. The BAD Mozart row is excluded. On Op. 38 alone the sequence is .150990, .170792, .165842, .146040. The opening trace in `asst_b_v8_opening.log` shows sound from the first hop, the first seven chords all octaves on middle C, CNN support .0904 at 40 ms and .1556 at 80 ms, but no tracker lock until .42 s. The trellis reverts from event 3 to event 1 at 1.42 s.

The delivered-hop check uses `bash asst_b_v8_run.sh livetest liveci livebuild` → `asst_b_v8_livetest.log`, `asst_b_v8_live_{B,odd}.csv`, `asst_b_v8_liveci.log`, `asst_b_v8_livebuild.log`. The first CI block compares to v7, the second compares to the stamp-limited spectral reporter. The same predictions are reused throughout.

## A-only tracker screen

`bash asst_b_v8_run.sh starttest screen` → `asst_b_v8_starttest.log` and `asst_b_v8_screen.log`, `asst_b_v8_screen.csv`. The tracker screen selects between two fixed alternatives for each of fast-transition penalties, score-deletion costs, chord emissions, tempo response, and quiet-note sensitivity using every eighth sorted A recording. It leaves the delivered-hop reporter frozen. The screen and trial scripts call its reference column “v7” for compatibility with the earlier bootstrap code. The comparison baseline for those files is **delivered-hop**, not original v7.

Delivered-hop results from `asst_b_v8_liveci.log` above. B .018671, accuracy .96153, v7 gain .004560 [.003473,.005711] recording / [.002386,.007130] composition. Odd .075071, accuracy .92307, v7 gain .002629 [.001064,.004052] / [.000722,.004221]. No losses. Relative to the stamp-limited model, gain .000946 [.000608,.001324] / [.000426,.001566] B and −.000085 [−.001168,.000744] / [−.001276,.000731] odd. The A choice improves B and is indistinguishable on odd. Odd has the lower point estimate with the earlier variant.

From `asst_b_v8_screen.log`, all ten tracker alternatives lost against the frozen reporter's baseline .028708 on the 19-recording A screen (31,995 onsets). Best of each pair was .032329 fast-transition, .029735 deletion, .029382 chord, .029985 tempo, .032064 quiet sensitivity. No losses. Rejected before further tuning. These are A-only negatives, not five held-out plateau results. From the initial livebuild output saved as `asst_b_v8_livebuild_initial.log`, all 78,097 checked streaming outputs match, flux and reporter RTF .0088–.0123.

### Opening prior

The `starttest` log above gives .069535 (145.88 beats) on valid Liszt/CaoJ03M, of which 55.42 falls in the 210–240 s segment. Around 237.857 s the label is 315.167, tracker 317.5, output 318.167. Treat the oscillations separately from normal timing error. The same log shows repeated opening notes in Op. 38. We boost only the first matching CNN evidence in the first six frames while unlocked and only for a score opening with three identical pitch sets. If selected, a second guard anticipates event two after 200 ms at the seeded first event until the tracker first moves on. No recording names, score identity, GT, or elapsed performance duration are inputs.

`bash asst_b_v8_run.sh seedfit seedtest seedci` → `asst_b_v8_{seedfit,seedtest,seedci}.log`, `asst_b_v8_seed_{B,odd}.csv`. Compare no boost or trigger .05, .10, .15 with and without that guard. The fit only needs to replay eligible A rows on which a change is possible plus the valid opening. Unaffected frozen predictions are copied directly on the held-out pass.

The selected .05 trigger with projection reduces Op. 38 from 29.5 to 4.0 total beats on 202 onsets (.019802), and from 25.5 to zero beats in the first 10 s. The four potentially affected A recordings retain 375.084692 combined error. The trigger never fires on B or odd, so those results exactly equal delivered-hop. This provides no held-out evidence for transfer to other clipped openings. Source is the seedfit/seedtest/seedci command above.

### Package and final checks

`bash asst_b_v8_run.sh livepackage` → `asst_b_v8_livepackage.log` generates `../v8_candidate/yoko-kanno-audio/`. `bash asst_b_v8_smoke.sh` runs `nice -n 15 "$P" -u matchmaker_eval/validate_submission.py "$R/experiments/v8_candidate/yoko-kanno-audio" --smoke` from code/matchmaker_benchmark, on the committed example only, restoring any older smoke results. See `asst_b_v8_smoke.log` and `asst_b_v8_smoke_metrics.json`. Assistant A runs official valid separately.

`bash asst_b_v8_run.sh postfit posttest postci` → `asst_b_v8_{postfit,posttest,postci}.log`, `asst_b_v8_post_{A,B,odd}.csv`. These files use column v7 to mean v8 with the selected start rule. The post-fit variants tune on full A (in-sample for the base learner), with one setting per idea carried through to the held-out comparison. The script asserts its base decisions match the previously saved candidate predictions.

### Robustness correction and negatives

From `asst_b_v8_postfit.log`, the delivered-hop model before contrast loses one A piece, GuoE02M, at .029961 pooled A MAE. `bash asst_b_v8_run.sh lost` → `asst_b_v8_lost.log` localizes a nine-onset window beginning 124.996 s, with worst median 2. At 137.625 s the tracker is correct at 378 and the reporter overshoots to 380 despite normalized support 1.0 versus .061. Contrast adds .15 times the adjacent-chord difference in normalized rise to the three interior threshold probabilities. This reduces the worst median to .333313. Of the A variants, only this setting tracks all 146 recordings, so tracking-first selection chooses it. The selected model retains the startup intervention. The earlier uncorrected smoke result .2572 RTF is archived in `asst_b_v8_smoke_initial.json` from the first smoke command. Earlier parity is `asst_b_v8_livebuild_initial.log`.

The following alternatives are from the postfit/posttest/postci commands. Each was frozen after A and checked once. All track B and odd, and only the chord variant also tracks all A. The other proposals therefore cannot replace it. The signed differences here are relative to the version without contrast. All paired intervals are in `asst_b_v8_postci.log`.

| Alternative | B MAE | odd MAE | Finding |
|---|---:|---:|---|
| Blend stamp-only probabilities at .10 | .018668 | .075345 | odd regression |
| Chord contrast .15 | .018597 | .074551 | resolves A loss, B gain CI spans zero by recording, odd cluster lower endpoint just .0000003 |
| Penalize advancing right after a jump | .018668 | .075074 | no reliable gain |
| Use geometric reporter within .01 of cutoff | .018667 | .074994 | no reliable gain |
| Adapt cutoff to local score density | .018827 | .074875 | B recording-level regression |
| Regularize ordinal probability ordering | .018629 | .075076 | small B gain, no odd gain, A loss remains |

The previous smoke-tested version retained the entire waveform and all spectra from v7. For the final build I retained just the overlapping samples needed by the next frame and the last eleven spectra. The CNN sees the same windows. `bash asst_b_v8_run.sh livebuild livepackage raw && bash asst_b_v8_smoke.sh` → `asst_b_v8_{livebuild,livepackage,raw,smoke}.log`, `asst_b_v8_smoke_metrics.json`. The raw script compares truncated and complete prefixes with the packaged module as well as against the earlier processor on the same input.

## Frozen submission result

`bash asst_b_v8_run.sh finalci` → `asst_b_v8_finalci.log` joins original v7 and final v8 saved per-recording summaries. The top block uses “v7” for pre-contrast and “chord0.15” for v8. The two bootstrap blocks correctly label the original baseline v7 and final model v8.

| Split | Tracked | v7 → v8 MAE | v8 acc@.1 | Gain 95% recordings | Gain 95% compositions |
|---|---|---|---:|---|---|
| A, in-sample | 146/146 | v8 .029952 | .941605 | — | — |
| B | 122/122 | .023231 → .018597 | .961805 | [.003549, .005787] | [.002487, .007187] |
| odd | 31/31 | .077700 → .074551 | .923578 | [.001773, .004381] | [.001635, .004464] |

From `asst_b_v8_livebuild.log` zero mismatches across 78,097 A frames. An initial raw check assumed 44.1 kHz throughout. The Liszt source was 48 kHz, so I resampled to 44.1 kHz before the prefix test and reran `bash asst_b_v8_run.sh finalci raw && bash asst_b_v8_smoke.sh`. `asst_b_v8_raw.log` shows all six truncated-input checks bit-exact, with identical outputs for the bounded and original buffering implementations. The raw Op. 38 opening has zero error on 20/20 labels in the first 10 s. This check compares prefixes of already resampled audio. `asst_b_v8_smoke.log` and `asst_b_v8_smoke_metrics.json` show PASS, one example tracked, MAE .0098, RTF .1796. This is not the official valid result. File inventory from `(cd ../v8_candidate/yoko-kanno-audio && shasum -a 256 *.py *.npz *.txt *.yaml) >asst_b_v8_sha256.txt`.

For clarity the Op. 38 whole-piece .019802 result in the seedfit experiment is before the final contrast adjustment. The raw check above measures only the opening of the packaged version.

### Tests after freezing v8

`bash asst_b_v8_run.sh plateaufit plateautest plateauci` → `asst_b_v8_{plateaufit,plateautest,plateauci}.log`, `asst_b_v8_plateau_{A,B,odd}.csv`. These files reuse the final v8 reference from the post experiment in the “v7” column. Each new idea compares two settings on A with the same base trees, then carries only one setting to both held-out splits. Intervals are exploratory without multiplicity adjustment. These are local changes to the decision rule. No finite sweep can rule out a better architecture.

`bash asst_b_v8_run.sh gtfinal gtci` → `asst_b_v8_{gtfinal,gtci}.log`, `asst_b_v8_gt_{B,odd}.csv`. Here “v7” also refers to v8. Replace the matched score index by GT through the CNN centre. Recompute the chord templates, tracker history and tempo features with the same final weights and contrast rule, preserving actual audio and clock. The repeated-opening special case was inactive on both splits.

| Frozen v8 change | A | B | odd | Paired-gain assessment |
|---|---:|---:|---:|---|
| Shrink towards monotone probability envelopes, .5 | .029927 | .018525 | .074494 | small gain in all four paired intervals |
| Prefer rising over falling chord energy, .07 | .029871 | .018587 | .074698 | intervals span zero |
| Discount chord size in the pitch maximum, .10 | .029938 | .018574 | .074598 | intervals span zero |
| Prior from median recent tempo, .03 | .030083 | .018531 | .074418 | A worse, cluster gains positive, both recording intervals span zero |
| Suppress weak advances after a rest, .08 | .029916 | .018609 | .074551 | B worse, odd tied |
| Penalize tied support on adjacent events, .10 | .029924 | .018626 | .074527 | intervals span zero |
| Attenuate contrast in quiet audio, .10 | .029952 | .018596 | .074551 | B interval spans zero, odd tied |

The ordinal adjustment shrinks each threshold probability halfway toward the midpoint between its prefix minimum and suffix maximum. It reduces local violations of ordering. Its gains against v8 are .0000716 B (recording [.0000362,.0001099], cluster [.0000338,.0001078]) and .0000568 odd ([.0000035,.0001201], [.0000051,.0001175]). The pulse gain is .0000654 B and .0001329 odd, but worsens A and lacks recording-level confirmation. Source for this table and paragraph is the plateau command above. Each row tracks all recordings. Repeated exploration on these sets weakens any claim of independent confirmation.

To preserve the v8 folder handed off for official valid, the ordinal alternative is separate, in `asst_b_v8_order/yoko-kanno-audio/`. It was not the A winner among these alternatives. Do not use the best held-out point estimate to select a release. `bash asst_b_v8_run.sh orderbuild orderci ordercheck && bash asst_b_v8_smoke.sh ordersmoke` → `asst_b_v8_{orderbuild,orderci,ordercheck,ordersmoke}.log`, `asst_b_v8_ordersmoke_metrics.json`.

From `asst_b_v8_gtci.log`, the shared v8 reporter on the GT tracker gives .021195 B and .093948 odd. Actual minus GT is −.002598 B (recording [−.004102,−.000878], composition [−.004779,.000325]) and −.019397 odd ([−.035761,−.005804], [−.037851,−.004962]). GT eliminates much of B's L error mass (610.46 → 138.97) while increasing A (741.00 → 1398.43) and M (500.99 → 899.63). These signatures condition on the original path. This is strong evidence that the tracker and reporter interact.

From `asst_b_v8_orderci.log`, the ordinal alternative vs original v7 gains .004706 B (recording [.003616,.005869], composition [.002535,.007280]) and .003206 odd ([.001810,.004456], [.001677,.004547]). Its .1-beat accuracies are .962054 and .923746. The paired intervals relative to frozen v8 are reported above.

## Stop-rule decision after the last batch

1. **Causal bound remains open.** Fixed-grid collisions account for only a fraction of v8 MAE. Onset-sampled evaluation and a timestamp different from the physical end of the chunk prevent interpreting the fixed-delay proof as a dataset floor.
2. **Tracking equality remains open.** The GT intervention is worse overall on both splits, with recording intervals excluding zero. Only B's clustered interval includes zero. A clean intervention would have to preserve detection timing while correcting identity.
3. **Reporter equality is not established for v8.** Ordinal smoothing is a small positive comparator. The GT time feature is unavailable to a real follower. Even a tie with every tested causal alternative would establish only an empirical tie.
4. **No lost dev recordings** for the selected contrast model or its ordinal variant, under the stated dev rule. The startup fix is supported by valid, with limited evidence for transfer. This does not guarantee future tracking.
5. **Local plateau only.** Six decisions after the ordinal alternative failed to improve both splits beyond both sets of intervals. One tempo intervention has positive clustered intervals, so a cluster-only criterion would not count those six as a clean plateau. These were parallel comparisons against the same frozen reference, not a sequential test against the ordinal variant. The tracker screen was A-only. I would not claim a global optimum or count the pre-v8 failures towards this criterion.

The tested changes exhaust this round's concrete hypotheses about latency, early attack evidence, tracker calibration, repeated openings, uncertainty and score rhythm. Additional adaptive selection on these recordings would weaken the evidence. Keep the final blind evaluation separate.

## Final verification

The ordinal check in `asst_b_v8_ordercheck.log` matched 97,040/97,040 A frames including GuoE02M, and `asst_b_v8_ordersmoke.log` / `asst_b_v8_ordersmoke_metrics.json` show PASS and RTF .3066 on the same smoke example. Both follow the orderbuild command above. Single-run RTFs include compilation and differ with system load.

`bash asst_b_v8_run.sh targets` → `asst_b_v8_targets.log` checks the final packages' replay decisions on the requested valid examples only. Frozen v8 and ordinal both get 4 total beats (.019802 MAE) on Op. 38 and zero error through the first 10 s. The remaining eligible Vienna valid examples give identical MAEs, .000000 on Chopin Op. 10 No. 3 and .022321 on Schubert. Liszt/CaoJ03M remains difficult, with 145.37 beats (.069288) for frozen v8 and 144.78 (.069010) with ordering. The comparison uses cached activations and score beats, not a substitute for official validation.

`(cd ../v8_candidate/yoko-kanno-audio && shasum -a 256 -c "$F/asst_b_v8_sha256.txt")` verifies the frozen payload, where F is the absolute directory containing this report. `asst_b_v8_verify.log` records this check and the summary consistency checks. No active training or scoring jobs remain.
