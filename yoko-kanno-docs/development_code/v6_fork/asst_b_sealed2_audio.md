# Sealed test 2 · Audio

## Findings

All four methods tracked 108/108 recordings under the official window rule. V7 had the lowest pooled MAE (0.292810 beats), and v8 had the highest accuracy within 0.1 beats (87.487%). The pooled MAE difference for v7 minus v8 was −0.001752 beats. Both paired intervals include zero. V8 improved on v6 by 0.003340 beats, with both paired intervals above zero. The primary tables and paired intervals below give the supporting counts and estimates.

BPSD accounts for 303.81 of the 388.68 additional beats of absolute error in v8 compared with v7. Its recording-level interval favors v7, but the interval clustered by the eight BPSD compositions includes zero. On MusicNet, v8 improved accuracy over v7 by 0.296 percentage points with both intervals excluding zero. The pooled stamp comparison is inconclusive.

**One short failure dominates absolute error.** MusicNet recording `musicnet__1735__schub_D959-4` contributes 74.48% of v8’s error mass. From 89.568 to 95.872 seconds, all methods ran ahead of the labels by a median of 847 beats over 57 consecutive annotations. By 95.903 seconds v8 was within 0.325 beats again. The 30-second medians missed this excursion. The manifest flags nonmonotone labels but marks this recording TRUSTED. The saved predictions alone cannot establish the cause.

The recording stays in every primary result and bootstrap. As a sensitivity check only, omitting it gives pooled MAE of 0.080796 for v6, 0.075677 for v7, 0.077990 for stamp and 0.077476 for v8. The mass breakdown and time series come from `nice -n 15 "$P" -u asst_b_sealed2_outlier.py >asst_b_sealed2_outlier.log` on saved results.

## Scope and reproducibility

One read-only pass on the usable audio manifest. No tuning, candidate edits, benchmark eval run or second pass. This is external testing on cached CNN activations, not an official benchmark run.

- Frozen v7 and v8 passed their own SHA-256 manifests. V6 has no separate digest manifest. I verified its entry point against the archived `v6_fork/submission/solution.py` and the other six files byte-for-byte against the verified v7 copies. See `asst_b_sealed2_sha.log` and the hashes in `asst_b_sealed2_audio.log`.
- From `experiments/v6_fork`, P denotes the absolute path to the project's `.venv-bench/bin/python`. Jobs ran serially at nice 15, with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS and NUMEXPR_NUM_THREADS set to 1, PYTHONDONTWRITEBYTECODE=1 and NUMBA_CACHE_DIR=<scratch>/asst_b-sealed2-numba.
- Preflight `nice -n 15 "$P" -u asst_b_sealed2_audio.py check >asst_b_sealed2_check.log 2>&1` verified the manifest, all 432 usable cache hashes, audio headers, array schemas, the compound-meter boundary and two unsealed 1,000-frame excerpts against all four streaming reporters. No mismatches. The excerpts included one repeated-chord opening. Neither preflight case was from sealed2.
- Single scoring command `nice -n 15 "$P" -u asst_b_sealed2_audio.py run`, logged with start/end dates in `asst_b_sealed2_audio.log`. Outputs are `asst_b_sealed2_audio.csv` and `asst_b_sealed2_paths/` with the evaluated report cells and primary labels. Exclusive output creation prevents accidental repetition. Do not rerun this command.
- Tables and intervals come from `nice -n 15 "$P" -u asst_b_sealed2_report.py >asst_b_sealed2_summary.log 2>&1`. This reads saved results only. It also checks each error mass, MAE, hit count, window failure count and maximum median directly from saved report cells and meter maps without importing a follower.

## Population and scoring

The verified `manifest.json` usable keys and primary `gt_t,gt_b` arrays determine counts. BPSD contributes 32 recordings, 8 canonical compositions and 21,116 beat annotations. MusicNet contributes 76 recordings, 69 compositions and 200,796 note annotations, including one raw fallback. Combined there are 108 recordings and 221,912 annotations across 70 compositions because seven compositions occur in both datasets. These totals supersede the inconsistent estimates in the build notes. The three quarantine keys are excluded. All included rows are TRUSTED or REVIEW, with no matching entries in the dev offset map. No secondary labels or new offsets were used. BPSD's beat labels need not coincide with a played note, so the two datasets probe different target distributions.

The cache supplies float16 onsets cast to float32, score beat and pitch arrays, and the meter map. The replay uses the existing 50 Hz clock with frame f reported at f/50 + .120 s and the initial score position before the first CNN result. It uses the common frozen Viterbi path and v6 projection, the earlier vectorized feature replay from `asst_b_audio_sweep.py` and `asst_b_audio2.py`, and the frozen tree decision kernels. For a repeated score opening v8 uses its packaged follower step. Only queried report cells are retained. The labels never enter a reporter. This follows the dev replay through cached frames, without simulating benchmark queue termination.

Flux uses the manifest's raw `audio_rel` under `external_data`, loaded mono with `librosa.load(sr=None)` and, when needed, `librosa.resample` to 44.1 kHz as in Matchmaker. The BPSD onset cache itself was generated by the dataset builder with polyphase upsampling. V8 sees only delivered audio, whose last sample ends 40 ms after the nominal report stamp. The extra **stamp** row uses the previously fitted stamp-limited spectral reporter from the non-live mode of `asst_b_v8_build.py`. Its flux ends at the stamp. This is an empirical comparison, since its weights, threshold, chord correction and startup logic also differ from final v8. It does not isolate a causal effect of those 40 ms.

MAE, mass and accuracy use absolute denominator-note beat errors at the last report at or before each annotation. Accuracy counts errors ≤0.1. Tracking alone uses `matchmaker_eval.verify_tracking.check_tracking` and `musical_beat_factors` at each reference beat. For every unique onset, compute the median in the forward 30 s window including its endpoint. Stop after the first window reaching the final onset. Any median >1 musical beat loses the recording.

## Primary results

Every usable recording contributes to the error and accuracy columns, including tracking failures. Each primary annotation receives equal weight.

| Dataset | Method | Tracked | Annotations | MAE | Acc@0.1 | Error mass |
|---|---|---:|---:|---:|---:|---:|
| bpsd | v6 | 32/32 | 21,116 | 0.127063 | 85.987% | 2,683.07 |
| bpsd | v7 | 32/32 | 21,116 | 0.119589 | 86.366% | 2,525.25 |
| bpsd | stamp | 32/32 | 21,116 | 0.131696 | 84.329% | 2,780.89 |
| bpsd | v8 | 32/32 | 21,116 | 0.133977 | 83.804% | 2,829.05 |
| musicnet | v6 | 76/76 | 200,796 | 0.315867 | 86.809% | 63,424.82 |
| musicnet | v7 | 76/76 | 200,796 | 0.311026 | 87.578% | 62,452.84 |
| musicnet | stamp | 76/76 | 200,796 | 0.312294 | 87.759% | 62,707.40 |
| musicnet | v8 | 76/76 | 200,796 | 0.311449 | 87.875% | 62,537.72 |
| pooled | v6 | 108/108 | 221,912 | 0.297901 | 86.730% | 66,107.89 |
| pooled | v7 | 108/108 | 221,912 | 0.292810 | 87.463% | 64,978.09 |
| pooled | stamp | 108/108 | 221,912 | 0.295109 | 87.432% | 65,488.29 |
| pooled | v8 | 108/108 | 221,912 | 0.294562 | 87.487% | 65,366.77 |
 
## Paired 95% intervals

Each difference is the named comparator minus v8. Positive MAE means v8 reduced error. Negative accuracy or tracking differences mean v8 improved those rates. Rate differences are percentage points. The bootstrap draws whole recordings or canonical compositions with replacement, using identical weights across models, then recomputes pooled metrics. There are 10,000 draws per dataset and unit, NumPy seed 42, percentile limits. A pooled composition draws its recordings across both datasets together. The small number of BPSD clusters limits precision. Degenerate intervals describe only the observed sample.

| Dataset | Difference | Resampling | MAE in beats | Acc@0.1 in pp | Tracking in pp |
|---|---|---|---:|---:|---:|
| bpsd | v7 − v8 | recording | -0.014388 [-0.028538, -0.001784] | +2.562038 [+0.089588, +5.290572] | +0.000000 [+0.000000, +0.000000] |
| bpsd | v6 − v8 | recording | -0.006914 [-0.020768, +0.006237] | +2.183179 [-0.497077, +5.064312] | +0.000000 [+0.000000, +0.000000] |
| bpsd | stamp − v8 | recording | -0.002281 [-0.004465, +0.000107] | +0.525668 [+0.022972, +0.959191] | +0.000000 [+0.000000, +0.000000] |
| bpsd | v7 − v8 | composition | -0.014388 [-0.026704, +0.000517] | +2.562038 [-0.503876, +4.899862] | +0.000000 [+0.000000, +0.000000] |
| bpsd | v6 − v8 | composition | -0.006914 [-0.013684, +0.004549] | +2.183179 [-0.462963, +4.011073] | +0.000000 [+0.000000, +0.000000] |
| bpsd | stamp − v8 | composition | -0.002281 [-0.004518, +0.001877] | +0.525668 [-0.372127, +0.992393] | +0.000000 [+0.000000, +0.000000] |
| musicnet | v7 − v8 | recording | -0.000423 [-0.001683, +0.000950] | -0.296321 [-0.570543, -0.030733] | +0.000000 [+0.000000, +0.000000] |
| musicnet | v6 − v8 | recording | +0.004418 [+0.002333, +0.006596] | -1.066256 [-1.440315, -0.711679] | +0.000000 [+0.000000, +0.000000] |
| musicnet | stamp − v8 | recording | +0.000845 [+0.000135, +0.001567] | -0.116038 [-0.228716, +0.004661] | +0.000000 [+0.000000, +0.000000] |
| musicnet | v7 − v8 | composition | -0.000423 [-0.001696, +0.000937] | -0.296321 [-0.580494, -0.013410] | +0.000000 [+0.000000, +0.000000] |
| musicnet | v6 − v8 | composition | +0.004418 [+0.002396, +0.006597] | -1.066256 [-1.450289, -0.705000] | +0.000000 [+0.000000, +0.000000] |
| musicnet | stamp − v8 | composition | +0.000845 [+0.000149, +0.001619] | -0.116038 [-0.234404, +0.004538] | +0.000000 [+0.000000, +0.000000] |
| pooled | v7 − v8 | recording | -0.001752 [-0.003940, +0.000047] | -0.024334 [-0.383498, +0.410328] | +0.000000 [+0.000000, +0.000000] |
| pooled | v6 − v8 | recording | +0.003340 [+0.000798, +0.005678] | -0.757057 [-1.192600, -0.252138] | +0.000000 [+0.000000, +0.000000] |
| pooled | stamp − v8 | recording | +0.000548 [-0.000155, +0.001274] | -0.054977 [-0.168881, +0.067157] | +0.000000 [+0.000000, +0.000000] |
| pooled | v7 − v8 | composition | -0.001752 [-0.004290, +0.000339] | -0.024334 [-0.452384, +0.491143] | +0.000000 [+0.000000, +0.000000] |
| pooled | v6 − v8 | composition | +0.003340 [+0.001255, +0.005599] | -0.757057 [-1.226137, -0.255697] | +0.000000 [+0.000000, +0.000000] |
| pooled | stamp − v8 | composition | +0.000548 [-0.000245, +0.001392] | -0.054977 [-0.188718, +0.073859] | +0.000000 [+0.000000, +0.000000] |
 
## Five worst v8 recordings

MASS ranks by total contribution to the error numerator. MAE ranks by average error within the recording. The worst 30 s median uses musical beats.

| Dataset | Rank by | Rank | Recording | N | Error mass | MAE | Worst 30 s | Tracked |
|---|---|---:|---|---:|---:|---:|---:|---|
| bpsd | MASS | 1 | `bpsd__Beethoven_Op106-01_FJ62` | 1,632 | 644.61 | 0.394981 | 0.5000 | yes |
| bpsd | MASS | 2 | `bpsd__Beethoven_Op106-01_WK64` | 1,632 | 371.45 | 0.227604 | 0.5000 | yes |
| bpsd | MASS | 3 | `bpsd__Beethoven_Op106-01_AS35` | 1,632 | 304.09 | 0.186327 | 0.3320 | yes |
| bpsd | MASS | 4 | `bpsd__Beethoven_Op106-01_FG58` | 1,632 | 228.08 | 0.139754 | 0.0000 | yes |
| bpsd | MASS | 5 | `bpsd__Beethoven_Op014No1-01_FJ62` | 884 | 224.09 | 0.253491 | 0.5000 | yes |
| bpsd | MAE | 1 | `bpsd__Beethoven_Op106-01_FJ62` | 1,632 | 644.61 | 0.394981 | 0.5000 | yes |
| bpsd | MAE | 2 | `bpsd__Beethoven_Op027No2-01_AS35` | 138 | 46.37 | 0.335994 | 0.3340 | yes |
| bpsd | MAE | 3 | `bpsd__Beethoven_Op014No1-01_FJ62` | 884 | 224.09 | 0.253491 | 0.5000 | yes |
| bpsd | MAE | 4 | `bpsd__Beethoven_Op106-01_WK64` | 1,632 | 371.45 | 0.227604 | 0.5000 | yes |
| bpsd | MAE | 5 | `bpsd__Beethoven_Op027No1-01_AS35` | 348 | 75.94 | 0.218224 | 0.1250 | yes |
| musicnet | MASS | 1 | `musicnet__1735__schub_D959-4` | 6,601 | 48,685.43 | 7.375462 | 0.0000 | yes |
| musicnet | MASS | 2 | `musicnet__1760__schub_D958-4` | 7,059 | 1,219.07 | 0.172697 | 0.0000 | yes |
| musicnet | MASS | 3 | `musicnet__2473__beeth_son_3-4` | 4,173 | 1,051.50 | 0.251977 | 0.3750 | yes |
| musicnet | MASS | 4 | `musicnet__2441__beeth_son_29-1` | 8,018 | 1,035.31 | 0.129124 | 0.2500 | yes |
| musicnet | MASS | 5 | `musicnet__1766__schub_D935-4` | 4,526 | 777.53 | 0.171793 | 0.0000 | yes |
| musicnet | MAE | 1 | `musicnet__1735__schub_D959-4` | 6,601 | 48,685.43 | 7.375462 | 0.0000 | yes |
| musicnet | MAE | 2 | `musicnet__2473__beeth_son_3-4` | 4,173 | 1,051.50 | 0.251977 | 0.3750 | yes |
| musicnet | MAE | 3 | `musicnet__2411__beeth_son_13-2` | 1,334 | 245.00 | 0.183658 | 0.0000 | yes |
| musicnet | MAE | 4 | `musicnet__1760__schub_D958-4` | 7,059 | 1,219.07 | 0.172697 | 0.0000 | yes |
| musicnet | MAE | 5 | `musicnet__1766__schub_D935-4` | 4,526 | 777.53 | 0.171793 | 0.0000 | yes |
| pooled | MASS | 1 | `musicnet__1735__schub_D959-4` | 6,601 | 48,685.43 | 7.375462 | 0.0000 | yes |
| pooled | MASS | 2 | `musicnet__1760__schub_D958-4` | 7,059 | 1,219.07 | 0.172697 | 0.0000 | yes |
| pooled | MASS | 3 | `musicnet__2473__beeth_son_3-4` | 4,173 | 1,051.50 | 0.251977 | 0.3750 | yes |
| pooled | MASS | 4 | `musicnet__2441__beeth_son_29-1` | 8,018 | 1,035.31 | 0.129124 | 0.2500 | yes |
| pooled | MASS | 5 | `musicnet__1766__schub_D935-4` | 4,526 | 777.53 | 0.171793 | 0.0000 | yes |
| pooled | MAE | 1 | `musicnet__1735__schub_D959-4` | 6,601 | 48,685.43 | 7.375462 | 0.0000 | yes |
| pooled | MAE | 2 | `bpsd__Beethoven_Op106-01_FJ62` | 1,632 | 644.61 | 0.394981 | 0.5000 | yes |
| pooled | MAE | 3 | `bpsd__Beethoven_Op027No2-01_AS35` | 138 | 46.37 | 0.335994 | 0.3340 | yes |
| pooled | MAE | 4 | `bpsd__Beethoven_Op014No1-01_FJ62` | 884 | 224.09 | 0.253491 | 0.5000 | yes |
| pooled | MAE | 5 | `musicnet__2473__beeth_son_3-4` | 4,173 | 1,051.50 | 0.251977 | 0.3750 | yes |
