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
