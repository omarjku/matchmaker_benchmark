# Shorter CNN look-ahead on the v5 follower

**Keep five frames for pooled MAE.** Three frames save 40 ms and improve live accuracy within 0.1 beat by 1.44 percentage points, but increase pooled error by 2.02% versus cached v5. One frame saves 80 ms and loses alignment badly on 13 of 122 dev B pieces.

## Results

Pooled mean absolute error in beats, lower is better. The live reporter runs at 50 Hz. The separate 100 Hz replay matches the published v5 comparison of 0.0286. Both use the same frozen leads.

| Look-ahead | Availability L | Lead | Dev A live | Dev B live | B within 0.1 beat, live | B pieces over 1 beat MAE, live | Dev B 100 Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| v5 cached, 5 | 120 ms | 105 ms | 0.053510 | 0.028824 | 93.25% | 0 | 0.028632 |
| Fresh audio, 5 | 120 ms | 105 ms | 0.053568 | 0.028774 | 93.26% | 0 | 0.028585 |
| Fresh audio, 3 | 80 ms | 65 ms | 0.058540 | 0.029405 | 94.69% | 0 | 0.029664 |
| Fresh audio, 1 | 40 ms | 45 ms | 5.590393 | 0.667060 | 84.27% | 13 | 0.667336 |

At 100 Hz, three frames cost 3.72% versus the rounded 0.0286 reference (3.60% versus the reproduced v5). One frame gives 23.3 times the reference error. With identical fresh audio preprocessing, three frames cost 2.19% live versus five, despite improving median piece MAE from 0.01028 to 0.00901 beats. Of 122 pieces, 59 improved, 48 worsened and 15 tied.

## Protocol

- Used `team/dev.py dev_sets()` with `LABELFIX=1`, applying `team/label_offsets.json` to ground-truth times. Tuned on dev A only (146 pieces, 248,481 points). Scored all frozen settings together once on dev B (122 pieces, 160,887 points) with `fastpred.eval_path`.
- Averaged audio channels and resampled to 44.1 kHz where needed. For output frame g and look-ahead k, kept spectra g−5 through g+k and repeated g+k for the remaining 5−k slots. The batched onset head agreed with the submission CNN on 126 dev A windows across both sample rates to within 0.0000012 absolute probability. The fresh five-frame control uses the same pipeline.
- Used the benchmark availability time g/50 + (k+1)/50 seconds, including the fixed 20 ms clock offset. These savings measure earlier CNN output availability. No slowdown-specific recovery time was measured.
- Fixed `asst_c_vtrack2.track` and `asst_c_online.Report2Online` with `w_geom=0.65`, `geom_tau=2.5` and other v5 defaults. Minimized live pooled MAE over reporter lead in 5 ms steps, 25–105 ms for three frames and 0–85 ms for one. Replayed `asst_c_predict.report2` at 100 Hz with those same leads.
