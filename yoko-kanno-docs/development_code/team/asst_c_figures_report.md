# Figures & Fact Sheet Report (`team/asst_c_figures_report.md`)

**Author:** Assistant C (peer engineer)  
**Deliverables:**
- Reproducible script: `experiments/team/asst_c_figures.py`
- 6 paper-ready PNG figures (150 dpi, colour-blind safe Okabe-Ito palette + redundant hatching/markers, sized for two-column paper readability) in `reports/figures/`:
  1. `reports/figures/fig1_pipeline.png` (`957 × 385` px, `150` dpi)
  2. `reports/figures/fig2_iterations.png` (`1015 × 551` px, `150` dpi)
  3. `reports/figures/fig3_per_dataset.png` (`945 × 532` px, `150` dpi)
  4. `reports/figures/fig4_example_piece.png` (`945 × 624` px, `150` dpi)
  5. `reports/figures/fig5_robustness.png` (`1174 × 587` px, `150` dpi)
  6. `reports/figures/fig6_error_decomposition.png` (`1243 × 604` px, `150` dpi)
- Numbered fact sheet (no paper prose): `reports/REPORT_FACTS.md` (`55` numbered facts, each with exact number, source file, and split; Section I holds explicit `[TBD]` placeholders for all `257` sealed test recordings and the benchmark eval fold).

---

## 1. Figure-by-Figure Manifest & Source-of-Truth Verification

| # | File | Content | Data Sources Loaded / Cited | Split(s) |
|---|---|---|---|---|
| 1 | `reports/figures/fig1_pipeline.png` | 5-stage causal pipeline (`Audio Stream → NumPy Onset CNN → Score-Informed HMM (vtrack2) → Next-Onset Reporter (Report2Online) → Position`) + static unfolded MusicXML score input + causality/runtime notes | `code/matchmaker_benchmark/submissions/yoko-kanno-audio/{solution.py,piano_cnn.py,si_online.py}`, `experiments/team/asst_c_online_report.md`, `results/runs/valid/yoko-kanno-audio-v4/metrics.json` | System spec + `valid (20)` RTF `0.088` |
| 2 | `reports/figures/fig2_iterations.png` | Log-scale mean beat error across 11 iterations (`arzt_tempo 0.360 → v4 0.0217`, `16.6×`), Leaderboard `#43` (`0.101`) line, and held-out `dev B` (`0.263 → 0.146` pre-GT-fix, vertical measurement-fix arrow at `v2` for 23 shifted dev B pieces, `0.0336 → 0.0302 → 0.0295` post-GT-fix) | `results/runs/valid/{arzt_tempo-audio,yoko-kanno-audio-v3,yoko-kanno-audio-v4}/metrics.json`, `experiments/team/RESULTS.md`, `experiments/team/asst_c_predict_report.md`, `experiments/team/asst_c_vtrack2_report.md`, `experiments/team/label_offsets.json` | `valid (20)` & `dev fold B (122)` |
| 3 | `reports/figures/fig3_per_dataset.png` | Two-panel comparison of `yoko-kanno-audio-v4` vs course baseline `arzt_tempo-audio` across `ASAP (n=10)`, `Batik (n=6)`, `Vienna (n=4)`, and `Pooled (n=20)`: (a) log-scale mean beat error + tracked counts, (b) `acc@0.1` (%) | Loaded directly from `code/matchmaker_benchmark/results/runs/valid/{arzt_tempo-audio,yoko-kanno-audio-v4}/metrics.json` | `valid (20)` |
| 4 | `reports/figures/fig4_example_piece.png` | Score position over time (ground truth vs live 50 Hz `v4` at `LAT=0.12 s`) + zoomed *Allegro → Lento* inset (`38–56 s`) + signed beat error (`v4 − GT`) strip for `asap__Etudes_op_25_10__Guo02M` (`mean_b=0.0487`, `med=0.0000`, `acc@0.1=89.6%`, `acc@0.5=97.6%`, `n=963`) | Computed by `team/asst_c_figures.py` via `dev.dev_sets()` fold B + `asst_c_vtrack2.track` + `asst_c_online.Report2Online` (asserted in `dev B`, disjoint from `split.json["test"]`, `0.0 s` GT clock offset) | `dev fold B` (held-out, 1 piece) |
| 5 | `reports/figures/fig5_robustness.png` | Horizontal bars for 20-piece DEV fold B audio stress test (`clean 0.0391`, `pause_3s 0.0397`, `stretch 0.9×/1.1× 0.0453/0.0543`, `skip_2s 0.0708`, `snr30/20/10 0.0451/0.0635/0.2482`) with `acc@0.1`, tracked counts, and bottom callout noting literal-resampling pitch-shift collapse (`0/20`, `348.3 / 388.5 b`) & `snr10` tracked-only mean (`0.1188 b`) | Loaded directly from `experiments/team/asst_c_robust_results.json` (verified bit-identical to `experiments/team/asst_c_robust_report.md` Sec. 2.2) | `dev fold B stress subset (20)` |
| 6 | `reports/figures/fig6_error_decomposition.png` | Two-panel real vs perfect-tracker decomposition: (a) exact `team/ceiling.py` baseline (`v2` vs best `C.report` grid on `valid 20`, `dev B 122`, `dev A 146`, `new dev 86`), (b) final `v4` vs lowered `report2` perfect-tracker grid floor (`dev B 122`, `dev A 146`, `new odd 32`, `new even 54`), with footnote explaining the `~40 ms` CNN early-edge effect | `experiments/team/RESULTS.md` (Update 02:25), `experiments/team/ceiling.py`, `experiments/team/asst_c_predict_report.md` (Sec. 1B), `experiments/team/asst_c_vtrack2_report.md` (Sec. 3B) | `valid (20)`, `dev A (146)`, `dev B (122)`, `new dev (86)` |

---

## 2. Visual QA, Accessibility & Compliance Checks

- **Visual inspection:** All 6 PNGs were rendered, opened, and inspected visually; two refinement passes removed all label collisions (box wrapping in `fig1`, legend/arrow spacing in `fig2`, top shared legends in `fig3`/`fig6`, curve-label clearance in `fig4`, bottom note strip in `fig5`, and staggered close-bar values in `fig6`).
- **Colour-blind safety:** Strict Okabe-Ito palette (`#0072B2`, `#D55E00`, `#009E73`, `#E69F00`, `#56B4E9`, `#CC79A7`) paired with redundant visual encodings (hatching `///`, dashed vs solid lines, open vs filled markers).
- **Resolution & format:** All 6 files verified `150` dpi PNG via Pillow (`Image.open(...).info["dpi"]`).
- **Hygiene & resources:** Zero sealed test recordings (`split.json["test"]`, `split_new.json["test"]`, `synth test`) and zero eval-fold recordings were loaded or scored; `team/asst_c_figures.py` asserts `key in fb` and `key not in test_keys`. Executed strictly single-threaded (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, 1 worker, `nice -n 10`).

---

## 3. Reproduction Command

```bash
cd "<project>/experiments"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ../.venv-bench/bin/python team/asst_c_figures.py
```
