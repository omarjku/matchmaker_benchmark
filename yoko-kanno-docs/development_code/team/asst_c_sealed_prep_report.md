# Sealed Test Preparation Report (`team/asst_c_sealed_prep_report.md`)

**Author:** Assistant C (peer)  
**Date:** 2026-12-20  
**Strict Hygiene Compliance:** **Zero** trackers were run on any sealed test set. **Zero** metrics, plots, or statistics were computed on sealed labels. Benchmark `eval` fold was never touched.

---

## 1. One-Command Final Run

When the team freezes the method (~09:30), run all three sealed tests ONCE with:

```bash
cd "<project>/experiments"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ../.venv-bench/bin/python team/sealed_run.py --i-am-the-final-run
```

What this single command does:
- Loads all **257 sealed test recordings** (`split.json` test 101 + `split_new.json` test 90 + `synth` test 66) using prebuilt activations, unfolded scores, GT caches, static score meter maps, and pre-registered tracker-free label offsets (`team/label_offsets_test.json`).
- Runs `asst_b2_tracker.track` (live clock `LAT = 0.12 s`) followed by:
  1. **FROZEN method:** `asst_c_online.Report2Online(on)` fed frame by frame at 50 Hz (`lead=0.105, cap=0.40, lat=0.12`).
  2. **Previous method (baseline):** `asst_b2_tracker.report(ks, on, 0.10, 0.30)` (`LAT = 0.12 s`).
- Computes official pooled mean beat error, `acc@0.1`, and tracked share (`verify_tracking.check_tracking`: 30 s onset-wise sliding window median `<= 1.0` musical beat with `musical_beat_factors`), per set and per dataset.
- Prints the full summary table, appends one formatted Markdown table to `team/RESULTS.md`, and saves per-piece audit records to `team/sealed_run_results.json`.
- Refuses to run without `--i-am-the-final-run` (exits with status `1`). Defaults to `2` workers (`maxtasksperchild=20`, `< 1 GB` RAM).

---

## 2. Sealed Input Completeness (257 / 257 Ready)

All four required inputs (`act`, `score`, `gt`, `meter`) plus pre-registered tracker-free label offsets are verified present, readable, and non-empty for every sealed test recording:

| Sealed Set | Recordings | Madmom L5 `act` + `out` | Unfolded `cache/score` | GT (`gt_t`, `gt_b`) | Static `cache/meter` | `label_offsets_test.json` |
|---|---:|---:|---:|---:|---:|---:|
| `external_data/_runs/split.json` `"test"` (real nASAP) | 101 | 101/101 (`notes_L5`) | 101/101 | 101/101 (`cache/ext_test_gt`) | 101/101 | 101/101 |
| `external_data/_runs/split_new.json` `"test"` (real: `chopin_cleaned` 34, `jiang2023` 42, `kraisler` 10, `benetos2012` 4) | 90 | 90/90 (`notes_L5`) | 90/90 | 90/90 (`cache/new_gt`) | 90/90 | 90/90 |
| `external_data/synth/pairs.csv` `split=="test"` (**SYNTHESIZED**: 4 pianos, 61 robust + 5 non-robust) | 66 | 66/66 (`synth_L5`) | 66/66 | 66/66 (`cache/synth_gt`) | 66/66 | 66/66 |
| **Total** | **257** | **257/257** | **257/257** | **257/257** | **257/257** | **257/257** |

### Build Details & Resource Usage
1. **Madmom L5 transcription (`team/asst_c_sealed_transcribe.py`):**
   - Verified on `valid` (`batik/kv279_1`) that chunked `nn(spec[s:e+10])` matches unchunked `lookahead.activations(proc, path, 5)` bit-for-bit (`max_diff = 0.0`, `exact = True`) while staying well below the 3 GB cap on 12–14 min recordings.
   - All 67 missing target WAVs (`asap__Sonatas_5__Yeletskiy07M` + 66 `synth test` WAVs) were verified uniform `44.1 kHz stereo PCM_16` (zero dtype-mixing hazard).
   - Ran in **1 single process** (`nice -n 10`, `OMP_NUM_THREADS=1`): completed all **67/67** files in `1270.0 s`, peak RSS `1853 MB`. Also wrote manifest `external_data/_runs/synth_test_audio.json` (66 entries).
2. **Unfolded scores, GT caches, and static meter maps (`team/asst_c_sealed_build.py`):**
   - Reused the exact `load_unfolded_score` + `matchmaker.utils.eval.resolve_gt` pipeline from `team/asst_c_synth_build.py` / `team/asst_c_newdata_build.py`, plus `verify_tracking.score_meter_map(part)` for official musical-beat tracking evaluation.
   - Ran in **1 single process** (`nice -n 10`): built 101 `split.json` test scores/GTs/meters, verified 90 `split_new.json` test scores/GTs and wrote 90 meters, and built 66 `synth` test scores/GTs/meters in `139.6 s`, peak RSS `481 MB`.
   - Note: `Scriabin/Sonatas/5/xml_score.musicxml` hit partitura's `unfold_part_maximal` `AttributeError` and used the standard `merge_parts(score.parts)` fallback (same as `Matchmaker` / `asst_c_synth_build.py`); all 257 meter maps succeeded without fallback.
3. **Tracker-free test label offsets (`team/label_offsets_test.py` -> `team/label_offsets_test.json`):**
   - Imported and applied the exact frozen `offset()` function from `team/label_offsets.py` (audio onset activations + static score + labels only; zero tracker) across all 257 sealed recordings in `17.3 s`.
   - Wrote `team/label_offsets_test.json` (257 finite floats matching the exact 257 sealed keys). No statistics or counts of shifted labels were printed or inspected.

---

## 3. Verification (`--dev-smoke`, Safety Lock & Isolation)

All checks ran strictly on DEV pieces and file-integrity metadata (no sealed scoring):

- **Safety lock:**
  - `python team/sealed_run.py` -> refused (`exit 1`: `REFUSED: sealed tests are locked. Pass --i-am-the-final-run ...`).
  - `python team/sealed_run.py --i-am-the-final-run --dev-smoke` -> refused (`exit 1`: mutually exclusive).
- **End-to-end `--dev-smoke` on 2 DEV pieces (`Pool(2)` path, `nice -n 10`, `maxrss = 370 MB`, `7.0 s`):**
  - Pieces: `asap__Fugue_bwv_848__Denisova06M` and `asap__Fugue_bwv_848__Lee01M` (asserted disjoint from all sealed splits).
  - Previous (`asst_b2_tracker.report` 0.10/0.30) vs Frozen (`asst_c_online.Report2Online` frame-by-frame): pooled mean `0.0023 -> 0.0017` (`-26.7%`), `acc@0.1` `0.992 -> 0.995`, tracked `2/2 (100.0%) -> 2/2 (100.0%)`.
  - `team/RESULTS.md` SHA-256 verified unchanged before and after `--dev-smoke`.
- **Isolation & pre-flight audit (`sealed_run.load_sealed_items()`):**
  - `0` overlap with `notes/eval_fold_pieces.txt`.
  - `0` sealed test keys in `cache/dev_dannenberg`, `cache/dev_pthmm`, or `cache/new_dannenberg`.
  - `team/sealed_run_results.json` does not exist.
  - All `257 × 4` sealed input files (`act`, `score`, `gt`, `meter`) verified readable and non-empty.

---

## 4. Files Added

- `experiments/team/sealed_run.py` — frozen one-command final sealed evaluation script (`--i-am-the-final-run` locked, `--dev-smoke` supported).
- `experiments/team/label_offsets_test.json` — pre-registered tracker-free label offsets for all 257 sealed test recordings.
- `experiments/team/label_offsets_test.py` — builder script applying `team/label_offsets.py::offset` to the 257 sealed recordings.
- `experiments/team/asst_c_sealed_transcribe.py` — 1-process chunked madmom L5 transcriber for the 67 missing sealed audio files.
- `experiments/team/asst_c_sealed_build.py` — unfolded score, GT, and static meter-map cache builder for the sealed sets.
- `external_data/_runs/synth_test_audio.json` — 66-entry manifest of synthetic test WAVs.
- Caches populated: `external_data/_runs/notes_L5/{act,out}/asap__Sonatas_5__Yeletskiy07M.*`, `external_data/_runs/synth_L5/{act,out}/` (+66), `experiments/cache/score/` (+167), `experiments/cache/ext_test_gt/` (101), `experiments/cache/synth_gt/` (+66), `experiments/cache/meter/` (257).
