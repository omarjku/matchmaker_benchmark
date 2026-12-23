# Run-2 External Datasets Preparation Report (`asst_c_newdata`)

Prepared 2026-12-19 / 2026-12-20 by Assistant C.
Pipeline script: `experiments/team/asst_c_newdata_build.py`. Per-piece GT stats: `experiments/team/asst_c_newdata_gt_stats.json`.

---

## 1. Counts per dataset and split

Frozen composition-level split: `external_data/_runs/split_new.json` (seed `20261219`, written first before any follower run and never modified).
ID convention: `cc/<folder>/<perf>` (`chopin_cleaned`), `jiang2023/<id>`, `kraisler/<id>`, `benetos2012/<id>`; cache key = `id.replace("/", "__")`.

| Dataset | `pairs.csv` rows | Flag-skipped | Kept | Dev comps / recs | Test comps / recs | Dev hrs | Test hrs | Dev GT pts | Test GT pts | GT onset cov (med, min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `chopin_cleaned` | 103 | 29 | 74 | 21 / 40 | 21 / 34 | 3.78 | 3.42 | 54,004 | 43,550 | dev 99.2% (83.4%), test 98.9% (87.7%) |
| `jiang2023` | 83 | 0 | 83 | 4 / 41 | 3 / 42 | 0.54 | 0.40 | 3,379 | 2,600 | dev 100.0% (100.0%), test 100.0% (100.0%) |
| `kraisler` | 20 | 0 | 20 | 10 / 10 | 10 / 10 | 0.22 | 0.20 | 2,470 | 1,957 | dev 99.5% (96.5%), test 99.4% (92.3%) |
| `benetos2012` | 7 | 0 | 7 | 3 / 3 | 4 / 4 | 0.05 | 0.06 | 571 | 700 | dev 96.9% (93.7%), test 93.8% (91.6%) |
| **Total** | **213** | **29** | **184** | **38 / 94** | **38 / 90** | **4.59** | **4.08** | **60,424** | **48,807** | **exact 50/50 over compositions** |

Notes on counts and split hygiene:
- `jiang2023` has **83** recordings in `pairs.csv` and on disk (`ASST_C_NEWDATA.md` mentioned ~90 in passing; `MANIFEST.md` also states 83).
- **Flag-skipped rows (29 total, all in `chopin_cleaned`)**:
  - 4 rows overlapping eval/valid compositions: `cc/Schumann/Toccata_repeat/Zhdanov06` (`same_comp_as_eval`), `cc/Chopin/Ballades/2/GuoE04` (`same_comp_as_eval_or_valid:vienna_Chopin_op38`), `cc/Mozart/Piano_Sonatas/12-2/MunA04` and `WuuE03` (`same_comp_as_eval_or_valid:batik_K332`).
  - 25 additional rows flagged `low_alignment_coverage` (`matched_frac < 0.80`; 26 total including `WuuE03`). Static note-count audit confirmed severe structural/audio-cut mismatches among these (e.g. `Beethoven/11-1/MaximovI02` has 3.02x note ratio / 22 min multi-movement cut; `Schubert/Impromptu_op.90_D.899/2/FaB06` has 1.79x note ratio; `Chopin/Sonata_2/1st_no_repeat/KaszoS13` has 1.41x repeat mismatch). All 74 kept rows have `matched_frac >= 0.80` and `0.75 <= perf_notes / unfolded_xml_notes <= 1.25`.
- **Cross-split leak prevention with `external_data/_runs/split.json`**:
  - Repeat variants (`Schubert/Piano_Sonatas/894-2` and `894-2_no_repeat`) were collapsed into one composition before splitting.
  - Compositions in `chopin_cleaned` whose `asap_title` already appears in `split.json["dev"]` (8 compositions) were locked to `split_new.json["dev"]`; those in `split.json["test"]` (7 compositions) were locked to `split_new.json["test"]`. Remaining unlocked compositions were shuffled with seed `20261219` to hit exact 21/21 composition balance. Zero composition overlap exists between `dev` and `test` across both `split.json` and `split_new.json`.
- **Strict test isolation**: No follower (neither Dannenberg nor SI-HMM) was ever run on any of the 90 `test` recordings.

### Composition splits for the 3 smaller datasets
- `jiang2023` dev (4): `CarelessLove`, `CielitoLindo`, `OverTheWaves`, `SheWoreAYellowRibbon` (41 recs).
  `jiang2023` test (3): `LavendersBlue`, `TheBlues`, `TheEntertainer` (42 recs).
- `kraisler` dev (10): `02, 03, 05, 06, 09, 11, 13, 15, 17, 18`.
  `kraisler` test (10): `01, 04, 07, 08, 10, 12, 14, 16, 19, 20`.
- `benetos2012` dev (3): `Disklavier_01_G1_A2`, `Disklavier_02_G1_A3`, `Disklavier_04_G1_B3`.
  `benetos2012` test (4): `Disklavier_03_G1_B1`, `Disklavier_05_G2_A3`, `Disklavier_06_G2_B2`, `Disklavier_07_G2_C3`.

---

## 2. Artifacts produced (100% complete)

| Artifact | Path | Dev | Test | Format / Notes |
|---|---|---:|---:|---|
| Split file | `external_data/_runs/split_new.json` | 94 | 90 | `{"dev": [...], "test": [...]}` |
| Audio list | `external_data/_runs/new_audio.json` | 94 | 90 | `[{"key", "audio"}, ...]` |
| Madmom L5 activations | `external_data/_runs/notes_L5/act/<key>.npz` | 94/94 | 90/90 | `onset`, `frame` (`float16`, 50 fps, 88 keys) |
| Madmom L5 decoded notes | `external_data/_runs/notes_L5/out/<key>.json` | 94/94 | 90/90 | `{"notes": [[on, pitch, vel, off], ...]}` |
| Unfolded score caches | `experiments/cache/score/<key>.npz` | 94/94 | 90/90 | `onset` (`float64`), `pitch` (`int64`), partitura unfolded |
| Ground truth staging | `experiments/cache/new_gt/<key>.npz` | 94/94 | 90/90 | `gt_t`, `gt_b` (`float64`, sorted & consecutive-deduped) |
| **Dev follower cache** | `experiments/cache/new_dannenberg/<key>.npz` | **94/94** | **0** | Exact `dev_dannenberg` schema: `t_ev, b_ev, composer, dataset, onsets, gt_t, gt_b, heard` (`test_leak = 0`) |
| Test inputs (no follower) | `experiments/cache/new_test_inputs/<key>.npz` | 0 | 90/90 | `composer, dataset, onsets, gt_t, gt_b, heard` (no `t_ev`/`b_ev`) |

---

## 3. Ground truth methodology and reliability per dataset

All GT pairs `(gt_t, gt_b)` follow the exact `matchmaker.utils.eval.gt_from_match` convention (stable sort by `gt_t`, drop consecutive duplicate `gt_b`). Score beats come from `partitura.score.unfold_part_maximal(..., ignore_leaps=False)` + `merge_parts`, matching `Matchmaker.__init__` and `experiments/cache_scores.py`.

1. **`benetos2012` (7 pieces) — Reliability: VERY HIGH (gold standard)**
   - **Method**: Aligned `mod/Disklavier_*_correct.mid` (Ewert 2016 manually corrected Disklavier GT, excluding false alarms) directly to `original/Score_*.mid` via `parangonar.AutomaticNoteMatcher`.
   - **Verification**: Across all 7 pieces, `len(correct) + len(missed) == len(score)` **exactly**, and parangonar achieved a **100.0% (1,502 / 1,502) pitch-verified bijection** (`matched == len(correct)`, 100% pitch match, unmatched score note pitch multiset equals `missed.mid` identically on all 7 pieces). Waveform onset cross-check confirmed `correct.mid` aligns to `.wav` within ~10–30 ms (zero offset).
   - **Caveats**: Untuned Yamaha U3 Disklavier; players make real mistakes (missed notes = 2–8% of onsets, extra `fa` notes present in audio); scores are MIDI-only (slight micro-quantization in `Score_*.mid`, e.g. `128.08` beats).

2. **`kraisler` (20 pieces) — Reliability: HIGH**
   - **Method**: Official `matchmaker.utils.eval.resolve_gt(alignment_match/*_PF.match, unfolded_score_na)`.
   - **Verification**: 92.3%–100.0% unique score onset coverage (median 99.5%); cross-check against `annotation_csv/*_beats.csv` confirmed zero systematic time offset between `.match` and `*_PF_dry.wav` (typically 0–30 ms difference on first piano beat; larger differences on tracks 11/15/18 are pickup notes or opening piano rests).
   - **Caveats**: Accompaniment stems from violin-piano duets (`*_PF_dry.wav`), so recordings contain silence/rests when the violin leads (tests hold-through-rest behavior).

3. **`chopin_cleaned` (74 kept pieces) — Reliability: HIGH (except 2 defective KAIST MusicXML scores in dev)**
   - **Method**: Aligned exact MAESTRO Disklavier performance MIDI (`<perf>.mid`, ~3 ms to audio) directly to unfolded `musicxml_cleaned.musicxml` (or `xml.xml` for 2 folders, see Section 4) via `parangonar.AutomaticNoteMatcher`, then applied the `pairs.csv` audio shift: **`gt_t = perf_onset_sec - cc_minus_audio_s`** (dropping any `gt_t < 0` notes cut off before audio start).
   - **Why parangonar instead of Nakamura `_infer_corresp.txt`**: Nakamura's alignment targets `midi_cleaned.mid` (which is not note-ID linked to MusicXML, is missing in 2 kept folders, and had lower coverage). Parangonar directly yields unfolded MusicXML `onset_beat` with 100% pitch-exact matches and higher note coverage (e.g. 98.8% vs 94.7% on `Bach/Fugue/bwv_857/Lan01`, 99.6% vs 97.7% on `Beethoven/31-2/AbdelmoulaJS04`, 92.5% vs 89.1% on `Liszt/HR6/KaiRuiR04`).
   - **Time-shift verification**: Verified empirically on audio waveforms for nonzero `cc_minus_audio_s` rows (9 kept rows, up to `3.20 s`): e.g. `Lan01` (`off=0.52`: `first_mid=1.15s`, `mid-off=0.63s`, `first_aud=0.62s`), `SINKEV11` (`off=3.20`: `first_mid=4.19s`, `mid-off=0.99s`, `first_aud=0.98s`).
   - **Two defective KAIST MusicXML scores found (both in `dev`; zero found in `test`)**:
     - `cc/Chopin/Sonata_3/3rd` (4 dev recs): `musicxml_cleaned.musicxml` contains 3 bogus empty beat-timeline gaps (`167.7 -> 330.5` [+162.8b], `398.1 -> 624.9` [+226.8b], `632.6 -> 863.4` [+230.8b]). Tracking accuracy is high (`acc@0.1 = 84%–91%`, `med = 0.00`, `IQR = 0.00`), but any 1-event jitter across a 230-beat XML gap inflates MAE to 5–9 beats.
     - `cc/Schubert/Piano_Sonatas/894-4` (4 dev recs): Static bin-level coverage audit shows 96–106% coverage everywhere except beats `[1400, 1800)`, where coverage collapses to 15–63% across all 4 pianists (~170-event structural/repeat discrepancy between `musicxml_cleaned.musicxml` and the performances). Both Dannenberg and SI-HMM track `0%..40%` at `0.0` error and then strand at beat ~1450 (MAE ~405–422 beats). Static audit of all 34 `test` pieces found **zero** XML beat gaps (>30b) and **zero** bin-level coverage drops (<65%).

4. **`jiang2023` (83 pieces, 7 beginner compositions) — Reliability: MODERATE**
   - **Method**: Each `.txt` line `<measure>+<num>/<den>\t<sec>` encodes the intra-measure offset in **whole notes** (confirmed across 4/4, 3/4, 6/8, and 2/2 time signatures), so `score_beat = measure_start_beat[m] + (num / den) * beat_type`.
   - **Critical onset-filtering fix**: ~7.7% of raw `.txt` lines (497 / 6,476) are HMM **staccato/note-off silence states** (e.g. `+1/8` in 4/4 `SheWoreAYellowRibbon`, `+5/8` in `TheBlues`, `+547/768` in `CarelessLove`) that do not correspond to any score note onset. Filtering lines to within `1e-3` beat of an unfolded score note onset removes all silence states while retaining **100.0% exact score-onset coverage** on all 83 recordings across all 7 pieces.
   - **Caveats**: GT timestamps come from an audio-to-score HMM with occasional manual fixes (not Disklavier MIDI), and amateur/beginner recordings contain genuine wrong notes, hesitations, and restarts (e.g. `SheWoreAYellowRibbon-10`, `OverTheWaves-08`).

---

## 4. Problems encountered and resolved

1. **CRITICAL BUG CAUGHT — `madmom` `ShortTimeFourierTransformProcessor.fft_window` dtype caching across mixed-format WAVs**:
   - **Root cause**: `jiang2023` mixes `44.1 kHz 32-bit FLOAT` WAVs (19 files, read by `scipy.io.wavfile` as `float32` in `[-1, 1]`) with `48 kHz 32-bit FLOAT` WAVs (64 files, resampled by `madmom` via `ffmpeg` to `int16` in `[-32768, 32767]`). All other datasets are `PCM_16` (`int16`).
   - `experiments/amt/madmom/lookahead.py` reuses a single `CNNPianoNoteProcessor()` instance across all files in `AUDIO_LIST`. `madmom`'s `ShortTimeFourierTransformProcessor` permanently caches `self.fft_window` on its **first** file (scaled by `1/32768` if `int16`, or `1.0` if `float32`).
   - Mixing both dtypes in one `lookahead.py` run caused **+90 dB spectrogram corruption** (61 files when `44.1k FLOAT` ran first -> `spec.mean = 4.13`, extreme-register false onsets at pitches 21–28 and 100–108, missed mid-register notes) or **-90 dB silence** (6 files when `int16` ran first -> `0` notes detected).
   - **Fix**: Deleted all affected outputs and re-ran `lookahead.py 5` in strictly dtype-homogeneous batches (one process for the 19 `44.1k FLOAT` files, separate processes for `int16` files), without modifying shared `lookahead.py`. Post-fix audit confirmed **184/184 clean activations** (0 silent, 0 +90 dB corrupted).
   - **Team warning**: Any future `lookahead.py` run touching `jiang2023` or `musicnet` (which also uses `44.1 kHz 32-bit float` WAVs) **must** separate `44.1k FLOAT` files from `int16`/`48k` files or instantiate a fresh `CNNPianoNoteProcessor()` per file!

2. **Missing `musicxml_cleaned.musicxml` in 2 `chopin_cleaned` folders**:
   - `Chopin/Etudes_op_25/6` (`YeZ03`, dev) and `Chopin/Polonaises/61` (`CaiC09`, `KimG07`, test) do not have `musicxml_cleaned.musicxml` or `midi_cleaned.mid`; the MusicXML score is named `xml.xml` in both folders. `asst_c_newdata_build.py` automatically falls back to `xml.xml` (both unfold cleanly and align at 96.6–99.2% onset coverage).

3. **`partitura.load_musicxml(..., ignore_invisible_objects=True)` crash on Liszt Hungarian Rhapsodies**:
   - `Liszt/Hungarian_Rhapsodies/6/musicxml_cleaned.musicxml` (`KaiRuiR04`, dev) raises `AttributeError: 'Rest' object has no attribute 'is_grace_chord'` when `ignore_invisible_objects=True` (as hardcoded in `Matchmaker.__init__`). Retrying with `ignore_invisible_objects=False` inside our local builder script loads and unfolds it cleanly (5,365 notes, 97.3% onset coverage).

4. **Memory / `memguard.py` management on 16 GB Mac**:
   - `lookahead.py 5` passes the full spectrogram to `nn(spec)` unchunked, peaking at ~3.7 GB RSS on 15-minute recordings (Beethoven 29-3). We kept runs to 1–2 `nice -n 15` processes with `OMP_NUM_THREADS=1`, split shard 1 by duration (short/medium/XL), and added per-piece `gc.collect()` during parangonar GT extraction so memory stayed safe while sharing the machine with `render_synth.py` and `run_submission.py`.

---

## 5. Dev-only verification (`verify_asst_c2.py`-style check)

Verified strictly on `experiments/cache/new_dannenberg/` (94 `dev` pieces; `test` split untouched). Zero `offset_bad` pieces (`med > 0.5, IQR < 0.15`) across all 94 dev recordings.

| Dev subset | n | Raw Dannenberg (pooled b) | `fastpred.current` (pooled b) | `asst_c2_final` SI-HMM + `ceil_cap_hold` (pooled b) | SI-HMM `acc@0.1b` | Worst 2 dev pieces (SI-HMM) |
|---|---:|---:|---:|---:|---:|---|
| `benetos2012` | 3 | 0.7822 | 0.2068 | **0.0394** | 0.960 | `Disklavier_01_G1_A2` (0.069), `Disklavier_04_G1_B3` (0.039) |
| `kraisler` | 10 | 0.5750 | 0.1994 | **0.1169** | 0.902 | `kraisler__05` (1.455), `kraisler__06` (0.054) |
| `jiang2023` | 41 | 1.2434 | 0.4242 | **0.2214** | 0.941 | `SheWoreAYellowRibbon-10` (4.005), `OverTheWaves-08` (1.443) |
| `chopin_cleaned` (all 40) | 40 | 88.4720 | 87.9593 | 87.3571 | 0.741 | `Schubert/894-4/Lee10` (422.5), `BianF16` (411.7) |
| `chopin_cleaned` (excl. `894-4`, 36) | 36 | 1.4533 | 1.0812 | 0.8497 | 0.830 | `Chopin/Sonata_3/3rd/HuangSW05` (8.95), `KimSJ09` (8.09) |
| `chopin_cleaned` (clean 32: excl. `894-4` & `Chopin 3-3`) | 32 | 0.6918 | 0.3089 | **0.1770** | 0.824 | `Beethoven/29-2/ChowK03` (0.606), `Schubert/894-2/KimSY16` (0.542) |

Everything loads directly through `fastpred.load("new_dannenberg")`, `asst_c2_final.load_onset_activations("ext", key)`, and `asst_c2_final.load_score_events(key)` with zero code changes to shared or team files.
