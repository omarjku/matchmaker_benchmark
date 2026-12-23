# SEALED TEST 2 Build & Audit Report (`experiments/sealed2/`)

**Author:** Assistant C (peer engineer)  
**Artifact directory:** `experiments/sealed2/` (locked read-only via `chmod -R a-w experiments/sealed2/`, `514 MB`, `447` SHA-256 verified files in `SHA256SUMS.txt`).  
**Compliance:** Built strictly from unused external datasets (`bpsd`, `musicnet`, `smd` scored subset). **Zero follower/tracker/reporter code was ever imported or executed on SEALED TEST 2.** All items are test-only (no split). Built with `<= 2` workers, `nice -n 10`, peak RSS `324 MB` parent / `1,165 MB` per worker (`< 3 GB` total), elapsed `486.8 s`.

---

## 1. Summary Counts (Test-Only, Zero Overlap)

| Dataset | Source Candidates | Excluded (Overlap) | Built in `sealed2/` | Quarantined (`< 60%` confirmed) | **Usable Test Set** | Unique Comps (Usable) | Usable Hours | Primary GT Points (Usable) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BPSD** (4 public-domain pianists) | 128 | 96 | 32 | **0** | **32** | 8 | 3.17 h | 21,116 (beat-level) |
| **MusicNet** (solo piano) | 156 | 77 | 79 | **3** | **76** | 67 | 7.36 h | 200,797 (EM-refined notes) |
| **SMD** (9 with ASAP scores) | 9 | 9 | 0 | 0 | **0** | 0 | 0.00 h | 0 |
| **TOTAL SEALED TEST 2** | **293** | **182** | **111** | **3** | **108** | **75*** | **10.53 h** | **221,913** |

*\*Across BPSD (8 Beethoven Sonata 1st movements) and MusicNet (67 unique usable compositions), 5 Beethoven 1st movements (`6-1`, `9-1`, `13-1`, `14-1`, `20-1`, `29-1` — actually 5–6 movements) appear in both BPSD and MusicNet; both datasets are test-only, so cross-test overlap is allowed and zero compositions overlap with `eval`, `valid`, `dev`, or `sealed test 1`.*

---

## 2. Composition-Level Exclusion Audit

Every candidate recording was mapped to a **canonical movement-level composition ID** (`beeth_son_<no>-<mov>`, `bach_bwv_<num>_{prelude,fugue}`, `schub_D<num>-<mov>`, `chopin_etude_<op>-<no>`) and excluded if it appeared in **any** of:
- Benchmark `eval` (`notes/eval_fold_pieces.txt`, 146 recordings)
- Benchmark `valid` (`experiments/amt/valid_audio.json`, 20 recordings)
- `dev` and `sealed test 1` (`external_data/_runs/split.json`, `split_new.json`, `synth/pairs.csv`)
- Full `nasap_selected.csv`, `chopin_cleaned/pairs.csv`, `jiang2023/pairs.csv`, `kraisler/pairs.csv`, `benetos2012/pairs.csv` (including unsplit/non-robust rows for strictest zero-leak hygiene).

### A. Breakdown by Dataset & Exclusion Source

| Dataset | Total Excluded | Unique Comps Excluded | `eval` / `valid` | `dev` / unsplit only | `sealed test 1` only | Notes |
|---|---:|---:|---:|---:|---:|---|
| **BPSD** | 96 / 128 | 24 / 32 | 16 (4 sonatas) | 76 (19 sonatas) | 4 (1 sonata) | Kept 8 unseen Beethoven 1st movs × 4 pianists (`AS35`, `FG58`, `FJ62`, `WK64`): Sonatas **6** (`Op10No2`), **9** (`Op14No1`), **13** (`Op27No1`), **14** (`Op27No2`), **19** (`Op49No1`), **20** (`Op49No2`), **25** (`Op79`), **29** (`Op106`). |
| **MusicNet** | 77 / 156 | 67 / 137 | 13 | 53 | 11 | Kept 79 recordings (76 usable): **Bach** 17 (16 usable, 17 WTC I preludes/fugues), **Beethoven** 41 (39 usable, 32 sonata movs), **Schubert** 21 (21 usable, 21 movs: D.567, D.784, D.845, D.850, D.935-2/4, D.958, D.959). |
| **SMD (scored)** | 9 / 9 | 9 / 9 | 1 | 7 | 1 | All 9 scored pieces overlap existing dev/test1/eval/valid compositions (see table below). Remaining 41 SMD pieces have no score. |

### B. Critical Metadata Catches (Prevented Leaks)
- **MusicNet Beethoven metadata typos (7 recordings caught via `musicnet_midis/*.mid` filenames):** `musicnet_metadata.csv` mislabeled `2404`, `2405`, `2406` (`ps31_01..03`, Sonata No. 31) and `2530`–`2533` (`ps32_01..02`, Sonata No. 32) as `"Piano Sonata No 20"`. Cross-checking MIDI filenames caught all 7 and excluded them (`31-1`, `31-2`, `31-3`, `32-1`, `32-2` all appear in `dev`/`test1`/`cc`).
- **MusicNet Schubert catalog match:** `1768` (`1768_sy_sps32.mid`, `"Piano Sonata in A major, 2. Andante"`) was identified as `D. 664 mov. 2` (`schub_D664-2`, present in `cc` & `synth`) and excluded.
- **All 9 SMD scored exclusions:** `BWV 875-01` (`dev_nasap`), `BWV 875-02` (`test1_nasap`), `BWV 888-01/02` (`dev_nasap`), `Beethoven Op31No2 17-1/2/3` (`dev_nasap`/`dev_new`/`dev_synth`), `Chopin Op10-3` (`eval`/`valid`/`dev_synth`), `Chopin Op10-4` (`dev_nasap`/`dev_synth`).

---

## 3. Format, Onset Activations (`piano_cnn` v5), and GT Construction

Directory layout in `experiments/sealed2/` (matches `team/dev.py` / `experiments/cache/` schemas):
- `act/<key>.npz`: compressed `float16` arrays `onset` `(T, 88)` and `frame` `(T, 88)` computed with exact `solution_build/piano_cnn.py` v5 settings (`SR = 44100 Hz` mono, `FRAME = 4096`, `HOP = 882` / `50 Hz`, 5-frame edge lookahead, 64-frame chunking). BPSD 22.05 kHz mono audio was upsampled by an exact factor of 2 via `scipy.signal.resample_poly(sig, 2, 1)`; MusicNet audio is native 44.1 kHz mono.
- `score/<key>.npz`: `onset` (`float64`, score beats) and `pitch` (`int32`, MIDI pitch).
  - **BPSD:** parsed from `0_RawData/score_xml_unfolded/Beethoven_<Op>-01.xml` via `partitura.load_musicxml`.
  - **MusicNet:** complete score note list `(start_beat, note)` from `{train,test}_labels/<id>.csv` (exact meter-beat units matching all 12 compound/alla-breve/time-sig-changing works and the 2 corrupt-header ref MIDIs `2227`, `2305`).
- `gt/<key>.npz`: standard `gt_t` (`float64`, seconds) and `gt_b` (`float64`, score beats), plus secondary reference arrays preserved in the same file:
  - **BPSD:** primary `gt_t, gt_b` from `ann_audio_beat` mapped through the exact piecewise-linear per-measure beat map of the unfolded MusicXML (handles pickups and mid-piece time-signature changes; `99.0%–100.0%` pitch+beat match within `±0.03 b` on `ann_audio_note` across all 8 sonatas); secondary `note_gt_t, note_gt_b` from `ann_audio_note`.
  - **MusicNet:** primary `gt_t, gt_b` from `musicnet_em/<id>.mid` matched uniquely per pitch to `labels.csv` within `±0.50 s` (used on `75/79` recordings where EM match rate is `92.3%–99.7%`, median `97.0%`, reducing median absolute onset error from `40 ms` to `20 ms` and lifting `gt_audit_all` confirmation from `66.2%` to `95.1%`); raw `labels.csv` fallback when EM is missing (`2227`, `2305`) or `< 50%` (`2477`, `2478`). Secondary `raw_gt_t, raw_gt_b` preserved in the same file.
- `meter/<key>.json`: static score meter maps (`verify_tracking.score_meter_map` schema) for official 30 s `check_tracking`.
- `manifest.json`, `quarantine.json`, `quarantine.txt`, `SHA256SUMS.txt`: full metadata, audit scores, quarantine list, and SHA-256 checksums (`447 / 447 OK`).

---

## 4. Tracker-Free GT Quality Audit (`team/gt_audit_all.py:score()`) & Quarantine

Ran the exact audio-evidence-only audit from `team/gt_audit_all.py` (`score()`: fraction of labelled score onsets with a same-pitch `piano_cnn` onset peak `>= 0.30` within `±50 ms` and `|median offset| <= 30 ms`) across all 111 built recordings **before locking**. Per team rule, any real recording with **`< 60%` confirmed** is quarantined (`quarantine.json` / `quarantine.txt`, `"quarantined": true` in `manifest.json` — **do not use their labels**).

### A. Per-Set `gt_audit_all` Summary

| Set | Built | `TRUSTED` (`>=85%`) | `REVIEW` (`70–85%`) | `BAD` (`<70%`) | **Quarantined (`<60%`)** | **Usable** | Confirmed Min / Med / Max (All) | Usable Min / Med | Secondary GT Med | Median Offset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BPSD** (primary beat GT) | 32 | **28** (87.5%) | 4 (12.5%) | 0 | **0** | **32** | 70.8% / **95.4%** / 99.2% | 70.8% / **95.4%** | 94.1% (`note_gt`) | `-20.0 ms` |
| **MusicNet** (EM-refined GT) | 79 | **76** (96.2%) | 0 | 3 | **3** | **76** | 16.8% / **95.1%** / 100.0% | 87.3% / **95.4%** | 66.2% (`raw_dtw`) | `0.0 ms` |
| **TOTAL** | **111** | **104** (93.7%) | **4** (3.6%) | **3** (2.7%) | **3** (2.7%) | **108** | — | **70.8% / 95.4%** | — | — |

Additional tracker-free quality notes:
- **BPSD:** `100.0%` strictly monotone `gt_b` across all 32 recordings (`audio_cov = 96.2%–98.9%`, `xml_note_match_003b = 99.0%–100.0%`). All 4 `REVIEW` recordings are well above the 60% quarantine cutoff (`Op027No2-01_AS35` `81.0%`, `Op049No2-01_FJ62` `70.8%`, `Op106-01_FJ62` `71.3%`, `Op106-01_WK64` `82.5%`, all `|median_ms| <= 20 ms`), reflecting historical 1935–1964 mono acoustics and fast *Hammerklavier* passages.
- **MusicNet (usable 76):** **Every single one of the 76 usable MusicNet recordings is `TRUSTED`** (`confirmed >= 87.3%`, median `95.4%`, `|median_ms| <= 20 ms`). Note: `2305` (`bach_bwv_859_prelude`) lacks `musicnet_em` and has a corrupt ref-MIDI track header, yet its raw DTW GT still scores **`TRUSTED`** cleanly (flagged `corrupt_ref_midi`, `no_musicnet_em`, uses `4/4` meter fallback). Minor `gt_b` micro-inversions (`median monotone = 0.977`) come from rolled chords when sorted by refined audio onset time `gt_t`.

### B. Quarantine List (`< 60%` Confirmed — DO NOT USE LABELS)

Recorded in `experiments/sealed2/quarantine.json` and `experiments/sealed2/quarantine.txt`:

| Key | Dataset | Composition | `gt_audit` Confirmed | Median Offset | Notes Checked | Flags / Diagnosis |
|---|---|---|---:|---:|---:|---|
| `musicnet__2478__beeth_son_3-4` | MusicNet | Beethoven Sonata 3-4 | **16.8%** | `+0 ms` | 4,478 | `low_em_match` (`13.3%`), severe DTW/repeat misalignment |
| `musicnet__2477__beeth_son_3-3` | MusicNet | Beethoven Sonata 3-3 | **17.7%** | `+0 ms` | 2,371 | `low_em_match` (`25.6%`), severe DTW/repeat misalignment |
| `musicnet__2227__bach_bwv_851_fugue` | MusicNet | Bach BWV 851 Fugue | **55.1%** | `-20 ms` | 890 | `corrupt_ref_midi`, `no_musicnet_em`, noisy raw DTW timing |

---

## 5. Integrity & Read-Only Lock Verification

- `shasum -a 256 -c SHA256SUMS.txt` inside `experiments/sealed2/`: **`447 / 447 OK`**.
- Permissions locked via `chmod -R a-w experiments/sealed2/`: directory `dr-xr-xr-x`, all files `-r--r--r--`.
- Zero follower/tracker evaluations were run on any file in `experiments/sealed2/`.
