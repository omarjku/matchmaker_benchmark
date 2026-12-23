# Synthetic Piano Test/Dev Set Report (SYNTHESIZED)

Built: 2026-12-19 to 2026-12-20
Generator script: `external_data/synth/render_synth.py` (deterministic per-piece RNG seeded with `20261219`)
Dataset root: `external_data/synth/` (manifest: `external_data/synth/pairs.csv`)

> **Important:** All 545 audio files under `external_data/synth/audio/` are **SYNTHESIZED** audio rendered from (n)ASAP MIDI-only performances (marked `audio_type=SYNTHESIZED` in `pairs.csv` and in `external_data/MANIFEST.md`). No follower was run on the `test` split, and `external_data/_runs/split.json` was never modified.

---

## 1. Dataset Counts, Splits, and Duration

- **Input scanned:** 547 MIDI-only performances on disk in `external_data/nasap/` (`audio_performance` empty in `nasap/metadata.csv`).
- **Skipped (2):** Missing `.match` alignment files on disk (`asap/Piano_Sonatas_17-2/KaszoS10`, `asap/Piano_Sonatas_29-4/DANILO01`).
- **Skipped for leak rules (0):** 0 overlap with `notes/eval_fold_pieces.txt`, `experiments/amt/valid_audio.json`, or `external_data/nasap_selected.csv`.
- **Rendered total:** **545 performances**, **138 unique compositions**, **50.47 hours** of 44.1 kHz stereo 16-bit PCM WAV.
- **Disk usage:** **31 GB** total (`30 GB` audio WAVs + `1.4 GB` SoundFont/IR assets).

### Split breakdown (by composition against read-only `external_data/_runs/split.json`)

| Split | Performances | Unique compositions | Robust alignment (`1.0` / `0.0` / blank) | Hours | Overlap flags |
|---|---:|---:|---|---:|---|
| `dev` | 479 | 120 | 352 / 126 / 1 | 44.00 | 43 flagged (`28 same_comp_as_eval`, `14 same_comp_as_eval;same_comp_as_valid`, `1 same_comp_as_valid`) |
| `test` | 66 | 18 | 61 / 5 / 0 | 6.47 | 0 flagged |
| **Total** | **545** | **138** | **413 / 131 / 1** | **50.47** | **0 composition overlap between `dev` and `test`** |

### Distribution by piano and room

| Piano (`pairs.csv` key) | Count | Hours |
|---|---:|---:|
| `salamander_grand` | 146 | 13.82 |
| `upright_kw` | 139 | 12.24 |
| `ydp_grand` | 137 | 12.21 |
| `musescore_grand` | 123 | 12.20 |

| Room IR (`pairs.csv` key) | Count | Hours |
|---|---:|---:|
| `york_liveroom` | 196 | 17.50 |
| `jack_lyons_hall` | 180 | 17.05 |
| `dixon_studio` | 169 | 15.91 |

### Composer distribution (545 performances)

Chopin (181), Beethoven (148), Liszt (73), Haydn (28), Ravel (22), Schumann (21), Schubert (18), Bach (17), Mozart (11), Prokofiev (8), Balakirev (7), Scriabin (6), Rachmaninoff (4), Brahms (1).

---

## 2. Sounds Used and Licenses

All instruments and room impulse responses are free, legally downloadable, open-licensed assets stored locally under `external_data/synth/assets/` alongside their original license/README files.

### Piano SoundFonts (4) — rendered with FluidSynth (`-r 44100 -R 0 -C 0`)

| Key | Instrument & Source | Format / Size | License | Local Asset Path |
|---|---|---|---|---|
| `salamander_grand` | Salamander Grand Piano V3+20200602 (Yamaha C5, Alexander Holm; FreePats SF2 assembly by Roberto) | SF2 / 1.21 GB | **CC BY 3.0** | `synth/assets/pianos/SalamanderGrandPiano-SF2-V3+20200602/` |
| `upright_kw` | Upright Piano KW 2022-02-21 (Kawai upright in living room; FreePats by Gonzalo & Roberto) | SF2 / 55 MB | **CC0 1.0 (Public Domain)** | `synth/assets/pianos/UprightPianoKW-SF2-20220221/` |
| `ydp_grand` | YDP Grand Piano 2016-08-04 (Yamaha Disklavier Pro multisamples by Zenph Studios / OLPC; FreePats SF2) | SF2 / 113 MB | **CC BY 3.0** | `synth/assets/pianos/YDP-GrandPiano-SF2-20160804/` |
| `musescore_grand` | MuseScore General v0.2 Acoustic Grand Piano (S. Christian Collins / Michael Cowgill / Frank Wen FluidR3) | SF3 / 38 MB | **MIT License** | `synth/assets/pianos/MuseScore_General.sf3` (`MuseScore_General_License.md`) |

### Room Impulse Responses (3) — OpenAIR (University of York AudioLab)

| Key | Room & Recording | Format | License | Local Asset Path |
|---|---|---|---|---|
| `york_liveroom` | Live Room (Dept. of Physics & Electronic Engineering, Univ. of York), B-format S1R1 | 4-ch B-format WAV (44.1 kHz) | **CC BY 4.0** | `synth/assets/irs/york_liveroom_s1r1_bformat.wav` |
| `dixon_studio` | Dixon Studio Theatre (Univ. of York), B-format R1 (6.4 m, Soundfield SPS422B) | 4-ch B-format WAV (96 kHz) | **CC BY 4.0** | `synth/assets/irs/dixon_studio_r1_bformat.wav` |
| `jack_lyons_hall` | Sir Jack Lyons Concert Hall (Univ. of York), B-format LP1 (3.0 m, Soundfield ST450) | 4-ch B-format WAV (96 kHz) | **CC BY 4.0** | `synth/assets/irs/jack_lyons_lp1_bformat.wav` |

---

## 3. Rendering Pipeline & Timing Preservation

Each performance MIDI is rendered with exact MIDI timing (no tempo modification) via `fluidsynth`:

1. **Dry synthesis:** `fluidsynth -ni -q -r 44100 -R 0 -C 0 -o synth.midi-bank-select=gm -o synth.polyphony=256`.
2. **Pre-attack latency compensation:** Salamander SF2 samples contain ~15 ms of leading silence before hammer strike; shifting dry audio earlier by `12.0 ms` aligns all four dry SoundFonts to ~3–5 ms physical onset latency relative to MIDI `note_on`.
3. **Zero-aligned room convolution:** Each 4-ch FuMa B-format IR is decoded to crossed-cardioid stereo, resampled to 44.1 kHz, trimmed so the **direct-sound arrival** (first arrival `>= 25%` of peak, avoiding locking onto louder later reflections such as the 43 ms early reflection in `jack_lyons_hall`) sits at sample 0, energy-normalized, and convolved per channel with seeded wet mix (`0.25–0.42` for `york_liveroom`, `0.30–0.48` for `dixon_studio`, `0.35–0.52` for `jack_lyons_hall`).
4. **Subtle acoustic variation:** Seeded minimum-phase EQ (30 Hz 2nd-order HPF, 200 Hz low-shelf `[-2.5, +2.5]` dB, 4 kHz high-shelf `[-3.0, +2.5]` dB) + subtle filtered pinkish/preamp room-tone noise (`44–56 dB` SNR relative to active RMS), normalized to `[-21.5, -18.5]` dBFS active RMS with a hard peak ceiling at `-1.0 dBFS`.
5. **Resource safety:** Rendered strictly sequentially (1 `fluidsynth` process at a time, no parallel workers, `nice -n 15`), with chunked in-place EQ/noise, per-channel convolution, explicit `gc.collect()`, and atomic `.tmp.wav -> .wav` writes to stay well within the 16 GB RAM limit.

---

## 4. Verification Checks Performed

### A. Pre-crash recovery & full-corpus integrity (all 545 files)
- Audited all 17 pre-crash WAVs: 0 truncated/corrupt files; re-rendered the 7 `jack_lyons_hall` pre-crash files after refining IR direct-sound alignment (`first >= 25%` arrival).
- Verified all **545/545** rows in `external_data/synth/pairs.csv`:
  - All `wav`, `xml_score`, and `match_file` paths exist on disk (`missing_files = 0`).
  - Exact 1-to-1 match with WAV files on disk under `external_data/synth/audio/` (`545` files, `0` leftover `.tmp.*` files).
  - Every WAV is 44.1 kHz, 2-channel, `PCM_16`, and non-truncated relative to its source MIDI (`wav_duration >= midi_duration - 0.5 s` for all 545 files; `truncated = 0`).
  - Every row has `audio_type == SYNTHESIZED`.

### B. Leak & split compliance
- `eval_fold_pieces.txt` overlap: **0**
- `valid_audio.json` overlap: **0**
- `nasap_selected.csv` overlap: **0**
- Split assignment independently re-checked against `external_data/_runs/split.json` by composition (`piece_id` without `/<Performer>`): **0 mismatches**, **0 composition overlap** between `dev` and `test` (including when stripping `_repeat`/`_no_repeat` suffixes).
- `external_data/_runs/split.json` timestamp unchanged (`Dec 19 21:29`).

### C. Onset alignment check (<= 10 ms target, `dev` split only)

Checked **12 `dev` renders** spanning all **4 pianos × 3 rooms** using 1 ms-hop high-pass (`>300 Hz`) onset-rise edge detection on well-separated MIDI onsets (`gap >= 250 ms`, `vel >= 45`):

| `piece_id` (`dev`) | Piano | Room | Isolated onset median (`ms`) | `n` onsets | 1st-note waveform onset (`ms`) | Global ODF xcorr (`ms`) | Peak (`dBFS`) |
|---|---|---|---:|---:|---:|---:|---:|
| `asap/Fugue_bwv_857/Lan01M` | `salamander_grand` | `jack_lyons_hall` | **+2.15** | 111 | +6.05 | +5.99 | -1.0 |
| `asap/Fugue_bwv_866/SOLOM02` | `upright_kw` | `jack_lyons_hall` | **+0.95** | 36 | +7.96 | +19.95* | -1.8 |
| `asap/Fugue_bwv_873/Lisiecki02` | `ydp_grand` | `jack_lyons_hall` | **-0.09** | 2 | +5.64 | +7.98 | -5.8 |
| `asap/Fugue_bwv_885/Chon02` | `salamander_grand` | `dixon_studio` | **+2.61** | 81 | +5.30 | +22.95* | -1.0 |
| `asap/Fugue_bwv_885/SINKEV01` | `ydp_grand` | `dixon_studio` | **+3.76** | 88 | +3.66 | +5.99 | -3.4 |
| `asap/Italian_concerto/LeeN07` | `salamander_grand` | `york_liveroom` | **+3.21** | 299 | +3.20 | +3.99 | -1.0 |
| `asap/Italian_concerto/TanakaM03` | `upright_kw` | `dixon_studio` | **+4.83** | 201 | +5.96 | +7.98 | -1.1 |
| `asap/Prelude_bwv_883/Lim01` | `musescore_grand` | `dixon_studio` | **-0.57** | 385 | +8.80 | +6.98 | -1.2 |
| `asap/Piano_Sonatas_11-1/NAKAJI01` | `musescore_grand` | `york_liveroom` | **+2.38** | 191 | +3.39 | +5.99 | -1.0 |
| `asap/Piano_Sonatas_14-3/Meek03` | `ydp_grand` | `york_liveroom` | **+3.40** | 37 | +7.84 | +4.99 | -1.0 |
| `asap/Piano_Sonatas_21-1/Dulu01` | `upright_kw` | `york_liveroom` | **+6.04** | 131 | +10.80 | +7.98 | -1.0 |
| `asap/Piano_Sonatas_21-1/Zuber01` | `musescore_grand` | `jack_lyons_hall` | **-0.20** | 129 | +5.95 | +9.98 | -1.0 |

\* In dense fugues with higher wet ratio in `dixon_studio` / `jack_lyons_hall`, the global energy-derivative cross-correlation locks onto the ~20–25 ms early-reflection peak of the room IR; the direct-sound onset edge (`iso_med`: `+0.95 ms` and `+2.61 ms`, and first-note waveform arrival: `+7.96 ms` and `+5.30 ms`) confirms true physical onset alignment well within 10 ms.

### D. Start-to-end timing drift check (4 long `dev` renders, 1 per piano)

Comparing isolated onset median error in the first third vs. final third of 4.3–5.9 minute performances confirms zero tempo/sample-rate drift:

| `piece_id` (`dev`) | Piano + Room | Duration | First 1/3 median | Final 1/3 median | Drift |
|---|---|---:|---:|---:|---:|
| `asap/Italian_concerto/KyykhynenT03` | `ydp_grand` + `dixon_studio` | 290.4 s | +3.02 ms (n=110) | +0.96 ms (n=105) | -2.06 ms |
| `asap/Italian_concerto/LeeN07` | `salamander_grand` + `york_liveroom` | 296.5 s | +4.09 ms (n=91) | +2.82 ms (n=101) | -1.27 ms |
| `asap/Italian_concerto/TanakaM03` | `upright_kw` + `dixon_studio` | 260.9 s | +5.44 ms (n=74) | +4.49 ms (n=55) | -0.95 ms |
| `asap/Piano_Sonatas_11-1/NAKAJI01` | `musescore_grand` + `york_liveroom` | 351.4 s | +1.46 ms (n=66) | +2.35 ms (n=77) | +0.89 ms |
