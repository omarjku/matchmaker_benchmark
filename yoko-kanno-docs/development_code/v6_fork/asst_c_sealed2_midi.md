# Pre-Registered MIDI Sealed Test Inputs (`experiments/sealed2_midi/`)

**Author:** Assistant C (Track B)  
**Artifact directory:** `experiments/sealed2_midi/` (locked read-only via `chmod -R a-w`, `650` SHA-256 verified files in `SHA256SUMS.txt`).  
**Compliance:** Pre-registered at the end of `notes/MAX_PLAN.md` (fixed 2026-12-21 13:00). **Zero follower or reference code was ever imported or executed on `experiments/sealed2_midi/`.** Command: `nice -n 10 .venv-bench/bin/python experiments/v6_fork/build_sealed2_midi.py`, followed by `shasum -a 256 -c SHA256SUMS.txt` and `chmod -R a-w experiments/sealed2_midi/`.

## 1. Summary Counts

| Tier | Source | Candidates | Excluded | **Usable** | Unique Comps | Hours | Total GT Notes | `gt_audit` Verdicts | Clock Lag (`neg<=1ms`) | Exact `0.0s` Sync |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **PRIMARY** (blind) | `sealed2` MusicNet (aligned note stream) | 79 | 3 (quarantined `<60%`) | **76** | 69 | 7.13 h | 200,796 | `76 TRUSTED / 0 REVIEW` | **0** | 200,796 (100.00%) |
| **SECONDARY** (partly blind) | `sealed1` nASAP (`split.json['test']`, real perf MIDI) | 101 | 0 | **101** | 37 | 7.16 h | 133,939 | `83 TRUSTED / 18 REVIEW` | **0** | 133,939 (100.00%) |
| **TOTAL** | — | 180 | 3 | **177** | 106 | **14.29 h** | **334,735** | `159 TRUSTED / 18 REVIEW` | **0** | 334,735 (100.00%) |

## 2. Exclusions & Leak Verification

- **PRIMARY (MusicNet, 76 usable / 79 sealed2 MusicNet):**
  - Inherits `experiments/sealed2/`'s full canonical composition exclusion (0 overlap with `eval`, `valid`, `dev_A`, `dev_B`, `new_dev`, `sealed test 1`).
  - Excluded the 3 quarantined `< 60%` confirmed MusicNet recordings from `experiments/sealed2/quarantine.json`: `musicnet__2227__bach_bwv_851_fugue`, `musicnet__2477__beeth_son_3-3`, `musicnet__2478__beeth_son_3-4`.
  - Composers: Bach: 16, Beethoven: 39, Schubert: 21.
- **SECONDARY (nASAP sealed test 1, 101 usable / 101 `split.json['test']`):**
  - Verified 0 key overlap with `split.json['dev']`, `midi_dev_manifest.json` (`dev_A`/`dev_B`/`new_even`/`new_odd`), and `valid`.
  - All 101 recordings pass `gt_audit_all.json` (`83 TRUSTED`, `18 REVIEW`, `0 BAD`, `0` quarantined).
  - Composers: Bach: 52, Balakirev: 3, Beethoven: 10, Chopin: 4, Haydn: 3, Liszt: 13, Mozart: 2, Rachmaninoff: 2, Schubert: 2, Schumann: 5, Scriabin: 5.
  - *Note per `MAX_PLAN.md`:* No MIDI follower ever ran on these 101 recordings, though the v5 audio sealed run revealed some hard pieces here (e.g., `Sonatas_5`), so this tier is pre-registered as **SECONDARY** (partly blind).

## 3. Construction Details & GT Quality

### PRIMARY (`sealed2` MusicNet, 76 pieces)
- **Critical bug avoided during build:** Raw `musicnet_em/*.mid` files contain overlapping same-pitch notes (e.g. `1733.mid` has 2,317 note-ons in `mido`/`pretty_midi`, of which `partitura.load_performance` silently drops 1,024 = 44%!). `build_sealed2_midi.py` reads all `musicnet_em/*.mid` notes via `pretty_midi` (75/76 pieces) and `labels.csv` (1/76: `musicnet__2305__bach_bwv_859_prelude`, no EM MIDI), resolves same-pitch overlaps cleanly (`note_off <= next note_on`), and writes lossless `2000 ticks/s` (`tpb=960`, `tempo=480000`) MIDI files.
- **Partitura zero-drop verification:** `209,046 / 209,046` notes read back cleanly by `matchmaker.utils.symbolic.midi_messages_from_performance` (**0 dropped notes** across all 76 recordings).
- **Score MIDI verification:** Written directly from `experiments/sealed2/score/<key>.npz` at neutral `120 BPM` (never leaks performance tempo) so `Matchmaker` references (`pthmm`, `SLT_OLTW`, `dannenberg`, `arzt`) can run without relying on corrupt/meter-mismatched `musicnet_midis`. Max round-trip beat error through `partitura.load_score`: **`0.000065` beats**.
- **GT quality:** All 76 are `TRUSTED` under `team/gt_audit_all.py:score()` (confirmed min `85.0%`, median **`95.1%`**, max `100.0%`). Clock alignment after build: `0` lagging notes (`neg<=1ms`), `0` notes `>2ms` from MIDI onset, `200,796/200,796` (`100.00%`) exact `0.0 s` match.

### SECONDARY (`sealed1` nASAP, 101 pieces)
- **Files:** Self-contained copies of the 101 real performance MIDI files (`secondary/midi/*.mid`) and `38` unique unfolded MusicXML scores (`secondary/score_xml/*.musicxml`), plus exact float64 `resolve_gt()` GT (`secondary/gt/*.npz`) and static score meter maps (`secondary/meter/*.json`).
- **GT quality:** `83 TRUSTED` + `18 REVIEW` under `gt_audit_all.json` (confirmed min `74.9%`, median **`98.4%`**, max `100.0%`). Clock alignment: `133,939/133,939` (`100.00%`) exact `0.0 s` match, `0` lagging notes.

## 4. Directory Layout & Lock Verification

```
experiments/sealed2_midi/        (dr-xr-xr-x, chmod -R a-w)
  manifest.json                  # complete metadata + audit stats
  SHA256SUMS.txt                 # 650 files verified OK
  cache/primary_{cache.npz,meta.json}    # eval_midi.py format (76 MusicNet)
  cache/secondary_{cache.npz,meta.json}  # eval_midi.py format (101 nASAP)
  primary/{midi,score_mid,gt,meter}/     # Matchmaker-ready raw files
  secondary/{midi,score_xml,gt,meter}/   # Matchmaker-ready raw files
```

- `shasum -a 256 -c SHA256SUMS.txt`: **0 failures** (`650/650 OK`).
- Permissions locked via `chmod -R a-w experiments/sealed2_midi/`.
- **Followers/references run on `experiments/sealed2_midi/`: `0`.**
