# Audio score following: exploration results (19 Dec 2026)

> **Note, 27 December 2026:** this is the first log. Its table mixes two units and two kinds of average. The corrected numbers are in the guide, test T4 (`t4_recheck.py`).

**Correction (Assistant C's review, verified):** the official unit is mean absolute error in score beats, pooled over all notes, with no musical-beat factor. In that unit our best system scores **0.117** (20/20 tracked, 73% within 0.1 beat), not 0.099. #43 reports 0.101, so we are close behind it, not level. Rows marked * below use the old unit; the official pooled numbers are: ours 0.117, no prediction 0.519, arzt_tempo 0.360, arzt 0.398, dixon 0.534, pfkorz 0.753.

All numbers are on the **validation fold** (20 pieces: ASAP 10, Batik 6, Vienna 4). Nothing was run on the eval fold or submitted. "Tracked" uses the audio rule (no 30 s window with median error > 1 beat). mean_b = mean beat error; acc@0.1 = share of onsets within 0.1 beat.

## 1. Results

| Approach | Tracked | mean_b | acc@0.1 | Delay | Leak-safe | Weights license |
|---|---|---|---|---|---|---|
| Built-in audio: particle filter (pfkorz) | 17/20 | 0.75 (0.17 on tracked) | – | ~0 | yes | – |
| Built-in audio: OLTW Arzt + tempo | 18/20 | 0.36 | – | ~0 | yes | – |
| Built-in audio: OLTW Arzt / Dixon / outer HMM | 18/20 | 0.40 / 0.53 / 1.60 | – | ~0 | yes | – |
| Built-in audio: switching Kalman (skf) | 5/20 | – | – | ~0 | yes | – |
| madmom CNN → dannenberg, no compensation | 20/20 | 0.61 | 0.02 | 146 ms | **yes** (MAPS only) | CC BY-NC-SA |
| madmom → dannenberg, compensate at notes only | 20/20 | 0.35 | 0.28 | 146 ms | yes | CC BY-NC-SA |
| **madmom → dannenberg, per-frame prediction, lead 0.15 s (no cap)** | **20/20** | **0.117** (official) | **0.755** | 146 ms | **yes** | CC BY-NC-SA |
| online_amt (KAIST) → dannenberg, per-frame prediction | 19/20 | 0.196 | 0.59 | 160 ms | unknown | MIT (data NC) |
| Onsets&Velocities → dannenberg (zero delay, not causal) | 20/20 | 0.066 | 0.84 | ~2.8 s real | yes | GPL-3.0 |
| Transkun → dannenberg (offline, upper bound) | 20/20 | 0.063 | 0.85 | offline | yes | MIT |
| basic-pitch → pthmm (zero delay) | 18/20 | 0.65 | 0.42 | not causal | **no (likely leak)** | Apache-2.0 |
| Perfect notes (oracle), +150 ms delay, per-frame prediction | 20/20 | 0.118 | 0.62 | 150 ms | – | – |
| Perfect notes, no delay | 20/20 | 0.016 | 0.98 | 0 | – | – |

Reference: the best audio entry on the leaderboard (#43, hybrid-notes-chroma) reports **20/20, mean 0.101** on this validation fold (144/146, 0.1125 on eval).

Our arbitrated follower (yoko-kanno) gives the same numbers as dannenberg on transcribed notes: the HMM fallback never triggers here.

## 2. What we learned

1. **The metric is step-hold at the true onsets.** At each ground-truth onset the benchmark takes the follower's last reported position at or before that time. A note detected even 1 ms late counts as the previous beat. So the near-perfect offline transcriber (Transkun, 98% notes matched, 0 ms median offset) only reaches acc@0.1 ≈ 0.57 with plain event updates.
2. **Delay is the main enemy, not transcription quality.** Perfect notes delayed by 150 ms: 0.64 beat mean error. madmom (worse notes, but onsets ~25 ms early) beats delayed perfect notes.
3. **Per-frame prediction fixes most of it.** Report, every frame, position + tempo × (lead + time since the last position change). Tempo comes from the follower's own last 3 s of output (causal). Best lead ≈ the transcriber delay (0.15 s). This takes madmom from 0.519 to 0.117 (official pooled unit).
4. **Data leakage** (Assistant C's check, notes/LEAK_CHECK.md, spot-checked): all ASAP eval and valid performances are in the MAESTRO v3 **test** split. Models trained on MAESTRO v3 train only are safe. madmom (MAPS), Onsets&Velocities and Transkun are safe; basic-pitch likely leaks; online_amt is unverified.
5. Matchmaker's MIDI stream misreads two-track MIDI files from pretty_midi; write MIDI with partitura.

## 3. Recommended starting point

**madmom piano CNN (causal, 146 ms) → DP note matcher (dannenberg) → per-frame position prediction (lead ≈ 0.15 s), with our HMM fallback kept for robustness.**

Why: leak-safe, light (RTF 0.13 on a laptop CPU), close behind the best entry on validation (0.117 vs 0.101), and every part is explainable in the report. madmom's weights are non-commercial (CC BY-NC-SA): fine for a course submission, but state it.

How we differ from existing entries: #33/#43 extrapolate at the followed tempo too; our new parts are the DP/HMM arbitration on transcribed notes and the explicit analysis of the step-hold metric (a strong report section).

## 4. Next ideas, ranked

1. Build it as a real `solution.py` (audio processor running madmom frame by frame, then the arbitrated follower, then prediction) and confirm the numbers with `test_submission.py`.
2. Tune lead and tempo window on validation only; try a tempo model per inter-onset interval instead of a 3 s window.
3. Lower-delay transcription: madmom with less look-ahead, or train a small causal model on MAESTRO v3 train only (as #38 did).
4. Use raw note activations as the matching cost instead of thresholded notes (Zeitler 2024; see research notes audio_approaches_2.md).
5. Stress tests (wrong notes, pauses, skips) to show where the HMM fallback helps.

Files: experiments/amt_replay_valid.py, experiments/predict_sweep.py, experiments/amt/*/ (outputs, NOTES.md, run_*.txt, pred_*.txt), experiments/out/audio/ (built-in baselines), notes/LEAK_CHECK.md (Assistant C).
