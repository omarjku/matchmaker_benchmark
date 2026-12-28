# Team Yoko Kanno: the complete guide to our score followers

Omar Kassem and Furi Seino · Music Informatics, JKU Linz, winter semester 2026/27 · guide written on 24 December 2026

**All files are on this branch:** <https://github.com/omarjku/matchmaker_benchmark/tree/yoko-kanno-docs>

This guide explains everything that we did: the idea, the code, every version, every test, the failures and the results.
You do not need to know machine learning to read it. New words are explained in [section 3](#3-small-dictionary).

**How to read it**

- You have 5 minutes: read [section 1](#1-the-whole-project-on-one-page).
- You have 30 minutes: read sections 1 to 7.
- You want every test: read [section 9](#9-every-test-one-by-one). Each test has a number (T1, T2, …), so we can talk about it easily.
- You want to run something: go to [section 14](#14-how-to-run-things).
- You prepare the talk or the exam: read [section 15](#15-questions-that-people-may-ask).

## Contents

1. [The whole project on one page](#1-the-whole-project-on-one-page)
2. [The task and the scoring rule](#2-the-task-and-the-scoring-rule)
3. [Small dictionary](#3-small-dictionary)
4. [What happened, day by day](#4-what-happened-day-by-day)
5. [The audio follower](#5-the-audio-follower)
6. [The MIDI follower](#6-the-midi-follower)
7. [Results](#7-results)
8. [The data and how we kept the tests fair](#8-the-data-and-how-we-kept-the-tests-fair)
9. [Every test, one by one](#9-every-test-one-by-one)
10. [Furi's comparison study and the hybrid idea](#10-furis-comparison-study-and-the-hybrid-idea)
11. [What we tried and did not keep](#11-what-we-tried-and-did-not-keep)
12. [Bugs and data problems that we found](#12-bugs-and-data-problems-that-we-found)
13. [Weak points that we must say openly](#13-weak-points-that-we-must-say-openly)
14. [How to run things](#14-how-to-run-things)
15. [Questions that people may ask](#15-questions-that-people-may-ask)
16. [Where is which file?](#16-where-is-which-file)
17. [What is still to do](#17-what-is-still-to-do)
18. [Sources and licences](#18-sources-and-licences)

---

## 1. The whole project on one page

**The task.** A pianist plays. The computer has the sheet music. At every moment, the computer must say where in the sheet music
the pianist is. It must do this live, so it cannot look into the future. This is called *score following*.

**What we built.** Two followers:

- an **audio follower**, which hears only the sound of the piano,
- a **MIDI follower**, which gets the exact keys from a digital piano.

**The result on the hidden test** (146 performances that we never used):

| Our follower | Pieces followed to the end | Mean error | Notes with an error of at most 0.1 beat |
|---|---|---|---|
| Audio | **146 of 146** | **0.0160 beats** | 97.49% |
| MIDI | **146 of 146** | **0.0097 beats** | 99.27% |

An error of 0.0160 beats means: if one beat is one second, we are wrong by 16 thousandths of a second on average.
Most notes have no error at all. The mean comes from a few notes with a bigger error.

**Compared with the others.** The public board of 16 December ranks first by pieces followed, then by mean error. The best entry there
was `pthmm-midi` with 146 of 146 and 0.0430. With these numbers, our MIDI follower would be first and our audio follower second.
This is our own calculation. The website did not show our entries yet on 23 December.

**The three ideas that made the difference**

1. **Use the score while you listen.** We do not first write down all notes and then search for them. We ask at every moment: "The score
   expects these notes now. Do I hear them?"
2. **Predict the next note.** Listening to audio takes 120 ms. Without a prediction, we would always report the note before.
3. **Keep test data away from development.** We tuned on one set, checked on a second set and used a third set only once. For this reason the hidden test
   gave no bad surprise.

---

## 2. The task and the scoring rule

The benchmark is the public [Matchmaker Benchmark](https://github.com/pymatchmaker/matchmaker_benchmark). It feeds a performance to a follower piece by
piece, like a live concert. The follower returns its position in **beats** of the score.

There are two groups of pieces:

| Name | Pieces | Content | Use |
|---|---|---|---|
| `valid` | 20 | 10 ASAP, 6 Batik, 4 Vienna; 19,533 notes | public, for development |
| `eval` | 146 | 32 ASAP, 30 Batik, 84 Vienna | **hidden test**. Nobody may tune on it. We never ran it ourselves. |

### How the score is calculated

For every note that the pianist really played, the benchmark knows the correct beat. At that moment it takes the **last position that the
follower reported**. The difference is the error of this note.

![Why a short delay costs a full beat](figures/scoring_rule.png)

This rule has a big effect. A follower that is only a little late still shows the *previous* note at the moment of scoring. The error is then not
"a little", it is the full distance between two notes. **So delay is the main enemy, and prediction is the main weapon.**

### When is a piece "lost"?

The benchmark moves a window of 30 seconds over the piece. In each window it takes the middle (median) error. A piece is lost if one window has a
middle error above the limit:

- audio: more than **1 beat**,
- MIDI: more than **0.1 beat** (much stricter).

### How the ranking works

First: how many pieces were followed to the end. Second: the mean error of the followed pieces.
So one lost piece is worse than a slightly higher error.

---

## 3. Small dictionary

| Word | Meaning |
|---|---|
| **Score** | the sheet music, as a file |
| **Onset** | the moment when a note starts |
| **Beat** | the unit of position in the score. In 4/4 time, one bar has 4 beats. |
| **MIDI** | a list of key presses: which key, when. No sound. |
| **Tracked / lost** | the follower stayed with the pianist to the end / did not (see section 2) |
| **Mean error** | the average distance between the reported and the correct position, in beats. Lower is better. |
| **≤ 0.1** | share of notes with an error of at most 0.1 beat. Higher is better. |
| **Causal** | uses only the past, never the future |
| **Latency** | how late we know something. Our audio network is 120 ms late. |
| **Real-time factor (RTF)** | computing time divided by music time. 0.2 means: 5 times faster than the music. Must be below 1. |
| **CNN** | a small neural network. Ours looks at the sound and says which piano keys were just pressed. |
| **HMM** | hidden Markov model. It keeps many possible positions, gives each one a score and follows the best one. |
| **Viterbi** | the calculation that finds the best path in an HMM |
| **OLTW** | online time warping: slides the score along the performance and takes the cheapest path. `arzt` and `dixon` use it. |
| **Reporter** | our last step. It decides which position we say out loud at each moment. |
| **Decision trees** | many small yes/no question trees that vote together |
| **Relocalisation** | "I am lost, where am I?" A search in the whole score. |
| **Dev set** | data for development |
| **Held-out set** | data that is not used for tuning, only for checking |
| **Sealed test** | data that a finished version sees exactly once |
| **95% interval** | the range where the true gain probably is. If it does not include 0, the gain is probably real. |
| **pp** | percentage points |

---

## 4. What happened, day by day

| Date | What we did |
|---|---|
| 18 Dec | Read the course topics and research papers. Quick trials on all course challenges (T1). Decision: score following. |
| 19 Dec, day | First MIDI follower (T2), first stress test (T3). Compared five programs that turn audio into notes (T4). |
| 19 Dec, evening | Built our own tracker. First real audio version **v0**, then **v1**. |
| 20 Dec, night | Collected more data, corrected the labels (T8), built **v2** to **v5**, stress tests with noise, cuts and pauses (T12). |
| 20 Dec, 08:15 | **Sealed audio test 1**, one run (T18). Then **v6**: finds its way back after big jumps (T13). |
| 21 Dec | **v7** and **v8** (decision trees). MIDI follower **v1, v2, v3**. Mathematical limits (T21). **Sealed test 2** (T19, T20). Furi's study and the hybrid tests (section 10). Both followers sent to the benchmark. |
| 22 Dec | The course team merged both. The official **hidden test** ran (T24). |
| 23 Dec | Small package with the hybrid tests. |
| 24 Dec | This guide, with all code and saved results. |

Our two official entries: [audio, pull request 46](https://github.com/pymatchmaker/matchmaker_benchmark/pull/46) and
[MIDI, pull request 47](https://github.com/pymatchmaker/matchmaker_benchmark/pull/47).

---

## 5. The audio follower

Submitted code: [`submissions/yoko-kanno-audio`](../submissions/yoko-kanno-audio)

![Audio pipeline](figures/audio_pipeline.png)

### Step 1: listen ([`piano_cnn.py`](../submissions/yoko-kanno-audio/piano_cnn.py))

- Every 20 ms, the program takes a short piece of sound (4096 samples, 93 ms) and measures the energy in 144 bands, from low to high.
- A small neural network looks at 11 such pictures: 5 before, 1 now, 5 after. It returns 88 numbers, one per piano key: how probable is it that this key was just pressed?
- We did not train this network. It comes from the open-source library *madmom* (JKU and OFAI). It was trained on the MAPS data set, which contains no benchmark recordings.
- We rewrote the calculation in plain numpy, so the submission does not need madmom. The largest difference to the original is 0.000002.
- "5 after" is the reason for the delay: in the benchmark we know a note **120 ms** after it sounds.

### Step 2: match ([`si_online.py`](../submissions/yoko-kanno-audio/si_online.py))

- The score becomes a list of events. One event = all notes that start together (a chord or one note).
- The tracker keeps many possible positions at the same time. For each new 20 ms, each position asks: do I hear the notes of my next event?
- A position gets a better score if the expected keys are active, and a worse score if unexpected keys are active or if the timing does not fit the current tempo.
- Going faster than expected costs more than going slower, because pianists often slow down.
- It may skip up to 16 events, so wrong or missing notes are no problem.

This is the *score-informed* idea: a weak sign of a note is enough if the score says that this note comes now.

### Step 3: recover when lost (same file)

If the last notes do not fit the current position, the tracker takes the last 16 heard onsets and searches for them in the whole score. It jumps only if
the match is very good, clearly better than all other places, and still good at a second check 0.7 to 6 seconds later. This prevents wrong jumps.

### Step 4: predict ([`reporter.py`](../submissions/yoko-kanno-audio/reporter.py), [`event_predictor.py`](../submissions/yoko-kanno-audio/event_predictor.py))

- The tracker knows what sounded 120 ms ago. We must report what sounds **now**.
- A first calculation uses the tempo of the last seconds and the note distances in the score.
- Then decision trees answer: has the pianist already moved on by 1, 2, 3 or 4 events? They see the tempo, the time since the last note, the next score notes,
  the network output and small changes of energy in the newest sound.
- The newest sound is not yet good enough for the network, but it already shows "something started". Version 8 uses this.
- One more rule helps at the very start, when a piece begins with the same chord again and again.

The trees were fitted on our own development data only ([section 8](#8-the-data-and-how-we-kept-the-tests-fair)).

### All audio versions

![Audio progress](figures/audio_progress.png)

"Valid" is the mean error on the 20 public pieces. "Held-out" is the mean error on 122 other recordings (dev B) that were not used for tuning.

| Version | What changed | Valid | Held-out |
|---|---|---|---|
| first idea | network → written notes → `dannenberg` matcher → simple prediction (simulation) | 0.117 | 0.263 * |
| | + report the next note, not a position between notes (simulation) | 0.073 | 0.229 * |
| | + choose between two matchers, limit the prediction to 0.25 s (simulation) | 0.064 | 0.219 * |
| | + smoother tempo estimate (simulation) | 0.062 | 0.216 * |
| | **own tracker** directly on the network output (simulation) | 0.034 | 0.164 * |
| **v0** | first real live version. Worse than the simulation, because the live delay is 120 ms and not 146 ms. | 0.0451 | – |
| **v1** | prediction tuned again for 120 ms | 0.0284 | 0.150 * |
| **v2** | fixes after a code review: tracker settings, start of the piece, repeated notes | 0.0234 | 0.0336 |
| **v3** | new next-note reporter: tempo, metre, skips | 0.0220 | 0.0302 |
| **v4** | tracker 2: better with long notes, pauses and quiet passages | 0.0217 | 0.0295 |
| v4b | same method, cleaner code: very short scores, licence text, no cache files | 0.0217 | – |
| **v5** | two tempo settings of the reporter tuned again | 0.0216 | 0.0288 |
| **v6** | finds its way back after big skips and repeats | 0.0216 | 0.0288 |
| **v7** | decision trees decide about the next note | 0.0183 | 0.0232 |
| **v8** | trees also see the newest energy changes; rule for repeated chords at the start. **Submitted.** | **0.0133** | **0.0186** |

\* Measured before we corrected wrong label times ([T8](#t8-are-the-labels-correct)), so you can compare these only with each other.
The first simulations and dev B in v2 to v4 were measured with other time steps than the later live runs. Small differences between the rows come from this too.

---

## 6. The MIDI follower

Submitted code: [`submissions/yoko-kanno-midi`](../submissions/yoko-kanno-midi)

![MIDI pipeline](figures/midi_pipeline.png)

With MIDI, we know the keys exactly and without delay. So we need no neural network and no prediction. The difficulty is different: wrong notes, extra
notes, trills, and the two hands that do not play exactly together.

### Step 1: match ([`si_midi_online.py`](../submissions/yoko-kanno-midi/si_midi_online.py))

For each key press, the tracker compares these cases and keeps the best path:

- the note belongs to the current chord,
- the note belongs to the next chord,
- the pianist skipped something,
- the note is extra (a trill or a mistake).

The important detail is the price of an "extra note". If the same pitch was played less than 0.3 s ago, it is probably a trill, so ignoring it is
cheap. If the pitch is new, ignoring it is expensive, because it is probably a real score note.

### Step 2: recover when lost (same file)

The same idea as for audio: search the last notes in the whole score, and jump only with strong evidence.

### Step 3: name the note ([`nid.py`](../submissions/yoko-kanno-midi/nid.py))

The tracker says "we are at chord 57". But the note that was just played may belong to chord 56 or 58, because hands and chords are not perfectly
together. This small program (about 70 lines) looks at the pitch and finds the nearest chord that contains it and where this note was not used yet. It looks up to 4 chords
forward and 8 chords back. We then report the beat of *that* chord.

### All MIDI versions

| Version | What changed | Tracked | Valid | Held-out (dev B) |
|---|---|---|---|---|
| **first follower** (19 Dec) | runs `pthmm` (safe) and `dannenberg` (exact) together. The safe one restarts the exact one when it is lost. | 20/20 | 0.0101 | – |
| v0 | audio tracker with MIDI notes as input | 19/20 | 0.0221 | – |
| v0 + audio reporter | shows that prediction is wrong for MIDI: we are then always one note too early | 0/20 | 0.4156 | – |
| **v1** | tracker for single key presses | 20/20 | 0.0079 | 0.00788 |
| **v2** | price of extra notes (trills), better tempo, no forced skips | 20/20 | 0.0060 | 0.00689 |
| **v3** | v2 + "name the note". **Submitted.** | 20/20 | **0.0056** | **0.00568** |

---

## 7. Results

### 7.1 Hidden test, 146 pieces (official run on 22 December)

![Hidden test](figures/hidden_test.png)

| | Audio | MIDI |
|---|---|---|
| Tracked | 146 of 146 | 146 of 146 |
| Mean error | 0.0160 | 0.0097 |
| ≤ 0.05 beat | 97.25% | 99.23% |
| ≤ 0.1 beat | 97.49% | 99.27% |
| ≤ 0.5 beat | 99.50% | 99.75% |
| ASAP, 32 pieces | 0.0172 | 0.0072 |
| Batik, 30 pieces | 0.0167 | 0.0137 |
| Vienna, 84 pieces | 0.0102 | 0.0019 |
| Real-time factor | 0.1625 (6 times faster than the music) | 0.0037 (270 times faster) |

What you can see:

- Our **audio** follower has a mean error 7 times lower than the best other audio entry by error (`hybrid-notes-chroma`, 0.1125).
- Our **MIDI** follower does **not** have the lowest mean error. `dannenberg-midi` has 0.0065, but it lost one of the 146 pieces. The benchmark ranks tracked pieces first, so we are in front.
- The board numbers are from 16 December and our runs from 22 December. All are official runs on the same 146 pieces.

Files: [`results/hidden_test`](results/hidden_test) (our two summary files), [`results/public_board_2026-12-16.csv`](results/public_board_2026-12-16.csv).
Official runs: [audio](https://github.com/pymatchmaker/matchmaker_benchmark/actions/runs/51123025057), [MIDI](https://github.com/pymatchmaker/matchmaker_benchmark/actions/runs/51123096422).

### 7.2 Public set, 20 pieces

![Public set](figures/valid_comparison.png)

| Input | Method | Tracked | Mean error | ≤ 0.05 | ≤ 0.1 | ≤ 0.5 |
|---|---|---|---|---|---|---|
| Audio | **ours, v8** | 20/20 | **0.0133** | 96.05% | 96.56% | 99.54% |
| Audio | arzt_tempo | 18/20 | 0.3598 | 36.80% | 57.01% | 85.92% |
| Audio | arzt | 18/20 | 0.3982 | 27.42% | 47.26% | 84.67% |
| Audio | dixon | 18/20 | 0.5342 | 24.68% | 37.37% | 78.68% |
| Audio | pfkorz | 17/20 | 0.7533 | 7.33% | 34.38% | 87.78% |
| Audio | outerhmm | 18/20 | 1.6028 | 35.42% | 35.68% | 77.84% |
| Audio | skf | 5/20 | 86.5494 | 4.96% | 5.94% | 12.78% |
| MIDI | **ours, v3** | 20/20 | **0.0056** | 99.13% | 99.16% | 99.74% |
| MIDI | dannenberg | 20/20 | 0.0085 | 98.58% | 98.75% | 99.55% |
| MIDI | SLT_OLTW | 20/20 | 0.0201 | 97.70% | 98.02% | 99.05% |
| MIDI | OTM | 20/20 | 0.0211 | 96.45% | 96.69% | 98.84% |
| MIDI | hmm | 20/20 | 0.0231 | 97.94% | 97.99% | 98.95% |
| MIDI | pthmm | 20/20 | 0.0236 | 97.93% | 97.98% | 98.94% |
| MIDI | outerhmm | 20/20 | 0.0317 | 96.06% | 96.53% | 98.51% |
| MIDI | arzt | 20/20 | 0.0367 | 94.87% | 95.48% | 98.27% |
| MIDI | SL_OLTW | 19/20 | 0.0715 | 91.97% | 92.06% | 96.50% |
| MIDI | dixon | 19/20 | 0.1178 | 87.30% | 87.56% | 94.81% |
| MIDI | OPTM | 19/20 | 1.3776 | 94.14% | 94.16% | 95.45% |

This table counts **all** 20 pieces, also lost ones. We used these 20 pieces during development, so the hidden test is the fairer number.

By data set, ours only: audio v8 has 0.0228 on ASAP, 0.0053 on Batik and 0.0114 on Vienna. MIDI v3 has 0.0108, 0.0014 and 0.0015.

### 7.3 One example

![Example piece](figures/example_piece.png)

Each spike is an error. The grey method is often half a beat or more away. Our follower is at 0 most of the time. Our worst moment here is the start: a big error, then quickly correct.

---

## 8. The data and how we kept the tests fair

A program can learn a test by heart. Then its result looks good, but it is worthless. This is called *overfitting*. Our protection has four levels:

| Level | Data | How often used |
|---|---|---|
| 1. Tuning | dev A: 146 recordings; new data, even half: 54; half of the synthetic data | as often as we want |
| 2. Held-out check | dev B: 122 recordings; new data, odd half: 32 (31 later); the other half of the synthetic data | once per finished candidate |
| 3. Sealed test | 257 recordings (test 1); 108 audio and 177 MIDI recordings (test 2) | **once in total**, with a frozen version |
| 4. Hidden test | the 146 benchmark pieces | only by the official system |

**Split by piece, not by recording.** If one pianist's *Ballade No. 1* is in tuning, then all recordings of this *Ballade* in that pool are in tuning.
Otherwise the program could learn the piece.

### Where the data comes from

| Data | Size | Use |
|---|---|---|
| (n)ASAP with MAESTRO recordings | 268 clean recordings | dev A and dev B |
| Chopin competition / cleaned alignments | 32 | new data |
| Jiang 2023, amateur pianists | 41 | new data. Difficult: stops and restarts. |
| Kraisler | 10 | new data |
| Benetos 2012 | 3 | new data |
| Synthetic | 352 for development, 66 for the sealed test | real performances, played by 4 software pianos in 3 rooms (T11) |
| BPSD (Beethoven sonatas) and MusicNet | 32 + 76 | sealed test 2 |

The recordings themselves are **not** in this package. Most of these data sets do not allow us to share them.

### Did our network already know the test pieces? (leak check)

All ASAP pieces of the benchmark are also in the MAESTRO data set. A network trained on them would have an unfair advantage. So we checked every candidate:

- **madmom (we use it): safe.** It was trained on MAPS only.
- Onsets & Velocities, Transkun: safe. They were trained on the MAESTRO training part only, and the benchmark pieces are in the MAESTRO test part.
- basic-pitch: probably a leak. online_amt: not clear. We used neither.

---

## 9. Every test, one by one

Each test has the same form: **Question → How → Result → What it means → Files.** File names are relative to this folder.
`development_code` is written as `dev/` to save space.

### Part A: before the followers

#### T1. Which course challenge fits us?

- **Question:** Where can we improve on the given baseline?
- **How:** quick trials on the *training* data of five other challenges. Nothing was submitted.
- **Result:**

| Challenge | Measure | Baseline | Our quick trial | How |
|---|---|---|---|---|
| Key estimation | tonal distance, lower is better | 0.360 | 0.231 | better key profile; bass notes and first/last part count more |
| Difficulty | macro-F1 | 0.355 | 0.429 | 25 more features, balanced random forest |
| Composer | macro-F1 | 0.31 | 0.558 | random forest on 72 simple features |
| Fingerprinting | accuracy | 56.3% | 72.7% | try all 12 transpositions |
| Melody | F1 | 0.898 | 0.954 | decision trees on each note |

- **What it means:** simple methods already help a lot there. We chose score following because it has a public live ranking and a clear rule.
- **Failure:** fingerprinting with intervals instead of pitches was much worse (26%).
- **Files:** `results/side_probes/`, `dev/key_probes.py`, `dev/difficulty_probes.py`, `dev/composer_probes.py`, `dev/fp_probes.py`, `dev/melody_probes.py`

#### T2. Can two built-in MIDI methods help each other?

- **Question:** `dannenberg` is exact but can get lost. `pthmm` is less exact but stable. Are they better together?
- **How:** run both. If `dannenberg` finds no match for 8 notes and the two disagree, restart it at the position of `pthmm`.
- **Result:** 20 of 20 tracked, mean error 0.0101. **Without** the restart it was 0.0085.
- **What it means:** on clean pieces, the restart made it slightly worse. It helps only when a pianist skips something (T3). This was our first follower, and our first lesson about hybrids.
- **Files:** `runs/midi/ours-first-follower*`

#### T3. First stress test

- **Question:** What happens with wrong notes, extra notes, a pause or a skip?
- **How:** we changed public pieces in four ways (10% wrong notes, 10% extra notes, a pause of 4 s, 6 s cut out) and ran three methods. The run stopped after 14 of the 20 pieces, so some rows have 13.
- **Careful:** even unchanged pieces count as lost here, although the official run follows them. The probable reason: this test saves each MIDI file again, and this moves notes by a tiny time (compare section 12). So use the table only to compare the methods. T14 does not have this problem.
- **Result:** pieces followed:

| | clean | wrong notes | extra notes | pause | skip | mean error after a skip |
|---|---|---|---|---|---|---|
| pthmm | 10/14 | 10/14 | 10/14 | 10/14 | 8/13 | 0.68 |
| dannenberg | 9/14 | 9/14 | 11/14 | 9/14 | 5/13 | 23.86 |
| our first follower | 9/14 | 9/14 | 11/14 | 8/13 | 8/13 | 0.59 |

- **What it means:** skips are the real danger. `dannenberg` gets completely lost. The restart repairs this. A later, better test is T14.
- **Files:** `results/first_stress_test.txt`, `dev/stress_test.py`

#### T4. Which program should listen to the piano?

- **Question:** Several programs turn sound into notes. Which one is best for live use?
- **How:** each program wrote the notes of the 20 public pieces. The same matcher (`dannenberg`; `pthmm` for basic-pitch) followed them. "Prediction" uses the tempo and looks ahead by the delay of the program. (With 150 ms in place of 146 ms, madmom gets 0.117, the number in the version table.)
- **Corrected on 27 December 2026:** all rows are calculated again with one rule, the mean error in score beats over all 19,533 notes. Before, some rows used another unit or another average.
- **Result:**

| Program | Tracked | Mean error | Delay | Usable? |
|---|---|---|---|---|
| **madmom** + prediction | 20/20 | 0.114 | 146 ms | **yes, our choice** |
| madmom, no prediction | 20/20 | 0.519 | 146 ms | too late |
| online_amt + prediction | 19/20 | 0.137 | 160 ms | possible leak |
| Onsets & Velocities + prediction | 20/20 | 0.075 | about 2.8 s | not live |
| Transkun + prediction | 20/20 | 0.069 | whole file | not live |
| basic-pitch + prediction | 18/20 | 0.709 | not live | probably a leak |
| *perfect notes, no delay* | 20/20 | 0.015 | 0 | only a comparison |
| *perfect notes, 150 ms late, no prediction* | 20/20 | 0.569 | 150 ms | only a comparison |
| *perfect notes, 150 ms late* + prediction | 20/20 | 0.098 | 150 ms | only a comparison |

- **What it means:** look at the last three rows. Even *perfect* notes are bad if they are 150 ms late. So we worked on prediction, not on a better network.
- **Files:** `dev/t4_recheck.py` (makes this table), `dev/amt_replay_valid.py`, `dev/predict_sweep.py`; first version with the old numbers: `dev/AUDIO_RESULTS.md`, `dev/amt/`

### Part B: is our program correct?

#### T5. Is our numpy network the same as the original?

- **How:** compare all outputs of our version with madmom.
- **Result:** largest difference 0.000002. On 20 recordings, the final error is the same to four decimals.
- **Files:** `dev/solution_build/check_cnn.py`

#### T6. Does it really never look into the future? (causality)

- **Question:** This is the most important rule. How can we be sure?
- **How:** cut a performance at some point, or destroy everything after this point. All reports **before** the point must stay exactly the same. (For the complete programs we compare the reports up to 0.1 seconds before the cut.)
- **Result:** always the same.

| Version | Test | Passed |
|---|---|---|
| audio v3 to v6, single parts | cut and destroy the future | 60/60, 60/60, 50/50 |
| audio v7, complete program | real benchmark program with a cut file | 6/6 |
| audio v8, complete program | the same | 6/6 |
| MIDI v2, complete program | the same | 6/6 |
| MIDI v3, complete program | the same, on two groups of pieces | 6/6 and 6/6 |
| MIDI v3, single part | 48 random cuts, 51,511 reports | all equal |

- **Files:** `dev/team/asst_a_causal_check.py`, `dev/midi_nid/causal_check.py`, `dev/v6_fork/asst_a_verify_*_causal.log`

#### T7. Is the live program the same as the one that we tuned?

- **How:** for speed, we tuned on saved network outputs. Then we compared this fast version with the live version, 20 ms by 20 ms.
- **Result:** identical on all 78,097 compared time steps (v8) and on 133,771 time steps (reporter of v3). After both programs were copied into the pull requests, a new run on the public set gave exactly the same files, bit for bit.
- **Files:** `dev/team/asst_c_online_test.py`, `dev/v6_fork/asst_b_v8_build.py`, `dev/v6_fork/asst_b_v8_raw.py`

#### T8. Are the labels correct?

- **Question:** Our error was high on some recordings. Is this our fault or a mistake in the data?
- **How:** shift the labels in time and test which shift fits the sound best. The final rule uses only the network output, not our tracker. So our tracker cannot make itself look better.
- **Result:** 39 of 268 recordings had labels that were wrong by a constant time, nearly always 0.5 s. After the correction, the error on dev B went from 0.146 to 0.034. No public benchmark piece was affected.
- We also audited 631 recordings (are the labels in order, do they fit the score?). We put aside 3 dev recordings.
- **What it means:** 97% of what looked like "our tracking error" was a label problem. Without this check we would have tuned on nonsense.
- **Files:** `dev/team/offset_check.py`, `dev/team/label_offsets.py`, `dev/team/gt_audit_all.py`, `dev/v6_fork/midi_dev_manifest.json`

### Part C: does it work on other music?

#### T9. Held-out test, audio

- **How:** tune on dev A, then run once on dev B (122 recordings) and on the odd half of the new data (31 or 32 recordings).
- **Result:** mean error, lower is better:

| | v2 | v3 | v4 | v5 / v6 | v7 | v8 |
|---|---|---|---|---|---|---|
| dev B | 0.0336 | 0.0302 | 0.0295 | 0.0288 | 0.0232 | **0.0186** |
| new data, odd half (32) | 0.0949 | 0.0927 | 0.0903 | 0.0903 / 0.0853 | | |
| the same without one broken recording (31) | | | | v6: 0.0803 | 0.0777 | **0.0746** |

- v6 → v7: gain on dev B 0.0056, 95% interval 0.0037 to 0.0079.
- v8 is better than v7 on both sets, and both intervals are above 0.
- **What it means:** the improvements are real on music that we did not tune on.
- **Files:** `dev/team/*_report.md`, `dev/v6_fork/asst_b_proof_audio.md`, `dev/v6_fork/asst_b_proof_audio2.md`

#### T10. Held-out test, MIDI

| | v1 | v2 | v3 |
|---|---|---|---|
| dev B, 122 recordings | 0.00788 | 0.00689 | **0.00568** |
| new data, odd half, 21 recordings | 0.0663 | 0.0645 | **0.0628** |

- All 122 and all 21 recordings were tracked in every version.
- v1 → v2: gain on dev B between 0.0004 and 0.0018. v2 → v3: gain on dev B between 0.0007 and 0.0018 (both 95% intervals).
- On the new data, the gain from v2 to v3 is **not certain**: its interval includes 0.
- **Files:** `results/midi_reporter_tests/heldout_e2.txt`, `results/midi_reporter_tests/final_eval.txt`

#### T11. Other pianos and other rooms

- **How:** 352 real performances, played by 4 software pianos in 3 virtual rooms (synthetic sound).
- **Result (v3):** mean error 0.0611, 349 of 352 tracked.

| Piano | Error | Room | Error |
|---|---|---|---|
| Salamander grand | 0.0508 | dry living room | 0.0460 |
| MuseScore grand | 0.0524 | concert hall | 0.0620 |
| YDP grand | 0.0530 | echoing studio | 0.0777 |
| upright piano | **0.0889** | upright in the echoing studio | **0.1333** |

- **What it means:** an upright piano in an echoing room is our hardest situation. v4 lowered the error on this data by a further 6.5%.
- **Files:** `dev/team/asst_c_robust_report.md`, `dev/team/asst_c_synth_report.md`

### Part D: stress tests

#### T12. Audio with noise, pauses and cuts

- **How:** 20 recordings of dev B, changed on purpose, version 3.

| Change | Mean error | Tracked |
|---|---|---|
| nothing | 0.0391 | 20/20 |
| pause of 3 s | 0.0397 | 20/20 |
| 10% slower | 0.0453 | 20/20 |
| 10% faster | 0.0543 | 20/20 |
| 2 s cut out | 0.0708 | 20/20 (correct again after 1.33 s, median) |
| a little noise (30 dB) | 0.0451 | 20/20 |
| more noise (20 dB) | 0.0635 | 20/20 |
| strong noise (10 dB) | 0.2482 | 17/20 |
| tape too slow or too fast, so the **pitch** changes by almost 2 semitones | 348 / 389 | **0/20** |

- **What it means:** very stable, with one clear limit. If the piano is tuned almost 2 semitones wrong, the follower cannot work, because it looks for exact keys.
- A second suite with 216 hard trials (silence for 4 to 8 s, jumps of 4 to 6 s, very quiet sound) showed: v3 lost its way for good in 15 trials, v4 in only 1.
- **Files:** `dev/team/asst_c_robust.py`, `dev/team/asst_c_robust_report.md`, `dev/team/asst_c_vtrack2_report.md`

#### T13. Big jumps: does version 6 find its way back?

- **How:** the same 20 recordings; the pianist skips 25 s or repeats 15 s without warning.

| | v5 | v6 |
|---|---|---|
| skip 25 s: tracked | 6/20 | **19/20** |
| skip 25 s: mean error | 39.38 | **2.23** |
| skip 25 s: time to be correct again | 17.0 s | **4.6 s** |
| repeat 15 s: tracked | 0/20 | **14/20** |
| repeat 15 s: mean error | 1.95 | **1.10** |

- **Does it jump when it should not?** In 726 normal recordings there was not one wrong jump. The only jump was correct: a pianist really repeated 50 seconds that were not marked.
- **Files:** `dev/v6_fork/asst_c_recover.py`, `dev/v6_fork/asst_c_recover.md`

#### T14. MIDI stress test

- **How:** 20 pieces × 12 situations = 240 trials. 12 pieces are tuning data and 8 are from the public set, so this shows stability, not a fair ranking on new music.

![MIDI stress test](figures/midi_stress.png)

| Method | Tracked (188 trials that all finished) | Mean error |
|---|---|---|
| **ours, v2** | **188** | **0.0703** |
| dannenberg | 177 | 3.49 |
| pthmm | 175 | 0.93 |
| dixon | 164 | 1.35 |
| SLT_OLTW | 157 | 9.63 |
| arzt | 133 | 2.36 |
| OTM | 122 | 8.33 |

- v2 tracked all 240 of its trials. An earlier setting tracked 237.
- v3 was tested on 228 trials (one piece with bad labels removed): all tracked, and better than v2 in 10 of 12 situations. With 5% wrong keys it was slightly worse, but this difference is not certain.
- We stopped OPTM and SL_OLTW after 58 trials, so they are not in the table.
- **Files:** `results/midi_stress/`, `results/midi_reporter_tests/final_eval_stress.txt`, `dev/midi_stress/`

### Part E: tuning tests

#### T15. How did we choose the MIDI settings?

- **How:** about 26 combinations for v2 and 42 for the note-naming step, on tuning data only.
- **Result:** 25 of the 26 v2 combinations tracked every piece of the public set and of dev A. So our choice is not a lucky point.
- The most useful single changes on dev A: do not force a skip (0.0326 → 0.0198), cheap repeated notes for trills (→ 0.0157), expensive new notes (no lost piece any more).
- v2 still loses two tuning recordings. Both are the first movement of Beethoven's *Tempest* sonata, and in both the labels themselves jump back and forth.
- For note naming, most of the gain comes from looking **forward**, not back. We expected the opposite.
- **Files:** `dev/midi/asst_d_MIDI.md`, `dev/midi/sweep_*.py`, `dev/midi_nid/NID_REPORT.md`, `dev/midi_nid/sweep*.txt`

#### T16. Can we listen faster?

- **Question:** the network waits for 5 pictures of the future (100 ms). What if it waits for fewer?

| Pictures | Delay | Error on dev B | Recordings with more than 1 beat error |
|---|---|---|---|
| **5** | 120 ms | **0.0288** | 0 |
| 3 | 80 ms | 0.0294 | 0 |
| 1 | 40 ms | 0.6671 | 13 of 122 |

- **What it means:** with 3 pictures, more notes are within 0.1 beat, but the mean error is higher. We kept 5.
- **Files:** `dev/v6_fork/asst_b_lag.md`

#### T17. Which part makes the remaining audio error?

- **How:** replace our tracker with the correct answer and keep the reporter. The error that remains comes from the reporter.
- **Result:** in v2, a *perfect* tracker with the same reporter was not better on dev B (0.0355 against 0.0336). So the problem was prediction. This led to v3, and later to the decision trees in v7 and v8.
- A strange detail: the real tracker can beat the "perfect" one, because the network sometimes hears a note early.
- **Files:** `dev/team/ceiling.py`, `dev/v6_fork/asst_b_proof_audio.md`

### Part F: sealed tests, one run each

#### T18. Sealed audio test 1 (20 December, version 5)

| Data | Tracked | Mean error |
|---|---|---|
| nASAP, 101 real recordings | 94/101 | 0.5721 |
| new data, 90 real recordings | 86/90 | 0.4633 |
| **all real, 191** | **180/191** | **0.5431** |
| synthetic, 66 | 58/66 | 0.7062 |

- **Why is the mean so high?** A few lost recordings make very large errors. The middle recording has an error of only **0.016**.
- Four recordings of one Beethoven sonata (Op. 10 No. 1) have labels that are about 24 beats away from the score. No follower can be correct there. Without them the mean is 0.214.
- **An honest detail:** without these four, the method before v5 was slightly better (0.194).
- **Files:** `results/sealed_test_1_audio.json`, `dev/team/sealed_run.py`

#### T19. Sealed audio test 2 (21 December, versions 6, 7 and 8)

32 recordings from BPSD and 76 from MusicNet.

| Version | Tracked | Mean error | Without one bad jump | ≤ 0.1 beat |
|---|---|---|---|---|
| v6 | 108/108 | 0.2979 | 0.0808 | 86.73% |
| v7 | 108/108 | 0.2928 | **0.0757** | 87.46% |
| v8 | 108/108 | 0.2946 | 0.0775 | **87.49%** |

- No recording was lost.
- In one Schubert rondo (D. 959, 4th movement), every version jumped far away for a short time. The main theme returns many times there, so the wrong place looks right.
- **v8 is not clearly better than v7 on this data.** On music like the benchmark it is better (T9). So we may only say: "v8 is better on data like the benchmark".
- **Files:** `results/sealed_test_2_audio.csv`, `dev/v6_fork/asst_b_sealed2_audio.md`, `dev/v6_fork/asst_b_sealed2_protocol.md`

#### T20. Sealed MIDI test (21 December)

| | ours v1 | ours v2 | ours v3 | pthmm | dannenberg | SLT_OLTW |
|---|---|---|---|---|---|---|
| **Real performances (101):** tracked | 96 | 96 | **96** | 95 | 88 | 88 |
| mean error | 0.541 | 0.510 | **0.508** | 0.544 | 0.590 | 37.43 |
| mean without the 4 recordings with wrong labels | 0.0928 | 0.0610 | **0.0586** | 0.0996 | 0.1422 | 29.83 |
| **MusicNet (76):** tracked | 66 | **70** | 69 | 58 | 69 | 67 |
| mean error | 0.333 | 0.219 | 0.230 | 0.719 | **0.058** | 0.360 |
| mean without D. 959 | 0.186 | 0.069 | 0.079 | 0.739 | **0.058** | 0.358 |

- On **real performances**, v3 is the best. The five recordings that it lost were also lost by all three other methods.
- On **MusicNet**, v2 is a little better than v3, and `dannenberg` has the lowest error. MusicNet MIDI is not a real performance: it is the score, moved to the time of a recording.
- The 101 real performances are the same as in T18, but there we used the sound and here the key presses.
- We submitted v3, because the benchmark uses real performances.
- **Files:** `results/sealed_midi_ours.csv`, `results/sealed_midi_references/`, `dev/team/asst_a_sealed_midi_compare.py`

### Part G: how much better could anyone be?

#### T21. Mathematical limits

- **Question:** Can the error become 0?
- **Answer:** No. An audio follower reports every 20 ms. If two notes with different beats fall into the same 20 ms, one report cannot be right for both. The same is true for a follower that only moves forward, when notes are played in another order than written.

| | Our error | Limit for **any** follower | Limit for a follower that never moves back |
|---|---|---|---|
| audio v8 | 0.01330 | 0.00168 (we are 7.9 times above) | 0.00457 (2.9 times) |
| audio v6, before the trees | 0.02155 | 0.00168 (12.8 times) | 0.00457 (4.7 times) |
| MIDI v3 | 0.00556 | 0.00012 (48 times) | 0.00443 (**1.26 times**) |
| MIDI v2 | 0.00604 | 0.00012 (52 times) | 0.00443 (1.36 times) |

- **What it means:** MIDI v3 is only 26% above the best possible follower that never moves back, even one that knows the future. Our follower *may* move back, so this second limit is a comparison, not a hard wall for us.
- **What we cannot prove:** that no other method can be better on new music. The limits are true for these 20 pieces and this scoring rule.
- The two short proofs are in `dev/PROOF.md`, appendix A.
- **Files:** `check_numbers.py` (table 2), `dev/PROOF.md`

#### T22. A limit that comes from the delay

- **Idea:** two pianists play the same until time T. Then one plays the next note at once, and the other one waits. For the next 120 ms the computer hears the same sound from both. So it must be wrong for at least one of them.
- **What it means:** after a sudden, unmarked slowdown, a small error is unavoidable. Only a faster network or a sign in the score can help. This is a principle, not a number for the benchmark.
- **Files:** `dev/v6_fork/LAG_BOUND.md`

#### T23. Where is the remaining error?

- **How:** at each note, compare us with the best of the 10 built-in MIDI methods.

| | Total error | Part where all 10 methods are also wrong |
|---|---|---|
| audio v8 | 259.8 beats | 25.3% |
| MIDI v2 | 118.1 beats | 53.2% |
| MIDI v3 | 108.7 beats | 57.8% |

- More than half of our remaining MIDI error is at notes where **everybody** is wrong. These are probably difficult ornaments or doubtful labels.
- One piece, Liszt's *Transcendental Étude No. 10*, holds 67% of the MIDI v3 error and 55% of the audio v8 error.
- **Files:** `check_numbers.py` (table 3), `dev/team/asst_a_shared_error.py`

### Part H: the official result

#### T24. Hidden test

- **How:** the course team merged our code. Their system ran it on the 146 hidden pieces, once.
- **Result:** see [section 7.1](#71-hidden-test-146-pieces-official-run-on-22-december). Both followers tracked everything.
- **What it means:** the audio error is close to our public result (0.0160 against 0.0133). The MIDI error is higher than on the public set (0.0097 against 0.0056), but it is still small. We do not change our followers because of this result.

---

## 10. Furi's comparison study and the hybrid idea

Furi compared four standard methods on the public set with MIDI input. This study gave us the baseline and the next question. Her numbers:

| Method | Tracked | Mean error | ≤ 0.1 beat | Real-time factor |
|---|---|---|---|---|
| HMM | 20/20 | 0.0231 | 97.99% | 0.1424 |
| Arzt | 20/20 | 0.0367 | 95.48% | 0.0017 |
| PTHMM | 19/20 | 0.0253 | | |
| Dixon | 19/20 | 0.1005 | | |

HMM was the most exact and Arzt the fastest. Her PTHMM run lost one piece because the disk was full. Her Dixon number counts only tracked pieces.
For these two reasons our numbers in section 7 are a little different (0.0236 and 0.1178). HMM and Arzt are identical in both runs, which is a good independent check.

**Her next step was:** "Are HMM and Arzt complementary, so can a hybrid be better?" We tested this with the saved predictions:

![Hybrid idea](figures/hybrid.png)

1. **Do they make the same mistakes?** Only partly. The correlation is 0.37 (1 = always the same mistakes, 0 = no connection). At 3.3% of the notes only HMM was right, at 0.8% only Arzt, and at 1.2% both were wrong.
2. **How good could a perfect switch be?** The switch always picks the better one, because it knows the answer. It reaches **0.0100**. This is much better than HMM alone (0.0231).
3. **But** our own follower reaches 0.0056 without knowing the answer. So we improved one follower and did not build a switch.
4. A perfect switch between HMM and *our* follower would reach 0.0040. So hybrids are not useless. But a real switch does not know the answer, and T2 showed how difficult a good switching rule is.

**Important:** we did not build a live HMM + Arzt hybrid. We only calculated the best case. The worst 1% of the notes makes 83% of the HMM error, so the correlation depends on few notes.

Everything for this part is in [`hybrid_tests`](hybrid_tests), with its own README and a text for the introduction of our report.

---

## 11. What we tried and did not keep

A failed test is also a result. We kept a change only if it helped on **held-out** data.

### Audio

| Idea | What happened |
|---|---|
| Tempo by regression line | worse |
| Switch between two matchers without evidence | repairs one piece, breaks another one |
| HMM alone on written notes | 0.152, worse than the matcher that we had |
| Extra signals for quiet notes under the pedal (6 kinds of energy change) | no real gain. The low-frequency part reacted to the noise of the pedal. |
| Tracker 3 with "quiet sound" correction | dev B a little better, new data worse |
| Slower tempo update | all three tuning sets better, held-out worse. **A typical example of overfitting.** |
| Shorter waiting time of the network | see T16 |
| 10 other tracker settings for v8 | all worse in a first check |
| 7 more ideas after v8 (probability order, uncertainty, score rhythm, tempo, …) | nothing clearly better on both held-out sets |
| Tuning tracker and reporter together; expecting a slowdown where the score marks one | no useful gain |

### MIDI

| Idea | What happened |
|---|---|
| Prediction as in audio | always one note too early: 0/20 |
| Extra rule for trills with neighbour notes | dev A clearly worse |
| Sum over all paths instead of the best path | lost more pieces |
| Middle of all possible positions as the report | no gain |
| Reset after a pause of 2 s | hurt Chopin's *Ballade No. 4* |
| Nearest chord by beat distance; median over notes at the same time | worse |

---

## 12. Bugs and data problems that we found

| Problem | Effect | Solution |
|---|---|---|
| Labels shifted by 0.5 s in 39 recordings | our error looked 4 times too high on dev B | automatic check and correction (T8) |
| MIDI labels a few millionths of a second too early in 46% of the new data | each of these notes counted as the note before | labels moved to the exact key time |
| Simulation used 146 ms delay, live system 120 ms | v0 worse than expected | tuned again (v1) |
| madmom saved some data in the wrong number format | sound level wrong by up to 90 dB | corrected before we used the data |
| The alignment program gives different results in two runs | 8 of 65 recordings different | these labels are marked as less reliable |
| Four recordings of Beethoven Op. 10 No. 1 do not fit the score | error of 24 beats for every follower | reported separately |
| pretty_midi files with two tracks are read wrongly by Matchmaker | wrong notes | write MIDI files with partitura |
| An early "best possible" calculation was wrong (our result was already better) | wrong picture of the limit | replaced by T17 and T21 |
| Our notes said 25.1% in T23 | small mistake | recalculated for this guide: 25.3% |

---

## 13. Weak points that we must say openly

We should write these in the report before somebody asks.

1. **The public set was used many times.** 0.0133 and 0.0056 may be a little too good. The hidden test is the fair number.
2. **The start rule of v8 comes from a public piece** (Chopin Op. 38). It did not act on any held-out piece, so we have no proof that it helps elsewhere.
3. **Dev B was used for several versions**, once per candidate. It is a check, but not as strong as a sealed test.
4. **v8 against v7 is not confirmed** on sealed test 2.
5. **v2 is better than v3 on MusicNet**, and `dannenberg` has the lowest error there and also a lower mean on the hidden test.
6. **Rare wrong jump:** 1 of 108 sealed audio recordings and 1 of 177 sealed MIDI recordings (the same Schubert rondo).
7. **Timing detail of audio:** the benchmark delivers sound that ends 40 ms after the time of our report. Our program uses all of the delivered sound. Every audio entry gets the same sound.
8. **Two development recordings** share their composition with a hidden piece (Beethoven, sonata No. 12, Op. 26, 1st movement), played by other pianists. No hidden recording was used.
9. **Pitch:** the audio follower needs a normally tuned piano (T12).
10. **The network has a non-commercial licence** (CC BY-NC-SA 4.0). This is fine for a course.
11. **We used AI assistants** for a large part of the code, the tests, the lab notes and this guide. The report must say this as the course rules ask. In the file names, `asst_a` to `asst_d` show which assistant wrote a file.

---

## 14. How to run things

### Level 1: check our numbers (1 minute, no music data needed)

You need Python 3.9 or newer.

```bash
git clone --branch yoko-kanno-docs https://github.com/omarjku/matchmaker_benchmark.git
cd matchmaker_benchmark/yoko-kanno-docs
pip install -r requirements.txt
python check_numbers.py       # calculates the main tables again and compares them with this guide
python make_figures.py        # draws all figures again
python hybrid_tests/hybrid_tests.py
```

If you have the zip file, unpack it, open a terminal in `yoko-kanno-docs` and start with the `pip` line.

`check_numbers.py` does not trust our tables. It reads the saved predictions, calculates each error again with the rule of section 2, and stops if a
number is different.

### Level 2: run the followers on the 20 public pieces

First install the benchmark as described in its main [README](../README.md). Then, in the main folder:

```bash
python matchmaker_eval/run_submission.py submissions/yoko-kanno-midi  --fold valid
python matchmaker_eval/run_submission.py submissions/yoko-kanno-audio --fold valid
```

> **Warning.** Always write `--fold valid`. Without it, the program uses the hidden test pieces. We must not do this.

The program downloads the 20 pieces itself. For Furi's four baselines:

```bash
python matchmaker_eval/run_references.py --input-type midi --fold valid --only dixon arzt hmm pthmm --no-leaderboard
```

### Level 3: repeat the development

The folder [`development_code`](development_code) shows how every number was made. It is our laboratory, not a finished product: the scripts need the
original recordings (many gigabytes, not included) and expect our folder structure. Read it to understand; do not expect one click to repeat everything.
Private paths are replaced by `<project>`.

---

## 15. Questions that people may ask

**What is new in your work?**
The combination: the tracker works directly on the network output with the score as a guide, and a learned reporter predicts the note that sounds now. The parts (onset network, HMM, decision trees, sequence search) are known methods.

**Why not one big neural network?**
Not enough data with correct labels, little time, and it must run live. Our parts can also be tested one by one.

**Why does the audio follower sometimes report before the note?**
On purpose. The scoring takes the last report before the note. We must predict to be right at this moment.

**Is prediction cheating?**
No. It uses only the past. T6 shows that a change of the future changes no earlier report.

**Why is MIDI so much better than audio?**
MIDI gives the exact key at once. Audio must first recognise it, and this takes 120 ms.

**What does "20 of 20 tracked" mean?**
In no 30-second window was the middle error above the limit. It does not mean that every note was correct.

**Why is the mean not 0 when most notes are perfect?**
Few notes with large errors make the mean. The median error is 0.

**How do you know that you did not overfit?**
Three signs: gains on held-out data, sealed tests that ran once, and the hidden test where all 146 pieces were tracked.

**Could you still improve?**
Audio: yes, mostly with a faster and better network. MIDI: a little on these pieces; more than half of the error is where all methods fail.

**What fails?**
A piano with another tuning, strong noise in quiet passages, and music where a theme returns many times (a rare wrong jump).

**Why did you not build the HMM + Arzt hybrid?**
We calculated its best case first: 0.0100. Our single follower was already at 0.0056.

**Is it fast enough?**
Yes. Audio needs 16% of the available time and MIDI less than 1%.

---

## 16. Where is which file?

### Main folder of the branch

| Path | Content |
|---|---|
| [`submissions/yoko-kanno-audio`](../submissions/yoko-kanno-audio) | **the submitted audio follower**: `solution.py` (connects the parts), `piano_cnn.py` (listen), `si_online.py` (match and recover), `reporter.py` and `event_predictor.py` (predict), two `.npz` files with the learned numbers |
| [`submissions/yoko-kanno-midi`](../submissions/yoko-kanno-midi) | **the submitted MIDI follower**: `solution.py`, `si_midi_online.py` (match and recover), `nid.py` (name the note) |
| everything else outside `yoko-kanno-docs` | the benchmark itself and the entries of other teams, not our work |

### Folder `yoko-kanno-docs`

| Path | Content |
|---|---|
| `DOCUMENTATION.md` / `.pdf` | this guide |
| `check_numbers.py` | calculates the main numbers again |
| `make_figures.py`, `figures/` | the figures and their code |
| `hybrid_tests/` | the hybrid tests for Furi's study, with data and text for the report |
| `runs/audio`, `runs/midi` | saved predictions (`.npz`) and official scores (`.metrics.json`) of our versions and all built-in methods on the 20 public pieces |
| `runs/ground_truth_*.npz` | the correct positions of these 20 pieces |
| `results/` | saved results of the stress tests, sealed tests, hidden test, side trials and the public board |
| `development_code/` | all development scripts and lab notes (next table) |

### Folder `development_code`

| Path | Content | Tests |
|---|---|---|
| `PROOF.md` | limits, proofs and what we may claim | T19–T23 |
| `AUDIO_RESULTS.md`, `amt/` | comparison of the listening programs | T4 |
| `*_probes*.py`, `key_nested.py` | trials on other course challenges | T1 |
| `stress_test.py` | first stress test | T3 |
| `team/RESULTS.md` | **diary of the audio versions v0 to v5** | |
| `team/dev.py`, `make_split.py` | the data split | |
| `team/asst_b2_*`, `asst_c2_*`, `verify_*` | first own tracker, code reviews and re-checks | T9 |
| `team/asst_c_vtrack*.py` | trackers 1, 2 (v4) and 3 (not kept) | T12 |
| `team/asst_c_predict*`, `asst_c_online*`, `asst_c_retune*` | next-note reporter (v3, v5) | T7, T9 |
| `team/asst_c_newdata*`, `asst_c_synth*` | new and synthetic data | T11 |
| `team/label_offsets*`, `gt_audit*` | label checks | T8 |
| `team/sealed_run.py` | sealed audio test 1 | T18 |
| `solution_build/` | old audio versions v1 to v5 and checks of the numpy network | T5 |
| `v6_fork/asst_c_recover*` | recovery after jumps (v6) | T13 |
| `v6_fork/asst_b_audio*`, `asst_b_proof_audio*`, `asst_b_v8_*` | decision-tree reporters (v7, v8) and late ideas | T9, T17 |
| `v6_fork/asst_b_sealed2_*` | sealed audio test 2 | T19 |
| `v6_fork/asst_a_verify_*` | independent checks of v6, v7, v8 | T6 |
| `midi/` | MIDI follower v0 to v3, tuning, sealed MIDI run | T10, T15, T20 |
| `midi_nid/` | "name the note" step of MIDI v3 | T10, T15 |
| `midi_stress/` | MIDI stress test | T14 |

If a lab note and this guide have different numbers, the guide is newer. Lab notes were written during the work and can contain preliminary values.

---

## 17. What is still to do

- **Report:** 6 pages, due 12 January 2027. The hybrid text for the introduction is ready in `hybrid_tests/INTRODUCTION_TEXT.docx`.
- **Talk:** January 2027.
- **AI statement** in the report, as the course rules ask.
- **Public board:** check when the website shows our two entries, and then use the published rank.
- **Annotation task** of the course: cancelled by the lecturer on 9 December 2026.

---

## 18. Sources and licences

| What | Source | Licence |
|---|---|---|
| Matchmaker and the benchmark | [pymatchmaker](https://github.com/pymatchmaker/matchmaker_benchmark) | Apache-2.0, see [`LICENSE`](../LICENSE) |
| Onset network | R. Kelz, S. Böck, G. Widmer: *Deep Polyphonic ADSR Piano Note Transcription*, ICASSP 2019; [madmom_models](https://github.com/CPJKU/madmom_models) | CC BY-NC-SA 4.0 |
| Our code | team Yoko Kanno | Apache-2.0 |
| ASAP, Batik and Vienna 4x22 annotations (20 public pieces) | the benchmark, see [`resources/ATTRIBUTION.md`](../resources/ATTRIBUTION.md) and the pages of the data sets | the licences of the data sets; use them for non-commercial research |
| Monotone limit (T21) | Robertson, Wright, Dykstra: *Order Restricted Statistical Inference*, 1988 | |

The names of the built-in methods and their papers are on the benchmark board.
