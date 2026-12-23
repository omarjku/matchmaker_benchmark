# PROOF: how close we are to the best possible follower (Track D, living document)
Started 2026-12-21 13:22, updated 14:35. Owner: Assistant A. Every number names its source file.

## 0. What can be proven, and what cannot
- **Provable (hard floors):** the scoring rule itself puts a floor under every follower (section 1).
- **Not provable:** "no method can ever do better" on unseen performances. On a finite benchmark a
  lookup table could score 0, so any lower bound on *generalisation* error needs a model of how
  performances are generated. Above the floors the evidence is empirical:
  - where the remaining error sits, and whether every other follower also fails there (section 2)
  - held-out and sealed tests, with 95% CIs (sections 3-5)
  - a plateau of distinct ideas
- Assistant B's audio stop-rule audit (`v6_fork/asst_b_proof_audio2.md`, "Stop-rule decision") agrees: the floors hold, and a
  causal floor stays open. The 40 ms chunk timing (section 3) and onset-sampled scoring stop the fixed-delay proof in
  `v6_fork/LAG_BOUND.md` from being a dataset floor.

## 1. Hard floors from the scoring rule (valid fold, 19,533 notes)
Rule: at each annotated onset the benchmark scores the LAST position the follower reported at or before it.
A follower reports once per 20 ms frame (audio) or once per MIDI message, so annotations between two
report times share one value.
- **Grid floor:** the minimum over free values per group, i.e. the sum of |b - group median|. It holds even for a follower that knows the future.
- **Monotone floor:** the same with values that never decrease (L1 isotonic regression, PAVA). It binds only followers that never move backward.

Script `team/asst_a_floors.py`. Its "actual" column reproduces the official means exactly.

| run (valid, official) | actual | grid floor | monotone floor | actual / grid | actual / monotone |
|---|---|---|---|---|---|
| **audio v8 (ours)** | **0.01330** | 0.00168 | 0.00457 | 7.9x | 2.9x |
| audio v7 | 0.01829 | 0.00168 | 0.00457 | 10.9x | 4.0x |
| audio v6 | 0.02155 | 0.00168 | 0.00457 | 12.8x | 4.7x |
| arzt_tempo audio (course baseline) | 0.35976 | 0.00252 | 0.00516 | 143x | 70x |
| **MIDI v2 (ours)** | **0.00604** | 0.00012 | 0.00443 | 52x | **1.36x** |
| MIDI v1 (ours) | 0.00788 | 0.00017 | 0.00448 | 47x | 1.8x |
| dannenberg-midi | 0.00845 | 0.00012 | 0.00443 | 73x | 1.9x |
| pthmm-midi (leaderboard #1 on eval) | 0.02364 | 0.00116 | 0.00454 | 20x | 5.2x |

Reading:
- **Audio:** even a clairvoyant follower can gain at most 7.9x over v8. A clairvoyant follower that never moves backward can gain at most 2.9x.
- **MIDI:** v2 is within 36% of the best possible follower that never moves backward, even one that knows the whole future.
  Only reporting a lower beat for notes played out of score order can go further (`midi_nid/`, v3).

## 2. Where the remaining error sits, and is it shared? (`team/asst_a_shared_error.py`)
For each annotated onset, take the error of the best of the 10 MIDI reference followers, chosen with hindsight.
Call this the envelope. It is a strong comparator: those followers read the exact played notes. Envelope mean: 0.0027.

| target (valid) | mass (beats) | mass where every reference errs > 0.1 | > 0.5 | mass above the envelope |
|---|---|---|---|---|
| audio v8 | 259.8 | 25.3% | 21.2% | 208.5 beats (80%) |
| MIDI v2 | 118.1 | 53.2% | 42.2% | 65.1 beats (55%) |

MIDI v2 source: `v6_fork/asst_a_shared_error_midi_v2.txt`.
- One piece, Liszt Transcendental Etude 10 (CaoJ03M), holds 55% of v8's error (143 beats) and 73% of MIDI v2's (86 beats).
  Even the envelope loses 48 beats there.
- **Audio:** most of the remaining error (80%) is where some MIDI follower is right. So the gap is audio *detection*
  (transcription quality and latency), not tracking logic. Closing it needs a better transcription front end than the
  2014 onset CNN. That is not possible before the deadline.
- **MIDI:** half of the remaining error is where every reference also fails (labels, ornaments, ambiguous repeats).

## 3. Audio: v8 status (verification `v6_fork/asst_a_verify_v8.md`)
- **Official valid:** 20/20, 0.0133 (v7 0.0183). 16 pieces better, 0 worse, 4 tied. Causality 6/6 through the real pipeline.
- **Held-out dev (replication sets):** B 0.0232 → 0.0186; odd 0.0777 → 0.0746. CIs exclude zero.
- **Sealed test 2 (fresh, run once):** 108/108 tracked. v8 beats v6. v8 vs v7 is **not replicated**:
  - MusicNet ties (acc@0.1 +0.3 pp).
  - BPSD is worse. Its labels are beats, a different target from the benchmark's.
  - One rondo recording had an 847-beat relocalisation excursion in every version.
- **Disclosures:**
  - The benchmark's audio chunk ends 40 ms after its output stamp, and v8 uses the whole chunk.
  - The repeated-chord startup rule was designed from valid Op.38.
- **Stop rule** (Assistant B audit):
  1. causal bound: open
  2. tracking gap: open
  3. reporter gap: not established
  4. lost pieces: 0 on dev
  5. plateau: local only. 7 post-freeze ideas gave no gain on both held-out splits beyond their CIs.

## 4. MIDI: status
- **v2 (Assistant D E2), frozen:**
  - Official valid: 20/20, 0.00604 (pthmm 0.0236, 3.9x higher). Causality 6/6.
  - Held-out dev B: 0.00788 → 0.00689, gain CI [+0.00036, +0.00179].
  - Held-out new_odd: 0.0663 → 0.0645, gain CI [+0.00087, +0.00321].
  - Stress suite: 240/240 tracked.
  - Sources: `midi/logs/heldout_e2.txt`, `midi/ASST_D_MIDI.md`.
- **v3** (v2 + note-identity reporter, `midi_nid/NID_REPORT.md`), frozen `midi/yoko-kanno-midi-v3/`:
  - Official valid: 20/20, 0.00556 (1.26x the monotone floor). Per piece: 4 better, 3 worse, 13 tied; the pooled valid gain
    comes from CaoJ03M. 58% of v3's remaining error falls where all 10 references err > 0.1 (`v6_fork/asst_a_shared_error_midi_v3.txt`).
  - Causality: 6/6 (agent's run) and 6/6 on three other pieces (`v6_fork/asst_a_verify_midi_v3_causal.log`).
  - Held-out dev B (run once): 0.00689 → 0.00568, gain CI [+0.00069, +0.00175].
  - Held-out new_odd: 0.0645 → 0.0628, gain CI [−0.00101, +0.00445] (not significant).
  - Stress: 228/228 tracked; better in 10 of 12 conditions.
- **Sealed (run once, `midi/logs/sealed2_midi_ours.txt`):** see section 5.
- **Choice:** v3 for the benchmark entry. The eval uses real performance MIDI. On real performances (nASAP sealed, dev B, valid),
  v3 has the lower error, and tracking is identical on all 661 such recordings. On the pre-registered primary sealed set (MusicNet),
  v2 was better. That set is an aligned note stream (score notes with alignment timing), not a performance. State this in the report.

## 5. Sealed tests (once per input type, frozen versions only)
**Audio, sealed2:** done 13:55 (`v6_fork/asst_b_sealed2_audio.md`).

| version | tracked | MAE | MAE without the D959-4 excursion | acc@0.1 |
|---|---|---|---|---|
| v6 | 108/108 | 0.2979 | 0.0808 | 86.73% |
| v7 | 108/108 | 0.2928 | 0.0757 | 87.46% |
| v8 | 108/108 | 0.2946 | 0.0775 | 87.49% |

**MIDI, sealed2_midi:** done 14:03 (`midi/logs/sealed2_midi_ours.txt`, run once by Assistant D).
Mean over all recordings, lost ones included. CIs are paired bootstrap, by recording and by composition.

| set | v1 | v2 | v3 | v2 − v3 |
|---|---|---|---|---|
| primary: MusicNet aligned note stream (76) | 66/76, 0.333 | **70/76, 0.219** | 69/76, 0.230 | −0.0105, CI < 0 (v2 better) |
| secondary: nASAP real performance MIDI (101) | 96/101, 0.541 | 96/101, 0.510 | **96/101, 0.508** | +0.0027, CI > 0 (v3 better) |

- nASAP: 4 of the 5 lost recordings (Sonatas_5, 4 performers) have a constant error of about 24 beats over the whole piece in
  every version. That is a score/label structure mismatch that no follower can fix.
- MusicNet losses are marginal: worst 30 s medians of 0.17-0.5 beat against the strict 0.1-beat MIDI rule.
**Reference methods on the same sealed MIDI sets** (each run once, 21 Dec 14:00-14:30, `team/asst_a_sealed_midi_refs.py`;
comparison `team/asst_a_sealed_midi_compare.py` → `v6_fork/asst_a_sealed2_midi_refs.txt`):

| sealed set | v3 (ours) | pthmm (eval #1) | dannenberg | SLT_OLTW |
|---|---|---|---|---|
| nASAP real performances (101): tracked | **96** | 95 | 88 | 88 |
| nASAP: mean without the 4 Sonatas_5 recordings (97) | **0.0586** | 0.0996 | 0.1422 | 29.83 |
| MusicNet aligned streams (76): tracked | 69 (v2: 70) | 58 | 69 | 67 |
| MusicNet: mean without D959-4 (75) | 0.0794 (v2: 0.0687) | 0.7387 | **0.0583** | 0.3577 |

- **nASAP (the eval's input type):** every recording v3 loses, all three references also lose (5 of 5). The references lose
  1-8 more that v3 tracks (dannenberg and SLT_OLTW: 8, mostly La Campanella). On the 88 recordings that both v3 and
  dannenberg track: v3 0.0135, dannenberg 0.0252; v3 is lower on 59 of 88.
- **MusicNet:** v3 loses one recording that all three references track (beeth_son_13-1). Without D959-4, dannenberg has the
  lowest error.
- **D959-4 (Schubert rondo, literal returns):** our MIDI follower also makes a far relocalisation excursion there. It holds
  30,740 of v3's 46,155 beat-errors on MusicNet (mean 4.66 beats; dannenberg 0.041). It is the same piece as the audio outlier.
  The piece stays "tracked" (the excursion fills less than half of every 30 s window), but it dominates the mean. The
  references have no global relocaliser, so they cannot jump far; instead they lose more recordings.

## 6. Bottom line (what we may claim)
1. Both followers sit close to the provable floor for followers that never move backward: audio 2.9x, MIDI 1.26x (v3).
   A 100x gain is mathematically impossible for audio: at most 7.9x, and only for a clairvoyant follower.
2. On the benchmark's own valid fold, our audio follower (0.0133) has a lower error than every MIDI reference except
   dannenberg-midi (0.0085), including leaderboard #1 pthmm-midi (0.0236). It is 27x lower than the best other audio method
   (arzt_tempo 0.3598, 18/20 tracked). Our MIDI follower (v3 0.0056, v2 0.0060) has the lowest error of all methods.
3. The v7 → v8 audio gain holds on benchmark-like data, but not on out-of-domain sealed recordings. Claim
   "v8 ≥ v7 in domain; v8 > v6 everywhere", not more.
4. The main known risk is a rare far relocalisation jump on music with literal returns: 1/108 sealed audio, 0/319 eval-like.
   The MIDI follower makes the same excursion on the same sealed piece (D959-4): 1/177 sealed MIDI recordings.
   On valid, the largest single step in the reported position is 6 beats for audio v8 and MIDI v3 (pthmm-midi: 8).
   Cost: on sealed MusicNet that one excursion raised v3's pooled mean from 0.079 to 0.230, with no change in tracking.
5. On sealed real-performance MIDI (nASAP), v3 tracks more recordings than every reference (96/101; pthmm 95, dannenberg 88,
   SLT_OLTW 88), and all three references also lose every recording v3 loses. So those losses come from the data (score and
   label mismatches), not from our method. A 100% eval tracking rate is still not guaranteed: the eval tracking rate decides
   the rank before the mean does.

## Appendix A. Formal statements of the two floors (for the report)
**Setting.** The benchmark gives annotated onsets $(t_i, b_i)$, $i = 1..N$, with times $t_i$ and score beats $b_i$. A follower
emits outputs $p_j$ at stream times $s_1 < s_2 < \dots$. The stream fixes these times: one per 20 ms hop for audio, one per
MIDI message for MIDI. Where several outputs share one time, the last one counts. The score at onset $i$ is $|p_{c(i)} - b_i|$
with $c(i) = \max\{j : s_j \le t_i\}$, and the reported metric is $E = \frac1N \sum_i |p_{c(i)} - b_i|$.

**Theorem 1 (grid floor).** Let $C_j = \{i : c(i) = j\}$. Every follower, even one that knows all $b_i$ in advance, has
$E \ge \frac1N \sum_j \sum_{i \in C_j} |b_i - \operatorname{med}(b_{C_j})|$.

*Proof.* $E = \frac1N \sum_j \sum_{i \in C_j} |p_j - b_i|$. The terms for different $j$ share no variable, so each can be minimised
alone. For one $j$, $\sum_{i \in C_j} |p - b_i|$ is minimised by any median of $\{b_i\}_{i \in C_j}$ (the L1 location problem). ∎

**Theorem 2 (monotone floor).** If, in addition, $p_1 \le p_2 \le \dots$, then $E \ge \frac1N \min_{q_1 \le q_2 \le \dots}
\sum_j \sum_{i \in C_j} |q_j - b_i|$. This minimum is the L1 isotonic regression of the cell data. The pool-adjacent-violators
algorithm with (weighted) block medians computes it exactly.

*Proof.* The constraint set only shrinks the minimisation in Theorem 1. L1 isotonic regression is solved exactly by PAVA
with medians: Robertson, Wright & Dykstra, *Order Restricted Statistical Inference* (1988), ch. 1. ∎

**Remarks.**
- (i) Both bounds use only the labels and the output grid. They hold for every possible follower, causal or not.
- (ii) Our followers move backward at times (v8 does so 328 times on dev B), so Theorem 2 does not bind them. Theorem 1 does.
- (iii) `team/asst_a_floors.py` computes both quantities. Its "actual" column reproduces the official metric exactly,
  which checks the cell construction $c(i)$ against the benchmark's own scoring code.
- (iv) No comparable theorem exists for *causal* followers without a model of performer timing. A lookup table can
  score 0 on any fixed finite set. This is why sections 2-5 use held-out and sealed evidence.
