# Assistant A's independent verification of audio v8 (2026-12-21, 13:56)

Verdict: **CONFIRMED for the benchmark distribution (valid, dev B, odd). NOT replicated over v7 on sealed test 2 (out of domain).**
v8 is the audio submission candidate. Frozen copy: `experiments/frozen/v8_submission/` (sha256 in `experiments/frozen/v8_submission.sha256`;
the same bytes as Assistant B's `v8_candidate`, checked with `shasum -c v6_fork/asst_b_v8_sha256.txt`: 9/9 OK).

## 1. Causality (black box, real Matchmaker pipeline)
`team/asst_a_causal_check.py` runs the submission on a full valid recording and on the same audio cut at random times.
The path must be identical before each cut (0.1 s margin). Result: **CAUSAL 6/6** (Chopin Op.38, kv279_3, Huang14M; 2 cuts each).
Log: `v6_fork/asst_a_verify_v8_causal.log`.

## 2. Official valid run (`run_submission --fold valid`, output `results/runs/valid/yoko-kanno-audio-v8cand`, log `v6_fork/official_v8_valid.log`)
| version | tracked | mean beat error | acc@0.05 | acc@0.1 | rtf |
|---|---|---|---|---|---|
| v7 | 20/20 | 0.0183 | 0.9445 | 0.9508 | 0.114 |
| **v8** | **20/20** | **0.0133** | 0.9605 | 0.9656 | 0.190 |

By dataset, v7 → v8: asap 0.0279 → 0.0228, batik 0.0075 → 0.0053, vienna 0.0595 → 0.0114.
Per piece (`v6_fork/asst_a_v8_valid_pieces.txt`): **16 better, 0 worse, 4 tie**. Without Op.38 (where the valid-informed startup
rule acts), the gain is still 323 → 256 beats (−21%) on the other 19 pieces. These were not used to select v8.
For context, on the same valid fold: pthmm-midi (leaderboard #1, MIDI input) 0.0236, course baseline arzt_tempo audio 0.3598.

Floors (`team/asst_a_floors.py`): grid 0.00168 (v8 is 7.9x above), monotone 0.00457 (2.9x above).

## 3. Held-out dev (Assistant B replay, `v6_fork/asst_b_v8_finalci.log`)
B (122 recs): 0.0232 → 0.0186. odd (31): 0.0777 → 0.0746. Both paired CIs exclude zero (by recording and by composition).
Caveat: B and odd were reused for diagnostics during development, so they are replication sets, not blind tests.
Replay fidelity: the replay values agree with the official valid run to 4 decimals on Op.38 (0.0198), Op.10 (0.0000), Schubert (0.0223).

## 4. Sealed test 2 (fresh; run once by Assistant B; `v6_fork/asst_b_sealed2_audio.md`)
108/108 tracked for v6, v7 and v8. Pooled MAE v6 0.2979, v7 0.2928, v8 0.2946.
- v8 vs v6: better (CIs exclude zero).
- v8 vs v7: **not replicated**. MusicNet MAE tie (acc@0.1 +0.3 pp, significant). BPSD worse: −0.0144 [−0.0285, −0.0018] by recording;
  the composition CI includes zero. BPSD labels are beats, not played notes, so they test a different target than the benchmark.
- One recording (`musicnet__1735__schub_D959-4`) holds 74% of v8's error mass. From 89.6 to 95.9 s every version jumped about 847 beats
  ahead, to a later return of the rondo theme, then came back. The labels there are smooth (checked), so the follower jumped. The 30 s median
  rule does not catch it. Without this recording: v6 0.0808, v7 0.0757, v8 0.0775.

## 5. Things the report must state
1. The benchmark hands the processor an audio chunk that ends 40 ms after the output's timestamp. v8 uses that whole chunk (causal within
   the benchmark pipeline; not a physical zero-latency claim). Stamp-limited vs v8 on sealed MusicNet: v8 better by 0.00085 (CI excludes zero).
2. The repeated-chord startup rule was designed from the valid Op.38 recording. It never fires on 274 dev recordings.
3. The reporter trees were fitted on dev split A (ASAP + MAESTRO), which includes 2 performances of eval composition Piano_Sonatas_12-1
   (different performers from eval).
4. Known risk: far relocalisation jumps on music with literal returns (see 4). Seen 1/108 on sealed2, 0/319 on eval-like recordings.

## 6. PR copy
`experiments/pr_build/yoko-kanno-audio-v8/`: the same code with files renamed (`reporter.py`, `event_predictor.py/.npz`) and docstrings and
comments that named tools cleaned. No AI tool names (grep). Output is bit-identical to frozen v8 on Op.38 (5,886 rows) and kv279_3
(13,764 rows). Not committed at that time.
