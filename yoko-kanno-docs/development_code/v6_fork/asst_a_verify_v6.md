# Assistant A: independent check of Assistant C's recovery (v6) — 2026-12-20

Script: `v6_fork/asst_a_verify_v6.py`. It is my own scoring code, not Assistant C's. It uses the live form: tracker at 50 Hz, then `Report2Online(w_geom=0.65, geom_tau=2.5)`, a 0.12 s clock, `LABELFIX=1` and `fastpred.eval_path`. v5 is `v6_fork/submission/si_online.py`; v6 is `asst_c_recover.py`. The splits are dev B from `dev.py` and the new-dev odd half from `asst_b3_eval.folds(held_out=True)`. Runtime is 30 s on 1 process.

| Check | Assistant C (50 Hz) | Assistant A |
|---|---|---|
| dev B, 122 pieces: mean beat error | 0.0288 → 0.0288 | 0.0288 → 0.0288, 0 → 0 pieces with mean > 1 beat |
| new odd, 32 pieces: mean beat error | 0.0903 → 0.0853, 1 → 1 piece > 1 beat | 0.0903 → 0.0853, 1 → 1 piece > 1 beat |
| Pieces where the path changes | only Schubert 894-2 KimSY16 | only Schubert 894-2 KimSY16 (0.1236 → 0.0321) |
| Causality (output on a prefix of the input = full output cut at the same point) | 50/50 | 15/15, including the jump piece |
| Frame-by-frame (as `solution.py` drives it) vs batch | 4/4 | 3/3, bit-identical |

I did not re-run the stress tests (skip_25s, rep_15s).

## Official benchmark

- **Submission:** `code/matchmaker_benchmark/submissions/yoko-kanno-audio-v6/`. It is a copy of `v6_fork/submission` with `si_online.py` replaced by `asst_c_recover.py` (same API). `solution.py` and the registered method name `yoko-kanno-audio` are unchanged.
- **Smoke test:** `validate_submission.py --smoke` passes (1/1 tracked). One warning: the method name differs from the directory name.
- **Valid run:** `run_submission.py submissions/yoko-kanno-audio-v6 --fold valid --output results/runs/valid/yoko-kanno-audio-v6`. Log: `v6_fork/official_v6_valid.log`.
- **Valid result:** v6 mean_b **0.0216**, 20/20 tracked, acc@0.1b 0.9397. v5 gives exactly the same: 0.0216, 20/20, 0.9397. All 20 `wp_*.tsv` files are byte-identical to v5.
- The eval fold was not run.

**Verdict:** Assistant C's numbers are confirmed. v6 is causal, identical to v5 on clean pieces, and only rescues a real jump, so it is safe to adopt as the v6 candidate.
