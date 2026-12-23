"""Reference MIDI methods on sealed2_midi, run once (Track D). Our own followers are NOT run here (Assistant D did that once).

Entries: exactly midi/run_sealed2_midi.build_sealed_entries (MusicNet TRUSTED 76 + nASAP 101).
Scoring: exactly v6_fork/midi_dev_eval.run_one_piece (eval_midi.eval_piece: official 30 s windows at 0.1 musical beat).
Usage (from experiments/): python team/asst_a_sealed_midi_refs.py run <method>   (resumes; one method per process)
                           python team/asst_a_sealed_midi_refs.py summary <method> [<method> ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP / "midi"), str(EXP / "v6_fork")]
OUT = EXP / "midi_sealed_runs"


def entries():
    import run_sealed2_midi as H
    out = []
    for tier in ("primary", "secondary"):
        for e in H.build_sealed_entries(tier):
            out.append(dict(key=e["key"], comp=e["comp"], split=tier, dataset=e["dataset"], gt_audit_verdict=e["verdict"],
                            score_path=e["score_path"], midi_path=e["midi_path"], gt_path=e["gt_path"],
                            meter_path=e["meter_path"], performance_tempo=None,
                            duration_s=float(np.load(e["gt_path"])["gt_t"].max())))
    return sorted(out, key=lambda e: (e["split"], e["score_path"], e["key"]))  # score cache locality


def run(method):
    import midi_dev_eval as N
    OUT.mkdir(exist_ok=True)
    f = OUT / f"{method}.jsonl"
    done = {json.loads(line)["key"] for line in f.read_text().splitlines() if line.strip()} if f.exists() else set()
    N.enable_score_cache(True)
    with f.open("a") as fo:
        for e in entries():
            if e["key"] in done:
                continue
            r = N.run_one_piece(method, e, timeout_s=900)
            r["comp"] = e["comp"]
            fo.write(json.dumps(r) + "\n")
            fo.flush()
    print("done", method, flush=True)


def summary(methods):
    for m in methods:
        rows = [json.loads(line) for line in (OUT / f"{m}.jsonl").read_text().splitlines() if line.strip()]
        by = defaultdict(list)
        for r in rows:
            by[r["split"]].append(r)
        for tier, rs in sorted(by.items()):
            tr = [r for r in rs if r["tracked"]]
            pool = lambda xs: sum(r["sum_ae"] for r in xs) / max(1, sum(r["n_fin"] for r in xs))
            acc = sum(r["n_01"] for r in rs) / max(1, sum(r["n_gt"] for r in rs))
            bad = [r["key"] for r in rs if r["status"] != "ok"]
            print(f"{m:11s} {tier:9s} tracked {len(tr)}/{len(rs)}  mean(all) {pool(rs):.5f}  mean(tracked) {pool(tr):.5f}"
                  f"  acc@0.1 {acc:.4f}  errors/timeouts {len(bad)}")
            print("    lost:", sorted(r["key"] for r in rs if not r["tracked"]))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "summary": lambda: summary(sys.argv[2:])}[sys.argv[1]]()
