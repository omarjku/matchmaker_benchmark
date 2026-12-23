"""Compare our MIDI followers (Assistant D's one sealed run) with reference methods on sealed2_midi, recording by recording.

Reads midi/logs/sealed2_midi_ours.csv (v1, v2, v3) and midi_sealed_runs/<ref>.jsonl. Uses only recordings that every
listed method has, so partial reference runs compare fairly. No method is run here.
Usage (from experiments/): python team/asst_a_sealed_midi_compare.py dannenberg pthmm SLT_OLTW
"""
import csv
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
# Single recordings that dominate a tier's mass (see PROOF.md section 5): a far jump on a rondo, and a score/label mismatch.
DROP = {"primary": ["schub_D959-4"], "secondary": ["Sonatas_5"]}


def load(refs):
    runs = {}
    for r in csv.DictReader(open(EXP / "midi/logs/sealed2_midi_ours.csv")):
        runs.setdefault(r["model"], {})[r["key"]] = dict(
            tier=r["tier"], tracked=r["tracked"] == "True", n_gt=int(r["n_gt"]), n_fin=int(r["n_fin"]),
            sum_ae=float(r["sum_ae"]), n_01=float(r["n_01"]))
    for m in refs:
        for line in (EXP / "midi_sealed_runs" / f"{m}.jsonl").read_text().splitlines():
            r = json.loads(line)
            runs.setdefault(m, {})[r["key"]] = dict(tier=r["split"], **{k: r[k] for k in ("tracked", "n_gt", "n_fin", "sum_ae", "n_01")})
    return runs


def stats(run, keys):
    rs = [run[k] for k in keys]
    mean = lambda xs: sum(r["sum_ae"] for r in xs) / max(1, sum(r["n_fin"] for r in xs))
    return (sum(r["tracked"] for r in rs), len(rs), mean(rs), mean([r for r in rs if r["tracked"]]),
            sum(r["n_01"] for r in rs) / max(1, sum(r["n_gt"] for r in rs)))


def main(refs):
    runs = load(refs)
    names = ["v1", "v2", "v3"] + refs
    common = set.intersection(*(set(runs[m]) for m in names))
    for tier in ("primary", "secondary"):
        keys = sorted(k for k in common if runs["v3"][k]["tier"] == tier)
        rest = [k for k in keys if not any(d in k for d in DROP[tier])]
        print(f"\n{tier}: {len(keys)} recordings common to all; 'rest' drops {DROP[tier]} ({len(keys) - len(rest)})")
        print("| method | tracked | mean (all) | mean (tracked) | acc@0.1 | mean (rest) | lost, also lost by v3 |")
        print("|---|---|---|---|---|---|---|")
        lost3 = {k for k in keys if not runs["v3"][k]["tracked"]}
        for m in names:
            t, n, ma, mt, acc = stats(runs[m], keys)
            lost = {k for k in keys if not runs[m][k]["tracked"]}
            print(f"| {m} | {t}/{n} | {ma:.4f} | {mt:.4f} | {acc:.4f} | {stats(runs[m], rest)[2]:.4f} | {len(lost)}, {len(lost & lost3)} |")
        for m in refs:
            only_us = sorted(k for k in lost3 if runs[m][k]["tracked"])
            only_ref = sorted(k for k in keys if not runs[m][k]["tracked"] and k not in lost3)
            print(f"  v3 lost, {m} tracked: {only_us}")
            print(f"  {m} lost, v3 tracked: {len(only_ref)} {only_ref[:10]}")


if __name__ == "__main__":
    main(sys.argv[1:])
