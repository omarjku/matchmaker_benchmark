"""Recompute the main numbers of DOCUMENTATION.md from the saved files in this folder.

Run:  python check_numbers.py      (Python 3.9+ and numpy; about one minute; no music data, no follower is run)
It prints every table and stops with an error if a number differs from the one in the guide.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS, RESULTS = HERE / "runs", HERE / "results"
TRUTH = {k: np.load(RUNS / f"ground_truth_{k}.npz") for k in ("audio", "midi")}
PIECES = [f"piece_{k}" for k in range(1, 21)]


def near(name, got, want, tol):
    assert abs(got - want) <= tol, f"{name}: computed {got}, the guide says {want}"


def last_reports(path):
    """Sort by time. If two reports have the same time, the last one counts."""
    path = path[np.argsort(path[:, 0], kind="stable")]
    return path[np.r_[path[1:, 0] != path[:-1, 0], True]]


def errors(run, kind):
    """The benchmark's rule: at each true onset, take the last position reported at or before it."""
    paths, out = np.load(RUNS / kind / f"{run}.npz"), []
    for p in PIECES:
        path, truth = last_reports(paths[p]), TRUTH[kind][p]
        i = np.searchsorted(path[:, 0], truth[:, 0], "right") - 1
        out.append(np.abs(path[np.maximum(i, 0), 1] - truth[:, 1]))
    return np.concatenate(out)


def floors(run, kind):
    """Theorems 1 and 2: the lowest mean error that ANY follower with the same report times could reach."""
    paths, grid, mono, n = np.load(RUNS / kind / f"{run}.npz"), 0.0, 0.0, 0
    for p in PIECES:
        truth = TRUTH[kind][p]
        cell = np.searchsorted(np.unique(paths[p][:, 0]), truth[:, 0], "right") - 1
        n += len(cell)
        order = np.argsort(cell, kind="stable")
        blocks = []
        for v in np.split(truth[order, 1], np.flatnonzero(np.diff(cell[order])) + 1):
            grid += np.abs(v - np.median(v)).sum()
            blocks.append((v, np.median(v)))
            while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:  # pool neighbours that go down
                v = np.r_[blocks[-2][0], blocks[-1][0]]
                blocks[-2:] = [(v, np.median(v))]
        mono += sum(np.abs(v - m).sum() for v, m in blocks)
    return grid / n, mono / n


def valid_table():
    """Section 8: all saved runs on the 20 public pieces."""
    want = {"ours-audio-v3": .0220, "ours-audio-v4": .0217, "ours-audio-v5": .0216, "ours-audio-v6": .0216, "ours-audio-v7": .0183,
            "ours-audio-v8": .0133, "arzt_tempo-audio": .3598, "arzt-audio": .3982, "dixon-audio": .5342, "pfkorz-audio": .7533,
            "outerhmm-audio": 1.6028, "skf-audio": 86.55, "ours-midi-v0-raw": .0221, "ours-midi-v0-audio-reporter": .4156,
            "ours-midi-v1": .0079, "ours-midi-v2": .0060, "ours-midi-v3": .0056, "ours-first-follower": .0101,
            "ours-first-follower-no-restart": .0085, "dannenberg-midi": .0085, "SLT_OLTW-midi": .0201, "OTM-midi": .0211,
            "hmm-midi": .0231, "pthmm-midi": .0236, "outerhmm-midi": .0317, "arzt-midi": .0367, "SL_OLTW-midi": .0715,
            "dixon-midi": .1178, "OPTM-midi": 1.3776}
    print("\n1. PUBLIC VALIDATION SET (20 pieces, 19,533 notes)")
    print(f"{'run':32}{'tracked':>9}{'mean':>10}{'<=0.05':>9}{'<=0.1':>9}{'<=0.5':>9}{'official':>10}")
    for kind in ("audio", "midi"):
        for f in sorted((RUNS / kind).glob("*.npz")):
            m = json.loads(f.with_name(f.stem + ".metrics.json").read_text())
            e, official = errors(f.stem, kind), m["summary_all"]["mean_b"]
            near(f"{f.stem} against the official score", e.mean(), official, 1e-4)
            if f.stem in want: near(f.stem, e.mean(), want[f.stem], 6e-5 if want[f.stem] < 10 else .01)
            print(f"{f.stem:32}{m['n_tracked']:>6}/20{e.mean():>10.4f}" + "".join(f"{(e <= t).mean():>9.4f}" for t in (.05, .1, .5))
                  + f"{official:>10.4f}")


def floor_table():
    print("\n2. HARD LIMITS (Theorems 1 and 2)")
    print(f"{'run':20}{'actual':>9}{'grid':>9}{'monotone':>10}{'actual/grid':>13}{'actual/monotone':>17}")
    for run, kind, g, m in [("ours-audio-v6", "audio", .00168, .00457), ("ours-audio-v7", "audio", .00168, .00457),
                            ("ours-audio-v8", "audio", .00168, .00457), ("ours-midi-v2", "midi", .00012, .00443),
                            ("ours-midi-v3", "midi", .00012, .00443), ("dannenberg-midi", "midi", .00012, .00443)]:
        a, (grid, mono) = errors(run, kind).mean(), floors(run, kind)
        near(run + " grid limit", grid, g, 6e-6); near(run + " monotone limit", mono, m, 6e-6)
        print(f"{run:20}{a:>9.5f}{grid:>9.5f}{mono:>10.5f}{a / grid:>12.1f}x{a / mono:>16.2f}x")


def shared_table():
    print("\n3. WHERE IS THE REMAINING ERROR? (compared with the best of 10 MIDI methods at every note)")
    refs = "dannenberg SLT_OLTW OTM hmm pthmm outerhmm arzt SL_OLTW dixon OPTM".split()
    best = np.min([errors(f"{r}-midi", "midi") for r in refs], axis=0)
    for run, kind, share in [("ours-audio-v8", "audio", .253), ("ours-midi-v2", "midi", .532), ("ours-midi-v3", "midi", .578)]:
        e = errors(run, kind)
        s = e[best > .1].sum() / e.sum()
        near(run + " shared error", s, share, 6e-4)
        print(f"{run:16} total error {e.sum():6.1f} beats; {s:.1%} of it is at notes where all 10 methods are also wrong by > 0.1 beat")


def hybrid_table():
    print("\n4. HYBRID TESTS (a perfect switch picks the better follower at every note)")
    for a, b, want in [("hmm-midi", "arzt-midi", .01002), ("hmm-midi", "ours-midi-v3", .00398), ("hmm-midi", "dannenberg-midi", .00534)]:
        x, y = errors(a, "midi"), errors(b, "midi")
        s = np.minimum(x, y).mean()
        near(f"switch {a} {b}", s, want, 6e-6)
        print(f"{a:10} + {b:16} perfect switch {s:.5f}   error correlation {np.corrcoef(x, y)[0, 1]:.2f}")


def sealed_tables():
    print("\n5. SEALED TESTS (each frozen version ran once)")
    d = json.loads((RESULTS / "sealed_test_1_audio.json").read_text())["per_piece"]
    ok, mean = sum(r["froz_tracked"] for r in d if r["subgroup"] == "real"), None
    real = [r for r in d if r["subgroup"] == "real"]
    mean = sum(r["froz_mean"] * r["n_gt"] for r in real) / sum(r["n_gt"] for r in real)
    assert (ok, len(real)) == (180, 191)
    near("sealed 1", mean, .5431, 6e-4)
    print(f"audio test 1, version 5 : {ok}/{len(real)} tracked, mean {mean:.4f}, median piece {np.median([r['froz_mean'] for r in real]):.3f}")
    rows = list(csv.DictReader(open(RESULTS / "sealed_test_2_audio.csv")))
    n = sum(int(r["n"]) for r in rows)
    for v, want in (("v6", .2979), ("v7", .2928), ("v8", .2946)):
        ok, mean = sum(int(r[v + "_tracked"]) for r in rows), sum(float(r[v + "_mass"]) for r in rows) / n
        assert ok == len(rows) == 108
        near("sealed 2 " + v, mean, want, 6e-5)
        rest = [r for r in rows if "D959-4" not in r["key"]]
        print(f"audio test 2, {v}        : {ok}/108 tracked, mean {mean:.4f}, without the one far jump "
              f"{sum(float(r[v + '_mass']) for r in rest) / sum(int(r['n']) for r in rest):.4f}")
    runs = {}
    for r in csv.DictReader(open(RESULTS / "sealed_midi_ours.csv")):
        runs.setdefault((r["tier"], "ours " + r["model"]), []).append((r["key"], r["tracked"] == "True", float(r["sum_ae"]), int(r["n_fin"])))
    for f in sorted((RESULTS / "sealed_midi_references").glob("*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            runs.setdefault((r["split"], f.stem), []).append((r["key"], r["tracked"], r["sum_ae"], r["n_fin"]))
    want = {("primary", "ours v1"): 66, ("primary", "ours v2"): 70, ("primary", "ours v3"): 69, ("primary", "dannenberg"): 69,
            ("primary", "pthmm"): 58, ("primary", "SLT_OLTW"): 67, ("secondary", "ours v1"): 96, ("secondary", "ours v2"): 96,
            ("secondary", "ours v3"): 96, ("secondary", "dannenberg"): 88, ("secondary", "pthmm"): 95, ("secondary", "SLT_OLTW"): 88}
    outlier = {"primary": "D959-4", "secondary": "Sonatas_5"}
    for (tier, name), rs in sorted(runs.items()):
        ok = sum(r[1] for r in rs)
        assert ok == want[tier, name], (tier, name, ok)
        avg = lambda xs: sum(r[2] for r in xs) / sum(r[3] for r in xs)
        label = {"primary": "MusicNet", "secondary": "real performances"}[tier]
        print(f"MIDI, {label:18} {name:11}: {ok}/{len(rs)} tracked, mean {avg(rs):7.4f}, without {outlier[tier]} "
              f"{avg([r for r in rs if outlier[tier] not in r[0]]):7.4f}")


def stress_table():
    print("\n6. MIDI STRESS TEST (188 trials that all these methods finished)")
    runs = {f.stem: {r["trial_id"]: r for r in map(json.loads, f.read_text().splitlines()) if r["status"] == "ok"}
            for f in (RESULTS / "midi_stress").glob("*.jsonl")}
    names = ["yoko_kanno_midi_v2", "dannenberg", "pthmm", "dixon", "SLT_OLTW", "arzt", "OTM"]
    want = dict(zip(names, (188, 177, 175, 164, 157, 133, 122)))
    common = set.intersection(*(set(runs[n]) for n in names))
    assert len(common) == 188
    for n in names:
        rs = [runs[n][t] for t in common]
        ok = sum(r["tracked"] for r in rs)
        assert ok == want[n], (n, ok)
        print(f"{n:20} {ok}/188 tracked, mean {sum(r['sum_ae'] for r in rs) / sum(r['n_fin'] for r in rs):.4f}")


def hidden_table():
    print("\n7. HIDDEN TEST (summary files of the official run, 146 pieces)")
    for kind, want in (("audio", .0160), ("midi", .0097)):
        m = json.loads((RESULTS / "hidden_test" / f"ours-{kind}.metrics.json").read_text())
        assert m["n_tracked"] == m["n_pieces"] == 146
        near("hidden " + kind, m["summary_all"]["mean_b"], want, 6e-5)
        print(f"{kind:6} {m['n_tracked']}/146 tracked, mean {m['summary_all']['mean_b']:.4f}")


if __name__ == "__main__":
    for table in (valid_table, floor_table, shared_table, hybrid_table, sealed_tables, stress_table, hidden_table): table()
    print("\nAll numbers agree with the guide.")
