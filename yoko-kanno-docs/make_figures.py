"""Draw all figures of the guide from the saved results in this folder.   Run: python make_figures.py   (numpy, matplotlib)"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from check_numbers import RESULTS, RUNS, TRUTH, errors, last_reports

OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#a3a3a3"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 170})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white", pad_inches=.15)
    plt.close(fig)


def flow(name, title, steps, colors):
    fig, ax = plt.subplots(figsize=(12.4, 2.9))
    ax.set(xlim=(0, len(steps) * 2.5 - .3), ylim=(0, 2.5)); ax.axis("off"); ax.set_title(title, pad=8)
    for i, ((head, text), c) in enumerate(zip(steps, colors)):
        x = i * 2.5
        ax.add_patch(FancyBboxPatch((x + .06, .25), 2.05, 1.95, boxstyle="round,pad=0.02,rounding_size=.09", fc=c + "18", ec=c, lw=1.6))
        ax.text(x + 1.08, 1.86, head, ha="center", va="center", weight="bold", fontsize=11)
        ax.text(x + 1.08, .97, text, ha="center", va="center", fontsize=9.3, color=INK, linespacing=1.4)
        if i: ax.annotate("", (x + .02, 1.22), (x - .33, 1.22), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6))
    save(fig, name)


def pipelines():
    flow("audio_pipeline.png", "Audio follower (version 8): from sound to score position", [
        ("Piano sound", "a new piece of sound\nevery 20 ms"), ("1. Listen", "a small neural network\ngives 88 numbers:\n\"was this key just\npressed?\""),
        ("2. Match", "a hidden Markov model\ncompares them with the\nnotes that the score\nexpects next"), ("3. Recover", "only if we look lost:\nsearch the whole score\nfor the last 16 onsets"),
        ("4. Predict", "decision trees guess\nwhich score note sounds\nright now (the network\nis 120 ms late)")], [GRAY, BLUE, BLUE, BLUE, BLUE])
    flow("midi_pipeline.png", "MIDI follower (version 3): from key press to score position", [
        ("Key press", "pitch and time of\none note"), ("1. Match", "a hidden Markov model:\nnext chord, same chord,\nskip, or extra note?"),
        ("2. Recover", "only if we look lost:\nsearch the whole score\nfor the last notes"), ("3. Name the note", "report the beat of the\nchord that this exact\nnote belongs to")], [GRAY, ORANGE, ORANGE, ORANGE])


def scoring_rule():
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    t, b = np.array([1, 2, 3, 4.]), np.array([1, 2, 3, 4.])
    late = np.r_[0, t + .13]
    ax.step(np.r_[late, 4.7], np.r_[0, b, 4], where="post", color=ORANGE, lw=2.2, label="follower that reports 0.13 s after each note")
    ax.step(np.r_[0, t - .1, 4.7], np.r_[0, b, 4], where="post", color=BLUE, lw=2.2, label="follower that predicts the next note")
    ax.plot(t, b, "o", ms=10, color=INK, mec="white", mew=1.5, label="true note (scored here)", zorder=5)
    ax.annotate("At this moment the late follower\nstill says beat 2: error = 1 beat", (3, 2.02), (3.35, 1.05), fontsize=10, arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set(xlabel="time (seconds)", ylabel="score position (beats)", title="Why a short delay costs a full beat (drawing, not data)", xlim=(.4, 4.7), ylim=(0, 4.6))
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left", fontsize=10); save(fig, "scoring_rule.png")


def progress():
    steps = [("first idea", .117), ("next-note\nreport", .073), ("own\ntracker", .034), ("v0\n(live)", .0451),
             ("v1", .0284), ("v2", .0234), ("v3", .0220), ("v4", .0217), ("v5", .0216), ("v6", .0216), ("v7", .0183), ("v8\n(submitted)", .0133)]
    y = [v for _, v in steps]
    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    ax.plot(range(3), y[:3], "--o", color=GRAY, lw=2, ms=8, mec="white", mew=1.5, label="simulation on saved network output")
    ax.plot(range(3, len(y)), y[3:], "-o", color=BLUE, lw=2.2, ms=8, mec="white", mew=1.5, label="official benchmark run")
    ax.legend(frameon=False, loc="upper right")
    for i, v in enumerate(y): ax.text(i, v + .0045, f"{v:.3f}" if v > .1 else f"{v:.4f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(y)), [s for s, _ in steps], fontsize=9)
    ax.set(ylim=(0, .13), ylabel="mean error (beats), lower is better", title="Audio: how the error went down (20 public pieces)")
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); save(fig, "audio_progress.png")


def dots(ax, rows, title, ours, xlim):
    rows = sorted(rows, key=lambda r: -r[1])
    for i, (name, v, tracked) in enumerate(rows):
        c = ours if name.startswith("Our") else GRAY
        ax.plot([xlim[0], v], [i, i], color=GRID, lw=1.2, zorder=1)
        ax.plot(v, i, "o", color=c, ms=9, mec="white", mew=1.5, zorder=3)
        ax.annotate(f"{v:.4f}   {tracked}", (v, i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5)
    for l, r in zip(ax.get_yticklabels(), rows): l.set_fontweight("bold" if r[0].startswith("Our") else "normal")
    ax.set(xscale="log", xlim=xlim, title=title, ylim=(-.7, len(rows) - .3)); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def valid():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": .38})
    for ax, kind, ours, color, lim in [(axes[0], "audio", {"ours-audio-v8": "Our audio v8"}, BLUE, (.008, 3000)),
                                       (axes[1], "midi", {"ours-midi-v3": "Our MIDI v3", "ours-first-follower": "Our first follower"}, ORANGE, (.004, 12))]:
        rows = []
        for f in (RUNS / kind).glob("*.npz"):
            if f.stem.startswith("ours") and f.stem not in ours: continue
            m = json.loads((RUNS / kind / f"{f.stem}.metrics.json").read_text())
            rows.append((ours.get(f.stem, f.stem.replace(f"-{kind}", "")), errors(f.stem, kind).mean(), f"{m['n_tracked']}/20"))
        dots(ax, rows, f"{'Sound' if kind == 'audio' else 'MIDI'} input", color, lim)
        ax.set_xlabel("mean error in beats (log scale), then pieces tracked")
    fig.suptitle("20 public pieces: our followers and the built-in methods", x=.07, ha="left", weight="bold", fontsize=14, y=1.0); save(fig, "valid_comparison.png")


def hidden():
    board = list(csv.DictReader(open(RESULTS / "public_board_2026-12-16.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"wspace": .5})
    for ax, kind, color, mean in [(axes[0], "audio", BLUE, .0160), (axes[1], "midi", ORANGE, .0097)]:
        rows = [(r["method"].replace(f"-{kind}", ""), float(r["mean_beats"]), f"{r['tracked_of_146']}/146") for r in board if r["input"] == kind]
        dots(ax, rows + [(f"Our {'audio' if kind == 'audio' else 'MIDI'} follower", mean, "146/146")], f"{'Sound' if kind == 'audio' else 'MIDI'} input", color, (.004, 5) if kind == "midi" else (.01, 5))
        ax.set_xlabel("mean error in beats (log scale), then pieces tracked")
    fig.suptitle("Hidden test, 146 pieces: our runs (22 Dec) and the public board (16 Dec)", x=.03, ha="left", weight="bold", fontsize=14, y=.99); save(fig, "hidden_test.png")


def stress():
    names = {"yoko_kanno_midi_v2": "Our MIDI v2", "pthmm": "pthmm", "dannenberg": "dannenberg", "dixon": "dixon", "SLT_OLTW": "SLT_OLTW", "arzt": "arzt", "OTM": "OTM"}
    conds = {"clean": "clean", "tempo_08x": "slower\n(0.8x)", "tempo_125x": "faster\n(1.25x)", "pause_3_5s": "pause\n3-5 s", "wrong_pitch_5pct": "5% wrong\nkeys", "drop_5pct": "5% notes\nmissing",
             "insert_5pct": "5% extra\nnotes", "trill_tremolo": "extra trill,\ntremolo", "repeat_4_8s": "repeat\n4-8 s", "skip_2s": "skip\n2 s", "skip_4s": "skip\n4 s", "skip_6s": "skip\n6 s"}
    runs = {n: {r["trial_id"]: r for r in map(json.loads, (RESULTS / "midi_stress" / f"{n}.jsonl").read_text().splitlines())} for n in names}
    common = set.intersection(*(set(r) for r in runs.values()))
    grid = np.array([[np.mean([r["tracked"] for t, r in runs[n].items() if t in common and r["cond"] == c]) for c in conds] for n in names])
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.imshow(grid, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#7db3ee", "#1c5fae"]), vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(conds)): ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", fontsize=9.5, color="white" if grid[i, j] > .62 else INK)
    ax.set_xticks(range(len(conds)), conds.values(), fontsize=9); ax.set_yticks(range(len(names)), names.values()); ax.tick_params(length=0)
    ax.set_xticks(np.arange(len(conds) + 1) - .5, minor=True); ax.set_yticks(np.arange(len(names) + 1) - .5, minor=True); ax.grid(which="minor", color="white", lw=2.5); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("MIDI stress test: share of pieces that the follower did not lose (188 shared trials)", pad=10); save(fig, "midi_stress.png")


def hybrid():
    e = {k: errors(k, "midi") for k in ("arzt-midi", "hmm-midi", "ours-midi-v3")}
    rows = [("Arzt alone", e["arzt-midi"].mean(), GRAY), ("HMM alone", e["hmm-midi"].mean(), GRAY), ("Perfect switch HMM + Arzt\n(knows the answer)", np.minimum(e["arzt-midi"], e["hmm-midi"]).mean(), AQUA),
            ("Our MIDI follower v3", e["ours-midi-v3"].mean(), ORANGE), ("Perfect switch HMM + ours\n(knows the answer)", np.minimum(e["ours-midi-v3"], e["hmm-midi"]).mean(), AQUA)][::-1]
    fig, ax = plt.subplots(figsize=(9.6, 3.5))
    ax.barh(range(5), [r[1] for r in rows], color=[r[2] for r in rows], height=.56)
    for i, r in enumerate(rows): ax.text(r[1] + .0005, i, f"{r[1]:.4f}", va="center")
    ax.set_yticks(range(5), [r[0] for r in rows]); ax.set(xlabel="mean error (beats), lower is better", title="Hybrid idea: how much could a switch help?", xlim=(0, .041))
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0); save(fig, "hybrid.png")


def example():
    piece = "piece_3"  # Mozart sonata K. 280, 1st movement: a middle piece for us (error 0.0075), not our best one
    fig, ax = plt.subplots(figsize=(10.5, 4))
    t = TRUTH["audio"][piece]
    for run, c, label in [("arzt_tempo-audio", GRAY, "arzt_tempo (built-in audio method)"), ("ours-audio-v8", BLUE, "our audio v8")]:
        p = last_reports(np.load(RUNS / "audio" / f"{run}.npz")[piece])
        i = np.maximum(np.searchsorted(p[:, 0], t[:, 0], "right") - 1, 0)
        ax.plot(t[:, 0], p[i, 1] - t[:, 1], color=c, lw=1.6, label=label)
    ax.axhline(0, color=INK, lw=.8)
    ax.set(xlabel="time in the performance (seconds)", ylabel="error (beats): above 0 = too early", title="One example: Mozart K. 280, 1st movement (a middle piece for us, not our best)")
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper right"); save(fig, "example_piece.png")


if __name__ == "__main__":
    for f in (pipelines, scoring_rule, progress, valid, hidden, stress, hybrid, example): f()
    print("figures written to", OUT)
