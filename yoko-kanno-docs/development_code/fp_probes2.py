"""Fingerprinting probe 2 (training data): why interval tokens fail, and the other transposition fix:
query 12 transposed copies (-6..+5) against the PITCH table and keep, per piece, the best count. Causal per query.
Breakdown by whether the segment of the query's last note was transformed (transposition or mode change)."""
import os, sys, pickle, warnings
from collections import defaultdict
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from fp_probes import M, gt, files, names, DATA, FD  # cached pitch/interval matches (fp_probes.py)
from fingerprinting import OnlineFingerprinting, build_hash_table_v2
from fingerprinting_challenge import QUERY_LENGTH
from utils import dataset_scores, load_note_array
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# transformed flag of each query (ground-truth CSVs, used for analysis only)
T = {}
for f, n in zip(files, names):
    notes = load_note_array(f)
    nc = pd.read_csv(f[:-4] + "_notes.csv").set_index("id"); sg = pd.read_csv(f[:-4] + "_segments.csv")
    seg = nc.loc[notes["id"], "segment"].values
    tr = ((sg.transposition != 0) | sg.mode_change.fillna("none").ne("none")).values
    T[n] = np.array([tr[seg[50 * k + 49]] for k in range(len(notes) // QUERY_LENGTH)])

cache = f"{R}/experiments/out/fp_matches_transp.pkl"  # self-generated
if os.path.exists(cache):
    MT = pickle.load(open(cache, "rb"))
else:
    score_files, unfold = dataset_scores(DATA)
    table = build_hash_table_v2(score_files, n1=5, n2=5, unfold=unfold)
    MT = {}
    for f, n in zip(files, names):
        notes = load_note_array(f); per_q = None
        for t in range(-6, 6):
            x = notes.copy(); x["pitch"] = x["pitch"] + t
            m = OnlineFingerprinting(table, window_size=QUERY_LENGTH, n1=5, n2=5); m.run_offline(x)
            mm = m.matches[: len(notes) // QUERY_LENGTH]
            if per_q is None: per_q = [defaultdict(int) for _ in mm]
            for q, lst in zip(per_q, mm):
                for p, _, c in lst: q[p] = max(q[p], c)
        MT[n] = [dict(q) for q in per_q]
        print(n, flush=True)
    pickle.dump(MT, open(cache, "wb"))


def pred_from(lst):  # lst of (piece, count)
    best = {}
    for p, c in lst: best[p] = max(best.get(p, 0), c)
    return max(best, key=best.get) if best else ""


def evaluate(tag, P):
    c = {True: [0, 0], False: [0, 0]}
    for n in names:
        for k, g in enumerate(gt[n]):
            ok = k < len(P[n]) and P[n][k] == g; c[bool(T[n][k])][0] += ok; c[bool(T[n][k])][1] += 1
    a = (c[True][0] + c[False][0]) / (c[True][1] + c[False][1])
    line = f"{tag:40s} all={a:.4f}  untransformed={c[False][0] / c[False][1]:.4f}  transformed={c[True][0] / c[True][1]:.4f}"
    print(line, flush=True); return line


out = [evaluate("pitch tokens (baseline)", {n: [pred_from(q) for q in M[(False, n)]] for n in names}),
       evaluate("interval tokens", {n: [pred_from(q) for q in M[(True, n)]] for n in names}),
       evaluate("12 transpositions x pitch table (max)", {n: [pred_from(q.items()) for q in MT[n]] for n in names})]
# fusion: original-pitch count wins ties/near-ties (untransformed is 60% of queries)
for bonus in [1.0, 1.5, 2.0]:
    P = {}
    for n in names:
        P[n] = []
        for q0, qt in zip(M[(False, n)], MT[n]):
            s = dict(qt)
            for p, c in q0: s[p] = max(s.get(p, 0), bonus * c)
            P[n].append(max(s, key=s.get) if s else "")
    out.append(evaluate(f"transpositions + {bonus}x untransposed", P))
open(f"{R}/experiments/out/fp_probes2.txt", "w").write("\n".join(out) + "\n")
