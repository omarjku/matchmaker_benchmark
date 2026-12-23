"""Fingerprinting probes on the 150 TRAINING sequences: interval tokens, pitch+interval fusion, causal memory.
All methods are causal: query k only uses matches of windows <= k."""
import os, sys, time, pickle, warnings
from collections import defaultdict
import numpy as np
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FD = f"{R}/code/miws26/symbolic_tasks_II/rt_fingerprinting"
sys.path.insert(0, FD)
from fingerprinting import OnlineFingerprinting, build_hash_table_v2
from fingerprinting_challenge import QUERY_LENGTH, load_submission
from utils import dataset_scores, list_files, load_note_array

DATA = f"{R}/data/fingerprinting_dataset"
gt = load_submission(f"{DATA}/train/fingerprinting_train_gt.npz")
files = list_files(f"{DATA}/train", (".mid",))
names = [os.path.splitext(os.path.basename(f))[0] for f in files]

cache = f"{R}/experiments/out/fp_matches.pkl"  # self-generated cache
if os.path.exists(cache):
    M = pickle.load(open(cache, "rb"))
else:
    score_files, unfold = dataset_scores(DATA)
    M = {}
    for iv in [False, True]:
        t = time.time(); table = build_hash_table_v2(score_files, n1=5, n2=5, unfold=unfold, intervals=iv)
        print(f"table intervals={iv}: {time.time() - t:.0f}s", flush=True); t = time.time()
        for f, n in zip(files, names):
            notes = load_note_array(f)
            m = OnlineFingerprinting(table, window_size=QUERY_LENGTH, n1=5, n2=5, intervals=iv)
            m.run_offline(notes)
            M[(iv, n)] = [[(p, c) for p, _, c in mm] for mm in m.matches[: len(notes) // QUERY_LENGTH]]
        print(f"queries intervals={iv}: {time.time() - t:.0f}s", flush=True)
    pickle.dump(M, open(cache, "wb"))


def predict(n, mode, lam=0.0, w_pitch=1.0):
    out, mem = [], defaultdict(float)
    for k in range(len(M[(False, n)])):
        s = defaultdict(float)
        for iv, w in ([(False, w_pitch)] if mode in ("pitch", "both") else []) + ([(True, 1.0)] if mode in ("int", "both") else []):
            best = {}
            for p, c in M[(iv, n)][k]: best[p] = max(best.get(p, 0), c)   # best bin per piece
            for p, c in best.items(): s[p] += w * c
        mem = defaultdict(float, {p: lam * v for p, v in mem.items()})   # causal decay of past evidence
        for p, v in s.items(): mem[p] += v
        out.append(max(mem, key=mem.get) if mem else "")
    return np.array(out)


def acc(sel, **kw):
    c = t = 0
    for n in sel:
        pr, g = predict(n, **kw), gt[n]; m = min(len(pr), len(g))
        c += (pr[:m] == g[:m]).sum(); t += len(g)
    return c / t


even, odd = names[::2], names[1::2]
lines = [f"pitch tokens (= baseline)          all={acc(names, mode='pitch'):.4f}",
         f"interval tokens                    all={acc(names, mode='int'):.4f}",
         f"pitch+interval fusion              all={acc(names, mode='both'):.4f}"]
for l in lines: print(l, flush=True)
# tune lambda / fusion on even files, report on odd (held-out) files
best = max(((m, lam) for m in ["int", "both"] for lam in [0, 0.2, 0.4, 0.6, 0.8]), key=lambda c: acc(even, mode=c[0], lam=c[1]))
lines.append(f"tuned on even files -> {best}; odd(held-out)={acc(odd, mode=best[0], lam=best[1]):.4f} "
             f"vs baseline odd={acc(odd, mode='pitch'):.4f}; all={acc(names, mode=best[0], lam=best[1]):.4f}")
print(lines[-1])
open(f"{R}/experiments/out/fp_probes.txt", "w").write("\n".join(lines) + "\n")
