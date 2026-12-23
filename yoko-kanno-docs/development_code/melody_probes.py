"""Melody probes on TRAINING data only: skyline (no training) and a note-level gradient-boosting classifier
with leave-one-sonata-out CV. Metric: mean per-piece F1 of melody notes (official f1_melody)."""
import os, sys, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = f"{R}/code/miws26/symbolic_tasks_II/melody_id"
sys.path.insert(0, MD)
from melody_utils import load_challenge_piece
from melody_identification_challenge import f1_melody

files = sorted(glob.glob(f"{R}/data/melody_id_dataset/train/kv*.csv"))
P = {os.path.basename(f)[:-4]: load_challenge_piece(f)[1] for f in files}


def feats(n):
    on, p, d = n["onset"], n["pitch"].astype(float), n["duration"]
    F = np.zeros((len(n), 12))
    uo, inv = np.unique(np.round(on, 3), return_inverse=True)
    top = np.full(len(uo), -1.0); bot = np.full(len(uo), 999.0); cnt = np.bincount(inv)
    np.maximum.at(top, inv, p); np.minimum.at(bot, inv, p)
    rank = np.array([np.sum(p[inv == inv[i]] > p[i]) for i in range(len(n))])
    for i in range(len(n)):
        w = (on > on[i] - 2) & (on < on[i] + 2)                     # +-2 beat context (offline; task is not causal)
        sounding = (on <= on[i]) & (on + d > on[i] + 1e-6)          # notes still held at this onset
        F[i] = [p[i], d[i], cnt[inv[i]], rank[i], p[i] - top[inv[i]], p[i] - bot[inv[i]],
                p[i] == top[inv[i]], p[i] - p[w].max(), p[i] - np.median(p[w]),
                p[i] >= p[sounding].max(), on[i] % 1, (p[i] - p[w].min()) / (np.ptp(p[w]) + 1)]
    return F


X = {k: feats(v) for k, v in P.items()}
sky = {k: X[k][:, 6].astype(int) for k in P}
print(f"skyline (no training)            mean F1 = {np.mean([f1_melody(P[k]['soprano'], sky[k]) for k in P]):.4f}")
sonata = {k: k.split("_")[0] for k in P}
f1s = []
for s in sorted(set(sonata.values())):
    tr = [k for k in P if sonata[k] != s]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(
        np.concatenate([X[k] for k in tr]), np.concatenate([P[k]["soprano"] for k in tr]))
    f1s += [f1_melody(P[k]["soprano"], clf.predict(X[k])) for k in P if sonata[k] == s]
print(f"note-level HistGB, leave-one-sonata-out  mean F1 = {np.mean(f1s):.4f}")
