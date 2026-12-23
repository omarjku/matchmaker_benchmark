"""Honest estimate: pick the KS config (profile x weighting) on 4 folds, score on the 5th."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from key_probes import PROFILES, prof_matrix, ks, parse, td_fixed, R
F = np.load(f"{R}/experiments/out/key_feats.npz")
y = np.array([parse(k) for k in pd.read_csv(f"{R}/data/key_estimation_dataset/train/key_estimation_train_gt.csv").key])
W = {w: F[w] for w in ["dur", "count", "bass", "edges"]}
W["dur+bass+edges"] = sum(F[w] / F[w].sum(1, keepdims=True) for w in ["dur", "bass", "edges"])
D = {(p, w): np.array([td_fixed(ks(h, prof_matrix(np.array(a, float), np.array(b, float))), g) for h, g in zip(W[w], y)])
     for p, (a, b) in PROFILES.items() for w in W}
for seed in range(3):
    tot = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y):
        best = min(D, key=lambda c: D[c][tr].mean()); tot += list(D[best][te]); print(seed, best)
    print("nested CV fixed_TD", np.mean(tot))
