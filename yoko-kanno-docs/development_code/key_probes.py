"""Key probes: profile ablation, weighting, small classifier. Training data only, 5-fold CV for learned models."""
import glob, os, sys, re, warnings
import numpy as np, pandas as pd, partitura as pt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KD = f"{R}/code/miws26/symbolic_tasks_I/1_key_estimation"
sys.path.insert(0, KD)
from key_estimation_challenge import compare_keys  # official (buggy for Fm/Cm/Gm)

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse(k):  # -> class 0..23 (0-11 major tonic, 12-23 minor tonic)
    s, a, m = re.match(r"([A-G])([b#]*)(m*)", k).groups()
    pc = (PC[s] + a.count("#") - a.count("b")) % 12
    return pc + (12 if m else 0)


def name(c):
    return NAMES[c % 12] + ("m" if c >= 12 else "")


def td_fixed(p, g):  # correct circle-of-fifths distance
    pos = lambda c: (7 * ((c % 12) + (3 if c >= 12 else 0))) % 12
    d = abs(pos(p) - pos(g)); d = min(d, 12 - d)
    return d + ((p >= 12) != (g >= 12))


PROFILES = {
    "kk": ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
           [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    "temperley_cbms": ([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
                       [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]),
    "temperley_kp": ([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400],
                     [0.712, 0.048, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]),
    "aarden": ([17.7661, 0.145624, 14.9265, 0.160186, 19.8049, 11.3587, 0.291248, 22.062, 0.145624, 8.15494, 0.232998, 4.95122],
               [18.2648, 0.737619, 14.0499, 16.8599, 0.702494, 14.4362, 0.702494, 18.6161, 4.56621, 1.93186, 7.37619, 1.75623]),
    "albrecht_shanahan": ([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081],
                          [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]),
}


def prof_matrix(maj, mnr):
    return np.array([np.roll(maj, k) for k in range(12)] + [np.roll(mnr, k) for k in range(12)])


def feats(fn):
    na = pt.load_performance_midi(fn).note_array()
    pc = na["pitch"] % 12
    dur, on = na["duration_sec"], na["onset_sec"]
    h = lambda w, mask=None: np.bincount(pc if mask is None else pc[mask], weights=w if mask is None else w[mask], minlength=12)
    # bass: lowest pitch among notes starting within 50 ms
    order = np.argsort(on); bass = np.zeros(len(na), bool)
    grp = np.cumsum(np.r_[True, np.diff(on[order]) > 0.05])
    for g in np.unique(grp):
        idx = order[grp == g]; bass[idx[np.argmin(na["pitch"][idx])]] = True
    T = on.max() + 1e-9
    return {"dur": h(dur), "count": h(np.ones(len(na))), "bass": h(dur, bass),
            "edges": h(dur, (on < 0.15 * T) | (on > 0.85 * T))}


def ks(hist, P):
    return int(np.argmax([np.corrcoef(hist, p)[0, 1] for p in P]))


def report(tag, preds, y):
    off = np.mean([compare_keys(name(p), name(g)) for p, g in zip(preds, y)])
    fix = np.mean([td_fixed(p, g) for p, g in zip(preds, y)])
    acc = np.mean(np.array(preds) == y)
    line = f"{tag:45s} official_TD={off:.3f}  fixed_TD={fix:.3f}  acc={acc:.3f}"
    print(line, flush=True); return line


if __name__ == "__main__":
    cache = f"{R}/experiments/out/key_feats.npz"
    gt = pd.read_csv(f"{R}/data/key_estimation_dataset/train/key_estimation_train_gt.csv")
    if not os.path.exists(cache):
        F = [feats(f"{R}/data/key_estimation_dataset/train/{f}") for f in gt.filename]
        np.savez(cache, **{k: np.array([f[k] for f in F]) for k in F[0]})
    F = np.load(cache); y = np.array([parse(k) for k in gt.key])

    out = []
    for pn, (ma, mi) in PROFILES.items():
        P = prof_matrix(np.array(ma, float), np.array(mi, float))
        for w in ["dur", "count", "bass", "edges"]:
            out.append(report(f"KS {pn} / {w}", [ks(h, P) for h in F[w]], y))
        # combined: dur + bass + edges, each normalised
        comb = sum(F[w] / F[w].sum(1, keepdims=True) for w in ["dur", "bass", "edges"])
        out.append(report(f"KS {pn} / dur+bass+edges", [ks(h, P) for h in comb], y))

    # Learned: logistic regression on tonic-rotated features (shared major/minor profile = transposition-equivariant).
    def X_of(i, r):  # features of file i, rotated so pitch class r is index 0
        v = np.concatenate([np.roll(F[w][i] / F[w][i].sum(), -r) for w in ["dur", "bass", "edges"]])
        return v
    def fit_predict(tr, te):
        # binary scorer: for each (file, candidate key) -> is this the key? candidate = (tonic r, mode m)
        Xs, ys = [], []
        for i in tr:
            for c in range(24):
                Xs.append(np.r_[X_of(i, c % 12) * (c < 12), X_of(i, c % 12) * (c >= 12)]); ys.append(int(c == y[i]))
        clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(np.array(Xs), ys)
        return [int(np.argmax(clf.decision_function(np.array(
            [np.r_[X_of(i, c % 12) * (c < 12), X_of(i, c % 12) * (c >= 12)] for c in range(24)])))) for i in te]
    preds = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(y, y):
        preds[te] = fit_predict(tr, te)
    out.append(report("LR learned profiles (dur+bass+edges), 5-fold CV", preds, y))
    pd.Series(out).to_csv(f"{R}/experiments/out/key_probes.txt", index=False, header=False)
