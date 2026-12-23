"""Difficulty probes on TRAINING data only: repeated stratified 5-fold CV, macro-F1.
Filenames are used ONLY to define families for evaluation breakdown, never as features."""
import os, sys, re, pickle, warnings
import numpy as np, pandas as pd, partitura as pt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DD = f"{R}/code/miws26/symbolic_tasks_I/2_piece_difficulty"
sys.path.insert(0, DD)
from Baseline_PieceDifficulty import compute_score_features  # official 8 features
SD = f"{R}/data/scores_difficulty_estimation/scores_difficulty_estimation"

gt = pd.read_csv(f"{DD}/difficulty_classification_training.csv")
y = gt.difficulty.values
fam = np.array(["bartok" if re.fullmatch(r"\d+\.musicxml", f) else "mozart" if f.startswith("K")
                else f.split("_")[0] for f in gt.file])

def load_npz(path):  # compact cache written by compact_cache.py (numeric fields only)
    z = np.load(path); off = z["offsets"]; names = [f for f in z.files if f != "offsets"]
    dt = [(f, "i8" if f == "pitch" else "f8") for f in names]
    out = []
    for i in range(len(off) - 1):
        a = np.zeros(off[i + 1] - off[i], dt)
        for f in names: a[f] = z[f][off[i]:off[i + 1]]
        out.append(a)
    return out


OUT = f"{R}/experiments/out"
if not os.path.exists(f"{OUT}/difficulty_all.npz"):  # parse once (needs ~2 GB RAM), then run compact_cache.py
    NA = {}
    for i, f in enumerate(gt.file):
        s = pt.load_musicxml(f"{SD}/{f}")
        for p in s.parts:
            p.use_musical_beat()
        kw = dict(include_pitch_spelling=True, include_key_signature=True, include_time_signature=True)
        NA[f] = (s[0].note_array(**kw), s.note_array(**kw), len(s.parts))
        print(i, f, flush=True)
    pickle.dump(NA, open(f"{OUT}/difficulty_na.pkl", "wb"))
    raise SystemExit("now run: python compact_cache.py out/difficulty_na.pkl difficulty && rm out/difficulty_na.pkl")
keys = list(np.load(f"{OUT}/difficulty_keys.npy"))
NA = {k: (a, b, None) for k, a, b in zip(keys, load_npz(f"{OUT}/difficulty_part0.npz"), load_npz(f"{OUT}/difficulty_all.npz"))}


def extra(na):
    on, du, p = na["onset_beat"], na["duration_beat"], na["pitch"]
    L = (on + du).max() - on.min()
    uo, cnt = np.unique(on, return_counts=True)          # chord sizes at each onset
    ioi = np.diff(uo) if len(uo) > 1 else np.array([1.0])
    # local density: notes per beat in 4-beat windows, 90th percentile
    bins = np.bincount(((on - on.min()) // 4).astype(int)) / 4
    # polyphony: mean number of sounding notes, sampled at onsets
    ends = np.sort(on + du); starts = np.sort(on)
    poly = np.searchsorted(starts, uo, "right") - np.searchsorted(ends, uo, "right")
    span = np.array([p[on == t].max() - p[on == t].min() for t in uo])  # vertical span per onset
    pc = np.bincount(p % 12, minlength=12) / len(p)
    mel = p[np.argsort(on, kind="stable")]
    return np.r_[len(na), L, len(na) / L, np.percentile(bins, 90), bins.max(),
                 p.max() - p.min(), p.std(), cnt.mean(), cnt.max(), np.mean(cnt >= 3),
                 poly.mean(), poly.max(), span.mean(), np.percentile(span, 90), np.mean(span > 12),
                 np.mean(na["alter"] != 0), np.abs(na["ks_fifths"]).mean(),
                 ioi.min(), np.median(ioi), np.mean(ioi < 0.25), len(np.unique(du)), np.mean(du < 0.25),
                 -(pc[pc > 0] * np.log2(pc[pc > 0])).sum(), np.abs(np.diff(mel)).mean(),
                 np.mean(np.abs(np.diff(mel)) > 7)]


def cv(X, model, reps=5, tag=""):
    f1s, pred_all = [], np.zeros((reps, len(y)), int)
    for r in range(reps):
        pred = np.zeros(len(y), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            pred[te] = model(r).fit(X[tr], y[tr]).predict(X[te])
        f1s.append(f1_score(y, pred, average="macro")); pred_all[r] = pred
    p0 = pred_all[0]
    fams = " ".join(f"{f}:F1={f1_score(y[fam == f], p0[fam == f], average='macro'):.2f},rho={spearmanr(y[fam == f], p0[fam == f])[0]:.2f}"
                    for f in ["bartok", "chopin", "beethoven", "mozart"])
    line = f"{tag:55s} macroF1={np.mean(f1s):.3f}±{np.std(f1s):.3f}  MAE={np.abs(pred_all - y).mean():.2f}  | {fams}"
    print(line, flush=True); return line


if __name__ == "__main__":
    X0 = np.array([compute_score_features(NA[f][0]) for f in gt.file])   # baseline, part 0
    Xa = np.array([compute_score_features(NA[f][1]) for f in gt.file])   # baseline feats, all parts
    Xe = np.array([extra(NA[f][1]) for f in gt.file])
    Xae = np.c_[Xa, Xe]
    DT = lambda r: DecisionTreeClassifier(random_state=r)
    RF = lambda r: RandomForestClassifier(500, class_weight="balanced", min_samples_leaf=2, random_state=r, n_jobs=4)
    GB = lambda r: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=r)
    out = [cv(X0, DT, tag="baseline feats part0 + DecisionTree (baseline in CV)"),
           cv(Xa, DT, tag="baseline feats ALL parts + DecisionTree"),
           cv(X0, RF, tag="baseline feats part0 + RF balanced"),
           cv(Xa, RF, tag="baseline feats ALL parts + RF balanced"),
           cv(Xae, RF, tag="baseline+extra feats ALL parts + RF balanced"),
           cv(Xae, GB, tag="baseline+extra feats ALL parts + HistGB balanced")]
    # Ordinal: RF regression -> rounded level
    from sklearn.ensemble import RandomForestRegressor
    class Rnd:
        def __init__(s, r): s.m = RandomForestRegressor(500, min_samples_leaf=2, random_state=r, n_jobs=4)
        def fit(s, X, y): s.m.fit(X, y); return s
        def predict(s, X): return np.clip(np.rint(s.m.predict(X)), 1, 9).astype(int)
    out.append(cv(Xae, Rnd, tag="baseline+extra ALL parts + RF regression, rounded"))
    # Confound check 1: predict the family-majority level (family known) -> how much does 'which composer' give?
    class FamMaj:
        def __init__(s, r): pass
        def fit(s, X, yy): s.m = pd.Series(yy).groupby(X[:, 0]).agg(lambda v: v.mode()[0]).to_dict(); return s
        def predict(s, X): return np.array([s.m[k] for k in X[:, 0]])
    out.append(cv(pd.factorize(fam)[0][:, None], FamMaj, tag="CONFOUND: family-majority level only (oracle family)"))
    # Confound check 2: leave-one-family-out with the best RF (can it generalise across composers?)
    for f in ["bartok", "chopin", "beethoven", "mozart"]:
        tr, te = fam != f, fam == f
        p = RF(0).fit(Xae[tr], y[tr]).predict(Xae[te])
        pr = RandomForestRegressor(500, min_samples_leaf=2, random_state=0, n_jobs=4).fit(Xae[tr], y[tr]).predict(Xae[te])
        line = f"LOFO held-out {f:9s} n={te.sum():3d}  clf acc={np.mean(p == y[te]):.2f} MAE={np.abs(p - y[te]).mean():.2f}  | regr rho={spearmanr(pr, y[te])[0]:.2f} MAE={np.abs(pr - y[te]).mean():.2f}"
        print(line, flush=True); out.append(line)
    pd.Series(out).to_csv(f"{R}/experiments/out/difficulty_probes.txt", index=False, header=False)
