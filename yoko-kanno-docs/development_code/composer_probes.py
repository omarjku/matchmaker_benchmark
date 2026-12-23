"""Composer probes on TRAINING data only, 5-fold CV split BY PIECE, piece-level macro-F1.
Filenames/metadata are never used as features (they leak the label)."""
import os, sys, pickle, warnings, time
import numpy as np, pandas as pd, partitura as pt, torch, torch.nn as nn
from partitura.utils.music import compute_pianoroll
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CD = f"{R}/code/miws26/symbolic_tasks_I/3_composer_id"
sys.path.insert(0, CD); sys.path.insert(0, f"{R}/experiments")
from composer_utils import encode_composer, segment_array
SD = f"{R}/data/scores_composer_identification/scores_composer_identification"
gt = pd.read_csv(f"{CD}/composer_classification_training.csv")
y = encode_composer(gt.Composer)

# Compact cache (compact_cache.py): numeric note fields of the merged score. The piano roll is rebuilt from it;
# the original pickle (full note arrays + rolls, 1.3 GB) was deleted to save disk.
from difficulty_probes import load_npz
keys = list(np.load(f"{R}/experiments/out/composer_keys.npy"))
C = {k: (None, na) for k, na in zip(keys, load_npz(f"{R}/experiments/out/composer_notes.npz"))}
roll = lambda na: compute_pianoroll(na, piano_range=True, time_unit="beat", time_div=10).T.tocsr()
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
out = []


def log(s):
    print(s, flush=True); out.append(s)
    open(f"{R}/experiments/out/composer_probes.txt", "w").write("\n".join(out) + "\n")


# ---- Probe A: feature-based random forest ----
from difficulty_probes import extra
def feats(na):
    p = na["pitch"]; on = na["onset_beat"]
    pc = np.bincount(p % 12, minlength=12) / len(p)
    k = int(np.argmax([np.corrcoef(pc, np.roll([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], t))[0, 1] for t in range(12)]))
    pc_rel = np.roll(pc, -k)                                   # pitch classes relative to a rough tonic
    mel = p[np.argsort(on, kind="stable")]
    iv = np.bincount(np.clip(np.abs(np.diff(mel)), 0, 24), minlength=25) / max(len(mel) - 1, 1)
    dur = np.histogram(np.log2(na["duration_beat"] + 1e-3), bins=10, range=(-6, 3))[0] / len(p)
    return np.r_[pc_rel, iv, dur, extra(na), na["ts_beats"].mean(), np.mean(na["ks_mode"] if "ks_mode" in na.dtype.names else 0)]
X = np.array([feats(C[f][1]) for f in gt.Score])
for cw in [None, "balanced"]:
    pred = np.zeros(len(y), int)
    for tr, te in folds:
        pred[te] = RandomForestClassifier(500, class_weight=cw, random_state=0, n_jobs=4).fit(X[tr], y[tr]).predict(X[te])
    log(f"RF features class_weight={cw}: macroF1={f1_score(y, pred, average='macro'):.3f} acc={np.mean(pred == y):.3f}")


# ---- Probe B: the baseline CNN recipe in CV, and with class weights + probability averaging ----
class CNN(nn.Module):  # same architecture as Baseline_ComposerIdentification.py
    def __init__(s, n=9, h=160, w=88):
        super().__init__()
        s.c1, s.c2, s.pool, s.relu = nn.Conv2d(1, 32, 3, 1, 1), nn.Conv2d(32, 64, 3, 1, 1), nn.MaxPool2d(2, 2), nn.ReLU()
        s.fc1, s.fc2 = nn.Linear(64 * (h // 4) * (w // 4), 128), nn.Linear(128, n)
    def forward(s, x):
        x = s.pool(s.relu(s.c2(s.pool(s.relu(s.c1(x))))))
        return s.fc2(s.relu(s.fc1(x.flatten(1))))


def segs(idx):
    X, Y, P = [], [], []
    for i in idx:
        sg = segment_array(roll(C[gt.Score[i]][1]).toarray().astype(np.float32), 160); X.append(sg); Y += [y[i]] * len(sg); P += [i] * len(sg)
    return torch.tensor(np.concatenate(X), dtype=torch.float32).unsqueeze(1), torch.tensor(Y), np.array(P)


def run_cnn(tr, te, weighted, seed):
    torch.manual_seed(seed)
    trn, val = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed)   # as baseline: 20% pieces for checkpoint
    Xt, Yt, _ = segs(trn); Xv, Yv, Pv = segs(val); Xe, _, Pe = segs(te)
    m = CNN(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    w = torch.tensor(len(Yt) / (9 * np.bincount(Yt.numpy(), minlength=9).clip(1)), dtype=torch.float32) if weighted else None
    lossf = nn.CrossEntropyLoss(weight=w); best, state = -1, None
    for ep in range(10):
        m.train(); perm = torch.randperm(len(Yt))
        for b in range(0, len(perm) - 63, 64):
            j = perm[b:b + 64]; opt.zero_grad(); lossf(m(Xt[j]), Yt[j]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): pv = torch.cat([m(Xv[b:b + 512]) for b in range(0, len(Xv), 512)]).argmax(1).numpy()
        # baseline selects by segment accuracy; the weighted variant selects by piece-level macro-F1
        if weighted:
            vp = [np.bincount(pv[Pv == i], minlength=9).argmax() for i in val]; sc = f1_score(y[val], vp, average="macro")
        else:
            sc = np.mean(pv == Yv.numpy())
        if sc > best: best, state = sc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    with torch.no_grad(): lo = torch.cat([m(Xe[b:b + 512]) for b in range(0, len(Xe), 512)])
    if weighted:  # average segment probabilities
        pr = lo.softmax(1).numpy(); return [pr[Pe == i].mean(0).argmax() for i in te]
    pv = lo.argmax(1).numpy(); return [np.bincount(pv[Pe == i], minlength=9).argmax() for i in te]  # majority vote


for weighted in [False, True]:
    for seed in [0, 1]:
        t = time.time(); pred = np.zeros(len(y), int)
        for tr, te in folds: pred[te] = run_cnn(tr, te, weighted, seed)
        log(f"CNN {'weighted+probavg+F1-ckpt' if weighted else 'baseline recipe'} seed={seed}: macroF1={f1_score(y, pred, average='macro'):.3f} acc={np.mean(pred == y):.3f} ({time.time() - t:.0f}s)")
