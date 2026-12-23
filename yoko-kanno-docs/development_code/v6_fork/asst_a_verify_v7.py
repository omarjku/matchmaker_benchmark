"""Assistant A's independent check of Assistant B AudioReporter (v7 candidate) vs v6 reporter.
Usage: python asst_a_verify_v7.py run B|odd ; python asst_a_verify_v7.py causal ; python asst_a_verify_v7.py summary
Own scoring: v6 si_online.track (batch, parity shown in v6 check) -> per-frame push into
Report2Online(.65,2.5) and AudioReporter; report clock f/50+.12; fastpred.eval_path; team loader (label_offsets)."""
import json, os, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
V = H.parents[1] / 'code/matchmaker_benchmark/submissions/yoko-kanno-audio-v6'
sys.path[:0] = [str(V), str(H), str(H.parent / 'team'), str(H.parent)]
import si_online as T
from asst_c_online import Report2Online
from asst_b_audio_online import AudioReporter
import asst_b3_eval as C
from fastpred import eval_path
OUT = Path('<scratch>')
audit = json.loads((H.parent / 'team/gt_audit_all.json').read_text())
quar = set(json.loads((H.parent / 'team/gt_quarantine.json').read_text())['keys'])

def keys(g):
    ks = C.folds(True)[g]
    return [k for k in ks if audit[k]['verdict'] in ('TRUSTED', 'REVIEW') and k not in quar], len(ks)

def run(act, on, P, O, path=None):
    path = T.track(act, on, P, O) if path is None else path
    r6, r7 = Report2Online(on, w_geom=.65, geom_tau=2.5), AudioReporter(on, P, O)
    b = np.empty((len(path) + 1, 2)); b[0] = on[0]
    for i, (k, a) in enumerate(zip(path.tolist(), act)):
        r6.push(k); r7.push(k, a); b[i + 1] = r6.position(), r7.position()
    return path, np.r_[0., np.arange(len(path)) / 50 + .12], b

def lost(t, e):  # any onset-anchored forward 30 s window with median error > 1 beat
    o = np.argsort(t); t, e = t[o], e[o]
    return max(np.median(e[i:np.searchsorted(t, t[i] + 30, 'right')]) for i in range(len(t))) > 1

mode = sys.argv[1]
if mode == 'run':
    g = sys.argv[2]; ks, n0 = keys(g); print(g, len(ks), 'of', n0, flush=True)
    for key in ks:
        f = OUT / f'{g}__{key}.npz'
        if f.exists(): continue
        act, (on, P, O), ref = C.load(g, key)
        _, t, b = run(act, on, P, O)
        e = np.stack([eval_path(t, b[:, j], ref) for j in (0, 1)], 1)
        np.savez(f, e=e, gt_t=ref['gt_t'], lost=[lost(ref['gt_t'], e[:, j]) for j in (0, 1)])
        print(key, e.mean(0).round(4), flush=True)
elif mode == 'causal':
    rng = np.random.default_rng(7); ok = n = 0
    for g, key in [('B', keys('B')[0][5]), ('B', keys('B')[0][60]), ('odd', keys('odd')[0][10])]:
        act, (on, P, O), _ = C.load(g, key)
        full, _, bf = run(act, on, P, O)
        for _ in range(2):
            cut = int(rng.integers(len(act) // 5, len(act) - 1))
            p, _, bp = run(act[:cut].copy(), on, P, O)
            n += 1; ok += np.array_equal(p, full[:cut]) and np.array_equal(bp, bf[:cut + 1])
            print(key, cut, len(act), ok, n, flush=True)
    print('causal', ok, '/', n)
elif mode == 'summary':
    rng = np.random.default_rng(42)
    for g in ('B', 'odd'):
        fs = sorted(OUT.glob(g + '__*.npz')); d = [dict(np.load(f)) for f in fs]
        n = np.array([len(x['e']) for x in d]); s = np.array([x['e'].sum(0) for x in d])
        h = np.array([(x['e'] <= .1).sum(0) for x in d]); L = np.array([x['lost'] for x in d])
        w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), 10000)
        mae = (w @ s) / (w @ n)[:, None]; acc = (w @ h) / (w @ n)[:, None]
        q = lambda a: np.quantile(a, [.025, .975]).round(6)
        print(g, 'recs', len(n), 'notes', n.sum(), 'tracked v6/v7', (~L).sum(0))
        print(' MAE v6 %.6f v7 %.6f  acc v6 %.6f v7 %.6f' % (*(s.sum(0) / n.sum()), *(h.sum(0) / n.sum())))
        print(' dMAE v6-v7 %.6f CI %s  dAcc v7-v6 %.6f CI %s' % ((s.sum(0) / n.sum()) @ [1, -1], q(mae @ [1, -1]),
              (h.sum(0) / n.sum()) @ [-1, 1], q(acc @ [-1, 1])))
        m = s / n[:, None]; print(' better/tie/worse', (m[:, 1] < m[:, 0] - 1e-9).sum(), (abs(m[:, 1] - m[:, 0]) <= 1e-9).sum(), (m[:, 1] > m[:, 0] + 1e-9).sum())
