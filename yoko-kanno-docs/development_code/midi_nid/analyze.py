"""Step 1: how much error sits on backward GT, and how much a pitch-identity oracle could recover.

For every GT annotation, e = last note-on at or before gt_t (the event whose output is scored).
  backward : gt_b < follower beat at e.
  explainable : the pitch of some note-on at time t[e] lies in the GT onset's chord, and that onset is
                within W onsets before the follower state.
Oracle (upper bound for a pitch reporter): per timestamp group, pick the best value among the follower beat
and every onset in [k-W, k-1] that holds one of the group's pitches.
Usage: python analyze.py [W]
"""
import sys

import numpy as np

import harness as H

W = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def piece(it):
    ks = H.follow(it)
    on, mask, p, t = it["on"], it["mask"], it["p_arr"], it["t_arr"]
    n = H.cut_end(ks, len(on))
    t, p, ks = t[:n], p[:n], ks[:n]
    gt_t, gt_b = it["gt_t"], it["gt_b"]
    e = np.searchsorted(t, gt_t, side="right") - 1
    ok = e >= 0
    pred = np.where(ok, on[ks[np.maximum(e, 0)]], np.nan)
    err = np.abs(pred - gt_b)
    back = ok & (gt_b < pred - 1e-9)
    j_gt = np.searchsorted(on, gt_b)
    j_gt = np.clip(j_gt, 0, len(on) - 1)
    exact = np.abs(on[j_gt] - gt_b) < 1e-6
    # group start for each event: first event with the same timestamp
    g0 = np.searchsorted(t, t, side="left")
    expl = np.zeros(len(gt_t), bool)
    for i in np.flatnonzero(back & exact):
        ee = e[i]
        k = ks[ee]
        j = j_gt[i]
        if not (k - W <= j < k):
            continue
        m = mask[j]
        expl[i] = any((m >> int(q)) & 1 for q in p[g0[ee]:ee + 1])
    # oracle per event (only events that govern GT)
    orc = 0.0
    for ee in np.unique(e[ok]):
        b = gt_b[e == ee]
        k = ks[ee]
        cands = [on[k]]
        pit = p[g0[ee]:ee + 1]
        for j in range(max(0, k - W), k):
            if any((mask[j] >> int(q)) & 1 for q in pit):
                cands.append(on[j])
        orc += min(np.abs(b - c).sum() for c in cands)
    nan_err = float(np.nansum(err[~ok])) if (~ok).any() else 0.0
    return dict(key=it["key"], n=len(gt_b), tot=float(np.nansum(err)), back=float(err[back].sum()),
                nback=int(back.sum()), expl=float(err[expl].sum()), nexpl=int(expl.sum()), orc=orc + nan_err)


def main():
    for split in ("valid", "dev_A"):
        rows = [piece(it) for it in H.load(split)]
        n = sum(r["n"] for r in rows)
        T = sum(r["tot"] for r in rows)
        B = sum(r["back"] for r in rows)
        X = sum(r["expl"] for r in rows)
        O = sum(r["orc"] for r in rows)
        print(f"{split} W={W}: pieces {len(rows)} notes {n}  mean {T/n:.5f}  backward-GT err {B/n:.5f} "
              f"({100*B/T:.1f}% of err, {sum(r['nback'] for r in rows)} notes)  pitch-explainable {X/n:.5f} "
              f"({100*X/max(B,1e-12):.1f}% of backward)  oracle reporter {O/n:.5f}")
        for r in sorted(rows, key=lambda r: -r["back"])[:6]:
            print(f"   {r['key'][:55]:55s} tot {r['tot']:7.2f} back {r['back']:7.2f} expl {r['expl']:7.2f} orc {r['orc']:7.2f}")


if __name__ == "__main__":
    main()
