"""CaoJ03M (valid): how much backward-GT error has the pitch OUTSIDE the follower's current chord
(recoverable by a pitch rule) vs INSIDE it (the oscillating match file; not causally recoverable)."""
import numpy as np
import harness as H
from nid import NID_PARAMS, nid_report

it = [x for x in H.load("valid") if "CaoJ03M" in x["key"]][0]
ks = H.follow(it); on, p, t, M = it["on"], it["p_arr"], it["t_arr"], it["mask"]
e = np.searchsorted(t, it["gt_t"], side="right") - 1
pred = on[ks[e]]; err = np.abs(pred - it["gt_b"]); back = it["gt_b"] < pred - 1e-9
ink = np.array([(M[ks[ee]] >> int(p[ee])) & 1 for ee in e], bool)
nb = nid_report(p, t, ks, on, it["s_lo"], it["s_hi"], **NID_PARAMS)
print(f"total err {err.sum():.1f} beats; backward {err[back].sum():.1f} ({back.sum()} notes): pitch in current chord "
      f"{err[back & ink].sum():.1f}, not in it {err[back & ~ink].sum():.1f}; follower+NID total {np.abs(nb[e] - it['gt_b']).sum():.1f}")
