"""Where does the reporter gain / lose vs the follower? Per changed event, GT error delta by category.
Usage: python diag.py split W F dt_max order"""
import sys
from collections import defaultdict
import numpy as np
import harness as H
from nid import nid_report

split = sys.argv[1]
P = dict(W=int(sys.argv[2]), F=int(sys.argv[3]), dt_max=float(sys.argv[4]), order=int(sys.argv[5]))
acc = defaultdict(lambda: [0, 0.0, 0.0])
per = []
for it in H.load(split):
    ks = H.follow(it); on = it["on"]; t = it["t_arr"]; p = it["p_arr"]
    n = H.cut_end(ks, len(on))
    fb = on[ks[:n]]; nb = nid_report(p[:n], t[:n], ks[:n], on, it["s_lo"], it["s_hi"], **P)
    e = np.searchsorted(t[:n], it["gt_t"], side="right") - 1
    ok = e >= 0
    d_tot = 0.0
    for ee in np.flatnonzero(fb != nb):
        g = ok & (e == ee)
        if not g.any():
            acc["changed, no GT"][0] += 1; continue
        b = it["gt_b"][g]
        d = np.abs(nb[ee] - b).sum() - np.abs(fb[ee] - b).sum()
        k = ks[ee]; inK = (it["mask"][k] >> int(p[ee])) & 1
        dup = (ee > 0 and t[ee - 1] == t[ee]) or (ee + 1 < n and t[ee + 1] == t[ee])
        j = int(np.searchsorted(on, nb[ee])); jg = int(np.searchsorted(on, np.median(b)))
        rel = "gt=rep" if jg == j else "gt=k" if jg == k else "gt fwd of k" if jg > k else "gt back of k"
        cat = ("fwd " if j > k else "back ") + f"d={min(abs(j-k),4)} " + rel + (" dup" if dup else "") + (" gain" if d < 0 else " loss" if d > 0 else " 0")
        a = acc[cat]; a[0] += 1; a[1] += d
        d_tot += d
    per.append((d_tot, it["key"]))
for c in sorted(acc): print(f"{c:36s} n={acc[c][0]:6d} delta_sum={acc[c][1]:9.2f}")
per.sort()
print("best", per[:4]); print("worst", per[-6:])
