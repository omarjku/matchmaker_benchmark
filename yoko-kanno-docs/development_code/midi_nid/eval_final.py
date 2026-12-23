"""Follower alone vs follower + NID on given splits: tracked, mean, acc@0.1, GT floors, paired bootstrap CI.
Held-out splits (dev_B, new_odd) are run ONCE for the frozen config.
Usage: python eval_final.py split [split ...]     (splits: valid dev_A new_even dev_B new_odd stress:<cond>)"""
import sys

import numpy as np

import harness as H
from nid import NID_PARAMS, nid_report

sys.path.insert(0, str(H.EXP / "team"))
import asst_a_floors as CF  # noqa: E402


def boot_gain(ra, rb, n_boot=5000, seed=0):
    """Paired per-recording bootstrap of pooled mean(A) - mean(B)."""
    sa = np.array([r["sum_ae"] for r in ra]); sb = np.array([r["sum_ae"] for r in rb])
    n = np.array([r["n_fin"] for r in ra], float)
    idx = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    d = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return (sa.sum() - sb.sum()) / n.sum(), *np.quantile(d, [0.025, 0.975])


def floors(it, ks):
    n = H.cut_end(ks, len(it["on"]))
    ok = np.isfinite(it["gt_t"]) & np.isfinite(it["gt_b"])
    g = CF.groups(it["t_arr"][:n], it["gt_t"][ok])
    return CF.grid_floor(g, it["gt_b"][ok]), CF.monotone_floor(g, it["gt_b"][ok])


def main(splits):
    print(f"NID_PARAMS {NID_PARAMS}  follower {H.FOLLOWER_NAME}")
    for s in splits:
        ra, rb, gf, mf = [], [], 0.0, 0.0
        for it in H.load(s):
            ks = H.follow(it)
            ra.append(H.evaluate(it, ks, it["on"][ks]))
            rb.append(H.evaluate(it, ks, nid_report(it["p_arr"], it["t_arr"], ks, it["on"], it["s_lo"], it["s_hi"], **NID_PARAMS)))
            a, b = floors(it, ks); gf += a; mf += b
        A, B = H.EM.summarize(ra), H.EM.summarize(rb)
        N = sum(r["n_gt"] for r in ra)
        g, lo, hi = boot_gain(ra, rb)
        gap = (A["mean_b"] - B["mean_b"]) / max(A["mean_b"] - mf / N, 1e-12)
        print(f"{s:16s} follower {A['tracked']:3d}/{A['n']:<3d} {A['mean_b']:.5f} acc01 {A['acc01']:.4f} | "
              f"+NID {B['tracked']:3d}/{B['n']:<3d} {B['mean_b']:.5f} acc01 {B['acc01']:.4f} | "
              f"gain {g:+.5f} 95% CI [{lo:+.5f}, {hi:+.5f}] ({100 * g / A['mean_b']:.1f}%) | "
              f"grid floor {gf / N:.5f} mono floor {mf / N:.5f} | closes {100 * gap:.0f}% of follower-mono gap", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
