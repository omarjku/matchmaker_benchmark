"""Furi's step 4.1 (Comparison_1.pdf): are two followers' errors complementary? Per annotated onset.
Oracle-min = pick the better of A and B at every onset with hindsight: an upper bound on what ANY
hybrid of A and B could reach (a causal arbiter gets less). Usage: python asst_a_complementarity.py A_dir B_dir..."""
import sys
from pathlib import Path
import numpy as np

def errs(d, k):
    w = np.loadtxt(d / f'wp_{k}.tsv', skiprows=1, ndmin=2); g = np.loadtxt(d / f'gt_{k}.tsv', skiprows=1, ndmin=2)
    o = np.argsort(w[:, 0], kind='stable'); w = w[o]; keep = np.r_[w[1:, 0] != w[:-1, 0], True]; w = w[keep]
    i = np.searchsorted(w[:, 0], g[:, 0], 'right') - 1
    return np.abs(w[np.maximum(i, 0), 1] - g[:, 1])

if __name__ == "__main__":
    A = Path(sys.argv[1])
    for B in map(Path, sys.argv[2:]):
        ea, eb = [], []
        for k in range(1, 21):
            ea.append(errs(A, k)); eb.append(errs(B, k))
        ea, eb = np.concatenate(ea), np.concatenate(eb)
        both = (ea > .1) & (eb > .1); only_a = (ea <= .1) & (eb > .1); only_b = (eb <= .1) & (ea > .1)
        r = np.corrcoef(ea, eb)[0, 1] if ea.std() and eb.std() else float('nan')
        print(f'{A.name} vs {B.name:16s} A {ea.mean():.5f} B {eb.mean():.5f} oracle-min {np.minimum(ea, eb).mean():.5f} '
              f'| >0.1: both {both.mean():.4f} onlyA-ok {only_a.mean():.4f} onlyB-ok {only_b.mean():.4f} | err corr {r:.2f}')
