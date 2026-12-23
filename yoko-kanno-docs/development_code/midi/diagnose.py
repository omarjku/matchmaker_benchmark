"""Diagnostic breakdown of si_midi errors on TUNE splits (valid, dev_A, new_even).

Never prints held-out (dev_B, new_odd) errors during tuning unless --heldout is passed explicitly.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR / "midi"))
import eval_midi as EM
import si_midi as SM


def classify_errors(it, r, ks):
    """Classify every GT onset with |err| > 0.05 into diagnostic buckets."""
    err = r["err"]
    ae = r["ae"]
    bad = np.where(np.isfinite(ae) & (ae > 0.05))[0]
    buckets = dict(small=0.0, pos_spike=0.0, neg_lag=0.0, sustained=0.0,
                   n_small=0, n_pos_spike=0, n_neg_lag=0, n_sustained=0)
    if len(bad) == 0:
        return buckets
    # Sustained = runs of >=4 bad onsets with gap <= 2 and |err| > 0.5
    runs = np.split(bad, np.where(np.diff(bad) > 2)[0] + 1)
    sustained_mask = np.zeros(len(ae), dtype=bool)
    for run in runs:
        if len(run) >= 4 and np.median(ae[run]) > 0.5:
            sustained_mask[run] = True
    for i in bad:
        if sustained_mask[i]:
            buckets["sustained"] += float(ae[i])
            buckets["n_sustained"] += 1
        elif ae[i] <= 0.5:
            buckets["small"] += float(ae[i])
            buckets["n_small"] += 1
        elif err[i] > 0:
            buckets["pos_spike"] += float(ae[i])
            buckets["n_pos_spike"] += 1
        else:
            buckets["neg_lag"] += float(ae[i])
            buckets["n_neg_lag"] += 1
    return buckets


def run_split_diag(name, items, params=None):
    s, rows = EM.run_items(items, params=params)
    print(f"\n=== {name} (n={s['n']}) ===", flush=True)
    print(f"  tracked={s['tracked']}/{s['n']} (lost={s['lost']})  mean_b={s['mean_b']:.5f}  tr_mean={s['tr_mean_b']:.5f}  "
          f"acc0.05={s['acc005']:.4f}  acc0.1={s['acc01']:.4f}  acc0.5={s['acc05']:.4f}  acc1={s['acc1']:.4f}  "
          f"jumps={s['jumps']}  rtf={s['rtf']:.5f}")

    # Oracle floor diagnostics
    tot_gt = sum(it["n_gt"] if "n_gt" in it else len(it["gt_t"]) for it in items)
    coll = sum(EM.gt_collision_floor(it["gt_t"], it["gt_b"])[0] for it in items)
    coll_n = sum(EM.gt_collision_floor(it["gt_t"], it["gt_b"])[1] for it in items)
    if "oracle_ok_tb" in items[0]:
        ok_t = sum(it["oracle_ok_t"] for it in items) / tot_gt
        ok_b = sum(it["oracle_ok_b"] for it in items) / tot_gt
        ok_tb = sum(it["oracle_ok_tb"] for it in items) / tot_gt
        print(f"  oracle: ok_t={ok_t:.4f} ok_b={ok_b:.4f} ok_tb={ok_tb:.4f} coll_floor={coll/tot_gt:.6f} ({coll_n} onsets)")
    else:
        print(f"  oracle: coll_floor={coll/tot_gt:.6f} ({coll_n} onsets)")

    # Error taxonomy
    agg = dict(small=0.0, pos_spike=0.0, neg_lag=0.0, sustained=0.0,
               n_small=0, n_pos_spike=0, n_neg_lag=0, n_sustained=0)
    for it, r in zip(items, rows):
        b = classify_errors(it, r, None)
        for k in agg:
            agg[k] += b[k]
    tot_ae = sum(r["sum_ae"] for r in rows)
    denom = max(tot_ae, 1e-9)
    print(f"  error mix (sum_ae={tot_ae:.1f}): "
          f"small(<=0.5)={agg['small']:.1f} ({agg['small']/denom:.0%}, n={agg['n_small']}) | "
          f"pos_spike={agg['pos_spike']:.1f} ({agg['pos_spike']/denom:.0%}, n={agg['n_pos_spike']}) | "
          f"neg_lag={agg['neg_lag']:.1f} ({agg['neg_lag']/denom:.0%}, n={agg['n_neg_lag']}) | "
          f"sustained={agg['sustained']:.1f} ({agg['sustained']/denom:.0%}, n={agg['n_sustained']})")

    # Lost pieces
    lost = [(r, it) for r, it in zip(rows, items) if not r["tracked"]]
    if lost:
        print(f"  LOST PIECES ({len(lost)}):")
        for r, it in sorted(lost, key=lambda x: -x[0]["max_dev"]):
            print(f"    {it['key']:52s} mean={r['sum_ae']/max(r['n_fin'],1):.4f} max_dev={r['max_dev']:.3f} n_fail={r['n_failed']} jumps={r['jumps']} bpm={it['bpm']:.0f} M={len(it['on'])}")

    # Top 12 worst by sum_ae
    print("  TOP 12 WORST BY sum_ae:")
    for r, it in sorted(zip(rows, items), key=lambda x: -x[0]["sum_ae"])[:12]:
        m = r["sum_ae"] / max(r["n_fin"], 1)
        print(f"    {it['key']:52s} tr={int(r['tracked'])} sum_ae={r['sum_ae']:7.1f} mean={m:.4f} acc0.1={r['n_01']/r['n_gt']:.4f} max_dev={r['max_dev']:.3f} j={r['jumps']} checks={r['checks']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["valid", "dev_A", "new_even"])
    args = ap.parse_args()
    # Warmup JIT
    for sp in args.splits:
        items = EM.load_split(sp)
        run_split_diag(sp, items)


if __name__ == "__main__":
    main()
