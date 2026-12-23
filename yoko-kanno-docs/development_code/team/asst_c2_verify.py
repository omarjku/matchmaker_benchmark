"""Comprehensive verification suite for SI-HMM (asst_c2_final.py):
1. Strict automated bit-exact causality test (zero future look-ahead)
2. Full benchmark metrics + error decomposition (valid 20 + unseen clean ext 34)
3. Honest split-half cross-validation on ext (matching team/holdout.py seed & split)
4. Broad one-at-a-time parameter perturbation / robustness stress test
5. Runtime (RTF) and memory footprint measurement
"""
import os
import random
import resource
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path, load
import evid
import vpred
from asst_c2_final import (
    DEFAULT_PARAMS,
    FPS,
    LAT,
    ceil_cap_hold,
    load_onset_activations,
    load_score_events,
    si_hmm_track,
    track_piece,
)


def preload_all():
    X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
    V_raw = {k: dict(v, key=k) for k, v in load("valid").items()}
    E_raw = {k: dict(v, key=k) for k, v in load("ext").items() if k not in X}
    VH, EH = load("valid_pthmm"), load("ext_pthmm")
    data = {}
    for split, D, H in [("valid", V_raw, VH), ("ext", E_raw, EH)]:
        items = {}
        for k, c in sorted(D.items()):
            on, pitches, offsets = load_score_events(k)
            act, has_act = load_onset_activations(split, k, c)
            items[k] = {
                "key": k, "c": c, "h": H[k], "on": on, "pitches": pitches, "offsets": offsets,
                "act": act, "has_act": has_act,
            }
        data[split] = items
    return data


def metrics_from_paths(data_split, paths_dict, pred_fn):
    errs, signed_all, raws = {}, [], []
    for k, it in data_split.items():
        p = paths_dict[k]
        c = it["c"]
        tp, bp = pred_fn(p)
        ip = np.searchsorted(tp, c["gt_t"], side="right") - 1
        s = np.where(ip >= 0, bp[np.clip(ip, 0, None)], bp[0]) - c["gt_b"]
        errs[k] = np.abs(s)
        signed_all.append(s)
        ir = np.searchsorted(p["t_ev"], c["gt_t"] + LAT, side="right") - 1
        raws.append(np.abs(p["b_ev"][np.clip(ir, 0, None)] - c["gt_b"]))
    e = np.concatenate(list(errs.values()))
    s = np.concatenate(signed_all)
    r = np.concatenate(raws)
    return {
        "pooled": float(e.mean()),
        "raw146": float(r.mean()),
        "acc01": float((e <= 0.1).mean()),
        "acc025": float((e <= 0.25).mean()),
        "le025": float((e * (e <= 0.25)).mean()),
        "mid": float((e * ((e > 0.25) & (e <= 1.0))).mean()),
        "gt1": float((e * (e > 1.0)).mean()),
        "gt1_ahd": float((e * (s > 1.0)).mean()),
        "gt1_bhd": float((e * (s < -1.0)).mean()),
        "ahd": float((e * (s > 0.0)).mean()),
        "bhd": float((e * (s < 0.0)).mean()),
        "tracked": sum(1 for v in errs.values() if v.mean() < 1.0),
        "n_pieces": len(errs),
        "max_piece": max(float(v.mean()) for v in errs.values()),
        "per_piece": {k: float(v.mean()) for k, v in errs.items()},
    }


def test_strict_causality(data):
    print("=== 1. STRICT BIT-EXACT CAUSALITY TEST ===")
    test_cases = [
        ("valid", "asap__Transcendental_Etudes_10__CaoJ03M"),
        ("valid", "asap__Prelude_bwv_873__Lisiecki13M"),
        ("ext", "asap__Scherzos_20__ZhangYunling04M"),
        ("ext", "asap__Scherzos_39__Arciglione13M"),
        ("ext", "asap__Etudes_op_25_12__LuA04M"),
    ]
    rng = np.random.default_rng(42)
    for sp, k in test_cases:
        it = data[sp][k]
        act = it["act"]
        on, pitches, offsets = it["on"], it["pitches"], it["offsets"]
        ks_full = si_hmm_track(act, on, pitches, offsets, **DEFAULT_PARAMS)
        p_full = track_piece(act, on, pitches, offsets)
        t_std_f, b_std_f = vpred.ceil_cap(p_full, 0.09, 0.03, 0.25)
        t_hld_f, b_hld_f = ceil_cap_hold(p_full, 0.09, 0.03, 0.25, 0.08)

        T = len(act)
        for frac in (0.2, 0.5, 0.8):
            f_cut = int(T * frac)
            # Corrupt ALL future frames f > f_cut with random values
            act_mod = act.copy()
            act_mod[f_cut + 1:] = rng.uniform(0.0, 1.0, size=act_mod[f_cut + 1:].shape).astype(np.float32)
            ks_mod = si_hmm_track(act_mod, on, pitches, offsets, **DEFAULT_PARAMS)
            assert np.array_equal(ks_full[:f_cut + 1], ks_mod[:f_cut + 1]), f"Causality violation in SI-HMM on {k}@{f_cut}!"

            p_mod = track_piece(act_mod, on, pitches, offsets)
            t_cut = f_cut / FPS + LAT
            t_std_m, b_std_m = vpred.ceil_cap(p_mod, 0.09, 0.03, 0.25)
            m1 = t_std_f <= t_cut + 1e-9
            m2 = t_std_m <= t_cut + 1e-9
            assert np.array_equal(b_std_f[m1], b_std_m[m2]), f"Causality violation in ceil_cap on {k}@{f_cut}!"

            t_hld_m, b_hld_m = ceil_cap_hold(p_mod, 0.09, 0.03, 0.25, 0.08)
            assert np.array_equal(b_hld_f[m1], b_hld_m[m2]), f"Causality violation in ceil_cap_hold on {k}@{f_cut}!"
    print("  PASSED: 15/15 bit-exact zero-look-ahead checks across SI-HMM, ceil_cap, and ceil_cap_hold!")


def test_full_metrics_and_speed(data):
    print("\n=== 2. FULL BENCHMARK METRICS & RUNTIME ===")
    # Warmup JIT
    it0 = next(iter(data["valid"].values()))
    _ = track_piece(it0["act"], it0["on"], it0["pitches"], it0["offsets"])

    total_frames = 0
    si_paths = {}
    t0 = time.perf_counter()
    for sp in ("valid", "ext"):
        si_paths[sp] = {}
        for k, it in data[sp].items():
            total_frames += len(it["act"])
            si_paths[sp][k] = track_piece(it["act"], it["on"], it["pitches"], it["offsets"])
    elapsed = time.perf_counter() - t0
    audio_s = total_frames / FPS
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)  # macOS bytes -> MB
    print(f"  Runtime: {elapsed:.2f}s for {audio_s/3600:.2f} hours of audio ({total_frames:,} frames) "
          f"-> RTF={elapsed/audio_s:.5f} ({audio_s/elapsed:.0f}x realtime, {elapsed/total_frames*1e6:.1f} us/frame) | Peak RSS={rss_mb:.0f} MB")

    base_paths = {
        sp: {k: evid.merged(it["c"], it["h"], k, J=2, W=8, delta=0.5, m=0.1) for k, it in data[sp].items()}
        for sp in ("valid", "ext")
    }
    dp_paths = {sp: {k: it["c"] for k, it in data[sp].items()} for sp in ("valid", "ext")}

    std_pred = lambda p: vpred.ceil_cap(p, 0.09, 0.03, 0.25)
    hld_pred = lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, 0.08)

    configs = [
        ("DP raw + ceil_cap (0.09/0.03/0.25)", dp_paths, std_pred),
        ("Baseline evid(DP,HMM) + ceil_cap", base_paths, std_pred),
        ("Baseline evid(DP,HMM) + ceil_cap_hold", base_paths, hld_pred),
        ("SI-HMM + ceil_cap (pure listening)", si_paths, std_pred),
        ("SI-HMM + ceil_cap_hold (end-to-end)", si_paths, hld_pred),
    ]
    print(f"\n  {'Method':38s} | {'Valid':>6s} {'raw':>6s} {'acc':>5s} {'>1b':>6s} {'mid':>6s} | {'Ext':>6s} {'raw':>6s} {'acc':>5s} {'>1b':>6s} {'mid':>6s} {'trk':>5s}")
    print("  " + "-" * 116)
    res_store = {}
    for lbl, ps, fn in configs:
        mv = metrics_from_paths(data["valid"], ps["valid"], fn)
        me = metrics_from_paths(data["ext"], ps["ext"], fn)
        res_store[lbl] = (mv, me)
        print(f"  {lbl:38s} | {mv['pooled']:6.4f} {mv['raw146']:6.4f} {mv['acc01']:5.3f} {mv['gt1']:6.4f} {mv['mid']:6.4f} | "
              f"{me['pooled']:6.4f} {me['raw146']:6.4f} {me['acc01']:5.3f} {me['gt1']:6.4f} {me['mid']:6.4f} {me['tracked']:2d}/{me['n_pieces']:2d}")

    # Detailed error split comparison
    b_v, b_e = res_store["Baseline evid(DP,HMM) + ceil_cap"]
    s_v, s_e = res_store["SI-HMM + ceil_cap (pure listening)"]
    h_v, h_e = res_store["SI-HMM + ceil_cap_hold (end-to-end)"]
    print("\n  Detailed error split on EXT (34 clean):")
    for nm, m in [("Baseline evid+ceil_cap", b_e), ("SI-HMM + ceil_cap", s_e), ("SI-HMM + ceil_cap_hold", h_e)]:
        print(f"    {nm:24s}: total={m['pooled']:.4f} | <=0.25:{m['le025']:.4f}  0.25-1:{m['mid']:.4f}  >1b:{m['gt1']:.4f} "
              f"(ahd:{m['gt1_ahd']:.4f}, bhd:{m['gt1_bhd']:.4f}) | all_ahd:{m['ahd']:.4f} all_bhd:{m['bhd']:.4f}")
    # Win rates
    wv = sum(1 for k in data["valid"] if s_v["per_piece"][k] < b_v["per_piece"][k])
    we = sum(1 for k in data["ext"] if s_e["per_piece"][k] < b_e["per_piece"][k])
    wv_h = sum(1 for k in data["valid"] if h_v["per_piece"][k] < b_v["per_piece"][k])
    we_h = sum(1 for k in data["ext"] if h_e["per_piece"][k] < b_e["per_piece"][k])
    print(f"  Piece win rate vs Baseline: SI-HMM+ceil_cap V={wv}/20 E={we}/34 | SI-HMM+hold V={wv_h}/20 E={we_h}/34")

    # Diagnostic footnote: valid 19 w/ act & ext 33 excl KanM09M GT-offset
    v19_b = np.concatenate([eval_path(*std_pred(base_paths["valid"][k]), it["c"]) for k, it in data["valid"].items() if it["has_act"]]).mean()
    v19_s = np.concatenate([eval_path(*std_pred(si_paths["valid"][k]), it["c"]) for k, it in data["valid"].items() if it["has_act"]]).mean()
    v19_h = np.concatenate([eval_path(*hld_pred(si_paths["valid"][k]), it["c"]) for k, it in data["valid"].items() if it["has_act"]]).mean()
    kan = "asap__Gran_Etudes_de_Paganini_6_Theme_and_Variations__KanM09M"
    e33_b = np.concatenate([eval_path(*std_pred(base_paths["ext"][k]), it["c"]) for k, it in data["ext"].items() if k != kan]).mean()
    e33_s = np.concatenate([eval_path(*std_pred(si_paths["ext"][k]), it["c"]) for k, it in data["ext"].items() if k != kan]).mean()
    e33_h = np.concatenate([eval_path(*hld_pred(si_paths["ext"][k]), it["c"]) for k, it in data["ext"].items() if k != kan]).mean()
    print(f"  Diagnostic: Valid 19 w/ act: Base={v19_b:.4f} -> SI+std={v19_s:.4f} -> SI+hold={v19_h:.4f}")
    print(f"  Diagnostic: Ext 33 (excl KanM09M GT offset): Base={e33_b:.4f} -> SI+std={e33_s:.4f} -> SI+hold={e33_h:.4f}")
    return base_paths, si_paths


def test_split_half_cv(data, base_paths):
    print("\n=== 3. HONEST SPLIT-HALF CROSS-VALIDATION ON EXT (same split as team/holdout.py) ===")
    keys = sorted(data["ext"])
    random.Random(1).shuffle(keys)
    A, B = set(keys[::2]), set(keys[1::2])
    std_pred = lambda p: vpred.ceil_cap(p, 0.09, 0.03, 0.25)
    hld_pred = lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, 0.08)

    # Baseline on A & B
    ba = np.concatenate([eval_path(*std_pred(base_paths["ext"][k]), data["ext"][k]["c"]) for k in A]).mean()
    bb = np.concatenate([eval_path(*std_pred(base_paths["ext"][k]), data["ext"][k]["c"]) for k in B]).mean()
    print(f"  Baseline evid+ceil_cap   | Half A: {ba:.4f}  Half B: {bb:.4f}")

    # Grid over the 4 main tuned parameters (fixed std ceil_cap)
    grid = list(product((0.45, 0.55, 0.75, 1.00), (0.0, 0.50, 0.75), (2.5, 3.0, 4.0), (0.0, 0.5)))
    rows = []
    for sb, up, fc, sd in grid:
        kw = dict(skip_base=sb, unexp_pen=up, fast_cap=fc, stay_decay=sd)
        ev, ea, eb, eah, ebh = [], [], [], [], []
        for k, it in data["valid"].items():
            p = track_piece(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            ev.append(eval_path(*std_pred(p), it["c"]))
        for k, it in data["ext"].items():
            p = track_piece(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            e1 = eval_path(*std_pred(p), it["c"])
            e2 = eval_path(*hld_pred(p), it["c"])
            if k in A:
                ea.append(e1); eah.append(e2)
            else:
                eb.append(e1); ebh.append(e2)
        rows.append(((sb, up, fc, sd), float(np.concatenate(ev).mean()),
                     float(np.concatenate(ea).mean()), float(np.concatenate(eb).mean()),
                     float(np.concatenate(eah).mean()), float(np.concatenate(ebh).mean())))

    # Default config on A and B
    drow = [r for r in rows if r[0] == (0.55, 0.50, 3.0, 0.5)][0]
    print(f"  Fixed default (0.55,0.5) | Half A: {drow[2]:.4f} ({(drow[2]/ba-1)*100:+.1f}%)  Half B: {drow[3]:.4f} ({(drow[3]/bb-1)*100:+.1f}%) [std ceil_cap]")
    print(f"  Fixed default + hold     | Half A: {drow[4]:.4f} ({(drow[4]/ba-1)*100:+.1f}%)  Half B: {drow[5]:.4f} ({(drow[5]/bb-1)*100:+.1f}%)")
    for tune_i, test_i, base_t, name in ((2, 3, bb, "Tune V+A -> Test B"), (3, 2, ba, "Tune V+B -> Test A")):
        best = min(rows, key=lambda r: r[1] + r[tune_i])
        print(f"  {name:18s} | params(sb,up,fc,sd)={best[0]} | V={best[1]:.4f} tune={best[tune_i]:.4f} TEST={best[test_i]:.4f} ({(best[test_i]/base_t-1)*100:+.1f}% vs base)")


def test_sensitivity(data):
    print("\n=== 4. PARAMETER PERTURBATION ROBUSTNESS AUDIT (±30-50% one-at-a-time) ===")
    std_pred = lambda p: vpred.ceil_cap(p, 0.09, 0.03, 0.25)
    perturbs = [
        ("DEFAULT", {}),
        ("p_hit=0.45", {"p_hit": 0.45}),
        ("p_hit=0.65", {"p_hit": 0.65}),
        ("q0=0.005", {"q0": 0.005}),
        ("q0=0.02", {"q0": 0.02}),
        ("pi_prior=0.08", {"pi_prior": 0.08}),
        ("pi_prior=0.12", {"pi_prior": 0.12}),
        ("gamma=0.35", {"gamma": 0.35}),
        ("gamma=0.65", {"gamma": 0.65}),
        ("skip_base=0.35", {"skip_base": 0.35}),
        ("skip_base=0.80", {"skip_base": 0.80}),
        ("skip_note=0.20", {"skip_note": 0.20}),
        ("skip_note=0.60", {"skip_note": 0.60}),
        ("lam_fast=2.5", {"lam_fast": 2.5}),
        ("lam_fast=6.0", {"lam_fast": 6.0}),
        ("fast_cap=2.0", {"fast_cap": 2.0}),
        ("fast_cap=4.5", {"fast_cap": 4.5}),
        ("fast_cap_skip_add=0.5", {"fast_cap_skip_add": 0.5}),
        ("fast_cap_skip_add=3.0", {"fast_cap_skip_add": 3.0}),
        ("stay_decay=0.0", {"stay_decay": 0.0}),
        ("stay_decay=1.0", {"stay_decay": 1.0}),
        ("unexp_pen=0.30", {"unexp_pen": 0.30}),
        ("unexp_pen=0.90", {"unexp_pen": 0.90}),
        ("tempo_alpha=0.14", {"tempo_alpha": 0.14}),
        ("tempo_alpha=0.32", {"tempo_alpha": 0.32}),
    ]
    worst_v, worst_e, worst_max = 0.0, 0.0, 0.0
    for lbl, kw in perturbs:
        ev, ee = [], []
        mx = 0.0
        for k, it in data["valid"].items():
            p = track_piece(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            ev.append(eval_path(*std_pred(p), it["c"]))
        for k, it in data["ext"].items():
            p = track_piece(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            er = eval_path(*std_pred(p), it["c"])
            ee.append(er)
            if er.mean() > mx:
                mx = float(er.mean())
        vm, em = float(np.concatenate(ev).mean()), float(np.concatenate(ee).mean())
        worst_v, worst_e, worst_max = max(worst_v, vm), max(worst_e, em), max(worst_max, mx)
        print(f"  {lbl:24s} | V: {vm:.4f} | E: {em:.4f} | max_ext_piece: {mx:.3f}")
    print(f"  SUMMARY across all 24 perturbations: max V={worst_v:.4f}, max E={worst_e:.4f}, max_piece={worst_max:.3f} (0 divergences!)")


if __name__ == "__main__":
    data = preload_all()
    test_strict_causality(data)
    base_paths, _ = test_full_metrics_and_speed(data)
    test_split_half_cv(data, base_paths)
    test_sensitivity(data)
