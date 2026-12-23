"""Score any causal (track, report) pair on the DEV-only Vienna-proxy yardstick.

Usage (from experiments/):
  # Score frozen v3 (asst_b2_tracker.track LAT=0.12 + asst_c_predict.report2) + ceiling split:
  nice -n 10 ../.venv-bench/bin/python team/vienna_proxy_eval.py --ceiling

  # Score v2 reporter (asst_b2_tracker.report lead=0.10 cap=0.30):
  nice -n 10 ../.venv-bench/bin/python team/vienna_proxy_eval.py --report v2

  # Score live 50 Hz v3 (asst_c_online.Report2Online):
  nice -n 10 ../.venv-bench/bin/python team/vienna_proxy_eval.py --report v3_50hz

  # Score any custom (track, report) pair, optionally on held-out roles only:
  nice -n 10 ../.venv-bench/bin/python team/vienna_proxy_eval.py \
      --track my_tracker:track --report asst_c_predict:report2 --roles real_heldout synth_dev

Python API:
  from team.vienna_proxy_eval import evaluate
  res = evaluate(track_fn, report_fn, lat=0.12, workers=2, include_ceiling=True)
"""
import argparse
import importlib
import json
import pickle
import resource
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_CLI_ARGV = list(sys.argv[1:])  # Save before importing ceiling.py (which truncates sys.argv)

TEAM_DIR = Path(__file__).resolve().parent
EXP_DIR = TEAM_DIR.parent
ROOT_DIR = EXP_DIR.parent
RUNS_DIR = ROOT_DIR / "external_data" / "_runs"
PROXY_JSON = TEAM_DIR / "vienna_proxy.json"
LABEL_FIX_JSON = TEAM_DIR / "label_offsets.json"

for _p in (str(TEAM_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ceiling as K
import asst_b2_tracker as C
import asst_c2_final as N
import asst_c_online as NO
import asst_c_predict as NP
from fastpred import eval_path


def default_track(act, on, pitches, offsets):
    return C.track(act, on, pitches, offsets)


def report_v3_100hz(ks, on):
    return NP.report2(ks, on)


def report_v3_50hz(ks, on):
    rep = NO.Report2Online(on, lat=NO.LAT)
    times = np.r_[0.0, np.arange(len(ks)) / 50.0 + NO.LAT]
    out = np.empty(len(times), dtype=np.float64)
    out[0] = float(on[0]) if len(on) else 0.0
    for f in range(len(ks)):
        rep.push(int(ks[f]))
        out[f + 1] = rep.position()
    return times, out


def report_v2_100hz(ks, on):
    return C.report(ks, on, 0.10, 0.30)


REPORT_SHORTCUTS = {
    "v3": report_v3_100hz,
    "v3_100hz": report_v3_100hz,
    "v3_50hz": report_v3_50hz,
    "v2": report_v2_100hz,
}


def resolve_callable(spec, kind="track"):
    if callable(spec):
        return spec
    if spec is None:
        return default_track if kind == "track" else report_v3_100hz
    if kind == "report" and spec in REPORT_SHORTCUTS:
        return REPORT_SHORTCUTS[spec]
    if ":" not in spec:
        raise ValueError(f"Expected 'module:func' for --{kind}, got {spec!r}")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def verify_dev_only(segments):
    """Hard guard ensuring zero valid, sealed test, or Vienna eval-piece leakage."""
    valid_keys = {p.stem for p in (EXP_DIR / "cache/valid").glob("*.npz")}
    sealed_ext = {x.replace("/", "__") for x in json.loads((RUNS_DIR / "split.json").read_text())["test"]}
    sealed_new = {x.replace("/", "__") for x in json.loads((RUNS_DIR / "split_new.json").read_text())["test"]}
    fix = json.loads(LABEL_FIX_JSON.read_text())
    vienna_ban = ("vienna__", "etudes_op_10_3", "op10_no3", "op_10_3", "ballades_2", "op38", "op_38", "k331", "k_331", "d783", "783")
    for s in segments:
        k = s["key"]
        assert k not in valid_keys, f"REFUSING valid key in proxy: {k}"
        assert k not in sealed_ext, f"REFUSING sealed ext test key in proxy: {k}"
        assert k not in sealed_new, f"REFUSING sealed new test key in proxy: {k}"
        assert not any(b in k.lower() for b in vienna_ban), f"REFUSING Vienna composition key: {k}"
        exp_off = 0.0 if s["pool"] == "synth_dev" else float(fix.get(k, 0.0))
        assert abs(float(s.get("label_offset_s", 0.0)) - exp_off) < 1e-6, (
            f"Label offset mismatch for {k}: proxy={s.get('label_offset_s')} vs frozen={exp_off}"
        )


def load_piece_inputs(pool, key, label_offset_s):
    if pool == "synth_dev":
        act = np.load(RUNS_DIR / "synth_L5/act" / f"{key}.npz")["onset"].astype(np.float32)
        g = np.load(EXP_DIR / "cache/synth_gt" / f"{key}.npz")
    elif pool.startswith("new_"):
        act = np.load(RUNS_DIR / "notes_L5/act" / f"{key}.npz")["onset"].astype(np.float32)
        g = np.load(EXP_DIR / "cache/new_gt" / f"{key}.npz")
    else:
        act = np.load(RUNS_DIR / "notes_L5/act" / f"{key}.npz")["onset"].astype(np.float32)
        g = np.load(EXP_DIR / "cache/dev_dannenberg" / f"{key}.npz")
    gt_t = g["gt_t"].astype(np.float64) + float(label_offset_s)
    gt_b = g["gt_b"].astype(np.float64)
    ord_t = np.lexsort((gt_b, gt_t))
    gt_t, gt_b = gt_t[ord_t], gt_b[ord_t]
    on, P, O = N.load_score_events(key)
    return act, on, P, O, {"gt_t": gt_t, "gt_b": gt_b}


def _eval_piece_worker(args):
    pool, key, label_offset_s, segs, track_fn, report_fn, lat, include_ceiling = args
    C.LAT = float(lat)
    NP.LAT = float(lat)
    NO.LAT = float(lat)

    act, on, P, O, full_c = load_piece_inputs(pool, key, label_offset_s)
    ks = track_fn(act, on, P, O)
    times, beats = report_fn(ks, on)

    pk_times, pk_beats = None, None
    if include_ceiling:
        pk = K.perfect_ks(full_c, on, len(act))
        pk_times, pk_beats = report_fn(pk, on)

    out = []
    for seg in segs:
        i0, i1 = int(seg["gt_i0"]), int(seg["gt_i1"])
        seg_c = {"gt_t": full_c["gt_t"][i0:i1], "gt_b": full_c["gt_b"][i0:i1]}
        assert len(seg_c["gt_t"]) == int(seg["n_gt"]), f"GT length mismatch on {seg['id']}"
        assert abs(float(seg_c["gt_t"][0]) - float(seg["t_start"])) < 0.01, f"t_start mismatch on {seg['id']}"
        assert abs(float(seg_c["gt_b"][0]) - float(seg["b_start"])) < 0.01, f"b_start mismatch on {seg['id']}"
        err = eval_path(times, beats, seg_c)
        pk_err = eval_path(pk_times, pk_beats, seg_c) if include_ceiling else None
        out.append((seg, err, pk_err))
    return out


def _summarize_bucket(items, include_ceiling=False):
    errs = np.concatenate([x[1] for x in items])
    seg_means = np.array([float(x[1].mean()) for x in items], dtype=np.float64)
    row = {
        "n_segs": len(items),
        "n_gt": int(len(errs)),
        "mean_b": round(float(errs.mean()), 4),
        "acc01": round(float((errs <= 0.1).mean()), 4),
        "acc05": round(float((errs <= 0.5).mean()), 4),
        "seg_med": round(float(np.median(seg_means)), 4),
        "seg_p90": round(float(np.quantile(seg_means, 0.90)), 4),
    }
    if include_ceiling:
        pk_errs = np.concatenate([x[2] for x in items])
        m_cur = float(errs.mean())
        m_pk = float(pk_errs.mean())
        row["pk_mean_b"] = round(m_pk, 4)
        row["pk_acc01"] = round(float((pk_errs <= 0.1).mean()), 4)
        row["trk_gap"] = round(m_cur - m_pk, 4)
        row["trk_share"] = round((m_cur - m_pk) / m_cur, 4) if m_cur > 1e-9 else 0.0
    return row


def _is_picklable(obj):
    try:
        pickle.dumps(obj)
        return True
    except Exception:
        return False


def evaluate(
    track_fn=None,
    report_fn=None,
    *,
    lat=0.12,
    proxy_path=PROXY_JSON,
    pools=None,
    roles=None,
    traits=None,
    workers=2,
    include_ceiling=False,
    verbose=True,
):
    t0 = time.time()
    track_fn = resolve_callable(track_fn, "track")
    report_fn = resolve_callable(report_fn, "report")

    data = json.loads(Path(proxy_path).read_text())
    segs = data["segments"]
    verify_dev_only(segs)

    if pools:
        pset = set(pools)
        segs = [s for s in segs if s["pool"] in pset]
    if roles:
        rset = set(roles)
        segs = [s for s in segs if s["role"] in rset]
    if traits:
        tset = set(traits)
        segs = [s for s in segs if s["trait"] in tset]
    if not segs:
        raise ValueError("No segments selected after filtering.")

    by_piece = defaultdict(list)
    for s in segs:
        by_piece[(s["pool"], s["key"], float(s.get("label_offset_s", 0.0)))].append(s)

    jobs = [
        (pool, key, off, p_segs, track_fn, report_fn, float(lat), bool(include_ceiling))
        for (pool, key, off), p_segs in sorted(by_piece.items())
    ]

    use_pool = int(workers) > 1 and _is_picklable(track_fn) and _is_picklable(report_fn)
    if use_pool:
        with Pool(int(workers)) as p:
            nested = p.map(_eval_piece_worker, jobs)
    else:
        nested = [_eval_piece_worker(j) for j in jobs]

    scored = [item for chunk in nested for item in chunk]
    scored.sort(key=lambda x: x[0]["id"])

    by_trait = defaultdict(list)
    by_role = defaultdict(list)
    by_pool = defaultdict(list)
    by_sub = defaultdict(list)
    for item in scored:
        s = item[0]
        by_trait[s["trait"]].append(item)
        by_role[s["role"]].append(item)
        by_pool[s["pool"]].append(item)
        if "sub" in s.get("stats", {}):
            by_sub[f"{s['trait']}:{s['stats']['sub']}"].append(item)

    overall = _summarize_bucket(scored, include_ceiling)
    trait_order = [t for t in data.get("traits", sorted(by_trait)) if t in by_trait]
    trait_summary = {t: _summarize_bucket(by_trait[t], include_ceiling) for t in trait_order}
    role_summary = {r: _summarize_bucket(by_role[r], include_ceiling) for r in ("real_heldout", "real_tune", "synth_dev") if r in by_role}
    pool_summary = {p: _summarize_bucket(by_pool[p], include_ceiling) for p in ("dev_B", "new_odd", "dev_A", "new_even", "synth_dev") if p in by_pool}
    sub_summary = {k: _summarize_bucket(v, include_ceiling) for k, v in sorted(by_sub.items())}

    overall["trait_macro_mean_b"] = round(float(np.mean([v["mean_b"] for v in trait_summary.values()])), 4)
    if include_ceiling:
        overall["trait_macro_pk_mean_b"] = round(float(np.mean([v["pk_mean_b"] for v in trait_summary.values()])), 4)

    per_seg = []
    for seg, err, pk_err in scored:
        rec = {
            "id": seg["id"],
            "trait": seg["trait"],
            "pool": seg["pool"],
            "role": seg["role"],
            "key": seg["key"],
            "piano": seg["piano"],
            "room": seg["room"],
            "t_start": seg["t_start"],
            "t_end": seg["t_end"],
            "n_gt": seg["n_gt"],
            "mean_b": round(float(err.mean()), 4),
            "acc01": round(float((err <= 0.1).mean()), 4),
        }
        if include_ceiling:
            rec["pk_mean_b"] = round(float(pk_err.mean()), 4)
            rec["trk_gap"] = round(float(err.mean() - pk_err.mean()), 4)
        per_seg.append(rec)

    worst = sorted(per_seg, key=lambda x: x["mean_b"], reverse=True)[:10]
    elapsed = round(time.time() - t0, 2)
    maxrss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)

    res = {
        "proxy_name": data["name"],
        "lat": float(lat),
        "n_segments": len(scored),
        "n_unique_pieces": len(by_piece),
        "elapsed_s": elapsed,
        "maxrss_mb": maxrss_mb,
        "overall": overall,
        "by_trait": trait_summary,
        "by_sub": sub_summary,
        "by_role": role_summary,
        "by_pool": pool_summary,
        "worst_segments": worst,
        "per_segment": per_seg,
    }

    if verbose:
        _print_report(res, include_ceiling)
    return res


def _print_tbl(title, rows, include_ceiling=False):
    print(f"\n=== {title} ===")
    if include_ceiling:
        print(f"{'Group':24s} {'segs':>4s} {'pts':>6s} | {'mean_b':>7s} {'@0.1':>6s} {'@0.5':>6s} {'med':>6s} {'p90':>6s} | {'pk_b':>7s} {'gap':>7s} {'trk%':>6s}")
        print("-" * 100)
        for k, s in rows.items():
            print(
                f"{k:24s} {s['n_segs']:4d} {s['n_gt']:6d} | "
                f"{s['mean_b']:7.4f} {s['acc01']:6.3f} {s['acc05']:6.3f} {s['seg_med']:6.4f} {s['seg_p90']:6.4f} | "
                f"{s['pk_mean_b']:7.4f} {s['trk_gap']:+7.4f} {s['trk_share']:5.1%}"
            )
    else:
        print(f"{'Group':24s} {'segs':>4s} {'pts':>6s} | {'mean_b':>7s} {'@0.1':>6s} {'@0.5':>6s} {'med':>6s} {'p90':>6s}")
        print("-" * 74)
        for k, s in rows.items():
            print(
                f"{k:24s} {s['n_segs']:4d} {s['n_gt']:6d} | "
                f"{s['mean_b']:7.4f} {s['acc01']:6.3f} {s['acc05']:6.3f} {s['seg_med']:6.4f} {s['seg_p90']:6.4f}"
            )


def _print_report(res, include_ceiling=False):
    ov = res["overall"]
    print(
        f"Vienna-Proxy DEV Yardstick ({res['proxy_name']}, LAT={res['lat']:.2f}s, "
        f"{res['n_segments']} segs across {res['n_unique_pieces']} unique DEV pieces, "
        f"{res['elapsed_s']:.2f}s, maxrss={res['maxrss_mb']:.0f}MB)"
    )
    _print_tbl("OVERALL", {"ALL_POOLED": ov}, include_ceiling)
    print(f"  Trait-macro mean_b: {ov['trait_macro_mean_b']:.4f}" + (
        f"  (perfect_ks macro: {ov['trait_macro_pk_mean_b']:.4f})" if include_ceiling else ""
    ))
    _print_tbl("BY TRAIT", res["by_trait"], include_ceiling)
    if res["by_sub"]:
        _print_tbl("FERMATA_CODA SUB-TRAITS", res["by_sub"], include_ceiling)
    _print_tbl("BY ROLE (real_heldout = dev_B + new_odd)", res["by_role"], include_ceiling)
    _print_tbl("BY POOL", res["by_pool"], include_ceiling)
    print("\n=== TOP 10 WORST SEGMENTS ===")
    for w in res["worst_segments"]:
        extra = f" pk={w['pk_mean_b']:.3f} gap={w['trk_gap']:+.3f}" if include_ceiling else ""
        print(
            f"  {w['id']} {w['trait']:20s} {w['pool']:9s} {w['mean_b']:6.3f} (@0.1={w['acc01']:.2f}{extra}) "
            f"{w['key']} [{w['t_start']:.1f}-{w['t_end']:.1f}s]"
        )


def main():
    ap = argparse.ArgumentParser(description="Score any (track, report) pair on team/vienna_proxy.json")
    ap.add_argument("--track", default="asst_b2_tracker:track", help="Tracker callable 'module:func'")
    ap.add_argument("--report", default="v3", help="Reporter shortcut (v3, v3_50hz, v2) or 'module:func'")
    ap.add_argument("--lat", type=float, default=0.12, help="Listening clock latency in seconds (default 0.12)")
    ap.add_argument("--proxy", default=str(PROXY_JSON), help="Path to vienna_proxy.json")
    ap.add_argument("--pools", nargs="*", help="Optional pool filter (e.g. dev_B new_odd synth_dev)")
    ap.add_argument("--roles", nargs="*", help="Optional role filter (real_heldout, real_tune, synth_dev)")
    ap.add_argument("--traits", nargs="*", help="Optional trait filter")
    ap.add_argument("--workers", type=int, default=2, help="Number of worker processes (default 2)")
    ap.add_argument("--ceiling", action="store_true", help="Also compute perfect_ks ceiling decomposition")
    ap.add_argument("--json", type=str, default=None, help="Optional path to save JSON results")
    args = ap.parse_args(_CLI_ARGV)

    res = evaluate(
        args.track,
        args.report,
        lat=args.lat,
        proxy_path=args.proxy,
        pools=args.pools,
        roles=args.roles,
        traits=args.traits,
        workers=args.workers,
        include_ceiling=args.ceiling,
        verbose=True,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
        print(f"\nSaved JSON to {args.json}")


if __name__ == "__main__":
    main()
