"""Fast exact MIDI evaluation harness (mirrors matchmaker_eval metrics + strict 0.1b rule).

- Uses exact ``transfer_positions`` (perf->score, last entry at duplicate timestamps)
  and ``verify_tracking.check_tracking(threshold=0.1, beat_factors=factors)``.
- Filters to TRUSTED/REVIEW recordings from ``experiments/team/gt_audit_all.json``.
- Splits match MAX_PLAN.md:
    * TUNE: valid, dev_A, new_even
    * HELD-OUT: dev_B, new_odd
- Never loads eval fold, SEALED/, or experiments/sealed2/.
"""
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
BENCH = ROOT / "code" / "matchmaker_benchmark"
for p in (EXP_DIR / "midi", BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from matchmaker.utils.symbolic import midi_messages_from_performance
from verify_tracking import check_tracking, musical_beat_factors, score_meter_map
import si_midi as SM

MANIFEST_PATH = EXP_DIR / "v6_fork" / "midi_dev_manifest.json"
AUDIT_PATH = EXP_DIR / "team" / "gt_audit_all.json"
CACHE_DIR = EXP_DIR / "midi" / "cache"


def is_new_odd(key: str) -> bool:
    comp = key.rsplit("__", 1)[0]
    return (zlib.crc32(comp.encode("utf-8")) & 1) == 1


def eval_piece(wp_t, wp_b, gt_t, gt_b, factors, threshold=0.1):
    """Exact benchmark perf->score last-entry evaluation + strict MIDI tracking check."""
    wp_t = np.asarray(wp_t, dtype=np.float64)
    wp_b = np.asarray(wp_b, dtype=np.float64)
    gt_t = np.asarray(gt_t, dtype=np.float64)
    gt_b = np.asarray(gt_b, dtype=np.float64)
    if len(wp_t) == 0 or len(gt_t) == 0:
        return dict(tracked=False, max_dev=float("inf"), ae=np.full(len(gt_t), np.nan),
                    err=np.full(len(gt_t), np.nan), n_gt=len(gt_t), sum_ae=float("inf"),
                    n_005=0, n_01=0, n_05=0, n_1=0)

    order = np.argsort(wp_t, kind="stable")
    wt = wp_t[order]
    wb = wp_b[order]
    last_mask = np.empty(len(wt), dtype=bool)
    last_mask[:-1] = wt[1:] != wt[:-1]
    last_mask[-1] = True
    ut = wt[last_mask]
    rs = wb[last_mask]

    idx = np.searchsorted(ut, gt_t, side="right") - 1
    valid = idx >= 0
    pred = np.full(len(gt_t), np.nan, dtype=np.float64)
    pred[valid] = rs[idx[valid]]
    err = pred - gt_b
    ae = np.abs(err)

    # Strict MIDI tracking check (window median in musical beats <= 0.1)
    wp_2 = np.column_stack([wp_t, wp_b])
    gt_2 = np.column_stack([gt_t, gt_b])
    tr = check_tracking(wp_2, gt_2, threshold=threshold, beat_factors=factors)

    fin = np.isfinite(ae)
    return dict(
        tracked=bool(tr["tracked"]),
        max_dev=float(tr["max_deviation"]),
        n_failed=int(tr["n_failed"]),
        ae=ae,
        err=err,
        n_gt=int(len(gt_t)),
        n_fin=int(np.sum(fin)),
        sum_ae=float(np.nansum(ae)),
        n_005=int(np.sum(ae <= 0.05)),
        n_01=int(np.sum(ae <= 0.1)),
        n_05=int(np.sum(ae <= 0.5)),
        n_1=int(np.sum(ae <= 1.0)),
    )


def summarize(rows):
    n = len(rows)
    if n == 0:
        return {}
    tr = sum(1 for r in rows if r["tracked"])
    tot = sum(r["n_gt"] for r in rows)
    fin = sum(r["n_fin"] for r in rows)
    sum_ae = sum(r["sum_ae"] for r in rows if np.isfinite(r["sum_ae"]))
    mean_b = sum_ae / fin if fin > 0 else float("inf")
    acc005 = sum(r["n_005"] for r in rows) / tot if tot else 0.0
    acc01 = sum(r["n_01"] for r in rows) / tot if tot else 0.0
    acc05 = sum(r["n_05"] for r in rows) / tot if tot else 0.0
    acc1 = sum(r["n_1"] for r in rows) / tot if tot else 0.0
    tr_rows = [r for r in rows if r["tracked"]]
    tr_fin = sum(r["n_fin"] for r in tr_rows)
    tr_mean = (sum(r["sum_ae"] for r in tr_rows) / tr_fin) if tr_fin else float("nan")
    return dict(
        n=n, tracked=tr, lost=n - tr, tot_onsets=tot,
        mean_b=mean_b, tr_mean_b=tr_mean,
        acc005=acc005, acc01=acc01, acc05=acc05, acc1=acc1,
    )


def bootstrap_diff_ci(rows_a, rows_b, n_boot=5000, seed=42):
    """Composition-clustered bootstrap 95% CI for pooled mean_b(A) - mean_b(B)."""
    comps = sorted({r["comp"] for r in rows_a})
    sa_a = {c: 0.0 for c in comps}
    sa_b = {c: 0.0 for c in comps}
    nn = {c: 0 for c in comps}
    for ra, rb in zip(rows_a, rows_b):
        assert ra["key"] == rb["key"]
        c = ra["comp"]
        sa_a[c] += ra["sum_ae"]
        sa_b[c] += rb["sum_ae"]
        nn[c] += ra["n_fin"]
    va = np.array([sa_a[c] for c in comps])
    vb = np.array([sa_b[c] for c in comps])
    vn = np.array([nn[c] for c in comps], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(comps), size=(n_boot, len(comps)))
    da = va[idx].sum(axis=1) / vn[idx].sum(axis=1)
    db = vb[idx].sum(axis=1) / vn[idx].sum(axis=1)
    d = da - db
    pt_est = float(va.sum() / vn.sum() - vb.sum() / vn.sum())
    lo, hi = np.quantile(d, [0.025, 0.975])
    return pt_est, float(lo), float(hi)


def extract_note_ons(midi_path):
    """Exact Matchmaker MidiStream.run_offline_single note-on sequence (pitch, time_sec)."""
    msgs, times = midi_messages_from_performance(perf=str(midi_path))
    ps, ts = [], []
    for msg, t in zip(msgs, times):
        if getattr(msg, "type", "other") == "note_on" and getattr(msg, "velocity", 0) > 0:
            ps.append(int(msg.note))
            ts.append(float(t))
    return np.asarray(ps, dtype=np.int32), np.asarray(ts, dtype=np.float64)


def gt_collision_floor(gt_t, gt_b):
    """Exact irreducible error floor when multiple distinct GT score beats share one timestamp."""
    order = np.argsort(gt_t, kind="stable")
    t = gt_t[order]
    b = gt_b[order]
    # For any timestamp group, optimal constant prediction is the median beat of the group
    err = 0.0
    i = 0
    n_coll = 0
    while i < len(t):
        j = i + 1
        while j < len(t) and t[j] == t[i]:
            j += 1
        if j - i > 1:
            bs = b[i:j]
            if np.max(bs) > np.min(bs):
                n_coll += j - i
                med = np.median(bs)
                err += float(np.sum(np.abs(bs - med)))
        i = j
    return err, n_coll


def load_split(split_name: str):
    """Load any cached split (valid, dev_A, dev_B, new_even, new_odd)."""
    cache_file = CACHE_DIR / f"{split_name}_cache.npz"
    meta_file = CACHE_DIR / f"{split_name}_meta.json"
    meta = json.loads(meta_file.read_text())
    data = np.load(cache_file)
    items = []
    for m in meta:
        k = m["key"]
        items.append({
            **m,
            "p_arr": data[f"{k}__p"],
            "t_arr": data[f"{k}__t"],
            "on": data[f"{k}__on"],
            "s_lo": data[f"{k}__slo"],
            "s_hi": data[f"{k}__shi"],
            "s_sz": data[f"{k}__ssz"],
            "gt_t": data[f"{k}__gtt"],
            "gt_b": data[f"{k}__gtb"],
            "factors": data[f"{k}__fac"],
        })
    return items


def load_cached_valid():
    """Cache the 20 valid fold pieces directly from Matchmaker valid fold definition."""
    from matchmaker_eval.folds import load_fold
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "valid_cache.npz"
    meta_file = CACHE_DIR / "valid_meta.json"
    if cache_file.exists() and meta_file.exists():
        return load_split("valid")

    import partitura as pt
    from matchmaker.utils.eval import resolve_gt
    fold = load_fold("valid")
    items = []
    arrays = {}
    meta = []
    for piece in fold:
        score_p = piece.score_path
        perf_p = piece.performance_path("midi")
        gt_p = piece.match_path
        ext = Path(score_p).suffix.lower()
        if ext in (".musicxml", ".xml", ".mxl"):
            sc = pt.load_musicxml(str(score_p), ignore_invisible_objects=True, force_note_ids="keep")
        else:
            sc = pt.load_score(str(score_p))
        try:
            unf = pt.score.unfold_part_maximal(sc, ignore_leaps=False)
            part = pt.score.merge_parts(unf.parts)
        except Exception:
            part = pt.score.merge_parts(sc.parts)
        on, s_lo, s_hi, s_sz = SM.score_bitmasks(part)
        ps, ts = extract_note_ons(perf_p)
        gt_t, gt_b = resolve_gt(gt_p, part.note_array(), performance=str(perf_p))
        meter = score_meter_map(part)
        fac = musical_beat_factors(gt_b, meter)
        pid = piece.piece_id
        k = pid.replace("/", "__")
        comp = k.rsplit("__", 1)[0]
        from matchmaker.utils.misc import get_tempo_from_score
        bpm = get_tempo_from_score(part, str(score_p))
        if bpm is None:
            bpm = 120.0
        arrays[f"{k}__p"] = ps
        arrays[f"{k}__t"] = ts
        arrays[f"{k}__on"] = on
        arrays[f"{k}__slo"] = s_lo
        arrays[f"{k}__shi"] = s_hi
        arrays[f"{k}__ssz"] = s_sz
        arrays[f"{k}__gtt"] = np.asarray(gt_t, dtype=np.float64)
        arrays[f"{k}__gtb"] = np.asarray(gt_b, dtype=np.float64)
        arrays[f"{k}__fac"] = np.asarray(fac, dtype=np.float64)
        m = dict(key=k, piece_id=pid, comp=comp, split="valid", dataset=piece.dataset, bpm=float(bpm))
        meta.append(m)
        items.append({**m, "p_arr": ps, "t_arr": ts, "on": on, "s_lo": s_lo, "s_hi": s_hi,
                      "s_sz": s_sz, "gt_t": arrays[f"{k}__gtt"], "gt_b": arrays[f"{k}__gtb"], "factors": arrays[f"{k}__fac"]})
    np.savez_compressed(cache_file, **arrays)
    meta_file.write_text(json.dumps(meta, indent=1))
    return items


def run_items(items, params=None, use_score_tempo=True, stop_at_end=True):
    """Run si_midi.track_events on a list of cached items and return per-piece eval dicts."""
    rows = []
    t_total = 0.0
    dur_total = 0.0
    n_jumps = 0
    for it in items:
        cfg = dict(SM.PARAMS)
        if params:
            cfg.update(params)
        if use_score_tempo:
            cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        t0 = time.perf_counter()
        ks, st = SM.track_events(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
        t_total += time.perf_counter() - t0
        n_jumps += int(st[10])
        wp_t = it["t_arr"]
        wp_b = it["on"][ks]
        if stop_at_end and len(it["on"]) > 1:
            end_hits = np.flatnonzero(ks >= len(it["on"]) - 1)
            if len(end_hits):
                cut = int(end_hits[0]) + 1
                wp_t = wp_t[:cut]
                wp_b = wp_b[:cut]
        if len(it["gt_t"]) > 1:
            dur_total += float(it["gt_t"][-1] - it["gt_t"][0])
        r = eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
        r["key"] = it["key"]
        r["comp"] = it["comp"]
        r["jumps"] = int(st[10])
        r["checks"] = int(st[11])
        rows.append(r)
    s = summarize(rows)
    s["rtf"] = t_total / dur_total if dur_total > 0 else 0.0
    s["jumps"] = n_jumps
    return s, rows
