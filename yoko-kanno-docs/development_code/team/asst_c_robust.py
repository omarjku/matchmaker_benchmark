"""Robustness evaluation for frozen submission v3 (DEV DATA ONLY).

Frozen-candidate method v3:
  asst_b2_tracker.track (LAT = 0.12) + asst_c_online.Report2Online (live 50 Hz).

Previous reporter v2 (for Part 1 comparison):
  asst_b2_tracker.track (LAT = 0.12) + asst_b2_tracker.report(lead=0.10, cap=0.30)
  evaluated both at live 50 Hz cadence (matching solution_v2.py) and at 100 Hz
  (matching team/asst_c_synth_eval_report.md for exact cross-check).

Two evaluations (strictly DEV data only; zero sealed test or eval-fold data):
  1. Synthetic DEV (352 recordings from external_data/_runs/synth_dev_audio_{0,1}.json):
     v3 vs previous reporter (v2), overall, per piano, per room, and piano x room.
  2. Audio stress on 20 stratified DEV fold B recordings (re-running the pure-numpy
     CNN in experiments/solution_build/piano_cnn.py on modified 44.1 kHz audio):
     - clean (unmodified audio, sanity check vs cached madmom activations)
     - snr30 / snr20 / snr10: added pinkish room-tone noise at 30 / 20 / 10 dB SNR
     - pause_3s: 3.0 s silence inserted mid-piece (with 5 ms edge tapers, GT shifted +3.0 s)
     - resample_0.9x / resample_1.1x: literal resampling (10/9 and 10/11) with scaled GT times
       (changes both tempo and pitch by -1.82 / +1.65 semitones)
     - stretch_0.9x / stretch_1.1x: pitch-preserving time-stretch (librosa, rate 0.9 / 1.1)
       with scaled GT times (isolates pure +-10% tempo change from pitch detuning)
     - skip_2s: 2.0 s audio deleted mid-piece (with 5 ms edge tapers, cut GT removed & tail shifted -2.0 s)

Resources:
  - Part 1 (synthetic dev, cached activations): <= 2 workers
  - Part 2 (numpy CNN on modified audio): strictly 1 process at a time
  - Run with: nice -n 10 ../.venv-bench/bin/python team/asst_c_robust.py
"""
import argparse
import csv
import gc
import json
import math
import os
import random
import resource
import sys
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")

TEAM_DIR = Path(__file__).resolve().parent
EXP_DIR = TEAM_DIR.parent
ROOT = EXP_DIR.parent
BENCH_EVAL_DIR = ROOT / "code" / "matchmaker_benchmark" / "matchmaker_eval"

for p in (TEAM_DIR, EXP_DIR, EXP_DIR / "solution_build", BENCH_EVAL_DIR):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import librosa
import numpy as np
import partitura as pt
import soundfile as sf
from scipy import signal as spsig

import asst_b2_tracker as C
import asst_c2_final as N
import asst_c_online as NO
import asst_c_predict as NP
import piano_cnn as PCNN
from dev import dev_sets
from fastpred import eval_path
from verify_tracking import check_tracking, musical_beat_factors, score_meter_map

C.LAT = 0.12
LAT = 0.12
SR = PCNN.SR  # 44100 Hz
HOP = PCNN.HOP  # 882 samples (50 Hz)
FRAME = PCNN.FRAME  # 4096 samples

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
SYNTH_ACT_DIR = RUNS / "synth_L5" / "act"
SYNTH_GT_DIR = EXP_DIR / "cache" / "synth_gt"
RESULTS_JSON = TEAM_DIR / "asst_c_robust_results.json"


# ---------------------------------------------------------------------------
# Frozen v3 & v2 reporting helpers
# ---------------------------------------------------------------------------
def report_v3_online(ks, on, lat=LAT):
    """Run frozen v3 live 50 Hz Report2Online on tracker index stream ks."""
    rep = NO.Report2Online(on, lat=lat)
    out = np.empty(len(ks) + 1, dtype=np.float64)
    out[0] = rep.position()
    for f, k in enumerate(ks):
        rep.push(int(k))
        out[f + 1] = rep.position()
    times = np.empty(len(ks) + 1, dtype=np.float64)
    times[0] = 0.0
    times[1:] = np.arange(len(ks), dtype=np.float64) / 50.0 + lat
    return times, out


def report_v2_prev(ks, on, lat=LAT):
    """Previous reporter (v2): asst_b2_tracker.report(lead=0.10, cap=0.30).

    Returns both live 50 Hz cadence (matching solution_v2.py) and 100 Hz
    (matching asst_c_synth_eval_report.md).
    """
    C.LAT = lat
    t100, b100 = C.report(ks, on, 0.10, 0.30)
    # Frame f corresponds to tick 2*f -> index 1 + 2*f in t100/b100
    t50 = np.r_[t100[0], t100[1::2]]
    b50 = np.r_[b100[0], b100[1::2]]
    return (t50, b50), (t100, b100)


def check_tracked_audio(times, beats, gt_t, gt_b, beat_factors=None):
    """Official audio tracking check: 30 s onset-wise sliding window median <= 1.0 beat."""
    wp = np.column_stack([times, beats])
    gt = np.column_stack([gt_t, gt_b])
    res = check_tracking(
        wp,
        gt,
        segment_duration=30.0,
        threshold=1.0,
        beat_factors=beat_factors,
    )
    return bool(res["tracked"]), float(res["max_deviation"]), int(res["n_failed"]), int(res["n_windows"])


# ---------------------------------------------------------------------------
# Part 1: Synthetic DEV (352 recordings)
# ---------------------------------------------------------------------------
def load_synth_dev_rows():
    """Load the 352 synthetic DEV recordings and enforce DEV-only invariant."""
    items = []
    for idx in (0, 1):
        items.extend(json.loads((RUNS / f"synth_dev_audio_{idx}.json").read_text()))
    assert len(items) == 352, f"Expected 352 synth dev items, got {len(items)}"

    by_key = {}
    with open(EXT / "synth" / "pairs.csv") as f:
        for r in csv.DictReader(f):
            k = "synth__" + r["piece_id"].replace("/", "__")
            by_key[k] = r

    rows = []
    for it in items:
        k = it["key"]
        r = dict(by_key[k])
        assert r["split"] == "dev", f"REFUSING non-dev key {k} (split={r['split']})"
        assert r["audio_type"] == "SYNTHESIZED", f"Non-synthesized row: {k}"
        r["key"] = k
        r["composer"] = r["wav"].split("/")[2]
        rows.append(r)
    return rows


def _synth_worker(row):
    """Evaluate v3 (Report2Online 50 Hz) vs previous reporter (v2 50 Hz & 100 Hz) on 1 synth piece."""
    C.LAT = LAT
    key = row["key"]
    g = np.load(SYNTH_GT_DIR / f"{key}.npz")
    gt_t = g["gt_t"].astype(np.float64)
    gt_b = g["gt_b"].astype(np.float64)
    c = {"gt_t": gt_t, "gt_b": gt_b}

    act = np.load(SYNTH_ACT_DIR / f"{key}.npz")["onset"].astype(np.float32)
    on, P, O = N.load_score_events(key)
    ks = C.track(act, on, P, O)

    # Frozen v3: live 50 Hz Report2Online
    t_v3, b_v3 = report_v3_online(ks, on, lat=LAT)
    e_v3 = eval_path(t_v3, b_v3, c)
    tr_v3, maxdev_v3, _, _ = check_tracked_audio(t_v3, b_v3, gt_t, gt_b, beat_factors=None)

    # Reference 100 Hz report2 (to quantify 50 Hz vs 100 Hz cadence difference)
    t_v3_100, b_v3_100 = NP.report2(ks, on, lat=LAT)
    e_v3_100 = eval_path(t_v3_100, b_v3_100, c)

    # Previous reporter v2: both live 50 Hz and 100 Hz (asst_c_synth_eval_report.md)
    (t_v2_50, b_v2_50), (t_v2_100, b_v2_100) = report_v2_prev(ks, on, lat=LAT)
    e_v2_50 = eval_path(t_v2_50, b_v2_50, c)
    e_v2_100 = eval_path(t_v2_100, b_v2_100, c)
    tr_v2_50, maxdev_v2_50, _, _ = check_tracked_audio(t_v2_50, b_v2_50, gt_t, gt_b, beat_factors=None)
    tr_v2_100, _, _, _ = check_tracked_audio(t_v2_100, b_v2_100, gt_t, gt_b, beat_factors=None)

    # Signed error summary for diagnostics
    i3 = np.searchsorted(t_v3, gt_t, side="right") - 1
    s3 = np.where(i3 >= 0, b_v3[np.clip(i3, 0, None)], b_v3[0]) - gt_b
    i2 = np.searchsorted(t_v2_50, gt_t, side="right") - 1
    s2 = np.where(i2 >= 0, b_v2_50[np.clip(i2, 0, None)], b_v2_50[0]) - gt_b

    return {
        "key": key,
        "piece_id": row["piece_id"],
        "piano": row["piano"],
        "room": row["room"],
        "composer": row["composer"],
        "flags": row["flags"],
        "n_gt": int(len(gt_t)),
        "e_v3": e_v3,
        "e_v3_100": e_v3_100,
        "e_v2_50": e_v2_50,
        "e_v2_100": e_v2_100,
        "tr_v3": tr_v3,
        "tr_v2_50": tr_v2_50,
        "tr_v2_100": tr_v2_100,
        "maxdev_v3": maxdev_v3,
        "maxdev_v2_50": maxdev_v2_50,
        "bias_v3": float(s3.mean()),
        "bias_v2_50": float(s2.mean()),
        "late_v3": float((s3 < -0.1).mean()),
        "early_v3": float((s3 > 0.1).mean()),
    }


def summarize_synth_bucket(items):
    e3 = np.concatenate([x["e_v3"] for x in items])
    e3_100 = np.concatenate([x["e_v3_100"] for x in items])
    e2_50 = np.concatenate([x["e_v2_50"] for x in items])
    e2_100 = np.concatenate([x["e_v2_100"] for x in items])
    p3 = np.array([float(x["e_v3"].mean()) for x in items])
    p2_50 = np.array([float(x["e_v2_50"].mean()) for x in items])
    p2_100 = np.array([float(x["e_v2_100"].mean()) for x in items])
    wins_vs_50 = int(np.sum(p3 < p2_50 - 1e-12))
    wins_vs_100 = int(np.sum(p3 < p2_100 - 1e-12))
    return {
        "n_pieces": len(items),
        "n_gt_pts": int(len(e3)),
        "v2_50_pooled": round(float(e2_50.mean()), 4),
        "v2_100_pooled": round(float(e2_100.mean()), 4),
        "v3_pooled": round(float(e3.mean()), 4),
        "v3_100_pooled": round(float(e3_100.mean()), 4),
        "delta_vs_v2_50": round(float(e3.mean() - e2_50.mean()), 4),
        "delta_vs_v2_100": round(float(e3.mean() - e2_100.mean()), 4),
        "v2_50_acc01": round(float((e2_50 <= 0.1).mean()), 4),
        "v2_100_acc01": round(float((e2_100 <= 0.1).mean()), 4),
        "v3_acc01": round(float((e3 <= 0.1).mean()), 4),
        "v3_100_acc01": round(float((e3_100 <= 0.1).mean()), 4),
        "v2_50_piece_med": round(float(np.median(p2_50)), 4),
        "v3_piece_med": round(float(np.median(p3)), 4),
        "v2_50_tracked": int(sum(x["tr_v2_50"] for x in items)),
        "v3_tracked": int(sum(x["tr_v3"] for x in items)),
        "v3_gt1b": int(np.sum(p3 > 1.0)),
        "v2_50_gt1b": int(np.sum(p2_50 > 1.0)),
        "v3_wins_vs_v2_50": wins_vs_50,
        "v3_wins_vs_v2_100": wins_vs_100,
    }


def run_part1_synthetic(workers=2):
    t0 = time.time()
    rows = load_synth_dev_rows()
    print(f"\n[Part 1] Evaluating {len(rows)} SYNTHETIC DEV recordings (workers={workers})...", flush=True)
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_synth_worker, rows)
    else:
        res = [_synth_worker(r) for r in rows]

    buckets = {
        "overall": defaultdict(list),
        "by_piano": defaultdict(list),
        "by_room": defaultdict(list),
        "by_piano_room": defaultdict(list),
        "by_composer": defaultdict(list),
    }
    for x in res:
        buckets["overall"]["ALL"].append(x)
        if "Nedayvoda01" not in x["key"]:
            buckets["overall"]["ex_Nedayvoda01"].append(x)
        buckets["by_piano"][x["piano"]].append(x)
        buckets["by_room"][x["room"]].append(x)
        buckets["by_piano_room"][f"{x['piano']}__{x['room']}"].append(x)
        buckets["by_composer"][x["composer"]].append(x)

    summary = {}
    for bname, bmap in buckets.items():
        summary[bname] = {k: summarize_synth_bucket(v) for k, v in sorted(bmap.items())}

    def _print_tbl(title, tbl):
        print(f"\n=== Part 1: {title} (SYNTHETIC DEV, LAT=0.12s) ===")
        print(
            f"{'Group':32s} {'n':>4s} {'pts':>7s} | {'v2(50)':>7s} {'v2(100)':>7s} {'v3(50)':>7s} {'d50':>8s} | "
            f"{'v2@0.1':>6s} {'v3@0.1':>6s} | {'tr v2/v3':>9s} | {'wins':>6s}"
        )
        print("-" * 116)
        for k, s in tbl.items():
            print(
                f"{k:32s} {s['n_pieces']:4d} {s['n_gt_pts']:7d} | "
                f"{s['v2_50_pooled']:7.4f} {s['v2_100_pooled']:7.4f} {s['v3_pooled']:7.4f} {s['delta_vs_v2_50']:+8.4f} | "
                f"{s['v2_50_acc01']:6.3f} {s['v3_acc01']:6.3f} | "
                f"{s['v2_50_tracked']:4d}/{s['v3_tracked']:<4d} | {s['v3_wins_vs_v2_50']:3d}/{s['n_pieces']:<3d}"
            )

    _print_tbl("OVERALL", summary["overall"])
    _print_tbl("PER PIANO", summary["by_piano"])
    _print_tbl("PER ROOM", summary["by_room"])
    _print_tbl("PER PIANO x ROOM", summary["by_piano_room"])
    _print_tbl("PER COMPOSER", summary["by_composer"])

    per_piece = [
        {
            "key": x["key"],
            "piano": x["piano"],
            "room": x["room"],
            "composer": x["composer"],
            "n_gt": x["n_gt"],
            "v2_50_mae": round(float(x["e_v2_50"].mean()), 4),
            "v2_100_mae": round(float(x["e_v2_100"].mean()), 4),
            "v3_mae": round(float(x["e_v3"].mean()), 4),
            "v2_50_acc01": round(float((x["e_v2_50"] <= 0.1).mean()), 4),
            "v3_acc01": round(float((x["e_v3"] <= 0.1).mean()), 4),
            "tr_v2_50": x["tr_v2_50"],
            "tr_v3": x["tr_v3"],
            "maxdev_v3": round(x["maxdev_v3"], 4),
            "bias_v3": round(x["bias_v3"], 4),
            "bias_v2_50": round(x["bias_v2_50"], 4),
            "late_v3": round(x["late_v3"], 4),
            "early_v3": round(x["early_v3"], 4),
        }
        for x in res
    ]
    worst_v3 = sorted(per_piece, key=lambda d: d["v3_mae"], reverse=True)[:15]
    print("\n=== Part 1: Worst 10 v3 recordings (SYNTHETIC DEV) ===")
    for w in worst_v3[:10]:
        print(
            f"  v3={w['v3_mae']:7.3f} v2={w['v2_50_mae']:7.3f} @0.1={w['v3_acc01']:.3f} "
            f"tr={int(w['tr_v3'])} maxdev={w['maxdev_v3']:6.2f} bias={w['bias_v3']:+.3f} "
            f"{w['piano']:16s} {w['room']:15s} {w['key']}"
        )

    elapsed = round(time.time() - t0, 2)
    print(f"[Part 1] Done in {elapsed:.1f}s.", flush=True)
    return {
        "synthetic": True,
        "split": "dev",
        "elapsed_s": elapsed,
        "summary": summary,
        "worst_v3": worst_v3,
        "per_piece": per_piece,
    }


# ---------------------------------------------------------------------------
# Part 2: Audio stress on 20 DEV fold B pieces (pure-numpy piano_cnn.py)
# ---------------------------------------------------------------------------
def select_20_dev_b_pieces():
    """Deterministic stratified selection of 20 distinct compositions from DEV fold B."""
    _, FB, _, _ = dev_sets()
    split_ids = json.loads((RUNS / "split.json").read_text())
    test_keys = {t.replace("/", "__") for t in split_ids["test"]}
    assert not (set(FB) & test_keys), "Sealed test leak detected in FB!"

    rows = {r["piece_id"].replace("/", "__"): r for r in csv.DictReader(open(EXT / "nasap_selected.csv"))}
    fix = json.loads((TEAM_DIR / "label_offsets.json").read_text())

    # Stratified composer quotas roughly proportional to dev fold B composition counts
    quota = {"Bach": 6, "Beethoven": 5, "Chopin": 4, "Schubert": 3, "Haydn": 1, "Debussy": 1}
    by_comp_grp = defaultdict(lambda: defaultdict(list))
    for k in sorted(FB):
        r = rows[k]
        wav = EXT / "maestro_asap_audio" / r["audio_performance"]
        dur = sf.info(str(wav)).duration
        comp = k.rsplit("__", 1)[0]
        by_comp_grp[r["composer"]][comp].append((k, dur, fix.get(k, 0.0)))

    rng = random.Random(2026)
    selected = []
    for composer, q in quota.items():
        comps = sorted(by_comp_grp[composer].keys())
        rng.shuffle(comps)
        for comp in sorted(comps[:q]):
            recs = sorted(by_comp_grp[composer][comp], key=lambda x: (x[1], x[0]))
            pick_k, pick_dur, pick_off = recs[len(recs) // 2]
            assert pick_k in FB and pick_k not in test_keys
            r = rows[pick_k]
            selected.append({
                "key": pick_k,
                "composer": composer,
                "composition": comp,
                "duration_s": round(float(pick_dur), 2),
                "label_offset_s": float(pick_off),
                "wav": str(EXT / "maestro_asap_audio" / r["audio_performance"]),
                "xml": str(EXT / "nasap" / r["xml_score"]),
            })
    assert len(selected) == 20
    return selected, FB


def load_meter_factors(xml_path, gt_b):
    """Build official musical-beat factors from unfolded MusicXML score."""
    sc = pt.load_musicxml(str(xml_path))
    part = pt.score.merge_parts(sc.parts)
    try:
        up = pt.score.unfold_part_maximal(part)
        if up is not None:
            part = up
    except Exception:
        pass
    meter = score_meter_map(part)
    return musical_beat_factors(gt_b, meter), meter


def run_numpy_cnn_on_mono(sig_mono, chunk_frames=64):
    """Run experiments/solution_build/piano_cnn.py identically to PianoOnsetProcessor.

    Pads 2048 zeros on each end (matching madmom / PianoOnsetProcessor), computes
    144-band log-filtered spectra at 50 Hz (hop 882, frame 4096), edge-pads 5 frames
    each side, and evaluates PCNN.network in bounded-RAM chunks.
    """
    sig_mono = np.asarray(sig_mono, dtype=np.float32)
    pad = np.concatenate([np.zeros(FRAME // 2, np.float32), sig_mono, np.zeros(FRAME // 2, np.float32)])
    n_frames = (len(pad) - FRAME) // HOP + 1
    spec = np.empty((n_frames, 144), dtype=np.float32)
    for t in range(n_frames):
        s = t * HOP
        spec[t] = PCNN.spec_frame(pad[s : s + FRAME])
    spec_pad = np.pad(spec, ((5, 5), (0, 0)), mode="edge")
    del pad, spec

    act = np.empty((n_frames, 88), dtype=np.float32)
    for s in range(0, n_frames, chunk_frames):
        e = min(n_frames, s + chunk_frames)
        act[s:e] = PCNN.network(spec_pad[s : e + 10])[:, :, 1]
    del spec_pad
    return act


def make_room_noise_mono(n_samples, target_rms, seed, chunk_size=1_000_000):
    """Pinkish room-tone noise (same spectral shape as render_synth.py) scaled to exact target_rms."""
    rng = np.random.default_rng(seed)
    b_lp, a_lp = spsig.butter(1, 500.0 / (SR / 2.0), btype="low")
    b_hp, a_hp = spsig.butter(2, 40.0 / (SR / 2.0), btype="high")
    zi_lp = np.zeros(max(len(a_lp), len(b_lp)) - 1, dtype=np.float64)
    zi_hp = np.zeros(max(len(a_hp), len(b_hp)) - 1, dtype=np.float64)
    out = np.empty(n_samples, dtype=np.float32)
    sq_sum = 0.0
    for start in range(0, n_samples, chunk_size):
        end = min(n_samples, start + chunk_size)
        white = rng.standard_normal(end - start)
        warm, zi_lp = spsig.lfilter(b_lp, a_lp, white, zi=zi_lp)
        mixed = 0.75 * warm + 0.25 * white
        filt, zi_hp = spsig.lfilter(b_hp, a_hp, mixed, zi=zi_hp)
        sq_sum += float(np.dot(filt, filt))
        out[start:end] = filt.astype(np.float32)
    cur_rms = math.sqrt(sq_sum / max(n_samples, 1)) + 1e-12
    out *= np.float32(target_rms / cur_rms)
    return out


def time_stretch_chunked(sig, rate, sr=SR, chunk_s=20.0, ov_s=0.25):
    """Zero-drift, bounded-RAM pitch-preserving time stretch via overlapped chunks."""
    n = len(sig)
    out_len = int(round(n / rate))
    chunk_n = int(round(chunk_s * sr))
    ov_n = int(round(ov_s * sr))
    if n <= chunk_n:
        y = librosa.effects.time_stretch(sig, rate=rate).astype(np.float32)
        if len(y) >= out_len:
            return y[:out_len]
        return np.pad(y, (0, out_len - len(y)))

    out = np.zeros(out_len, dtype=np.float32)
    fade = int(round(0.015 * sr))  # 15 ms seam crossfade
    pos = 0
    first = True
    while pos < n:
        end = min(n, pos + chunk_n)
        in_start = max(0, pos - ov_n)
        in_end = min(n, end + ov_n)
        seg = librosa.effects.time_stretch(sig[in_start:in_end], rate=rate).astype(np.float32)

        # Exact target coordinates in `out`
        o_start = int(round(pos / rate))
        o_end = min(out_len, int(round(end / rate)))
        s_off = int(round((pos - in_start) / rate))

        # Place core into [o_start, o_end) with seamless fade over [o_start, o_start + fade)
        need = o_end - o_start
        avail = max(0, len(seg) - s_off)
        take = min(need, avail)
        if take > 0:
            src = seg[s_off : s_off + take]
            if not first and fade > 0:
                f_len = min(fade, take, o_start)
                # Blend using segment samples leading up to s_off if available, else crossfade [o_start:o_start+f_len]
                w = np.linspace(0.0, 1.0, f_len, dtype=np.float32)
                out[o_start : o_start + f_len] = (
                    out[o_start : o_start + f_len] * (1.0 - w) + src[:f_len] * w
                )
                if take > f_len:
                    out[o_start + f_len : o_start + take] = src[f_len:]
            else:
                out[o_start : o_start + take] = src

        # Write short lookahead tail beyond o_end so the next chunk has valid signal to crossfade against
        if end < n and fade > 0:
            tail_end = min(out_len, o_end + fade)
            t_need = tail_end - o_end
            t_s = s_off + need
            t_take = min(t_need, max(0, len(seg) - t_s))
            if t_take > 0:
                out[o_end : o_end + t_take] = seg[t_s : t_s + t_take]

        first = False
        pos = end
    return out


def taper_edges(pre, post, n_taper=220):
    """Apply short 5 ms half-cosine fade-out on pre tail and fade-in on post head to prevent clicks."""
    pre = pre.copy()
    post = post.copy()
    if len(pre) >= n_taper:
        w = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n_taper, dtype=np.float32)))
        pre[-n_taper:] *= w
    if len(post) >= n_taper:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_taper, dtype=np.float32)))
        post[:n_taper] *= w
    return pre, post


STRESS_CONDITIONS = [
    "clean",
    "snr30",
    "snr20",
    "snr10",
    "pause_3s",
    "resample_0.9x",
    "resample_1.1x",
    "stretch_0.9x",
    "stretch_1.1x",
    "skip_2s",
]


def apply_stress(cond, sig, gt_t, gt_b, factors, piece_idx):
    """Apply one audio perturbation and return (mod_sig, mod_gt_t, mod_gt_b, mod_factors, meta)."""
    n = len(sig)
    # Active performance span for SNR reference
    i0 = max(0, min(n - 1, int(round(float(gt_t.min()) * SR))))
    i1 = max(i0 + 1, min(n, int(round(float(gt_t.max()) * SR))))
    sig_rms = math.sqrt(float(np.mean(sig[i0:i1].astype(np.float64) ** 2))) + 1e-12
    mid_t = 0.5 * (float(gt_t.min()) + float(gt_t.max()))
    s0 = max(SR, min(n - 3 * SR, int(round(mid_t * SR))))
    t0_ex = s0 / SR

    if cond == "clean":
        return sig, gt_t, gt_b, factors, {"sig_rms": round(sig_rms, 5)}

    if cond in ("snr30", "snr20", "snr10"):
        snr_db = float(cond[3:])
        noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
        seed = 100000 + piece_idx * 100 + int(snr_db)
        noise = make_room_noise_mono(n, noise_rms, seed)
        mod = sig + noise
        real_snr = 20.0 * math.log10(sig_rms / (math.sqrt(float(np.mean(noise[i0:i1].astype(np.float64) ** 2))) + 1e-12))
        return mod, gt_t, gt_b, factors, {"target_snr_db": snr_db, "realized_snr_db": round(real_snr, 2)}

    if cond == "pause_3s":
        gap_n = int(round(3.0 * SR))
        gap_s = gap_n / SR
        pre, post = taper_edges(sig[:s0], sig[s0:])
        mod = np.concatenate([pre, np.zeros(gap_n, dtype=np.float32), post])
        mod_gt_t = np.where(gt_t >= t0_ex, gt_t + gap_s, gt_t)
        return mod, mod_gt_t, gt_b, factors, {"splice_t": round(t0_ex, 3), "gap_s": gap_s}

    if cond == "skip_2s":
        cut_n = int(round(2.0 * SR))
        cut_s = cut_n / SR
        s1 = s0 + cut_n
        t1_ex = s1 / SR
        pre, post = taper_edges(sig[:s0], sig[s1:])
        mod = np.concatenate([pre, post])
        keep = (gt_t < t0_ex) | (gt_t >= t1_ex)
        mod_gt_t = np.where(gt_t[keep] >= t1_ex, gt_t[keep] - cut_s, gt_t[keep])
        return mod, mod_gt_t, gt_b[keep], factors[keep], {
            "cut_t0": round(t0_ex, 3),
            "cut_t1": round(t1_ex, 3),
            "n_cut_gt": int(np.sum(~keep)),
        }

    if cond == "resample_0.9x":
        mod = spsig.resample_poly(sig, 10, 9).astype(np.float32)
        return mod, gt_t / 0.9, gt_b, factors, {"speed": 0.9, "pitch_shift_semitones": round(12 * math.log2(0.9), 2)}

    if cond == "resample_1.1x":
        mod = spsig.resample_poly(sig, 10, 11).astype(np.float32)
        return mod, gt_t / 1.1, gt_b, factors, {"speed": 1.1, "pitch_shift_semitones": round(12 * math.log2(1.1), 2)}

    if cond == "stretch_0.9x":
        mod = time_stretch_chunked(sig, rate=0.9)
        return mod, gt_t / 0.9, gt_b, factors, {"speed": 0.9, "pitch_shift_semitones": 0.0}

    if cond == "stretch_1.1x":
        mod = time_stretch_chunked(sig, rate=1.1)
        return mod, gt_t / 1.1, gt_b, factors, {"speed": 1.1, "pitch_shift_semitones": 0.0}

    raise ValueError(f"Unknown condition: {cond}")


def run_part2_audio_stress(limit_pieces=None):
    """Run numpy CNN + frozen v3 sequentially (1 process at a time) across 20 DEV fold B pieces."""
    t0_all = time.time()
    selected, FB = select_20_dev_b_pieces()
    if limit_pieces is not None:
        selected = selected[:limit_pieces]

    print(
        f"\n[Part 2] Running numpy CNN + frozen v3 on {len(selected)} DEV fold B pieces "
        f"x {len(STRESS_CONDITIONS)} conditions (1 process at a time)...",
        flush=True,
    )

    # Also verify clean cached madmom activations vs fresh numpy CNN on clean audio
    cond_errs = {c: [] for c in STRESS_CONDITIONS}
    cond_errs_tracked = {c: [] for c in STRESS_CONDITIONS}
    cond_recs = {c: [] for c in STRESS_CONDITIONS}
    cached_clean_errs = []

    for pi, info in enumerate(selected):
        t_piece = time.time()
        key = info["key"]
        c_raw = FB[key]
        gt_t0 = (c_raw["gt_t"] + info["label_offset_s"]).astype(np.float64)
        gt_b0 = c_raw["gt_b"].astype(np.float64)
        on, P, O = N.load_score_events(key)
        factors0, meter = load_meter_factors(info["xml"], gt_b0)

        # Cached madmom activation parity check
        act_cached, _ = N.load_onset_activations("ext", key, c_raw)
        ks_cached = C.track(act_cached, on, P, O)
        tc, bc = report_v3_online(ks_cached, on, lat=LAT)
        ec = eval_path(tc, bc, {"gt_t": gt_t0, "gt_b": gt_b0})
        cached_clean_errs.append(ec)
        del act_cached

        # Load mono WAV and resample to 44.1 kHz if needed (some MAESTRO WAVs are 48 kHz)
        sig, sr = sf.read(info["wav"], dtype="float32")
        if sig.ndim > 1:
            sig = sig.mean(axis=1)
        if sr != SR:
            g_sr = math.gcd(sr, SR)
            sig = spsig.resample_poly(sig, SR // g_sr, sr // g_sr).astype(np.float32)

        piece_line = []
        for cond in STRESS_CONDITIONS:
            mod_sig, gt_t, gt_b, factors, meta = apply_stress(cond, sig, gt_t0, gt_b0, factors0, pi)
            act = run_numpy_cnn_on_mono(mod_sig)
            ks = C.track(act, on, P, O)
            t_v3, b_v3 = report_v3_online(ks, on, lat=LAT)

            err = eval_path(t_v3, b_v3, {"gt_t": gt_t, "gt_b": gt_b})
            tr, max_dev, n_fail, n_win = check_tracked_audio(t_v3, b_v3, gt_t, gt_b, beat_factors=factors)

            # Extra diagnostics for pause / skip recovery
            diag = {}
            if cond == "pause_3s":
                sp = meta["splice_t"]
                post_mask = (gt_t >= sp + 3.0) & (gt_t <= sp + 13.0)
                pre_mask = gt_t < sp
                if post_mask.any():
                    diag["post10s_mae"] = round(float(err[post_mask].mean()), 4)
                    diag["post10s_max"] = round(float(err[post_mask].max()), 4)
                if pre_mask.any():
                    diag["pre_mae"] = round(float(err[pre_mask].mean()), 4)
                # Did tracker drift forward during the 3 s silence?
                f_start = int(round(sp * 50))
                f_end = min(len(ks) - 1, int(round((sp + 3.0) * 50)))
                k_start = int(ks[min(f_start, len(ks) - 1)])
                k_end = int(ks[f_end])
                diag["silence_dk"] = k_end - k_start
                if k_start >= 0 and k_end >= 0:
                    diag["silence_db"] = round(float(on[k_end] - on[k_start]), 4)
            elif cond == "skip_2s":
                t0_c = meta["cut_t0"]
                pre_mask = gt_t < t0_c
                post_mask = gt_t >= t0_c
                post30_mask = (gt_t >= t0_c) & (gt_t <= t0_c + 30.0)
                if pre_mask.any():
                    diag["pre_mae"] = round(float(err[pre_mask].mean()), 4)
                if post_mask.any():
                    diag["post_mae"] = round(float(err[post_mask].mean()), 4)
                    diag["post_acc01"] = round(float((err[post_mask] <= 0.1).mean()), 4)
                    # Recovery time: first post-cut GT point where error stays <= 0.5b for 5 consecutive notes
                    post_e = err[post_mask]
                    post_t = gt_t[post_mask] - t0_c
                    rec_s = None
                    for idx_r in range(len(post_e)):
                        win_e = post_e[idx_r : idx_r + 5]
                        if len(win_e) >= 1 and float(np.max(win_e)) <= 0.5:
                            rec_s = round(float(post_t[idx_r]), 2)
                            break
                    diag["recovery_s"] = rec_s
                if post30_mask.any():
                    diag["post30s_mae"] = round(float(err[post30_mask].mean()), 4)

            rec = {
                "key": key,
                "composer": info["composer"],
                "duration_s": info["duration_s"],
                "n_gt": int(len(gt_t)),
                "mean_b": round(float(err.mean()), 4),
                "median_b": round(float(np.median(err)), 4),
                "acc01": round(float((err <= 0.1).mean()), 4),
                "acc05": round(float((err <= 0.5).mean()), 4),
                "tracked": tr,
                "max_dev": round(max_dev, 4),
                "n_failed_win": n_fail,
                "n_win": n_win,
                "meta": meta,
                "diag": diag,
            }
            cond_recs[cond].append(rec)
            cond_errs[cond].append(err)
            if tr:
                cond_errs_tracked[cond].append(err)

            piece_line.append(f"{cond}={err.mean():.3f}({'T' if tr else 'F'})")
            del mod_sig, act, ks, t_v3, b_v3

        del sig
        gc.collect()
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
        print(
            f"  [{pi+1:2d}/{len(selected)}] {key:48s} ({time.time()-t_piece:5.1f}s, rss={rss_mb:4.0f}MB) "
            f"clean={cond_recs['clean'][-1]['mean_b']:.3f} snr10={cond_recs['snr10'][-1]['mean_b']:.3f} "
            f"pause={cond_recs['pause_3s'][-1]['mean_b']:.3f} skip={cond_recs['skip_2s'][-1]['mean_b']:.3f} "
            f"res09={cond_recs['resample_0.9x'][-1]['mean_b']:.3f} str09={cond_recs['stretch_0.9x'][-1]['mean_b']:.3f}",
            flush=True,
        )

    # Summarize per condition
    summary = {}
    print("\n=== Part 2: Audio Stress Summary (20 DEV fold B pieces, frozen v3, numpy CNN) ===")
    print(
        f"{'Condition':16s} {'n_pts':>6s} | {'mean_b':>8s} {'tr_mean':>8s} {'p_med':>7s} | "
        f"{'acc@0.1':>7s} {'acc@0.5':>7s} | {'tracked':>11s} | {'max_dev_med':>11s}"
    )
    print("-" * 102)
    for cond in STRESS_CONDITIONS:
        all_e = np.concatenate(cond_errs[cond])
        recs = cond_recs[cond]
        n_tr = sum(r["tracked"] for r in recs)
        tr_mean = float(np.concatenate(cond_errs_tracked[cond]).mean()) if cond_errs_tracked[cond] else float("nan")
        p_means = np.array([r["mean_b"] for r in recs])
        max_devs = np.array([r["max_dev"] for r in recs])
        s = {
            "n_pieces": len(recs),
            "n_gt_pts": int(len(all_e)),
            "mean_b": round(float(all_e.mean()), 4),
            "mean_b_tracked": round(tr_mean, 4) if not math.isnan(tr_mean) else None,
            "piece_mean_med": round(float(np.median(p_means)), 4),
            "piece_mean_p90": round(float(np.quantile(p_means, 0.90)), 4),
            "acc01": round(float((all_e <= 0.1).mean()), 4),
            "acc05": round(float((all_e <= 0.5).mean()), 4),
            "n_tracked": int(n_tr),
            "tracked_share": round(float(n_tr / len(recs)), 4),
            "max_dev_med": round(float(np.median(max_devs)), 4),
        }
        summary[cond] = s
        tr_s = f"{tr_mean:8.4f}" if not math.isnan(tr_mean) else "     N/A"
        print(
            f"{cond:16s} {s['n_gt_pts']:6d} | {s['mean_b']:8.4f} {tr_s} {s['piece_mean_med']:7.4f} | "
            f"{s['acc01']:7.4f} {s['acc05']:7.4f} | {n_tr:2d}/{len(recs):<2d} ({s['tracked_share']*100:5.1f}%) | "
            f"{s['max_dev_med']:11.4f}"
        )

    cached_all = np.concatenate(cached_clean_errs)
    print(
        f"\n  [Sanity] Cached madmom clean on same {len(selected)} pieces: "
        f"mean_b={cached_all.mean():.4f}, acc@0.1={(cached_all <= 0.1).mean():.4f} "
        f"(vs fresh numpy CNN clean: mean_b={summary['clean']['mean_b']:.4f}, acc@0.1={summary['clean']['acc01']:.4f})"
    )

    elapsed = round(time.time() - t0_all, 2)
    print(f"[Part 2] Done in {elapsed:.1f}s.", flush=True)
    return {
        "split": "dev_fold_B",
        "n_pieces": len(selected),
        "elapsed_s": elapsed,
        "selected_pieces": selected,
        "cached_clean_parity": {
            "mean_b": round(float(cached_all.mean()), 4),
            "acc01": round(float((cached_all <= 0.1).mean()), 4),
        },
        "summary": summary,
        "per_condition": cond_recs,
    }


def main():
    ap = argparse.ArgumentParser(description="Robustness report evaluation for frozen v3 (DEV data only).")
    ap.add_argument("--workers", type=int, default=2, help="Workers for Part 1 synthetic eval (max 2)")
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--skip-part2", action="store_true")
    ap.add_argument("--limit-p2", type=int, default=None, help="Limit Part 2 pieces (for quick smoke test)")
    ap.add_argument("--save", type=str, default=str(RESULTS_JSON))
    args = ap.parse_args()

    workers = max(1, min(2, args.workers))
    t_start = time.time()

    payload = {
        "method": "v3 = asst_b2_tracker.track (LAT=0.12) + asst_c_online.Report2Online (50 Hz)",
        "previous_reporter": "v2 = asst_b2_tracker.report(lead=0.10, cap=0.30)",
        "dev_only": True,
        "sealed_test_touched": False,
        "eval_fold_touched": False,
    }

    if not args.skip_part1:
        payload["part1_synthetic_dev"] = run_part1_synthetic(workers=workers)
    if not args.skip_part2:
        payload["part2_audio_stress_devB"] = run_part2_audio_stress(limit_pieces=args.limit_p2)

    payload["total_elapsed_s"] = round(time.time() - t_start, 2)
    payload["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)

    Path(args.save).write_text(json.dumps(payload, indent=1))
    print(f"\nSaved all verified results to {args.save} (maxrss={payload['maxrss_mb']:.1f} MB, total={payload['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
