"""Build the TUNE-only MIDI stress suite (experiments/midi_stress/).

Strictly uses TUNE data ONLY (valid + dev_A, zero held-out/eval/sealed pieces).
Fixed seed (20261221) for complete reproducibility.

Outputs in experiments/midi_stress/:
  - manifest.json                  (all base pieces, trials, perturbation parameters)
  - midi/<cond>/<key>.mid          (lossless 2000-ticks/s mido MIDI files)
  - gt/<cond>/<key>.npz            (gt_t, gt_b, factors aligned 0.0us to MIDI clock)
  - meter/<key>.json               (static score meter map per base piece)
  - cache/<cond>_cache.npz         (Assistant D eval_midi/build_cache.py format)
  - cache/<cond>_meta.json         (Assistant D eval_midi/build_cache.py format)
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

STRESS_DIR = Path(__file__).resolve().parent
EXP_DIR = STRESS_DIR.parent
ROOT = EXP_DIR.parent
BENCH = ROOT / "code" / "matchmaker_benchmark"

for p in (EXP_DIR / "midi", BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import mido
import numpy as np
import partitura as pt
from matchmaker.utils.misc import get_tempo_from_score
from matchmaker_eval.folds import load_fold
from verify_tracking import musical_beat_factors, score_meter_map
import eval_midi as EM
import si_midi as SM

SEED = 20261221
TPB = 960
TEMPO_US = 480000  # 2000 ticks/sec = 0.5 ms exact tick grid
TICKS_PER_SEC = TPB * 1_000_000 / TEMPO_US  # 2000.0

CONDITIONS = [
    "clean",
    "skip_2s",
    "skip_4s",
    "skip_6s",
    "repeat_4_8s",
    "wrong_pitch_5pct",
    "drop_5pct",
    "insert_5pct",
    "trill_tremolo",
    "tempo_08x",
    "tempo_125x",
    "pause_3_5s",
]


def q_sec(t: float) -> float:
    return round(float(t) * TICKS_PER_SEC) / TICKS_PER_SEC


def q_arr(arr: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(arr, dtype=np.float64) * TICKS_PER_SEC) / TICKS_PER_SEC


def load_unfolded_part(score_path: str):
    ext = Path(score_path).suffix.lower()
    if ext in (".musicxml", ".xml", ".mxl"):
        try:
            sc = pt.load_musicxml(score_path, ignore_invisible_objects=True, force_note_ids="keep")
        except AttributeError:
            sc = pt.load_musicxml(score_path, ignore_invisible_objects=False, force_note_ids="keep")
    else:
        sc = pt.load_score(score_path)
    try:
        unf = pt.score.unfold_part_maximal(sc, ignore_leaps=False)
        part = pt.score.merge_parts(unf.parts)
    except Exception:
        part = pt.score.merge_parts(sc.parts)
    return part


def extract_notes_f64(midi_path: str) -> list[dict]:
    """Extract float64 notes (onset, offset, pitch, velocity) from performance MIDI."""
    perf = pt.load_performance(str(midi_path))
    pparts = perf.performedparts if hasattr(perf, "performedparts") else [perf]
    notes = []
    for pp in pparts:
        for n in pp.notes:
            on = float(n["note_on"])
            off = max(on + 0.02, float(n["note_off"]))
            p = int(np.clip(int(n["pitch"]), 0, 127))
            vel = max(1, min(127, int(n.get("velocity", 64))))
            notes.append({"on": on, "off": off, "pitch": p, "vel": vel})
    notes.sort(key=lambda x: (x["on"], x["pitch"]))
    return notes


def write_notes_midi(notes: list[dict], out_path: Path):
    """Write notes losslessly on the 2000 ticks/s grid (tpb=960, tempo=480000)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    events = []
    for idx, n in enumerate(notes):
        t_on = max(0, int(round(n["on"] * TICKS_PER_SEC)))
        t_off = max(t_on + 20, int(round(n["off"] * TICKS_PER_SEC)))
        p = int(np.clip(n["pitch"], 0, 127))
        v = max(1, min(127, int(n["vel"])))
        # Order note_off (0) before note_on (1) at identical tick
        events.append((t_on, 1, p, v, idx))
        events.append((t_off, 0, p, 0, idx))
    events.sort(key=lambda x: (x[0], x[1], x[2], x[4]))

    mf = mido.MidiFile(type=1, ticks_per_beat=TPB)
    tr_meta = mido.MidiTrack()
    tr_meta.append(mido.MetaMessage("set_tempo", tempo=TEMPO_US, time=0))
    tr_meta.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr_meta)

    tr_notes = mido.MidiTrack()
    prev = 0
    for tick, is_on, p, v, _ in events:
        dt = tick - prev
        prev = tick
        if is_on:
            tr_notes.append(mido.Message("note_on", note=p, velocity=v, channel=0, time=dt))
        else:
            tr_notes.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=dt))
    tr_notes.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr_notes)
    mf.save(str(out_path))


def snap_gt_to_notes(gt_t: np.ndarray, notes: list[dict], tol: float = 0.002) -> np.ndarray:
    """Snap GT times to exact quantized note-on timestamps when within tol."""
    if len(gt_t) == 0 or len(notes) == 0:
        return q_arr(gt_t)
    t_u = np.unique(q_arr(np.array([n["on"] for n in notes], dtype=np.float64)))
    idx = np.searchsorted(t_u, gt_t, side="left")
    ir = np.clip(idx, 0, len(t_u) - 1)
    il = np.clip(idx - 1, 0, len(t_u) - 1)
    dr = np.abs(t_u[ir] - gt_t)
    dl = np.abs(t_u[il] - gt_t)
    use_l = dl <= dr
    nearest = np.where(use_l, t_u[il], t_u[ir])
    dmin = np.where(use_l, dl, dr)
    return np.where(dmin <= tol, nearest, q_arr(gt_t))


def select_base_pieces(rng: np.random.Generator) -> list[dict]:
    """Deterministically select 20 diverse TUNE pieces (8 valid + 12 dev_A)."""
    # 1. Valid fold (8 pieces across batik, asap, vienna)
    fold = load_fold("valid")
    valid_by_key = {}
    for pc in fold:
        k = pc.piece_id.replace("/", "__")
        valid_by_key[k] = pc
    valid_items = {it["key"]: it for it in EM.load_split("valid")}

    # Pick 8 diverse valid pieces (medium duration, all 3 datasets)
    wanted_valid = [
        "asap__Prelude_bwv_862__Song04M",
        "asap__Prelude_bwv_891__Duepree06M",
        "asap__Fugue_bwv_858__VuV01M",
        "asap__Transcendental_Etudes_10__CaoJ03M",
        "batik__kv282_3__kv282_3",
        "batik__kv283_3__kv283_3",
        "vienna__Chopin_op10_no3__Chopin_op10_no3_p07",
        "vienna__Mozart_K331_1st-mov__Mozart_K331_1st-mov_p13",
    ]
    selected = []
    for k in wanted_valid:
        pc = valid_by_key[k]
        it = valid_items[k]
        selected.append({
            "key": k,
            "base_split": "valid",
            "dataset": pc.dataset,
            "composer": pc.dataset,
            "comp": it["comp"],
            "score_path": str(pc.score_path),
            "midi_path": str(pc.performance_path("midi")),
            "gt_t": it["gt_t"].copy(),
            "gt_b": it["gt_b"].copy(),
            "factors": it["factors"].copy(),
            "on": it["on"].copy(),
            "s_lo": it["s_lo"].copy(),
            "s_hi": it["s_hi"].copy(),
            "s_sz": it["s_sz"].copy(),
            "bpm": float(it["bpm"]),
        })

    # 2. dev_A (12 pieces across all 7 composers, 1 per unique composition, preferring <= 280 s)
    man = json.loads((EXP_DIR / "v6_fork" / "midi_dev_manifest.json").read_text())
    devA_items = {it["key"]: it for it in EM.load_split("dev_A")}
    devA_entries = [
        e for e in man["entries"]
        if e["split"] == "dev_A" and e["key"] in devA_items and e["duration_s"] >= 55.0
    ]
    quotas = {
        "Bach": 2,
        "Beethoven": 2,
        "Chopin": 3,
        "Haydn": 1,
        "Liszt": 2,
        "Mozart": 1,
        "Schubert": 1,
    }
    used_comps = set()
    for composer, quota in quotas.items():
        cands = [e for e in devA_entries if e["composer"] == composer]
        # Group by composition, pick shortest/medium recording per composition for fast stress eval
        by_c = {}
        for e in cands:
            by_c.setdefault(e["composition"], []).append(e)
        comp_list = sorted(by_c.keys())
        # Prefer compositions with a recording <= 300s if enough exist
        short_comps = [c for c in comp_list if min(x["duration_s"] for x in by_c[c]) <= 300.0]
        pool = short_comps if len(short_comps) >= quota else comp_list
        chosen_comps = list(rng.choice(pool, size=quota, replace=False))
        for c in sorted(chosen_comps):
            used_comps.add(c)
            recs = sorted(by_c[c], key=lambda x: x["duration_s"])
            e = recs[0]
            it = devA_items[e["key"]]
            selected.append({
                "key": e["key"],
                "base_split": "dev_A",
                "dataset": e["dataset"],
                "composer": e["composer"],
                "comp": e["composition"],
                "score_path": e["score_path"],
                "midi_path": e["midi_path"],
                "gt_t": it["gt_t"].copy(),
                "gt_b": it["gt_b"].copy(),
                "factors": it["factors"].copy(),
                "on": it["on"].copy(),
                "s_lo": it["s_lo"].copy(),
                "s_hi": it["s_hi"].copy(),
                "s_sz": it["s_sz"].copy(),
                "bpm": float(it["bpm"]),
                "meter_path": e["meter_path"],
            })

    return selected


def apply_perturbation(cond: str, base_notes: list[dict], gt_t: np.ndarray, gt_b: np.ndarray,
                       factors: np.ndarray, rng: np.random.Generator):
    """Apply named perturbation to notes + GT consistently. Returns (notes, gt_t, gt_b, factors, meta)."""
    notes = [dict(n) for n in base_notes]
    gt_t = gt_t.copy()
    gt_b = gt_b.copy()
    factors = factors.copy()
    t_min = float(min(notes[0]["on"], gt_t[0]))
    t_max = float(max(notes[-1]["on"], gt_t[-1]))
    dur = t_max - t_min
    meta = {"cond": cond}

    if cond == "clean":
        pass

    elif cond in ("skip_2s", "skip_4s", "skip_6s"):
        skip_s = float({"skip_2s": 2.0, "skip_4s": 4.0, "skip_6s": 6.0}[cond])
        t0 = q_sec(t_min + float(rng.uniform(0.35, 0.48)) * dur)
        t1 = q_sec(t0 + skip_s)
        meta.update({"skip_s": skip_s, "t_start": t0, "t_end": t1})
        new_notes = []
        for n in notes:
            if n["on"] < t0:
                nn = dict(n)
                if nn["off"] > t0:
                    nn["off"] = max(nn["on"] + 0.02, t0)
                new_notes.append(nn)
            elif n["on"] >= t1:
                nn = dict(n)
                nn["on"] = q_sec(nn["on"] - skip_s)
                nn["off"] = max(nn["on"] + 0.02, q_sec(nn["off"] - skip_s))
                new_notes.append(nn)
        notes = new_notes
        keep = (gt_t < t0) | (gt_t >= t1)
        gt_t = np.where(gt_t >= t1, gt_t - skip_s, gt_t)[keep]
        gt_b = gt_b[keep]
        factors = factors[keep]

    elif cond == "repeat_4_8s":
        rep_len = q_sec(float(rng.uniform(4.0, 8.0)))
        lo = max(t_min + rep_len + 4.0, t_min + 0.40 * dur)
        hi = min(t_max - 8.0, t_min + 0.60 * dur)
        t0 = q_sec(float(rng.uniform(lo, max(lo + 0.5, hi))))
        t_from = q_sec(t0 - rep_len)
        meta.update({"repeat_s": rep_len, "t_from": t_from, "t_jump": t0})
        part1 = []
        rep_blk = []
        part2 = []
        for n in notes:
            if n["on"] < t0:
                nn = dict(n)
                if nn["off"] > t0:
                    nn["off"] = max(nn["on"] + 0.02, t0)
                part1.append(nn)
                if n["on"] >= t_from:
                    rn = dict(n)
                    rn["on"] = q_sec(rn["on"] + rep_len)
                    rn["off"] = min(q_sec(t0 + rep_len), max(rn["on"] + 0.02, q_sec(rn["off"] + rep_len)))
                    rep_blk.append(rn)
            else:
                nn = dict(n)
                nn["on"] = q_sec(nn["on"] + rep_len)
                nn["off"] = max(nn["on"] + 0.02, q_sec(nn["off"] + rep_len))
                part2.append(nn)
        notes = part1 + rep_blk + part2
        m1 = gt_t < t0
        m_rep = (gt_t >= t_from) & (gt_t < t0)
        m2 = gt_t >= t0
        gt_t = np.concatenate([gt_t[m1], gt_t[m_rep] + rep_len, gt_t[m2] + rep_len])
        gt_b = np.concatenate([gt_b[m1], gt_b[m_rep], gt_b[m2]])
        factors = np.concatenate([factors[m1], factors[m_rep], factors[m2]])

    elif cond == "wrong_pitch_5pct":
        n_mod = max(1, int(round(0.05 * len(notes))))
        idxs = rng.choice(len(notes), size=n_mod, replace=False)
        shifts = rng.choice([-2, -1, 1, 2], size=n_mod)
        for i, s in zip(idxs, shifts):
            notes[i]["pitch"] = int(np.clip(notes[i]["pitch"] + int(s), 21, 108))
        meta.update({"n_wrong": n_mod, "frac": round(n_mod / len(notes), 4)})

    elif cond == "drop_5pct":
        n_drop = max(1, int(round(0.05 * len(notes))))
        drop_set = set(rng.choice(len(notes), size=n_drop, replace=False).tolist())
        notes = [n for i, n in enumerate(notes) if i not in drop_set]
        # Keep GT entries that still have a surviving note-on within 2ms (exact .match semantics)
        surv_t = np.sort(np.array([n["on"] for n in notes], dtype=np.float64))
        idx = np.searchsorted(surv_t, gt_t, side="left")
        ir = np.clip(idx, 0, len(surv_t) - 1)
        il = np.clip(idx - 1, 0, len(surv_t) - 1)
        dmin = np.minimum(np.abs(surv_t[ir] - gt_t), np.abs(surv_t[il] - gt_t))
        keep = dmin <= 0.002
        meta.update({"n_dropped_notes": n_drop, "n_dropped_gt": int((~keep).sum())})
        gt_t = gt_t[keep]
        gt_b = gt_b[keep]
        factors = factors[keep]

    elif cond == "insert_5pct":
        n_ins = max(1, int(round(0.05 * len(notes))))
        real_ts = np.array([n["on"] for n in notes], dtype=np.float64)
        real_ps = np.array([n["pitch"] for n in notes], dtype=np.int32)
        gt_u = np.unique(gt_t)
        intervals = np.array([-12, -7, -5, -3, -2, -1, 1, 2, 3, 5, 7, 12], dtype=np.int32)
        extra = []
        for _ in range(n_ins):
            t = q_sec(float(rng.uniform(t_min + 0.1, max(t_min + 0.2, t_max - 0.1))))
            # Avoid exact collision with any GT timestamp
            gi = np.searchsorted(gt_u, t)
            if (gi < len(gt_u) and abs(gt_u[gi] - t) < 0.005) or (gi > 0 and abs(gt_u[gi - 1] - t) < 0.005):
                t = q_sec(t + 0.015)
            ri = int(np.clip(np.searchsorted(real_ts, t), 0, len(real_ps) - 1))
            p = int(np.clip(int(real_ps[ri]) + int(rng.choice(intervals)), 21, 108))
            v = int(rng.integers(48, 86))
            d = q_sec(float(rng.uniform(0.06, 0.18)))
            extra.append({"on": t, "off": q_sec(t + d), "pitch": p, "vel": v})
        notes.extend(extra)
        meta.update({"n_inserted": n_ins})

    elif cond == "trill_tremolo":
        # Two unwritten ornaments per piece: trill (~30%) + tremolo (~65%)
        orn_specs = [
            ("trill", 0.30, [1, 2, -1, -2]),
            ("tremolo", 0.65, [3, 4, 5, 7, 12, -3, -4, -5, -7]),
        ]
        orn_records = []
        cum_shift = 0.0
        for kind, frac_pos, step_choices in orn_specs:
            # Find anchor GT timestamp closest to target
            cur_t_min = float(gt_t[0])
            cur_dur = float(gt_t[-1] - gt_t[0])
            target_t = cur_t_min + frac_pos * cur_dur
            gi = int(np.argmin(np.abs(gt_t - target_t)))
            t_anchor = float(gt_t[gi])
            # Pick highest pitch among notes at t_anchor
            at_anchor = [n for n in notes if abs(n["on"] - t_anchor) <= 0.02]
            p0 = max(n["pitch"] for n in at_anchor) if at_anchor else 60
            step = int(rng.choice(step_choices))
            p1 = int(np.clip(p0 + step, 21, 108))
            if p1 == p0:
                p1 = int(np.clip(p0 - step, 21, 108))
            orn_dur = q_sec(float(rng.uniform(0.5, 1.5)))
            ioi = q_sec(float(rng.uniform(0.065, 0.085)))
            # Find next note strictly after anchor chord
            after_ts = [n["on"] for n in notes if n["on"] > t_anchor + 0.025]
            gap = (min(after_ts) - t_anchor) if after_ts else (orn_dur + 0.1)
            shift = q_sec(max(0.0, orn_dur + 0.05 - gap))
            if shift > 0:
                for n in notes:
                    if n["on"] > t_anchor + 0.025:
                        n["on"] = q_sec(n["on"] + shift)
                        n["off"] = q_sec(n["off"] + shift)
                gt_t = np.where(gt_t > t_anchor + 0.025, gt_t + shift, gt_t)
                cum_shift += shift
            # Generate alternating ornament notes
            n_alt = max(4, int(orn_dur / ioi))
            for k_alt in range(1, n_alt + 1):
                tk = q_sec(t_anchor + k_alt * ioi)
                pk = p1 if (k_alt % 2 == 1) else p0
                notes.append({
                    "on": tk,
                    "off": q_sec(tk + max(0.03, ioi * 0.85)),
                    "pitch": pk,
                    "vel": int(rng.integers(58, 82)),
                })
            orn_records.append({
                "kind": kind, "t_anchor": round(t_anchor, 3), "p0": p0, "p1": p1,
                "orn_dur": orn_dur, "ioi": ioi, "n_notes": n_alt, "shift_s": shift,
            })
        meta["ornaments"] = orn_records

    elif cond == "tempo_08x":
        scale = 1.0 / 0.8  # 1.25x duration (0.8x speed)
        for n in notes:
            n["on"] = q_sec(n["on"] * scale)
            n["off"] = max(n["on"] + 0.02, q_sec(n["off"] * scale))
        gt_t = gt_t * scale
        meta.update({"tempo_scale": 0.8, "time_scale": scale})

    elif cond == "tempo_125x":
        scale = 1.0 / 1.25  # 0.8x duration (1.25x speed)
        for n in notes:
            n["on"] = q_sec(n["on"] * scale)
            n["off"] = max(n["on"] + 0.02, q_sec(n["off"] * scale))
        gt_t = gt_t * scale
        meta.update({"tempo_scale": 1.25, "time_scale": scale})

    elif cond == "pause_3_5s":
        pause_s = q_sec(float(rng.uniform(3.0, 5.0)))
        t_target = t_min + float(rng.uniform(0.40, 0.55)) * dur
        gi = int(np.argmin(np.abs(gt_t - t_target)))
        t_cut = float(gt_t[gi])
        for n in notes:
            if n["on"] > t_cut + 0.025:
                n["on"] = q_sec(n["on"] + pause_s)
                n["off"] = q_sec(n["off"] + pause_s)
        gt_t = np.where(gt_t > t_cut + 0.025, gt_t + pause_s, gt_t)
        meta.update({"pause_s": pause_s, "t_cut": round(t_cut, 3)})

    else:
        raise ValueError(f"Unknown condition: {cond}")

    # Quantize & sort notes, snap GT to exact quantized note-on timestamps
    for n in notes:
        n["on"] = q_sec(max(0.0, n["on"]))
        n["off"] = max(n["on"] + 0.02, q_sec(n["off"]))
    notes.sort(key=lambda x: (x["on"], x["pitch"]))
    gt_t = snap_gt_to_notes(gt_t, notes, tol=0.002)
    # Sort GT stably by time
    order = np.argsort(gt_t, kind="stable")
    gt_t, gt_b, factors = gt_t[order], gt_b[order], factors[order]
    return notes, gt_t, gt_b, factors, meta


def main():
    t0 = time.time()
    rng_sel = np.random.default_rng(SEED)
    base_pieces = select_base_pieces(rng_sel)
    print(f"Selected {len(base_pieces)} TUNE base pieces (valid={sum(p['base_split']=='valid' for p in base_pieces)}, dev_A={sum(p['base_split']=='dev_A' for p in base_pieces)})", flush=True)

    (STRESS_DIR / "meter").mkdir(parents=True, exist_ok=True)
    (STRESS_DIR / "cache").mkdir(parents=True, exist_ok=True)

    # Save meter maps & base notes
    base_info = []
    for p in base_pieces:
        k = p["key"]
        m_out = STRESS_DIR / "meter" / f"{k}.json"
        if "meter_path" in p and Path(p["meter_path"]).exists():
            m_out.write_text(Path(p["meter_path"]).read_text())
        else:
            part = load_unfolded_part(p["score_path"])
            m_out.write_text(json.dumps(score_meter_map(part), indent=1))
        p["stress_meter_path"] = str(m_out)
        p["base_notes"] = extract_notes_f64(p["midi_path"])
        base_info.append({
            "key": k,
            "base_split": p["base_split"],
            "dataset": p["dataset"],
            "composer": p["composer"],
            "comp": p["comp"],
            "score_path": p["score_path"],
            "orig_midi_path": p["midi_path"],
            "meter_path": str(m_out),
            "bpm": p["bpm"],
            "n_base_notes": len(p["base_notes"]),
            "n_base_gt": int(len(p["gt_t"])),
            "duration_s": round(float(p["gt_t"][-1] - p["gt_t"][0]), 2),
        })

    trials = []
    total_neg_clock = 0
    total_gt_checked = 0

    for ci, cond in enumerate(CONDITIONS):
        arrays = {}
        meta_list = []
        for pi, p in enumerate(base_pieces):
            k = p["key"]
            rng = np.random.default_rng(SEED + ci * 1000 + pi)
            notes, gt_t, gt_b, fac, pmeta = apply_perturbation(
                cond, p["base_notes"], p["gt_t"], p["gt_b"], p["factors"], rng
            )
            mid_out = STRESS_DIR / "midi" / cond / f"{k}.mid"
            gt_out = STRESS_DIR / "gt" / cond / f"{k}.npz"
            gt_out.parent.mkdir(parents=True, exist_ok=True)
            write_notes_midi(notes, mid_out)

            # Extract exact Matchmaker note-ons from written MIDI & verify 0 clock lag!
            ps, ts = EM.extract_note_ons(str(mid_out))
            # Snap gt_t to exact float64 ts if within 1e-4 (guarantees exact 0.0s float64 identity)
            t_u = np.unique(ts)
            idx = np.searchsorted(t_u, gt_t, side="left")
            ir = np.clip(idx, 0, len(t_u) - 1)
            il = np.clip(idx - 1, 0, len(t_u) - 1)
            dr = np.abs(t_u[ir] - gt_t)
            dl = np.abs(t_u[il] - gt_t)
            use_l = dl <= dr
            nearest = np.where(use_l, t_u[il], t_u[ir])
            dmin = np.where(use_l, dl, dr)
            gt_t = np.where(dmin <= 1e-3, nearest, gt_t)

            # Audit clock lag
            idx2 = np.searchsorted(ts, gt_t, side="left")
            ir2 = np.clip(idx2, 0, len(ts) - 1)
            il2 = np.clip(idx2 - 1, 0, len(ts) - 1)
            d2 = np.where(np.abs(gt_t - ts[il2]) <= np.abs(gt_t - ts[ir2]), gt_t - ts[il2], gt_t - ts[ir2])
            neg_c = int(((d2 < 0) & (d2 >= -1e-3)).sum())
            total_neg_clock += neg_c
            total_gt_checked += len(gt_t)

            np.savez(gt_out, gt_t=gt_t, gt_b=gt_b, factors=fac)

            arrays[f"{k}__p"] = ps
            arrays[f"{k}__t"] = ts
            arrays[f"{k}__on"] = p["on"]
            arrays[f"{k}__slo"] = p["s_lo"]
            arrays[f"{k}__shi"] = p["s_hi"]
            arrays[f"{k}__ssz"] = p["s_sz"]
            arrays[f"{k}__gtt"] = gt_t
            arrays[f"{k}__gtb"] = gt_b
            arrays[f"{k}__fac"] = fac

            dur_s = round(float(gt_t[-1] - gt_t[0]), 2) if len(gt_t) > 1 else 0.0
            meta_list.append({
                "key": k,
                "comp": p["comp"],
                "split": cond,
                "base_split": p["base_split"],
                "dataset": p["dataset"],
                "composer": p["composer"],
                "bpm": p["bpm"],
                "n_notes": int(len(ps)),
                "n_events": int(len(p["on"])),
                "n_gt": int(len(gt_t)),
                "duration_s": dur_s,
                "perturbation": pmeta,
            })
            trials.append({
                "trial_id": f"{cond}__{k}",
                "cond": cond,
                "key": k,
                "base_split": p["base_split"],
                "dataset": p["dataset"],
                "composer": p["composer"],
                "comp": p["comp"],
                "score_path": p["score_path"],
                "midi_path": str(mid_out),
                "gt_path": str(gt_out),
                "meter_path": p["stress_meter_path"],
                "bpm": p["bpm"],
                "n_notes": int(len(ps)),
                "n_gt": int(len(gt_t)),
                "duration_s": dur_s,
                "perturbation": pmeta,
            })

        np.savez_compressed(STRESS_DIR / "cache" / f"{cond}_cache.npz", **arrays)
        (STRESS_DIR / "cache" / f"{cond}_meta.json").write_text(json.dumps(meta_list, indent=1))
        print(f"  Built {cond:18s}: {len(meta_list)} pcs, tot_gt={sum(m['n_gt'] for m in meta_list):6d}", flush=True)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "source_splits": ["valid", "dev_A"],
        "held_out_or_eval_used": False,
        "midi_ticks_per_sec": TICKS_PER_SEC,
        "conditions": CONDITIONS,
        "n_base_pieces": len(base_pieces),
        "n_trials": len(trials),
        "clock_audit_neg_1ms": total_neg_clock,
        "clock_audit_gt_total": total_gt_checked,
        "base_pieces": base_info,
        "trials": trials,
    }
    (STRESS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"DONE midi_stress ({len(trials)} trials) in {time.time()-t0:.1f}s | "
        f"clock_audit neg<=1ms = {total_neg_clock}/{total_gt_checked}",
        flush=True,
    )


if __name__ == "__main__":
    main()
