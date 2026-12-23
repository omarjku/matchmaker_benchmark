"""Sealed Test 2 MIDI ONE-SHOT runner (v1, v2, and optional v3).

Strictly read-only on experiments/sealed2_midi/ (verifies SHA256SUMS.txt before scoring).
Verifies frozen submission SHA-256 manifests (yoko-kanno-midi-v2.sha256, yoko-kanno-midi-v3.sha256).
Executes each frozen submission's registered solution.py inside an isolated subprocess
(zero sys.modules collisions), passing genuine Partitura score_part and exact
midi_messages_from_performance note-ons matching PitchProcessor(polling_period=None).

Evaluation: exact eval_midi.eval_piece (official 30 s onset-wise window rule at 0.1 musical
beat via static score meter beat_factors), pooled mean_b, acc@0.1, paired bootstrap 95% CIs
(10,000 resamples, seed=42) by recording AND by composition for v1-v2, v1-v3, v2-v3.

Usage:
  # Dry run ONLY on 2 dev_A pieces (NEVER touches sealed2_midi):
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 python run_sealed2_midi.py --dry-run

  # Real ONE-SHOT run (verifies SHA256SUMS + v2/v3 sha256):
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 python run_sealed2_midi.py
"""
import argparse
import csv
import hashlib
import json
import queue
import subprocess
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
MIDI_DIR = EXP_DIR / "midi"
BENCH = ROOT / "code" / "matchmaker_benchmark"
SEALED_DIR = EXP_DIR / "sealed2_midi"
LOGS_DIR = MIDI_DIR / "logs"

for p in (MIDI_DIR, BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import eval_midi as EM


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_sha(sha_file: Path, base_dir: Path, label: str) -> dict:
    assert sha_file.exists(), f"Missing SHA manifest: {sha_file}"
    checked = 0
    mapping = {}
    for line in sha_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        fp = base_dir / rel
        assert fp.exists(), f"[{label}] Missing file: {fp}"
        actual = sha256_file(fp)
        assert actual == expected, f"[{label}] SHA mismatch for {rel}: {actual} != {expected}"
        mapping[rel] = actual
        checked += 1
    print(f"SHA256 OK [{label}]: {checked}/{checked} files verified", flush=True)
    return mapping


def dir_sha_summary(sub_dir: Path) -> dict:
    out = {}
    for fp in sorted(sub_dir.iterdir()):
        if fp.is_file() and fp.suffix in (".py", ".yaml", ".txt", ".npz"):
            out[fp.name] = sha256_file(fp)
    return out


def load_part(score_path: str):
    import partitura as pt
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


def run_worker(sub_dir: Path, entries_json: Path, out_json: Path, label: str):
    """Run one frozen submission's registered OnlineAlignment on a list of raw piece entries."""
    from matchmaker.utils.symbolic import midi_messages_from_performance
    from matchmaker_eval.submission import load_solution
    from matchmaker import CUSTOM_METHODS
    from verify_tracking import musical_beat_factors

    method_name, input_type = load_solution(sub_dir / "solution.py")
    assert input_type == "midi", f"Expected midi submission, got {input_type}"
    build_follower = CUSTOM_METHODS[(input_type, method_name)]["build_follower"]

    pieces = json.loads(entries_json.read_text())
    score_cache = {}
    rows = []
    t_wall_tot = 0.0
    dur_tot = 0.0

    for i, e in enumerate(pieces):
        sp = e["score_path"]
        if sp not in score_cache:
            part = load_part(sp)
            na = part.note_array()
            score_pos = np.unique(na["onset_beat"].astype(np.float64))
            score_cache[sp] = (part, score_pos)
        part, score_pos = score_cache[sp]

        mm = SimpleNamespace(
            score_positions=score_pos,
            score_part=part,
            tempo=float(e["bpm"]),
            stream=SimpleNamespace(queue=queue.Queue()),
            reference_features=part.note_array(),
        )
        follower = build_follower(mm)

        msgs, times = midi_messages_from_performance(perf=str(e["midi_path"]))
        note_ps = []
        note_ts = []
        for msg, t in zip(msgs, times):
            if getattr(msg, "type", "other") == "note_on" and getattr(msg, "velocity", 0) > 0:
                note_ps.append(int(msg.note))
                note_ts.append(float(t))

        wp_t = []
        wp_b = []
        feat1 = np.empty(1, dtype=np.float32)
        t0 = time.perf_counter()
        for p_val, t_val in zip(note_ps, note_ts):
            feat1[0] = float(p_val)
            follower.current_perf_time = t_val
            follower.step(feat1)
            wp_t.append(t_val)
            wp_b.append(float(follower.get_current_position()))
            if not follower.is_still_following():
                break
        wall = time.perf_counter() - t0
        t_wall_tot += wall

        gt = np.load(e["gt_path"])
        gt_t = np.asarray(gt["gt_t"], dtype=np.float64)
        gt_b = np.asarray(gt["gt_b"], dtype=np.float64)
        meter = json.loads(Path(e["meter_path"]).read_text())
        factors = musical_beat_factors(gt_b, meter)
        if len(gt_t) > 1:
            dur_tot += float(gt_t[-1] - gt_t[0])

        r = EM.eval_piece(wp_t, wp_b, gt_t, gt_b, factors, threshold=0.1)
        rec = dict(
            model=label,
            method=method_name,
            key=e["key"],
            comp=e["comp"],
            dataset=e.get("dataset", ""),
            composer=e.get("composer", ""),
            verdict=e.get("verdict", ""),
            tracked=bool(r["tracked"]),
            max_dev=float(r["max_dev"]),
            n_failed=int(r["n_failed"]),
            n_gt=int(r["n_gt"]),
            n_fin=int(r["n_fin"]),
            sum_ae=float(r["sum_ae"]),
            mean_b=float(r["sum_ae"] / r["n_fin"]) if r["n_fin"] > 0 else float("inf"),
            n_005=int(r["n_005"]),
            n_01=int(r["n_01"]),
            n_05=int(r["n_05"]),
            n_1=int(r["n_1"]),
            acc01=float(r["n_01"] / r["n_gt"]) if r["n_gt"] > 0 else 0.0,
            wall_s=float(wall),
            dur_s=float(gt_t[-1] - gt_t[0]) if len(gt_t) > 1 else 0.0,
            n_wp=int(len(wp_t)),
            n_notes=int(len(note_ps)),
        )
        rows.append(rec)
        if (i + 1) % 25 == 0 or (i + 1) == len(pieces):
            print(f"  [{label}] {i+1}/{len(pieces)} done", flush=True)

    s = EM.summarize(rows)
    s["rtf"] = t_wall_tot / dur_tot if dur_tot > 0 else 0.0
    out_json.write_text(json.dumps({"label": label, "method": method_name, "summary": s, "rows": rows}, indent=1))
    print(f"  [{label}] DONE: {s['tracked']}/{s['n']} mean_b={s['mean_b']:.5f} acc@0.1={s['acc01']:.4f} rtf={s['rtf']:.5f}", flush=True)


def paired_boot_both(rows_a, rows_b, n_boot=10000, seed=42):
    """Paired bootstrap 95% CIs for gain = mean_b(A) - mean_b(B) (positive = B better),
    both by recording and by composition, plus acc@0.1 (B - A)."""
    n = len(rows_a)
    assert n == len(rows_b)
    for ra, rb in zip(rows_a, rows_b):
        assert ra["key"] == rb["key"] and ra["n_fin"] == rb["n_fin"]

    # By recording (pooled onset-weighted)
    sa_a = np.array([r["sum_ae"] for r in rows_a], dtype=np.float64)
    sa_b = np.array([r["sum_ae"] for r in rows_b], dtype=np.float64)
    nn = np.array([r["n_fin"] for r in rows_a], dtype=np.float64)
    a01_a = np.array([r["n_01"] for r in rows_a], dtype=np.float64)
    a01_b = np.array([r["n_01"] for r in rows_b], dtype=np.float64)
    ng = np.array([r["n_gt"] for r in rows_a], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx_r = rng.integers(0, n, size=(n_boot, n))
    dr = sa_a[idx_r].sum(axis=1) / nn[idx_r].sum(axis=1) - sa_b[idx_r].sum(axis=1) / nn[idx_r].sum(axis=1)
    pt = float(sa_a.sum() / nn.sum() - sa_b.sum() / nn.sum())
    r_lo, r_hi = np.quantile(dr, [0.025, 0.975])

    dar = a01_b[idx_r].sum(axis=1) / ng[idx_r].sum(axis=1) - a01_a[idx_r].sum(axis=1) / ng[idx_r].sum(axis=1)
    apt = float(a01_b.sum() / ng.sum() - a01_a.sum() / ng.sum())
    ar_lo, ar_hi = np.quantile(dar, [0.025, 0.975])

    # By composition (pooled onset-weighted, clustered)
    comps = sorted({r["comp"] for r in rows_a})
    ca = {c: 0.0 for c in comps}
    cb = {c: 0.0 for c in comps}
    cn = {c: 0.0 for c in comps}
    caa = {c: 0.0 for c in comps}
    cab = {c: 0.0 for c in comps}
    cng = {c: 0.0 for c in comps}
    for ra, rb in zip(rows_a, rows_b):
        c = ra["comp"]
        ca[c] += ra["sum_ae"]
        cb[c] += rb["sum_ae"]
        cn[c] += ra["n_fin"]
        caa[c] += ra["n_01"]
        cab[c] += rb["n_01"]
        cng[c] += ra["n_gt"]
    va = np.array([ca[c] for c in comps])
    vb = np.array([cb[c] for c in comps])
    vn = np.array([cn[c] for c in comps])
    vaa = np.array([caa[c] for c in comps])
    vab = np.array([cab[c] for c in comps])
    vng = np.array([cng[c] for c in comps])

    rng2 = np.random.default_rng(seed)
    idx_c = rng2.integers(0, len(comps), size=(n_boot, len(comps)))
    dc = va[idx_c].sum(axis=1) / vn[idx_c].sum(axis=1) - vb[idx_c].sum(axis=1) / vn[idx_c].sum(axis=1)
    c_lo, c_hi = np.quantile(dc, [0.025, 0.975])
    dac = vab[idx_c].sum(axis=1) / vng[idx_c].sum(axis=1) - vaa[idx_c].sum(axis=1) / vng[idx_c].sum(axis=1)
    ac_lo, ac_hi = np.quantile(dac, [0.025, 0.975])

    return dict(
        pt_gain=pt,
        rec_ci=(float(r_lo), float(r_hi)),
        comp_ci=(float(c_lo), float(c_hi)),
        n_comps=len(comps),
        acc01_pt_gain=apt,
        acc01_rec_ci=(float(ar_lo), float(ar_hi)),
        acc01_comp_ci=(float(ac_lo), float(ac_hi)),
    )


def invoke_worker(sub_dir: Path, entries_json: Path, out_json: Path, label: str):
    import os
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker", str(sub_dir), str(entries_json), str(out_json), label,
    ]
    env_full = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(cmd, check=True, env=env_full)


def build_dry_run_entries():
    """Pick 2 dev_A pieces from midi_dev_manifest.json + verify exact parity vs eval_midi."""
    manifest = json.loads((EXP_DIR / "v6_fork" / "midi_dev_manifest.json").read_text())
    deva_meta = {m["key"]: m for m in json.loads((MIDI_DIR / "cache" / "dev_A_meta.json").read_text())}
    picked = []
    for e in manifest["entries"]:
        if e["split"] == "dev_A" and e.get("gt_audit_verdict") in ("TRUSTED", "REVIEW"):
            k = e["key"]
            picked.append(dict(
                key=k,
                comp=e["composition"],
                dataset=e["dataset"],
                composer=e.get("composer", ""),
                verdict=e["gt_audit_verdict"],
                score_path=e["score_path"],
                midi_path=e["midi_path"],
                gt_path=e["gt_path"],
                meter_path=e["meter_path"],
                bpm=float(deva_meta[k]["bpm"]),
            ))
            if len(picked) == 2:
                break
    return picked


def build_sealed_entries(tier: str):
    manifest = json.loads((SEALED_DIR / "manifest.json").read_text())
    cache_meta = {m["key"]: m for m in json.loads((SEALED_DIR / "cache" / f"{tier}_meta.json").read_text())}
    entries = []
    for e in manifest[tier]:
        k = e["key"]
        verdict = e.get("gt_audit_verdict", "")
        if tier == "primary":
            assert verdict == "TRUSTED", f"Non-TRUSTED key in primary: {k} ({verdict})"
        else:
            assert verdict in ("TRUSTED", "REVIEW"), f"Bad verdict in secondary: {k} ({verdict})"
        comp = e.get("canonical_comp") or e.get("composition") or k.rsplit("__", 1)[0]
        bpm = float(e.get("bpm", cache_meta[k]["bpm"]))
        def resolve_s(p_str):
            pp = Path(p_str)
            return str(pp if pp.is_absolute() else (SEALED_DIR / pp))

        entries.append(dict(
            key=k,
            comp=comp,
            dataset=e.get("dataset", ""),
            composer=e.get("composer", ""),
            verdict=verdict,
            score_path=resolve_s(e["score_path"]),
            midi_path=resolve_s(e["midi_path"]),
            gt_path=resolve_s(e["gt_path"]),
            meter_path=resolve_s(e["meter_path"]),
            bpm=bpm,
        ))
    if tier == "primary":
        assert len(entries) == 76, f"Expected 76 primary MusicNet TRUSTED, got {len(entries)}"
    else:
        assert len(entries) == 101, f"Expected 101 secondary nASAP, got {len(entries)}"
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4, metavar=("SUB_DIR", "ENTRIES_JSON", "OUT_JSON", "LABEL"))
    ap.add_argument("--dry-run", action="store_true", help="Test runner ONLY on 2 dev_A pieces")
    ap.add_argument("--allow-no-v3", action="store_true", help="Proceed with v1 + v2 if v3.sha256 is absent")
    args = ap.parse_args()

    if args.worker:
        sub_dir, ej, oj, lbl = args.worker
        run_worker(Path(sub_dir), Path(ej), Path(oj), lbl)
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    v1_dir = MIDI_DIR / "yoko-kanno-midi-v1"
    v2_dir = MIDI_DIR / "yoko-kanno-midi-v2"
    v3_dir = MIDI_DIR / "yoko-kanno-midi-v3"
    v2_sha_file = MIDI_DIR / "yoko-kanno-midi-v2.sha256"
    v3_sha_file = MIDI_DIR / "yoko-kanno-midi-v3.sha256"

    if args.dry_run:
        print("=== DRY RUN ON 2 dev_A PIECES ONLY (NEVER TOUCHES sealed2_midi) ===", flush=True)
        entries = build_dry_run_entries()
        ej = LOGS_DIR / "_dry_run_entries.json"
        ej.write_text(json.dumps(entries, indent=1))
        dry_models = [("v1", v1_dir), ("v2", v2_dir)]
        res = {}
        for lbl, sd in dry_models:
            oj = LOGS_DIR / f"_dry_run_{lbl}.json"
            invoke_worker(sd, ej, oj, lbl)
            res[lbl] = json.loads(oj.read_text())
        # Verify exact parity against eval_midi.load_split("dev_A") for v2
        deva_map = {it["key"]: it for it in EM.load_split("dev_A")}
        sys.path.insert(0, str(v2_dir))
        import si_midi_online as S2O
        for r_row in res["v2"]["rows"]:
            it = deva_map[r_row["key"]]
            cfg = dict(S2O.PARAMS)
            cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
            ks, _ = S2O.track_events(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
            wp_t, wp_b = it["t_arr"], it["on"][ks]
            eh = np.flatnonzero(ks >= len(it["on"]) - 1)
            if len(eh):
                cut = int(eh[0]) + 1
                wp_t, wp_b = wp_t[:cut], wp_b[:cut]
            ref = EM.eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
            assert abs(ref["sum_ae"] - r_row["sum_ae"]) < 1e-9, f"Parity mismatch {r_row['key']}: {ref['sum_ae']} vs {r_row['sum_ae']}"
            assert bool(ref["tracked"]) == bool(r_row["tracked"])
        ci = paired_boot_both(res["v1"]["rows"], res["v2"]["rows"], n_boot=1000, seed=42)
        print(f"DRY RUN PARITY PASS (2/2 dev_A exact sum_ae match to <1e-9)! Sample v1-v2 gain={ci['pt_gain']:+.5f}")
        # Clean up temp dry-run files
        for p in (ej, LOGS_DIR / "_dry_run_v1.json", LOGS_DIR / "_dry_run_v2.json"):
            p.unlink(missing_ok=True)
        return

    # ---- REAL ONE-SHOT SEALED TEST 2 RUN ----
    out_txt = LOGS_DIR / "sealed2_midi_ours.txt"
    out_csv = LOGS_DIR / "sealed2_midi_ours.csv"
    assert not out_txt.exists(), f"REFUSING TO RE-RUN: {out_txt} already exists! (One-shot sealed rule)"

    print("=== VERIFYING SHA-256 CHECKSUMS ===", flush=True)
    verify_manifest_sha(SEALED_DIR / "SHA256SUMS.txt", SEALED_DIR, "sealed2_midi")
    v2_shas = verify_manifest_sha(v2_sha_file, v2_dir, "yoko-kanno-midi-v2")
    v1_shas = dir_sha_summary(v1_dir)
    print(f"SHA256 RECORDED [yoko-kanno-midi-v1 (unfrozen)]: {v1_shas}", flush=True)

    models = [("v1", v1_dir), ("v2", v2_dir)]
    v3_shas = None
    if v3_sha_file.exists() and v3_dir.is_dir():
        v3_shas = verify_manifest_sha(v3_sha_file, v3_dir, "yoko-kanno-midi-v3")
        models.append(("v3", v3_dir))
    elif args.allow_no_v3:
        print("NOTE: yoko-kanno-midi-v3.sha256 absent; proceeding with v1 and v2 only (--allow-no-v3).", flush=True)
    else:
        raise RuntimeError("yoko-kanno-midi-v3.sha256 not found; pass --allow-no-v3 only after 14:55.")

    lines = []
    lines.append("SEALED TEST 2 MIDI — ONE-SHOT EVALUATION")
    lines.append(f"Timestamp UTC: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    lines.append(f"sealed2_midi SHA256SUMS.txt: VERIFIED (650 files)")
    lines.append(f"v1 (yoko-kanno-midi-v1) SHAs: {json.dumps(v1_shas)}")
    lines.append(f"v2 (yoko-kanno-midi-v2) SHAs: {json.dumps(v2_shas)}")
    if v3_shas is not None:
        lines.append(f"v3 (yoko-kanno-midi-v3) SHAs: {json.dumps(v3_shas)}")
    else:
        lines.append("v3 (yoko-kanno-midi-v3): ABSENT (not frozen by 14:55; run proceeded with v1 and v2 only)")
    lines.append("Scoring: official 30 s onset-wise forward window, threshold 0.1 musical beat, pooled mean_b, acc@0.1.")
    lines.append("Bootstrap: 10,000 resamples, seed=42; gain = mean_b(A) - mean_b(B) (positive = B better).")
    lines.append("")

    csv_rows = []
    summary_all = {}
    for tier, tier_desc in [
        ("primary", "PRIMARY (blind MusicNet TRUSTED, 76 pcs; 3 quarantined skipped)"),
        ("secondary", "SECONDARY (partly blind nASAP test, 101 pcs: 83 TRUSTED / 18 REVIEW)"),
    ]:
        print(f"\n=== RUNNING {tier_desc} ===", flush=True)
        entries = build_sealed_entries(tier)
        ej = LOGS_DIR / f"_sealed2_entries_{tier}.json"
        ej.write_text(json.dumps(entries, indent=1))
        tier_res = {}
        for lbl, sd in models:
            oj = LOGS_DIR / f"_sealed2_{tier}_{lbl}.json"
            invoke_worker(sd, ej, oj, lbl)
            tier_res[lbl] = json.loads(oj.read_text())
            for r in tier_res[lbl]["rows"]:
                csv_rows.append({"tier": tier, **r})
        ej.unlink(missing_ok=True)

        lines.append(f"=== {tier_desc} ===")
        for lbl, _ in models:
            s = tier_res[lbl]["summary"]
            lost = [(r["key"], round(r["max_dev"], 4), round(r["mean_b"], 5)) for r in tier_res[lbl]["rows"] if not r["tracked"]]
            lines.append(
                f"  {lbl}: tracked={s['tracked']:3d}/{s['n']}  mean_b={s['mean_b']:.5f}  tr_mean={s['tr_mean_b']:.5f}  "
                f"acc@0.05={s['acc005']:.4f}  acc@0.1={s['acc01']:.4f}  acc@0.5={s['acc05']:.4f}  rtf={s['rtf']:.5f}"
            )
            lines.append(f"      lost ({len(lost)}): {lost}")

        pairs = [("v1", "v2")]
        if v3_shas is not None:
            pairs += [("v1", "v3"), ("v2", "v3")]
        cis = {}
        for a, b in pairs:
            ci = paired_boot_both(tier_res[a]["rows"], tier_res[b]["rows"], n_boot=10000, seed=42)
            cis[f"{a}-{b}"] = ci
            rlo, rhi = ci["rec_ci"]
            clo, chi = ci["comp_ci"]
            arlo, arhi = ci["acc01_rec_ci"]
            aclo, achi = ci["acc01_comp_ci"]
            sa_m = tier_res[a]["summary"]["mean_b"]
            pct = 100.0 * ci["pt_gain"] / sa_m if sa_m > 0 else 0.0
            lines.append(
                f"  {a}-{b} mean_b gain: {ci['pt_gain']:+.5f} ({pct:+.1f}% vs {a}) | "
                f"by-rec 95% CI [{rlo:+.5f}, {rhi:+.5f}] | by-comp ({ci['n_comps']}) 95% CI [{clo:+.5f}, {chi:+.5f}]"
            )
            lines.append(
                f"  {b}-{a} acc@0.1 gain: {ci['acc01_pt_gain']:+.5f} | "
                f"by-rec 95% CI [{arlo:+.5f}, {arhi:+.5f}] | by-comp 95% CI [{aclo:+.5f}, {achi:+.5f}]"
            )
        lines.append("")
        summary_all[tier] = {
            "summaries": {lbl: tier_res[lbl]["summary"] for lbl, _ in models},
            "cis": cis,
        }

    # Write CSV
    fieldnames = [
        "tier", "model", "method", "key", "comp", "dataset", "composer", "verdict",
        "tracked", "max_dev", "n_failed", "n_gt", "n_fin", "sum_ae", "mean_b",
        "n_005", "n_01", "n_05", "n_1", "acc01", "wall_s", "dur_s", "n_wp", "n_notes",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    txt = "\n".join(lines) + "\n"
    out_txt.write_text(txt)
    (LOGS_DIR / "sealed2_midi_ours.json").write_text(json.dumps(summary_all, indent=1))
    # Keep per-model raw jsons for auditability or clean up? Keep them cleanly alongside.
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
