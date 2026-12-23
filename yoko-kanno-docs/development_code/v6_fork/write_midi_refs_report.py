"""Generate experiments/v6_fork/asst_c_midi_refs.md from official valid metrics + midi_dev_runs/*.jsonl."""
import json
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
VALID_DIR = ROOT / "code" / "matchmaker_benchmark" / "results" / "runs" / "valid"
DEV_RUNS_DIR = EXP_DIR / "v6_fork" / "midi_dev_runs"
MANIFEST_PATH = EXP_DIR / "v6_fork" / "midi_dev_manifest.json"
QUARANTINE_PATH = EXP_DIR / "team" / "gt_quarantine.json"
OUT_MD = EXP_DIR / "v6_fork" / "asst_c_midi_refs.md"

METHODS = [
    "dannenberg",
    "SLT_OLTW",
    "OTM",
    "hmm",
    "pthmm",
    "outerhmm",
    "arzt",
    "SL_OLTW",
    "dixon",
    "OPTM",
]
SPLITS = ["dev_A", "dev_B", "new_even", "new_odd"]


def load_valid_metrics():
    out = {}
    for m in METHODS:
        p = VALID_DIR / f"{m}-midi" / "metrics.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        sa = d["summary_all"]
        st = d["summary_tracked"]
        pcs = d.get("pieces", [])
        rtfs = [x["rtf"] for x in pcs if x.get("rtf") is not None]
        lost = [x["piece_id"] for x in pcs if not x.get("tracked", True)]
        out[m] = {
            "n_pieces": d["n_pieces"],
            "n_tracked": d["n_tracked"],
            "tracked_rate": d["n_tracked"] / max(d["n_pieces"], 1),
            "all_mean_b": sa["mean_b"],
            "all_acc01": sa["accuracy_0.1b"],
            "tr_mean_b": st["mean_b"],
            "tr_acc01": st["accuracy_0.1b"],
            "rtf": round(sum(rtfs) / len(rtfs), 5) if rtfs else None,
            "lost": lost,
            "source": str(p.relative_to(ROOT)),
        }
    return out


def summarize_dev(rows):
    n = len(rows)
    if n == 0:
        return None
    ok = [r for r in rows if r["status"] == "ok"]
    tr = [r for r in ok if r["tracked"]]

    def pool(sub):
        n_fin = sum(r["n_fin"] for r in sub)
        n_gt = sum(r["n_gt"] for r in sub)
        if n_fin == 0 or n_gt == 0:
            return None, None
        return sum(r["sum_ae"] for r in sub) / n_fin, sum(r["n_01"] for r in sub) / n_gt

    all_mb, all_a01 = pool(rows)
    tr_mb, tr_a01 = pool(tr)
    tot_el = sum(r["elapsed_s"] for r in ok)
    tot_dur = sum(r["duration_s"] for r in ok)
    lost = sorted(r["key"] for r in rows if not r["tracked"])
    errs = sorted((r["key"], r["status"], r.get("error", "")) for r in rows if r["status"] != "ok")
    return {
        "n_pieces": n,
        "n_ok": len(ok),
        "n_err": len(errs),
        "n_tracked": len(tr),
        "tracked_rate": len(tr) / n,
        "all_mean_b": all_mb,
        "all_acc01": all_a01,
        "tr_mean_b": tr_mb,
        "tr_acc01": tr_a01,
        "rtf": tot_el / max(tot_dur, 1e-3) if tot_dur > 0 else None,
        "lost": lost,
        "errs": errs,
    }


def fmt(v, nd=4):
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    quarantine = set(json.loads(QUARANTINE_PATH.read_text()).get("keys", []))
    trusted_keys = {
        e["key"]: e["split"]
        for e in manifest["entries"]
        if e.get("gt_audit_verdict") in ("TRUSTED", "REVIEW") and e["key"] not in quarantine
    }
    split_counts = {sp: sum(1 for v in trusted_keys.values() if v == sp) for sp in SPLITS}

    valid = load_valid_metrics()
    dev = {}
    for m in METHODS:
        jp = DEV_RUNS_DIR / f"{m}.jsonl"
        if not jp.exists():
            continue
        by_key = {}
        for line in jp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["key"] in trusted_keys:
                    by_key[r["key"]] = r
        dev[m] = {}
        for sp in SPLITS:
            rows = [r for k, r in by_key.items() if trusted_keys[k] == sp]
            dev[m][sp] = summarize_dev(rows)

    lines = []
    lines.append("# MIDI Reference Methods Benchmark (`valid` + MIDI Dev Splits)")
    lines.append("")
    lines.append("**Author:** Assistant C (Track B)  ")
    lines.append("**Purpose:** Comparison numbers only (no tuning on reference methods). Strict MIDI lost-piece rule: a piece is lost if median absolute error (in musical beats) in any 30 s onset-anchored forward window exceeds `0.1` beat (`verify_tracking.check_tracking(..., threshold=0.1)`).  ")
    lines.append("**Labels & Hygiene:** Strictly `TRUSTED`/`REVIEW` from `experiments/team/gt_audit_all.json`, quarantine excluded (`kraisler__05` excluded from `new_even`). `new_even` and `new_odd` use the **fixed** float64 MIDI clock GT & lossless 480-tpb `benetos2012` performance MIDI (`build_midi_dev.py` fix: 0/18,535 and 0/22,909 lagging notes). **Eval fold never touched.**")
    lines.append("")
    lines.append("## 0. Step 1 GT Clock Fix Summary (All 5 Splits)")
    lines.append("")
    lines.append("Root causes found in `experiments/v6_fork/build_midi_dev.py` + `experiments/cache/new_gt/`:")
    lines.append("1. **`chopin_cleaned` (32 pcs) & `benetos2012` (3 pcs):** `new_gt/*.npz` extracted `onset_sec` from `partitura` `note_array()`, which stores `onset_sec` in **`float32`** (`±0.5 ULP`, up to `30.2 µs`), whereas `matchmaker.utils.symbolic.midi_messages_from_performance` uses **`float64`** `ppart.notes['note_on']`. Half of all notes rounded `0.001–30.2 µs` early, causing `searchsorted(side='right') - 1` to lag by one event.")
    lines.append("2. **`benetos2012` (3 pcs):** `merge_benetos_midi()` re-wrote merged `correct + fa` notes through `pretty_midi.PrettyMIDI(initial_tempo=120.0)` (`resolution=220` tpb = `±1.136 ms` quantization, median `-568 µs`) instead of preserving native `480`-tpb `mido` ticks.")
    lines.append("")
    lines.append("| Split | Pieces (TRUSTED/REVIEW) | GT Notes | Before Fix: `gt_t < t_arr` (`<=1ms`) | After Fix: `gt_t < t_arr` (`<=1ms`) | After Fix: Exact `0.0s` Match | Fixed Cache Written |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    lines.append("| `valid` (official, untouched) | 20 | 19,533 | 0 (0.00%) | 0 (0.00%) | 18,549 (95.0%, rest `+0..1ms`) | — (already clean) |")
    lines.append("| `dev_A` (`nasap`) | 146 | 248,481 | 0 (0.00%) | 0 (0.00%) | 248,481 (100.00%) | — (already clean) |")
    lines.append("| `dev_B` (`nasap`) | 122 | 160,887 | 0 (0.00%) | 0 (0.00%) | 160,887 (100.00%) | — (already clean) |")
    lines.append("| `new_even` (16 cc, 5 kr, 2 ben) | 23 | 18,535 | **8,585 (46.32%)** (`cc` 8,430, `ben` 155) | **0 (0.00%)** | **18,535 (100.00%)** | `experiments/midi/cache/new_even_fixed_{cache.npz,meta.json}` |")
    lines.append("| `new_odd` (16 cc, 4 kr, 1 ben) | 21 | 22,909 | **10,834 (47.29%)** (`cc` 10,757, `ben` 77) | **0 (0.00%)** | **22,909 (100.00%)** | `experiments/midi/cache/new_odd_fixed_{cache.npz,meta.json}` |")
    lines.append("")
    lines.append("Commands: `nice -n 10 .venv-bench/bin/python experiments/v6_fork/build_midi_dev.py && nice -n 10 .venv-bench/bin/python experiments/v6_fork/build_midi_fixed_cache.py`. Sanity check `si_midi(allow_sub_skip=0)` on `new_even` (TUNE): `7/23` (`mean_b=0.38769`, `acc@0.1=0.5033`) → **`20/23`** (`mean_b=0.13914`, `acc@0.1=0.9206`).")
    lines.append("")

    # Section 1: Official valid table
    lines.append("## 1. Official `valid` Fold (20 pieces — tabulated from `results/runs/valid/*-midi/metrics.json`, not re-run)")
    lines.append("")
    lines.append("*Note: `pfkorz-midi` was not completed in `results/runs/valid/` (particle filter ~0.30 RTF, timed/stopped at 5/20 with 4/5 lost) and has no `metrics.json`; the 10 complete official MIDI reference methods are tabulated below and evaluated on all 4 dev splits.*")
    lines.append("")
    lines.append("| Method | Tracked | Track Rate | All `mean_b` | Tracked `mean_b` | All `acc@0.1` | Mean RTF | Lost Pieces |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    valid_sorted = sorted(valid.items(), key=lambda kv: (-kv[1]["n_tracked"], kv[1]["all_mean_b"]))
    for m, v in valid_sorted:
        lost_s = ", ".join(f"`{x}`" for x in v["lost"]) if v["lost"] else "—"
        lines.append(
            f"| `{m}` | {v['n_tracked']}/{v['n_pieces']} | {100*v['tracked_rate']:.1f}% | "
            f"{fmt(v['all_mean_b'])} | {fmt(v['tr_mean_b'])} | {fmt(v['all_acc01'])} | {fmt(v['rtf'], 5)} | {lost_s} |"
        )
    lines.append("")

    # Section 2: Per-split tables on dev_A, dev_B, new_even (fixed), new_odd (fixed)
    lines.append("## 2. MIDI Dev Splits (Exact `eval_midi.py` + `verify_tracking.check_tracking(0.1)` Scoring)")
    lines.append("")
    lines.append("Commands:")
    lines.append("- `nice -n 10 .venv-bench/bin/python experiments/v6_fork/midi_dev_eval.py --methods dannenberg arzt dixon SL_OLTW SLT_OLTW pthmm`")
    lines.append("- `nice -n 10 .venv-bench/bin/python experiments/v6_fork/midi_dev_eval.py --methods OTM OPTM hmm outerhmm`")
    lines.append("Outputs: `experiments/v6_fork/midi_dev_runs/<method>.jsonl`.")
    lines.append("")

    split_labels = {
        "dev_A": f"`dev_A` (TUNE, nASAP, {split_counts['dev_A']} pcs)",
        "dev_B": f"`dev_B` (HELD-OUT, nASAP, {split_counts['dev_B']} pcs)",
        "new_even": f"`new_even` (TUNE, fixed clock, {split_counts['new_even']} pcs)",
        "new_odd": f"`new_odd` (HELD-OUT, fixed clock, {split_counts['new_odd']} pcs)",
    }

    for sp in SPLITS:
        lines.append(f"### 2.{SPLITS.index(sp)+1} {split_labels[sp]}")
        lines.append("")
        lines.append("| Method | Tracked | Track Rate | All `mean_b` | Tracked `mean_b` | All `acc@0.1` | Errors/Timeouts | Pooled RTF |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        sp_rows = []
        for m in METHODS:
            if m in dev and dev[m].get(sp):
                sp_rows.append((m, dev[m][sp]))
        sp_rows.sort(key=lambda kv: (-kv[1]["n_tracked"], kv[1]["all_mean_b"] if kv[1]["all_mean_b"] is not None else 999))
        for m, st in sp_rows:
            lines.append(
                f"| `{m}` | {st['n_tracked']}/{st['n_pieces']} | {100*st['tracked_rate']:.1f}% | "
                f"{fmt(st['all_mean_b'])} | {fmt(st['tr_mean_b'])} | {fmt(st['all_acc01'])} | {st['n_err']} | {fmt(st['rtf'], 5)} |"
            )
        lines.append("")

    # Section 3: Cross-split summary matrix (Tracked + mean_b)
    lines.append("## 3. Cross-Split Summary Matrix (Tracked / `all_mean_b` / `acc@0.1`)")
    lines.append("")
    lines.append("| Method | `valid` (20) | `dev_A` (146) | `dev_B` (122) | `new_even` fix (23) | `new_odd` fix (21) | **All Dev (312)** |")
    lines.append("|---|---|---|---|---|---|---|")
    # Rank by total tracked across all 312 dev pieces, then pooled dev_A+dev_B mean_b
    def dev_total(m):
        if m not in dev:
            return (0, 999.0, 0.0)
        tr = sum(dev[m][sp]["n_tracked"] for sp in SPLITS if dev[m].get(sp))
        jp = DEV_RUNS_DIR / f"{m}.jsonl"
        rows = [json.loads(l) for l in jp.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r["key"] in trusted_keys]
        s = summarize_dev(rows)
        return (tr, s["all_mean_b"] if s and s["all_mean_b"] is not None else 999.0, s["all_acc01"] if s and s["all_acc01"] is not None else 0.0, s)

    ranked = sorted(METHODS, key=lambda m: (-dev_total(m)[0], dev_total(m)[1]))
    for m in ranked:
        cells = []
        if m in valid:
            v = valid[m]
            cells.append(f"{v['n_tracked']}/{v['n_pieces']} / {fmt(v['all_mean_b'])} / {fmt(v['all_acc01'], 3)}")
        else:
            cells.append("—")
        for sp in SPLITS:
            st = dev.get(m, {}).get(sp)
            if st:
                cells.append(f"{st['n_tracked']}/{st['n_pieces']} / {fmt(st['all_mean_b'])} / {fmt(st['all_acc01'], 3)}")
            else:
                cells.append("—")
        tr_tot, mb_tot, a01_tot, st_tot = dev_total(m)
        if st_tot:
            cells.append(f"**{st_tot['n_tracked']}/{st_tot['n_pieces']}** ({100*st_tot['tracked_rate']:.1f}%) / {fmt(st_tot['all_mean_b'])} / {fmt(st_tot['all_acc01'], 3)}")
        else:
            cells.append("—")
        lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Section 4: Lost-piece lists per method and split
    lines.append("## 4. Lost-Piece Lists (per Method & Split)")
    lines.append("")
    for m in ranked:
        if m not in dev:
            continue
        lines.append(f"### `{m}`")
        for sp in SPLITS:
            st = dev[m].get(sp)
            if not st:
                continue
            lost = st["lost"]
            lines.append(f"- **`{sp}` ({len(lost)}/{st['n_pieces']} lost):** " + (", ".join(f"`{k}`" for k in lost) if lost else "none"))
            if st["errs"]:
                err_str = "; ".join(f"`{k}` ({s}: {e})" for k, s, e in st["errs"])
                lines.append(f"  - *Runtime errors/timeouts ({len(st['errs'])}):* {err_str}")
        lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
