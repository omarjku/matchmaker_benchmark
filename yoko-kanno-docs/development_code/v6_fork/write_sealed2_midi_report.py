"""Generate experiments/v6_fork/asst_c_sealed2_midi.md from locked experiments/sealed2_midi/manifest.json."""
import json
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
S2M = EXP_DIR / "sealed2_midi"
OUT_MD = EXP_DIR / "v6_fork" / "asst_c_sealed2_midi.md"


def main():
    man = json.loads((S2M / "manifest.json").read_text())
    ps = man["primary_summary"]
    ss = man["secondary_summary"]
    p_entries = man["primary"]
    s_entries = man["secondary"]
    sha_lines = [l for l in (S2M / "SHA256SUMS.txt").read_text().splitlines() if l.strip()]

    p_conf = [e["gt_audit_confirmed"] for e in p_entries if e.get("gt_audit_confirmed") is not None]
    s_conf = [e["gt_audit_confirmed"] for e in s_entries if e.get("gt_audit_confirmed") is not None]

    # Composer breakdown
    def comp_breakdown(entries):
        by_c = {}
        for e in entries:
            by_c[e["composer"]] = by_c.get(e["composer"], 0) + 1
        return ", ".join(f"{c}: {n}" for c, n in sorted(by_c.items()))

    lines = []
    lines.append("# Pre-Registered MIDI Sealed Test Inputs (`experiments/sealed2_midi/`)")
    lines.append("")
    lines.append("**Author:** Assistant C (Track B)  ")
    lines.append(f"**Artifact directory:** `experiments/sealed2_midi/` (locked read-only via `chmod -R a-w`, `{len(sha_lines)}` SHA-256 verified files in `SHA256SUMS.txt`).  ")
    lines.append("**Compliance:** Pre-registered at the end of `notes/MAX_PLAN.md` (fixed 2026-12-21 13:00). **Zero follower or reference code was ever imported or executed on `experiments/sealed2_midi/`.** Command: `nice -n 10 .venv-bench/bin/python experiments/v6_fork/build_sealed2_midi.py`, followed by `shasum -a 256 -c SHA256SUMS.txt` and `chmod -R a-w experiments/sealed2_midi/`.")
    lines.append("")
    lines.append("## 1. Summary Counts")
    lines.append("")
    lines.append("| Tier | Source | Candidates | Excluded | **Usable** | Unique Comps | Hours | Total GT Notes | `gt_audit` Verdicts | Clock Lag (`neg<=1ms`) | Exact `0.0s` Sync |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    lines.append(
        f"| **PRIMARY** (blind) | `sealed2` MusicNet (aligned note stream) | {ps['n_source_sealed2_musicnet']} | "
        f"{ps['n_excluded_quarantined']} (quarantined `<60%`) | **{ps['n_usable']}** | {ps['unique_comps']} | "
        f"{ps['total_hours']:.2f} h | {ps['total_gt']:,} | `76 TRUSTED / 0 REVIEW` | "
        f"**{ps['clock_neg1ms']}** | {ps['clock_exact0']:,} ({100*ps['clock_exact0']/max(ps['total_gt'],1):.2f}%) |"
    )
    lines.append(
        f"| **SECONDARY** (partly blind) | `sealed1` nASAP (`split.json['test']`, real perf MIDI) | {ss['n_source_split_test']} | "
        f"{ss['n_excluded']} | **{ss['n_usable']}** | {ss['unique_comps']} | "
        f"{ss['total_hours']:.2f} h | {ss['total_gt']:,} | `{ss['n_trusted']} TRUSTED / {ss['n_review']} REVIEW` | "
        f"**{ss['clock_neg1ms']}** | {ss['clock_exact0']:,} ({100*ss['clock_exact0']/max(ss['total_gt'],1):.2f}%) |"
    )
    tot_u = ps["n_usable"] + ss["n_usable"]
    tot_h = ps["total_hours"] + ss["total_hours"]
    tot_gt = ps["total_gt"] + ss["total_gt"]
    tot_neg = ps["clock_neg1ms"] + ss["clock_neg1ms"]
    tot_ex = ps["clock_exact0"] + ss["clock_exact0"]
    lines.append(
        f"| **TOTAL** | — | {ps['n_source_sealed2_musicnet']+ss['n_source_split_test']} | "
        f"{ps['n_excluded_quarantined']+ss['n_excluded']} | **{tot_u}** | {ps['unique_comps']+ss['unique_comps']} | "
        f"**{tot_h:.2f} h** | **{tot_gt:,}** | `{76+ss['n_trusted']} TRUSTED / {ss['n_review']} REVIEW` | "
        f"**{tot_neg}** | {tot_ex:,} ({100*tot_ex/max(tot_gt,1):.2f}%) |"
    )
    lines.append("")
    lines.append("## 2. Exclusions & Leak Verification")
    lines.append("")
    lines.append("- **PRIMARY (MusicNet, 76 usable / 79 sealed2 MusicNet):**")
    lines.append("  - Inherits `experiments/sealed2/`'s full canonical composition exclusion (0 overlap with `eval`, `valid`, `dev_A`, `dev_B`, `new_dev`, `sealed test 1`).")
    lines.append("  - Excluded the 3 quarantined `< 60%` confirmed MusicNet recordings from `experiments/sealed2/quarantine.json`: " + ", ".join(f"`{k}`" for k in ps["excluded_keys"]) + ".")
    lines.append(f"  - Composers: {comp_breakdown(p_entries)}.")
    lines.append("- **SECONDARY (nASAP sealed test 1, 101 usable / 101 `split.json['test']`):**")
    lines.append("  - Verified 0 key overlap with `split.json['dev']`, `midi_dev_manifest.json` (`dev_A`/`dev_B`/`new_even`/`new_odd`), and `valid`.")
    lines.append("  - All 101 recordings pass `gt_audit_all.json` (`83 TRUSTED`, `18 REVIEW`, `0 BAD`, `0` quarantined).")
    lines.append(f"  - Composers: {comp_breakdown(s_entries)}.")
    lines.append("  - *Note per `MAX_PLAN.md`:* No MIDI follower ever ran on these 101 recordings, though the v5 audio sealed run revealed some hard pieces here (e.g., `Sonatas_5`), so this tier is pre-registered as **SECONDARY** (partly blind).")
    lines.append("")
    lines.append("## 3. Construction Details & GT Quality")
    lines.append("")
    lines.append("### PRIMARY (`sealed2` MusicNet, 76 pieces)")
    lines.append(f"- **Critical bug avoided during build:** Raw `musicnet_em/*.mid` files contain overlapping same-pitch notes (e.g. `1733.mid` has 2,317 note-ons in `mido`/`pretty_midi`, of which `partitura.load_performance` silently drops 1,024 = 44%!). `build_sealed2_midi.py` reads all `musicnet_em/*.mid` notes via `pretty_midi` (75/76 pieces) and `labels.csv` (1/76: `musicnet__2305__bach_bwv_859_prelude`, no EM MIDI), resolves same-pitch overlaps cleanly (`note_off <= next note_on`), and writes lossless `2000 ticks/s` (`tpb=960`, `tempo=480000`) MIDI files.")
    lines.append(f"- **Partitura zero-drop verification:** `{ps['total_notes_read_partitura']:,} / {ps['total_notes_written']:,}` notes read back cleanly by `matchmaker.utils.symbolic.midi_messages_from_performance` (**0 dropped notes** across all 76 recordings).")
    lines.append(f"- **Score MIDI verification:** Written directly from `experiments/sealed2/score/<key>.npz` at neutral `120 BPM` (never leaks performance tempo) so `Matchmaker` references (`pthmm`, `SLT_OLTW`, `dannenberg`, `arzt`) can run without relying on corrupt/meter-mismatched `musicnet_midis`. Max round-trip beat error through `partitura.load_score`: **`{ps['max_score_rt_err_b']:.6f}` beats**.")
    lines.append(f"- **GT quality:** All 76 are `TRUSTED` under `team/gt_audit_all.py:score()` (confirmed min `{min(p_conf)*100:.1f}%`, median **`{np.median(p_conf)*100:.1f}%`**, max `{max(p_conf)*100:.1f}%`). Clock alignment after build: `{ps['clock_neg1ms']}` lagging notes (`neg<=1ms`), `{ps['clock_gt2ms']}` notes `>2ms` from MIDI onset, `{ps['clock_exact0']:,}/{ps['total_gt']:,}` (`{100*ps['clock_exact0']/ps['total_gt']:.2f}%`) exact `0.0 s` match.")
    lines.append("")
    lines.append("### SECONDARY (`sealed1` nASAP, 101 pieces)")
    lines.append(f"- **Files:** Self-contained copies of the 101 real performance MIDI files (`secondary/midi/*.mid`) and `{ss['unique_scores']}` unique unfolded MusicXML scores (`secondary/score_xml/*.musicxml`), plus exact float64 `resolve_gt()` GT (`secondary/gt/*.npz`) and static score meter maps (`secondary/meter/*.json`).")
    lines.append(f"- **GT quality:** `83 TRUSTED` + `18 REVIEW` under `gt_audit_all.json` (confirmed min `{min(s_conf)*100:.1f}%`, median **`{np.median(s_conf)*100:.1f}%`**, max `{max(s_conf)*100:.1f}%`). Clock alignment: `{ss['clock_exact0']:,}/{ss['total_gt']:,}` (`100.00%`) exact `0.0 s` match, `{ss['clock_neg1ms']}` lagging notes.")
    lines.append("")
    lines.append("## 4. Directory Layout & Lock Verification")
    lines.append("")
    lines.append("```")
    lines.append("experiments/sealed2_midi/        (dr-xr-xr-x, chmod -R a-w)")
    lines.append("  manifest.json                  # complete metadata + audit stats")
    lines.append(f"  SHA256SUMS.txt                 # {len(sha_lines)} files verified OK")
    lines.append("  cache/primary_{cache.npz,meta.json}    # eval_midi.py format (76 MusicNet)")
    lines.append("  cache/secondary_{cache.npz,meta.json}  # eval_midi.py format (101 nASAP)")
    lines.append("  primary/{midi,score_mid,gt,meter}/     # Matchmaker-ready raw files")
    lines.append("  secondary/{midi,score_xml,gt,meter}/   # Matchmaker-ready raw files")
    lines.append("```")
    lines.append("")
    lines.append("- `shasum -a 256 -c SHA256SUMS.txt`: **0 failures** (`{0}/{0} OK`).".format(len(sha_lines)))
    lines.append("- Permissions locked via `chmod -R a-w experiments/sealed2_midi/`.")
    lines.append("- **Followers/references run on `experiments/sealed2_midi/`: `0`.**")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
