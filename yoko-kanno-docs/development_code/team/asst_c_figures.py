"""Generate the 6 publication figures for the 6-page course paper (dev/valid only).

Outputs (PNG, 150 dpi, colour-blind safe Okabe-Ito palette, readable in a two-column paper):
  ../reports/figures/fig1_pipeline.png
  ../reports/figures/fig2_iterations.png
  ../reports/figures/fig3_per_dataset.png
  ../reports/figures/fig4_example_piece.png
  ../reports/figures/fig5_robustness.png
  ../reports/figures/fig6_error_decomposition.png

Strict hygiene:
  - Uses ONLY dev/valid files and official validation runs.
  - Sealed tests are NEVER loaded or scored.
  - Single worker, low memory, nice +10 friendly.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import numpy as np

TEAM_DIR = Path(__file__).resolve().parent
EXP_DIR = TEAM_DIR.parent
ROOT = EXP_DIR.parent
FIG_DIR = ROOT / "reports" / "figures"
VALID_RUNS = ROOT / "code" / "matchmaker_benchmark" / "results" / "runs" / "valid"

sys.path[:0] = [str(TEAM_DIR), str(EXP_DIR)]

# Okabe-Ito colour-blind safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
DARK = "#222222"
GRAY = "#555555"

DPI = 150


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
    })


def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 1: Pipeline diagram
# ---------------------------------------------------------------------------
def make_fig1_pipeline():
    fig, ax = plt.subplots(figsize=(8.0, 3.1))
    ax.set_xlim(0, 132)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color=DARK, lw=1.35, title_fs=7.4, body_fs=6.4):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.3",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h - 1.6, title,
            ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_color,
        )
        ax.text(
            x + w / 2, y + (h - 4.8) / 2, body,
            ha="center", va="center", fontsize=body_fs, color="#262626", linespacing=1.32,
        )

    def draw_arrow(x1, y1, x2, y2, label=None, label_dy=1.6, color=DARK):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=1.3, color=color, mutation_scale=1.0,
        )
        ax.add_patch(arr)
        if label:
            ax.text(
                (x1 + x2) / 2, (y1 + y2) / 2 + label_dy, label,
                ha="center", va="bottom", fontsize=6.5, color=GRAY, style="italic",
            )

    # Top title
    ax.text(
        66, 45.2,
        "Online Audio Score-Following Pipeline (yoko-kanno-audio v4, 50 Hz, RTF 0.088)",
        ha="center", va="top", fontsize=9.8, fontweight="bold", color=DARK,
    )

    # Main 5 horizontal stages (concise text with generous internal padding)
    y0, bh = 18.5, 21.0
    draw_box(
        1.0, y0, 18.8, bh,
        "1. Audio Stream",
        "44.1 kHz mono\n20 ms hop (882)\n4096-pt Hann FFT\n144 log bands",
        fc="#F3F6FA", ec=GRAY,
    )
    draw_box(
        24.2, y0, 23.8, bh,
        "2. NumPy Onset CNN",
        "piano_cnn.py\n(madmom weights)\n±5 frames (120 ms)\n→ 88 key onset probs",
        fc="#E6F2FA", ec=BLUE, title_color="#004C78",
    )
    draw_box(
        54.0, y0, 27.6, bh,
        "3. Score-Informed HMM",
        "si_online.py (vtrack2)\nCausal Viterbi on onsets\nBernoulli (p_hit=0.45)\nFrontier (−200/+400, −160)",
        fc="#FDF0E6", ec=VERMILION, title_color="#963D00",
    )
    draw_box(
        87.2, y0, 27.2, bh,
        "4. Next-Onset Reporter",
        "Report2Online (O(1))\n3 s + geom. tempo, metrical\nslowness (P ∈ {0.5..6}),\nhorizon (0.105 / 0.40 s)",
        fc="#E6F6F0", ec=GREEN, title_color="#00664B",
    )
    draw_box(
        118.8, y0, 12.2, bh,
        "5. Output",
        "Score\nposition\n(beats)\n@ 50 Hz",
        fc="#F5EDF2", ec=PURPLE, title_color="#7A3B5E",
    )

    # Main horizontal arrows
    ym = y0 + bh / 2
    draw_arrow(20.2, ym, 23.8, ym)
    draw_arrow(48.4, ym, 53.6, ym, label="a_t (88)", label_dy=1.4)
    draw_arrow(82.0, ym, 86.8, ym, label="k_t", label_dy=1.4)
    draw_arrow(114.8, ym, 118.4, ym)

    # Static Score (MusicXML) input box cleanly below stages 3 & 4 (with wide internal margin)
    draw_box(
        54.0, 1.4, 77.0, 10.6,
        "Static Unfolded Score Input (MusicXML → score_events)",
        "Unique onset beats on[0..M−1] & expected MIDI pitches per chord event\n(parsed once from MusicXML before live playback)",
        fc="#FFF9E6", ec=ORANGE, title_color="#8A5A00", lw=1.2, title_fs=7.4, body_fs=6.4,
    )
    # Arrows from Score up to SI-HMM and Reporter
    draw_arrow(67.8, 12.4, 67.8, 18.1, color="#8A5A00")
    ax.text(69.0, 15.2, "on, pitches", ha="left", va="center", fontsize=6.6, color="#8A5A00")
    draw_arrow(100.8, 12.4, 100.8, 18.1, color="#8A5A00")
    ax.text(102.0, 15.2, "onset grid on", ha="left", va="center", fontsize=6.6, color="#8A5A00")

    # Left bottom engineering note badge (compact, wide daylight before x=54.0)
    ax.text(
        1.4, 6.7,
        "• Strictly causal (verified)\n"
        "• Pure NumPy (no madmom)\n"
        "• Reporter: ~1 µs/frame",
        ha="left", va="center", fontsize=6.5, color=GRAY, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#D0D5DD", lw=0.85),
    )

    return save_fig(fig, "fig1_pipeline.png")


# ---------------------------------------------------------------------------
# Figure 2: Error per iteration (baseline 0.360 ... v4 0.0217) + held-out dev B
# ---------------------------------------------------------------------------
def make_fig2_iterations():
    m_arzt = json.load(open(VALID_RUNS / "arzt_tempo-audio" / "metrics.json"))
    m_v3 = json.load(open(VALID_RUNS / "yoko-kanno-audio-v3" / "metrics.json"))
    m_v4 = json.load(open(VALID_RUNS / "yoko-kanno-audio-v4" / "metrics.json"))

    arzt_val = m_arzt["summary_all"]["mean_b"]   # 0.3598
    v3_val = m_v3["summary_all"]["mean_b"]       # 0.0220
    v4_val = m_v4["summary_all"]["mean_b"]       # 0.0217

    labels = [
        "Baseline\narzt_tempo",
        "Start\nDP+lin.",
        "+Next-on.\nreport",
        "+Arbiter\n& cap",
        "+Alpha-\nbeta",
        "SI-HMM\n(146 ms)",
        "Live v0\n(120 ms)",
        "v1\nre-tuned",
        "v2\nasst_b",
        "v3\nReport2",
        "v4\nvtrack2",
    ]
    x = np.arange(len(labels))

    val_y = np.array([
        arzt_val,   # 0.3598
        0.117,      # RESULTS.md Update 22:55
        0.073,      # RESULTS.md Update 22:55
        0.064,      # RESULTS.md Update 22:55
        0.062,      # RESULTS.md Update 22:55
        0.034,      # RESULTS.md Update 22:55
        0.0451,     # RESULTS.md Update 23:15
        0.0284,     # RESULTS.md Update 23:30
        0.0234,     # RESULTS.md Update 01:20
        v3_val,     # 0.0220
        v4_val,     # 0.0217
    ])

    devb_pre_x = np.array([1, 2, 3, 4, 5, 7, 8])
    devb_pre_y = np.array([0.263, 0.229, 0.219, 0.216, 0.164, 0.1502, 0.1458])

    devb_post_x = np.array([8, 9, 10])
    devb_post_y = np.array([0.0336, 0.0302, 0.0295])

    fig, ax = plt.subplots(figsize=(7.5, 3.85))

    # Shaded post-label-fix zone for dev B
    ax.axvspan(7.62, 10.48, color="#FFF6DA", alpha=0.55, zorder=0)
    ax.axvline(7.62, color=ORANGE, linestyle=":", linewidth=1.0, zorder=1)
    ax.text(
        9.05, 0.375, "Dev B after GT clock fix\n(23 shifted pcs; valid unaffected)",
        ha="center", va="top", fontsize=7.1, color="#7A4F00",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFDF5", edgecolor="#E6C27A", lw=0.7),
    )

    # Leaderboard #43 reference line
    ax.axhline(0.101, color=GREEN, linestyle="--", linewidth=1.15, zorder=1)
    ax.text(
        2.35, 0.105, "Reported leaderboard #43 (0.101)",
        color="#00664B", fontsize=7.6, fontweight="bold", va="bottom",
    )

    # Series
    ax.plot(
        x, val_y, color=BLUE, marker="o", markersize=5.4, linewidth=2.0,
        label="Validation (20 pcs, official/harness)", zorder=4,
    )
    ax.plot(
        devb_pre_x, devb_pre_y, color=VERMILION, marker="s", markersize=5.0,
        markerfacecolor="white", markeredgewidth=1.4, linestyle="--", linewidth=1.65,
        label="Held-out dev B (122 pcs, pre-GT-fix)", zorder=3,
    )
    ax.plot(
        devb_post_x, devb_post_y, color=VERMILION, marker="s", markersize=5.4,
        linestyle="-", linewidth=2.0,
        label="Held-out dev B (122 pcs, GT clock fixed)", zorder=4,
    )

    # Vertical measurement-fix drop arrow at x=8 (stops cleanly above 0.0336 marker)
    ax.annotate(
        "", xy=(8.0, 0.0385), xytext=(8.0, 0.133),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28",
                        color=VERMILION, linestyle=":", lw=1.25),
        zorder=3,
    )
    ax.text(
        7.82, 0.074, "GT clock fix\n(measurement,\nnot method)",
        ha="right", va="center", fontsize=6.9, color="#963D00", style="italic",
    )

    # Direct value labels for Validation (zero collisions)
    val_offsets = {
        0: (0.16, 2, "left"),
        1: (0.08, 7, "left"),
        2: (0.0, -13, "center"),
        3: (0.0, -13, "center"),
        4: (0.0, -13, "center"),
        5: (0.0, 10, "center"),     # moved ABOVE dot so it never touches legend
        6: (0.0, 8, "center"),
        7: (0.0, -13, "center"),
        8: (0.0, -14, "center"),
        9: (0.0, -14, "center"),
        10: (0.06, -14, "center"),
    }
    for i, yv in enumerate(val_y):
        dx, dy, ha = val_offsets[i]
        fmt = f"{yv:.4f}" if i >= 6 else f"{yv:.3f}"
        ax.annotate(
            fmt, (x[i] + dx, yv), xytext=(0, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=7.1, color="#004C78",
            fontweight="bold" if i in (0, 10) else "normal",
        )

    # Direct value labels for Dev B (pre-fix)
    for xi, yi in zip(devb_pre_x, devb_pre_y):
        ax.annotate(
            f"{yi:.3f}", (xi, yi), xytext=(0, 7), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.0, color="#963D00",
        )

    # Direct value labels for Dev B (post-fix): put 0.0336 cleanly to the left of x=8 dot
    post_offsets = {8: (-8, -2, "right"), 9: (0, 8, "center"), 10: (0, 8, "center")}
    for xi, yi in zip(devb_post_x, devb_post_y):
        dx_pt, dy_pt, ha = post_offsets[xi]
        ax.annotate(
            f"{yi:.4f}", (xi, yi), xytext=(dx_pt, dy_pt), textcoords="offset points",
            ha=ha, va="bottom" if xi != 8 else "center", fontsize=7.1, color="#963D00",
            fontweight="bold" if xi == 10 else "normal",
        )

    ax.set_yscale("log")
    ax.set_ylim(0.0145, 0.46)
    ax.set_xlim(-0.5, 10.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.3)
    ax.set_ylabel("Pooled mean beat error (log scale, lower is better)")
    ax.set_title("Error per Iteration: Validation (0.360 → 0.0217, 16.6×) & Held-Out Dev B")
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.5, color="#DCDFE4")
    ax.grid(True, which="minor", axis="y", linestyle=":", linewidth=0.35, color="#ECEEF2")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=7.4, borderpad=0.4, handlelength=2.1)

    return save_fig(fig, "fig2_iterations.png")


# ---------------------------------------------------------------------------
# Figure 3: Per-dataset bars for v4 vs course baseline arzt_tempo
# ---------------------------------------------------------------------------
def make_fig3_per_dataset():
    m_arzt = json.load(open(VALID_RUNS / "arzt_tempo-audio" / "metrics.json"))
    m_v4 = json.load(open(VALID_RUNS / "yoko-kanno-audio-v4" / "metrics.json"))

    groups = [
        ("ASAP\n(n=10)", m_arzt["datasets"]["asap"], m_v4["datasets"]["asap"]),
        ("Batik\n(n=6)", m_arzt["datasets"]["batik"], m_v4["datasets"]["batik"]),
        ("Vienna\n(n=4)", m_arzt["datasets"]["vienna"], m_v4["datasets"]["vienna"]),
        ("Pooled\n(n=20)", m_arzt, m_v4),
    ]

    x = np.arange(len(groups))
    w = 0.36

    arzt_err = [g[1]["summary_all"]["mean_b"] for g in groups]
    v4_err = [g[2]["summary_all"]["mean_b"] for g in groups]
    arzt_acc = [100.0 * g[1]["summary_all"]["accuracy_0.1b"] for g in groups]
    v4_acc = [100.0 * g[2]["summary_all"]["accuracy_0.1b"] for g in groups]
    arzt_trk = [f"{g[1]['n_tracked']}/{g[1]['n_pieces']}" for g in groups]
    v4_trk = [f"{g[2]['n_tracked']}/{g[2]['n_pieces']}" for g in groups]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"wspace": 0.28})

    # Panel (a): Mean beat error (log scale)
    b1 = ax1.bar(
        x - w / 2 - 0.015, arzt_err, width=w, color=VERMILION, edgecolor="#7A3200",
        linewidth=0.7, hatch="///", alpha=0.90, label="Course baseline (arzt_tempo)",
    )
    b2 = ax1.bar(
        x + w / 2 + 0.015, v4_err, width=w, color=BLUE, edgecolor="#004C78",
        linewidth=0.7, alpha=0.95, label="Ours (yoko-kanno-audio v4)",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.004, 3.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax1.set_ylabel("Mean beat error (log scale, lower is better)")
    ax1.set_title("(a) Mean Beat Error by Dataset (Valid)", pad=8)
    ax1.grid(True, which="major", axis="y", linestyle="-", linewidth=0.5, color="#DCDFE4")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for rect, val, trk in zip(b1, arzt_err, arzt_trk):
        ax1.text(
            rect.get_x() + rect.get_width() / 2 - 0.02, val * 1.15,
            f"{val:.3f}\n({trk})", ha="center", va="bottom",
            fontsize=6.8, color="#7A3200", linespacing=1.08,
        )
    for rect, val, trk in zip(b2, v4_err, v4_trk):
        ax1.text(
            rect.get_x() + rect.get_width() / 2 + 0.04, val * 1.17,
            f"{val:.4f}\n({trk})", ha="center", va="bottom",
            fontsize=6.8, color="#004C78", fontweight="bold", linespacing=1.08,
        )

    # Panel (b): Accuracy @ 0.1 beat (%)
    b3 = ax2.bar(
        x - w / 2 - 0.015, arzt_acc, width=w, color=VERMILION, edgecolor="#7A3200",
        linewidth=0.7, hatch="///", alpha=0.90, label="Course baseline (arzt_tempo)",
    )
    b4 = ax2.bar(
        x + w / 2 + 0.015, v4_acc, width=w, color=BLUE, edgecolor="#004C78",
        linewidth=0.7, alpha=0.95, label="Ours (yoko-kanno-audio v4)",
    )
    ax2.set_ylim(0, 114)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax2.set_ylabel("Accuracy within 0.1 beat (%)")
    ax2.set_title("(b) Accuracy @ 0.1 Beat (Valid)", pad=8)
    ax2.grid(True, which="major", axis="y", linestyle="-", linewidth=0.5, color="#DCDFE4")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for rect, val in zip(b3, arzt_acc):
        ax2.text(
            rect.get_x() + rect.get_width() / 2 - 0.02, val + 2.0,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#7A3200",
        )
    for rect, val in zip(b4, v4_acc):
        ax2.text(
            rect.get_x() + rect.get_width() / 2 + 0.03, val + 2.0,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#004C78",
            fontweight="bold",
        )

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", ncol=2,
        bbox_to_anchor=(0.5, 1.04), frameon=True, fontsize=8.2,
    )
    fig.subplots_adjust(top=0.82, bottom=0.14)
    return save_fig(fig, "fig3_per_dataset.png")


# ---------------------------------------------------------------------------
# Figure 4: Example piece (score position over time, GT vs v4) — dev fold B
# ---------------------------------------------------------------------------
def make_fig4_example_piece():
    from dev import dev_sets
    import asst_c2_final as N
    import asst_c_vtrack2 as V
    import asst_c_online as NO

    _, fb, _, _ = dev_sets()
    split = json.loads((ROOT / "external_data/_runs/split.json").read_text())
    test_keys = {t.replace("/", "__") for t in split["test"]}
    fix = json.loads((TEAM_DIR / "label_offsets.json").read_text())

    key = "asap__Etudes_op_25_10__Guo02M"
    assert key in fb, f"{key} must be in dev fold B"
    assert key not in test_keys, f"{key} must NOT be in sealed test"
    assert not fix.get(key), f"{key} should have zero GT clock offset"

    c = fb[key]
    act, _ = N.load_onset_activations("ext", key, c)
    on, P, O = N.load_score_events(key)
    ks = V.track(act, on, P, O)

    rep = NO.Report2Online(on)
    ts = np.empty(len(ks) + 1, np.float64)
    bs = np.empty(len(ks) + 1, np.float64)
    ts[0], bs[0] = 0.0, float(on[0])
    for f, ki in enumerate(ks):
        rep.push(int(ki))
        ts[f + 1] = f / 50.0 + 0.12
        bs[f + 1] = rep.position()

    gt_t = c["gt_t"]
    gt_b = c["gt_b"]
    idx = np.clip(np.searchsorted(ts, gt_t, side="right") - 1, 0, len(bs) - 1)
    signed_err = bs[idx] - gt_b
    abs_err = np.abs(signed_err)
    mean_b = float(abs_err.mean())
    med_b = float(np.median(abs_err))
    acc01 = float((abs_err <= 0.1).mean())
    acc05 = float((abs_err <= 0.5).mean())

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(7.1, 4.2), sharex=True,
        gridspec_kw={"height_ratios": [3.05, 1.05], "hspace": 0.08},
    )

    # Section tempo bands
    ax_top.axvspan(0, 45, color="#EBF4FA", alpha=0.55, zorder=0)
    ax_top.axvspan(45, 205, color="#FFF8E8", alpha=0.55, zorder=0)
    ax_top.axvspan(205, 245, color="#EBF4FA", alpha=0.55, zorder=0)
    ax_top.text(22.5, 392, "Allegro\n(~2.4 b/s)", ha="center", va="top", fontsize=7.4, color="#004C78")
    ax_top.text(122, 392, "Lento (rubato, 1.0–1.5 b/s)", ha="center", va="top", fontsize=7.6, color="#7A4F00")
    # Put Tempo I cleanly below the rising curve in open whitespace
    ax_top.text(227, 295, "Tempo I\n(~2.5 b/s)", ha="center", va="top", fontsize=7.4, color="#004C78")

    ax_top.plot(gt_t, gt_b, color=DARK, linewidth=2.4, label="Ground truth (n=963 events)", zorder=2)
    ax_top.step(
        ts, bs, where="post", color=VERMILION, linewidth=1.35, linestyle="--",
        label="v4 online output (50 Hz, 120 ms clock)", zorder=3,
    )
    ax_top.set_ylabel("Score position (beats)")
    ax_top.set_ylim(-10, 418)
    ax_top.set_xlim(0, 245)
    ax_top.set_title(
        f"Example Piece (Held-Out Dev Fold B): Chopin Étude Op. 25 No. 10 (Guo02M)\n"
        f"v4: mean_b = {mean_b:.4f}, median = {med_b:.4f}, acc@0.1 = {100*acc01:.1f}%, acc@0.5 = {100*acc05:.1f}%",
        fontsize=9.2,
    )
    ax_top.grid(True, linestyle=":", linewidth=0.45, color="#CCCCCC")
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(loc="upper left", bbox_to_anchor=(0.01, 0.81), fontsize=7.8)

    # Zoom inset placed lower-right cleanly below main curve (no collision with curve)
    ax_ins = inset_axes(
        ax_top, width="37%", height="40%", loc="lower right",
        bbox_to_anchor=(-0.015, 0.05, 1.0, 1.0), bbox_transform=ax_top.transAxes,
    )
    m_gt = (gt_t >= 37.5) & (gt_t <= 56.5)
    m_tr = (ts >= 37.5) & (ts <= 56.5)
    ax_ins.plot(gt_t[m_gt], gt_b[m_gt], color=DARK, marker="o", markersize=2.5, linewidth=1.25)
    ax_ins.step(ts[m_tr], bs[m_tr], where="post", color=VERMILION, linewidth=1.25, alpha=0.92)
    ax_ins.set_xlim(38.0, 56.0)
    ax_ins.set_ylim(88.0, 123.0)
    ax_ins.set_title("Zoom: Allegro → Lento (38–56 s)", fontsize=7.2, fontweight="bold", pad=2.5)
    ax_ins.tick_params(labelsize=6.7)
    ax_ins.grid(True, linestyle=":", linewidth=0.4, color="#CCCCCC")
    ax_ins.set_facecolor("white")
    mark_inset(ax_top, ax_ins, loc1=2, loc2=3, fc="none", ec=GRAY, lw=0.7, ls=":")

    # Bottom panel: Signed beat error
    ax_bot.axhspan(-0.1, 0.1, color=GREEN, alpha=0.16, label="±0.1 beat band")
    ax_bot.axhline(0.0, color=GRAY, linewidth=0.7, linestyle="-")
    ax_bot.vlines(gt_t, 0, signed_err, color=BLUE, linewidth=0.65, alpha=0.75)
    ax_bot.scatter(gt_t, signed_err, s=5, color=BLUE, alpha=0.85, zorder=3)
    ax_bot.set_ylim(-1.25, 2.25)
    ax_bot.set_yticks([-1.0, 0.0, 1.0, 2.0])
    ax_bot.set_ylabel("v4 − GT\n(beats)")
    ax_bot.set_xlabel("Performance time (s)")
    ax_bot.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#CCCCCC")
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(loc="upper right", fontsize=7.4)

    meta = {
        "piece_key": key,
        "split": "dev fold B (held-out, unshifted)",
        "n_gt": int(len(gt_t)),
        "duration_s": round(float(gt_t[-1] - gt_t[0]), 1),
        "beats": round(float(gt_b[-1] - gt_b[0]), 1),
        "mean_b": round(mean_b, 4),
        "median_b": round(med_b, 4),
        "acc01": round(acc01, 4),
        "acc05": round(acc05, 4),
        "max_abs_err": round(float(abs_err.max()), 3),
    }
    return save_fig(fig, "fig4_example_piece.png"), meta


# ---------------------------------------------------------------------------
# Figure 5: Robustness bars (noise SNR, pause, skip, tempo) from asst_c_robust
# ---------------------------------------------------------------------------
def make_fig5_robustness():
    rob = json.loads((TEAM_DIR / "asst_c_robust_results.json").read_text())
    s = rob["part2_audio_stress_devB"]["summary"]

    rows = [
        ("clean",        "Clean baseline",             BLUE),
        ("pause_3s",     "Pause: 3 s silence",         GREEN),
        ("stretch_0.9x", "Tempo: 0.9× (pitch-pres.)",  SKY),
        ("stretch_1.1x", "Tempo: 1.1× (pitch-pres.)",  SKY),
        ("skip_2s",      "Skip: 2 s mid-piece cut",    PURPLE),
        ("snr30",        "Noise: +30 dB SNR",          ORANGE),
        ("snr20",        "Noise: +20 dB SNR",          ORANGE),
        ("snr10",        "Noise: +10 dB SNR",          VERMILION),
    ]

    labels = [r[1] for r in rows]
    means = [s[r[0]]["mean_b"] for r in rows]
    acc01s = [100.0 * s[r[0]]["acc01"] for r in rows]
    trks = [f"{s[r[0]]['n_tracked']}/{s[r[0]]['n_pieces']}" for r in rows]
    colors = [r[2] for r in rows]

    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.0, 4.15))

    bars = ax.barh(
        y, means, height=0.62, color=colors, edgecolor="#333333",
        linewidth=0.7, alpha=0.92,
    )
    bars[-1].set_hatch("//")

    # Subtle group dividers
    for gy in (0.5, 1.5, 3.5, 4.5):
        ax.axhline(gy, color="#E2E5EA", linewidth=0.65, linestyle="-", zorder=0)

    clean_val = s["clean"]["mean_b"]
    ax.axvline(clean_val, color=BLUE, linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)

    for i, (bar, mv, av, tk) in enumerate(zip(bars, means, acc01s, trks)):
        txt = f" {mv:.4f} b  ({av:.1f}% @0.1, {tk} trk)"
        ax.text(
            mv + 0.004, bar.get_y() + bar.get_height() / 2,
            txt, va="center", ha="left", fontsize=7.6,
            fontweight="bold" if rows[i][0] in ("clean", "snr10") else "normal",
            color="#7A3200" if rows[i][0] == "snr10" else DARK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.42)
    ax.set_xlabel("Pooled mean absolute beat error (beats, lower is better)")
    ax.set_title("Audio Robustness Stress Test (20 Stratified Dev Fold B Pieces, Frozen v3 + NumPy CNN)")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Full-width note strip cleanly BELOW the x-axis (zero overlap with any bar/label)
    r09 = s["resample_0.9x"]["mean_b"]
    r11 = s["resample_1.1x"]["mean_b"]
    snr10_trk = s["snr10"]["mean_b_tracked"]
    note = (
        f"Off-scale pitch-shift check: literal resampling 0.9× / 1.1× (−1.82 / +1.65 st) fails 0/20 tracked ({r09:.1f} / {r11:.1f} b),\n"
        f"whereas pitch-preserving ±10% tempo stays 20/20 tracked.  +10 dB SNR tracked-only mean: {snr10_trk:.4f} b (3 pp losses); 2 s skip median re-lock: 1.33 s."
    )
    fig.subplots_adjust(bottom=0.23)
    fig.text(
        0.5, 0.025, note, ha="center", va="bottom", fontsize=6.9, color="#333333",
        linespacing=1.38,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF8EE", edgecolor=VERMILION, lw=0.85),
    )

    return save_fig(fig, "fig5_robustness.png")


# ---------------------------------------------------------------------------
# Figure 6: Error decomposition — real tracker vs perfect tracker (ceiling.py)
# ---------------------------------------------------------------------------
def make_fig6_error_decomposition():
    # Panel (a): Exact team/ceiling.py numbers from team/RESULTS.md Update 02:25
    splits_a = ["Valid\n(n=20)", "Dev B\n(n=122)", "Dev A\n(n=146)", "New Dev\n(n=86)"]
    real_a = [0.0229, 0.0336, 0.0623, 0.1511]
    perf_a = [0.0244, 0.0355, 0.0515, 0.1197]

    # Panel (b): Final v4 (vtrack2 + report2) vs report2 perfect-tracker GRID floor
    splits_b = ["Dev B\n(HO, 122)", "Dev A\n(Tune, 146)", "New Odd\n(HO, 32)", "New Even\n(Tune, 54)"]
    real_b = [0.0295, 0.0535, 0.0903, 0.2057]
    perf_b = [0.0289, 0.0462, 0.0986, 0.1388]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), gridspec_kw={"wspace": 0.27})
    w = 0.37

    def plot_panel(ax, splits, real_v, perf_v, ylim, title, gap_dy, near_thr=0.002):
        x = np.arange(len(splits))
        b1 = ax.bar(
            x - w / 2 - 0.015, real_v, width=w, color=BLUE, edgecolor="#004C78",
            linewidth=0.7,
        )
        b2 = ax.bar(
            x + w / 2 + 0.015, perf_v, width=w, color=GREEN, edgecolor="#00664B",
            linewidth=0.7, hatch="///", alpha=0.88,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(splits, fontsize=7.9)
        ax.set_ylim(0, ylim)
        ax.set_title(title, fontsize=9.4, pad=8)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CCCCCC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for i, (r1, r2, rv, pv) in enumerate(zip(b1, b2, real_v, perf_v)):
            ax.text(
                r1.get_x() + r1.get_width() * 0.45, rv + ylim * 0.014, f"{rv:.4f}",
                ha="center", va="bottom", fontsize=6.5, color="#004C78", fontweight="bold",
            )
            extra_y = ylim * 0.048 if abs(rv - pv) < ylim * 0.055 else 0.0
            ax.text(
                r2.get_x() + r2.get_width() * 0.58, pv + ylim * 0.014 + extra_y, f"{pv:.4f}",
                ha="center", va="bottom", fontsize=6.5, color="#00664B",
            )
            gap = rv - pv
            top = max(rv + ylim * 0.014, pv + ylim * 0.014 + extra_y) + gap_dy
            if gap > near_thr:
                pct = 100.0 * gap / rv
                ax.text(
                    x[i] - 0.04, top, f"+{gap:.4f}\n({pct:.0f}% trk)",
                    ha="center", va="bottom", fontsize=6.5, color=VERMILION, fontweight="bold",
                )
            elif gap > 0:
                ax.text(
                    x[i], top, f"+{gap:.4f}\n(near floor)",
                    ha="center", va="bottom", fontsize=6.5, color=GRAY,
                )
            else:
                ax.text(
                    x[i], top, "at floor*",
                    ha="center", va="bottom", fontsize=6.6, color=GRAY, style="italic",
                )

    plot_panel(ax1, splits_a, real_a, perf_a, 0.195, "(a) Baseline (team/ceiling.py, v2)", gap_dy=0.013)
    ax1.set_ylabel("Pooled mean beat error (beats)")
    plot_panel(ax2, splits_b, real_b, perf_b, 0.268, "(b) Final v4 vs. report2 Floor", gap_dy=0.020)

    handles = [
        mpatches.Patch(facecolor=BLUE, edgecolor="#004C78", label="Real tracker (v2 in (a); v4 in (b))"),
        mpatches.Patch(facecolor=GREEN, edgecolor="#00664B", hatch="///", alpha=0.88,
                       label="Perfect tracker (best reporter grid)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=2,
        bbox_to_anchor=(0.5, 1.03), frameon=True, fontsize=8.0,
    )
    fig.subplots_adjust(top=0.82, bottom=0.18)
    fig.text(
        0.5, 0.015,
        "*Real tracker can slightly edge perfect_ks because CNN rising edges trigger ~32 ms before GT while perfect_ks rounds up to the next 20 ms frame (~40 ms net advantage).",
        ha="center", va="bottom", fontsize=6.7, color=GRAY, style="italic",
    )

    return save_fig(fig, "fig6_error_decomposition.png")


def main():
    setup_style()
    outputs = {}
    outputs["fig1_pipeline.png"] = str(make_fig1_pipeline())
    outputs["fig2_iterations.png"] = str(make_fig2_iterations())
    outputs["fig3_per_dataset.png"] = str(make_fig3_per_dataset())
    p4, meta4 = make_fig4_example_piece()
    outputs["fig4_example_piece.png"] = str(p4)
    outputs["fig5_robustness.png"] = str(make_fig5_robustness())
    outputs["fig6_error_decomposition.png"] = str(make_fig6_error_decomposition())

    print("=== Generated 6 figures ===")
    for name, path in outputs.items():
        sz = os.path.getsize(path)
        print(f"  {name:30s} {sz:8d} bytes  -> {path}")
    print("Figure 4 piece metadata:", json.dumps(meta4, indent=2))


if __name__ == "__main__":
    main()
