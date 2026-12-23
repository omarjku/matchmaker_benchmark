"""Verification & benchmark suite for ``team/asst_c_online.py`` (Report2Online).

Checks exact equivalence against ``asst_c_predict.report2`` on:
1. 10 diverse dev pieces (from ``dev_sets()`` — strictly no sealed test pieces),
   run through the real tracker ``asst_b2_tracker.track``, comparing EVERY 50 Hz
   frame ``f`` against ``report2(ks, on)[1][1 + 2*f]`` AND verifying the direct
   prefix contract ``report2(ks[:f+1], on)[1][1 + 2*f]``.
2. Synthetic edge cases (empty/short scores, leading/spurious -1s, backward
   jumps, skips, >6-event far cascades, out-of-range indices, non-default
   hyperparameters, repeated ``position()`` calls).

Prints max |diff| and ms/frame (including events) and asserts |diff| < 1e-9
(expected: exact 0.0 bit-for-bit) and mean cost < 0.5 ms/frame.
"""
import resource
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]

import numpy as np

import asst_b2_tracker as C
import asst_c2_final as N
import asst_c_online as NO
import asst_c_predict as NP
from dev import dev_sets


def pick_10_dev_pieces():
    fa, fb, _, _ = dev_sets()
    all_dev = sorted(list(fa.items()) + list(fb.items()))
    seen = set()
    picked = []
    step = max(1, len(all_dev) // 20)
    for i in range(0, len(all_dev), step):
        key, c = all_dev[i]
        comp = key.rsplit("__", 1)[0]
        if comp not in seen:
            seen.add(comp)
            picked.append((key, c))
        if len(picked) == 10:
            break
    assert len(picked) == 10
    return picked


def run_edge_case_tests():
    """Verify exact prefix contract on adversarial/edge-case sequences and params."""
    cases = [
        ("empty_on", np.array([], dtype=np.float64), np.array([-1, 0, 1], dtype=np.int64), {}),
        ("len1_on", np.array([2.5]), np.array([-1, 0, 0, 5, -1, 0], dtype=np.int64), {}),
        ("len2_on", np.array([0.0, 1.0]), np.array([-1, -1, 0, 0, 1, 0, 1], dtype=np.int64), {}),
        ("all_neg1", np.arange(20, dtype=np.float64) * 0.5, np.full(40, -1, dtype=np.int64), {}),
        (
            "spurious_neg1_and_oob",
            np.arange(10, dtype=np.float64) * 0.25,
            np.array([-1, 0, 0, -1, 0, 1, 2, -1, 2, 15, 16, 15, 3, 2, 4, 9], dtype=np.int64),
            {},
        ),
        (
            "far_cascade_gt6",
            # Dense score onsets (0.02 beat apart) with rapid advance so >6-event fallback triggers
            np.arange(300, dtype=np.float64) * 0.02,
            np.repeat(np.arange(0, 200, 4, dtype=np.int64), 2),
            {"lead": 0.15, "cap": 0.45, "hor_offset": None},
        ),
        (
            "far_cascade_with_hor",
            np.arange(300, dtype=np.float64) * 0.02,
            np.repeat(np.arange(0, 200, 4, dtype=np.int64), 2),
            {"lead": 0.15, "cap": 0.45, "hor_offset": -0.02, "hor_skip_scale": 0.03},
        ),
        (
            "float32_on_int32_ks",
            np.cumsum(np.r_[0.0, np.tile([0.25, 0.5, 0.25, 1.0], 15)]).astype(np.float32),
            np.repeat(np.arange(40, dtype=np.int32), 3),
            {},
        ),
        (
            "no_geom_no_met",
            np.cumsum(np.r_[0.0, np.tile([0.25, 0.5, 0.25, 1.0], 25)]),
            np.repeat(np.arange(60, dtype=np.int64), 4),
            {"w_geom": 0.0, "met_alpha": 0.0, "periods": (), "hor_offset": None},
        ),
        (
            "custom_params_metrical",
            np.cumsum(np.r_[0.0, np.tile([0.5, 0.25, 0.25, 0.5, 0.5], 30)]),
            np.concatenate([
                np.full(5, -1, dtype=np.int64),
                np.repeat(np.arange(100, dtype=np.int64), [4, 2, 2, 5, 3] * 20),
            ]),
            {"lead": 0.12, "cap": 0.35, "w_geom": 0.3, "geom_tau": 1.5,
             "hor_offset": -0.01, "hor_skip_scale": 0.05, "periods": (1.0, 2.0, 4.0),
             "met_alpha": 0.8, "vmax": 10.0, "lat": 0.10},
        ),
    ]

    max_diff_all = 0.0
    total_checks = 0
    far_hits = 0
    for name, on, ks, kwargs in cases:
        if "lead" in kwargs and "cap" in kwargs and name == "far_cascade_gt6":
            kw_rest = {k: v for k, v in kwargs.items() if k not in ("lead", "cap")}
            online = NO.Report2Online(on, kwargs["lead"], kwargs["cap"], **kw_rest)
        else:
            online = NO.Report2Online(on, **kwargs)
        # Check position() before first push
        expected_init = float(on[0]) if len(on) > 0 else 0.0
        assert online.position() == expected_init, f"{name}: init pos mismatch"

        for f, k in enumerate(ks):
            online.push(k)  # test numpy scalar directly as well as Python int
            p1 = online.position()
            p2 = online.position()  # repeated call on same frame must be identical
            assert p1 == p2, f"{name} frame {f}: repeated position() mismatch"

            ref = float(NP.report2(ks[: f + 1], on, **kwargs)[1][1 + 2 * f])
            diff = abs(p1 - ref)
            if diff > max_diff_all:
                max_diff_all = diff
            total_checks += 1
            if name == "far_cascade_gt6" and k >= 0:
                if int(np.searchsorted(on, p1)) - int(k) > 6:
                    far_hits += 1
            assert diff < 1e-9, f"{name} frame {f}: online={p1} ref={ref} diff={diff}"

    assert far_hits > 0, "far_cascade_gt6 did not exercise >6-event fallback branch"
    print(
        f"[edge cases] {len(cases)} scenarios, {total_checks} exact prefix checks, "
        f"far(>6) hits={far_hits}, max |diff| = {max_diff_all:.3e}",
        flush=True,
    )
    return max_diff_all


def main():
    edge_max_diff = run_edge_case_tests()

    pieces = pick_10_dev_pieces()
    total_frames = 0
    total_events = 0
    total_online_sec = 0.0
    total_init_sec = 0.0
    global_max_diff = 0.0
    global_prefix_max_diff = 0.0
    total_prefix_checks = 0

    print("\nPiece-by-piece verification on 10 dev pieces (real asst_b2_tracker):", flush=True)
    header = (
        f"{'Piece':62s} {'Frames':>7s} {'Events':>6s} {'MaxDiff':>9s} "
        f"{'PrefDiff':>9s} {'ms/frm':>8s} {'init_ms':>8s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    p99_ms = 0.0
    max_frame_ms = 0.0
    nondef_max_diff = 0.0

    for idx_p, (key, c) in enumerate(pieces):
        act = N.load_onset_activations("ext", key, c)[0]
        on, P, O = N.load_score_events(key)
        ks = C.track(act, on, P, O)

        # Reference full offline report2
        _, ref_full = NP.report2(ks, on)
        ref_frames = ref_full[1::2]
        assert len(ref_frames) == len(ks)

        # Streaming frame-by-frame timing & output collection
        ks_list = ks.tolist()
        n_frames = len(ks_list)
        n_events = int(np.sum((np.diff(ks, prepend=-1) != 0) & (ks >= 0)))

        t_i0 = time.perf_counter()
        online = NO.Report2Online(on)
        t_i1 = time.perf_counter()

        out_online = np.empty(n_frames, dtype=np.float64)
        t0 = time.perf_counter()
        push = online.push
        position = online.position
        for f, k in enumerate(ks_list):
            push(k)
            out_online[f] = position()
        t1 = time.perf_counter()

        # On piece 0, also profile per-frame latency distribution & non-default params
        if idx_p == 0:
            online_prof = NO.Report2Online(on)
            pf_push = online_prof.push
            pf_pos = online_prof.position
            frame_ns = np.empty(n_frames, dtype=np.int64)
            for f, k in enumerate(ks_list):
                a = time.perf_counter_ns()
                pf_push(k)
                pf_pos()
                frame_ns[f] = time.perf_counter_ns() - a
            p99_ms = float(np.percentile(frame_ns, 99)) / 1e6
            max_frame_ms = float(frame_ns.max()) / 1e6

            for kw in (
                {"lead": 0.145, "cap": 0.35, "w_geom": 0.0},
                {"hor_offset": None, "met_alpha": 0.5},
                {"periods": (), "vmax": 8.0},
            ):
                _, r_alt = NP.report2(ks, on, **kw)
                on_alt = NO.Report2Online(on, **kw)
                out_alt = np.empty(n_frames, dtype=np.float64)
                for f, k in enumerate(ks_list):
                    on_alt.push(k)
                    out_alt[f] = on_alt.position()
                d_alt = float(np.max(np.abs(out_alt - r_alt[1::2])))
                if d_alt > nondef_max_diff:
                    nondef_max_diff = d_alt
                assert d_alt < 1e-9, f"non-default {kw}: diff={d_alt}"

        piece_sec = t1 - t0
        init_sec = t_i1 - t_i0
        diffs = np.abs(out_online - ref_frames)
        piece_max_diff = float(diffs.max()) if n_frames else 0.0

        # Direct literal prefix contract check: report2(ks[:f+1], on)[1][1 + 2*f]
        check_fs = list(range(min(200, n_frames)))
        if n_frames > 200:
            check_fs.extend(np.linspace(200, n_frames - 1, 50, dtype=int).tolist())
        check_fs = sorted(set(check_fs))
        piece_pref_diff = 0.0
        for f in check_fs:
            ref_f = float(NP.report2(ks[: f + 1], on)[1][1 + 2 * f])
            d = abs(out_online[f] - ref_f)
            if d > piece_pref_diff:
                piece_pref_diff = d
            total_prefix_checks += 1

        total_frames += n_frames
        total_events += n_events
        total_online_sec += piece_sec
        total_init_sec += init_sec
        if piece_max_diff > global_max_diff:
            global_max_diff = piece_max_diff
        if piece_pref_diff > global_prefix_max_diff:
            global_prefix_max_diff = piece_pref_diff

        ms_per_frame = 1000.0 * piece_sec / n_frames
        init_ms = 1000.0 * init_sec
        print(
            f"{key:62s} {n_frames:7d} {n_events:6d} {piece_max_diff:9.2e} "
            f"{piece_pref_diff:9.2e} {ms_per_frame:8.5f} {init_ms:8.3f}",
            flush=True,
        )
        assert piece_max_diff < 1e-9, f"{key}: max diff {piece_max_diff}"
        assert piece_pref_diff < 1e-9, f"{key}: prefix max diff {piece_pref_diff}"

    avg_ms_per_frame = 1000.0 * total_online_sec / total_frames
    avg_incl_init_ms = 1000.0 * (total_online_sec + total_init_sec) / total_frames
    # macOS ru_maxrss is in bytes
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

    print("-" * len(header), flush=True)
    print(
        f"SUMMARY (10 dev pieces, {total_frames} frames, {total_events} events):\n"
        f"  max |diff| vs full report2 (all {total_frames} frames):   {global_max_diff:.3e}\n"
        f"  max |diff| vs direct prefix ({total_prefix_checks} frames):      {global_prefix_max_diff:.3e}\n"
        f"  max |diff| on non-default params (piece 0):       {nondef_max_diff:.3e}\n"
        f"  max |diff| on synthetic edge cases:               {edge_max_diff:.3e}\n"
        f"  mean cost per frame (push + position):            {avg_ms_per_frame:.5f} ms/frame\n"
        f"  mean cost per frame (incl. __init__):             {avg_incl_init_ms:.5f} ms/frame\n"
        f"  per-frame latency on piece 0 (p99 / max):         {p99_ms:.5f} / {max_frame_ms:.5f} ms\n"
        f"  peak RSS:                                         {rss_mb:.1f} MB",
        flush=True,
    )
    assert global_max_diff < 1e-9
    assert global_prefix_max_diff < 1e-9
    assert avg_ms_per_frame < 0.5, f"Too slow: {avg_ms_per_frame:.5f} ms/frame >= 0.5 ms"
    print("ALL CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
