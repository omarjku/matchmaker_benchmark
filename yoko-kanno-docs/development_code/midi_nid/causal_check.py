"""Causality check for follower + NID reporter.
(1) prefix runs: outputs on events[:n] equal the full run's first n outputs (8 valid pieces x 6 cuts);
(2) streaming: one note-on at a time through midi_hmm_step_v2 + NidReporter.step (as in solution.py)
    equals the batch outputs bit for bit (3 pieces)."""
import numpy as np
import harness as H
from nid import NID_PARAMS, NidReporter, nid_report

rng = np.random.default_rng(0)
items = H.load("valid")
n_cmp = 0
for it in items[:8]:
    ks = H.follow(it)
    full = nid_report(it["p_arr"], it["t_arr"], ks, it["on"], it["s_lo"], it["s_hi"], **NID_PARAMS)
    for n in sorted(rng.integers(1, len(ks), 6)):
        sub = dict(it, p_arr=it["p_arr"][:n], t_arr=it["t_arr"][:n])
        ks_n = H.follow(sub)
        out_n = nid_report(sub["p_arr"], sub["t_arr"], ks_n, it["on"], it["s_lo"], it["s_hi"], **NID_PARAMS)
        assert np.array_equal(ks_n, ks[:n]) and np.array_equal(out_n, full[:n]), (it["key"], n)
        n_cmp += n
print(f"prefix check ok: 48 prefixes, {n_cmp} outputs identical")

SO = H.SO
for it in items[:3]:
    cfg = dict(SO.PARAMS)
    cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
    ks = H.follow(it)
    full = nid_report(it["p_arr"], it["t_arr"], ks, it["on"], it["s_lo"], it["s_hi"], **NID_PARAMS)
    on, lo, hi, sz = (np.ascontiguousarray(it[k]) for k in ("on", "s_lo", "s_hi", "s_sz"))
    cs = SO.build_ev_skip_cs(lo, hi, sz, cfg["skip_base"], cfg["skip_note"], cfg["ost_lookback"],
                             cfg["ost_note_scale"], cfg["ost_base_scale"])
    state = SO.new_state(len(on), init_tempo=cfg["init_tempo"], bcap=max(SO.B_MAX, cfg["reloc_w"] + 2))
    rep = NidReporter(on, lo, hi, **NID_PARAMS)
    out = []
    for p, t in zip(it["p_arr"], it["t_arr"]):
        k = int(SO.midi_hmm_step(np.array([p], np.int32), np.array([t]), *state, on, lo, hi, sz, cs, **cfg)[0])
        out.append(rep.step(p, t, k))
    assert np.array_equal(np.array(out), full), it["key"]
print("streaming check ok: 3 pieces, one note-on at a time == batch")
