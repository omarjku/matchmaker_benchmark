# Live Frame-by-Frame `report2` (`team/asst_c_online.py`)

**Author:** Assistant C (peer)  
**Deliverables:**
- `team/asst_c_online.py` — self-contained `Report2Online(on, lead=0.105, cap=0.40, ...)` with `push(k)` and `position()` (pure Python + NumPy, no Numba needed, no edits to `asst_c_predict.py` or tracker files).
- `team/asst_c_online_test.py` — exactness & speed verification on 10 diverse dev pieces + 10 synthetic edge cases.

## Implementation Summary

`Report2Online` maintains the exact causal state of `asst_c_predict.report2` incrementally in **O(1) amortized time per 50 Hz frame**:

1. **Exact change detection:** Tracks raw previous tracker index `_prev_k` (initialized to `-1`) and triggers an event at tick `2*f` iff `k != _prev_k and k >= 0`, matching `np.flatnonzero(np.diff(ks, prepend=-1))` filtered by `ks[changes] >= 0` even under spurious `-1`s or out-of-range indices.
2. **Sliding 3 s event window (`collections.deque`):** Keeps `(ev_tick, ev_beat)` pairs with `ev_tick >= now - 300` (retaining the latest event when older). Monotonic eviction matches `np.minimum(j, np.searchsorted(events, now - 300))` in O(1) amortized time for both `v3_ev` (on events) and diluted `tempo` (on every frame).
3. **Event-driven metrical / geometric / horizon state:** On event frames only, updates the 6-period online metrical relative-slowness tables (`P ∈ {0.5, 1, 2, 3, 4, 6}`, 12 bins/beat), pause-safe geometric tempo `v_geom`, skip-rate EWMA `sr`, adaptive censoring horizon `hor_eff`, and the 6 lookahead slowness multipliers `smult[0..5]`.
4. **Per-frame reporting (`position()`):** Lazily computes and caches the frame's reported beat using unrolled 6-step expected arrival times `T[0..5]`, temporal midpoint switching, and `bisect_left` over precomputed score midpoints for the rare `>6`-event cascade fallback.

## Verification Results (`nice -n 10 ../.venv-bench/bin/python team/asst_c_online_test.py`)

10 diverse dev pieces from `dev_sets()` (Chopin Ballades 1 & 4, Etudes Op. 10 No. 1 & 4, Op. 25 No. 10 & 12, Bach Fugues BWV 848 & 885, Liszt Paganini Etude No. 6, Schubert Impromptu D.899 No. 3; sealed test splits never loaded), real `asst_b2_tracker.track`, 1 worker:

| Piece | Frames | Events | Max \|diff\| (all frames) | Max \|diff\| (direct prefix) | ms/frame | `__init__` (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `asap__Ballades_1__BuiJL04M` | 27,989 | 2,401 | `0.00e+00` | `0.00e+00` | 0.00095 | 0.248 |
| `asap__Ballades_4__MiyashitaM04M` | 32,128 | 2,592 | `0.00e+00` | `0.00e+00` | 0.00089 | 0.203 |
| `asap__Etudes_op_10_1__MunA07M` | 5,266 | 1,148 | `0.00e+00` | `0.00e+00` | 0.00126 | 0.117 |
| `asap__Etudes_op_10_4__ZhangE03M` | 5,681 | 1,204 | `0.00e+00` | `0.00e+00` | 0.00129 | 0.112 |
| `asap__Etudes_op_25_10__Ozel05M` | 12,562 | 910 | `0.00e+00` | `0.00e+00` | 0.00087 | 0.085 |
| `asap__Etudes_op_25_12__HouKimberly03M` | 6,944 | 1,059 | `0.00e+00` | `0.00e+00` | 0.00110 | 0.121 |
| `asap__Fugue_bwv_848__SunY01M` | 6,248 | 828 | `0.00e+00` | `0.00e+00` | 0.00104 | 0.080 |
| `asap__Fugue_bwv_885__Guo01M` | 7,774 | 883 | `0.00e+00` | `0.00e+00` | 0.00097 | 0.082 |
| `asap__Gran_Etudes_de_Paganini_6_Theme_and_Variations__WangA07M` | 14,080 | 1,651 | `0.00e+00` | `0.00e+00` | 0.00107 | 0.195 |
| `asap__Impromptu_op.90_D.899_3__Woo10M` | 15,099 | 1,803 | `0.00e+00` | `0.00e+00` | 0.00105 | 0.162 |
| **Total / Mean** | **133,771** | **14,479** | **`0.00e+00`** | **`0.00e+00`** (2,500 checks) | **0.00099** | **0.141** |

- **Exactness:** `0.000e+00` (bit-for-bit identical) across all 133,771 dev frames, 2,500 direct truncated-prefix checks `report2(ks[:f+1], on)[1][1 + 2*f]`, 3 non-default parameter configurations on piece 0, and 10 synthetic edge cases (957 exact prefix checks covering empty/short scores, leading/spurious `-1`s, backward jumps, out-of-range indices, float32 `on`, int32 scalars, positional args, and 74 hits of the `>6`-event fallback).
- **Speed:** **0.00099 ms/frame** mean (~1 µs/frame, ~500× under the 0.5 ms/frame target); **0.00100 ms/frame** including `__init__`; per-frame latency on `Ballades_1` is **p99 = 0.00429 ms**, **max = 0.01029 ms**.
- **Memory:** 269.3 MB peak RSS for the full test process (including tracker & activations); `Report2Online` itself holds only O(`len(on)`) static arrays plus a ≤150-element 3 s deque.
