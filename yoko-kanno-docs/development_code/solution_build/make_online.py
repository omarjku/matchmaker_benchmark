"""Generate si_online.py: Assistant C's si_hmm_track turned into a chunked, stateful tracker."""
import re
src = open("../team/asst_c2_final.py").read()
a = src.index("@nb.njit(cache=True)\ndef si_hmm_track(")
b = src.index("def track_piece(")
f = src[a:b]
f = f.replace("def si_hmm_track(\n    act,", "def si_hmm_step(\n    act,\n    f0,\n    dp,\n    t_ent,\n    v_est,\n    n_steps,\n    prev_a,\n    r_prev1,\n    st,")
# remove state initialisation (now passed in)
for pat in [r"\n    dp = np\.full\(N, NEG_INF, dtype=np\.float64\)", r"\n    t_ent = np\.full\(N, -1\.0, dtype=np\.float64\)",
            r"\n    v_est = np\.full\(N, init_tempo, dtype=np\.float64\)", r"\n    n_steps = np\.zeros\(N, dtype=np\.int32\)",
            r"\n    dp\[0\] = 0\.0", r"\n    best_state = 0\n", r"\n    prev_a = np\.zeros\(88, dtype=np\.float32\)",
            r"\n    r_prev1 = np\.zeros\(88, dtype=np\.float32\)", r"\n    act_lo = 0", r"\n    act_hi = 0"]:
    f, n = re.subn(pat, "\n", f, count=1)
    assert n == 1, pat
f = f.replace("    for f in range(T):\n        t_now = f / FPS",
              "    best_state = st[0]\n    act_lo = st[1]\n    act_hi = st[2]\n    for f in range(T):\n        t_now = (f0 + f) / FPS")
f = f.replace("    return out_k\n", "    st[0] = best_state\n    st[1] = act_lo\n    st[2] = act_hi\n    return out_k\n")
hdr = src[:src.index("ROOT = ")].replace("import vpred\n", "")
open("si_online.py", "w").write(hdr + 'FPS = 50.0\n\n' + src[src.index("DEFAULT_PARAMS"):src.index(")\n", src.index("DEFAULT_PARAMS")) + 2] + "\n\n" + f + '''

def new_state(M, init_tempo=2.0):
    N = M + 1
    dp = np.full(N, -1e18); dp[0] = 0.0
    return [dp, np.full(N, -1.0), np.full(N, init_tempo), np.zeros(N, np.int32),
            np.zeros(88, np.float32), np.zeros(88, np.float32), np.zeros(3, np.int64)]
''')
print("ok")
