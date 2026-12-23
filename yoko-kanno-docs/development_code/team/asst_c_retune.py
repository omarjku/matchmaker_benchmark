"""Re-tuned next-onset reporter defaults for the v4 tracker (Assistant C).

Frozen 2-parameter retune of ``asst_c_predict.report2`` and its bit-exact online
streaming form ``asst_c_online.Report2Online`` for the fixed v4 tracker
(``team/asst_c_vtrack2.py``):

- ``w_geom``:   ``0.20 -> 0.65`` (higher weight on pause-safe, age-diluted
                exponential geometric event-rate tempo, capped at ``1.5 * v_3``
                and active only when ``v_3 > 0.05``)
- ``geom_tau``: ``2.0  -> 2.5`` s (slightly longer decay constant matched to the
                higher geometric blend weight)

All other parameters (``lead=0.105``, ``cap=0.40``, ``hor_offset=-0.02``,
``hor_skip_scale=0.03``, ``periods=(0.5, 1.0, 2.0, 3.0, 4.0, 6.0)``,
``met_alpha=1.0``, ``vmax=12.0``) and the reporter algorithm itself are
unchanged. Strictly causal and bit-for-bit identical between batch ``report2_v4``
and frame-by-frame ``Report2OnlineV4``.
"""
import numpy as np

import asst_c_online as NO
import asst_c_predict as NP

RETUNE_PARAMS = dict(
    w_geom=0.65,
    geom_tau=2.5,
)


def report2_v4(
    ks,
    on,
    lead=NP.DEFAULT_LEAD,
    cap=NP.DEFAULT_CAP,
    *,
    lat=None,
    w_geom=RETUNE_PARAMS["w_geom"],
    geom_tau=RETUNE_PARAMS["geom_tau"],
    hor_offset=-0.02,
    hor_skip_scale=0.03,
    periods=NP.PERIODS,
    met_alpha=1.0,
    vmax=12.0,
):
    """Drop-in 100 Hz reporter with frozen v4-retuned defaults."""
    return NP.report2(
        ks,
        on,
        lead=lead,
        cap=cap,
        lat=lat,
        w_geom=w_geom,
        geom_tau=geom_tau,
        hor_offset=hor_offset,
        hor_skip_scale=hor_skip_scale,
        periods=periods,
        met_alpha=met_alpha,
        vmax=vmax,
    )


class Report2OnlineV4(NO.Report2Online):
    """Exact 50 Hz streaming online form of ``report2_v4``."""

    def __init__(
        self,
        on,
        lead=NO.DEFAULT_LEAD,
        cap=NO.DEFAULT_CAP,
        *,
        lat=None,
        w_geom=RETUNE_PARAMS["w_geom"],
        geom_tau=RETUNE_PARAMS["geom_tau"],
        hor_offset=-0.02,
        hor_skip_scale=0.03,
        periods=NO.PERIODS,
        met_alpha=1.0,
        vmax=12.0,
    ):
        super().__init__(
            on,
            lead=lead,
            cap=cap,
            lat=lat,
            w_geom=w_geom,
            geom_tau=geom_tau,
            hor_offset=hor_offset,
            hor_skip_scale=hor_skip_scale,
            periods=periods,
            met_alpha=met_alpha,
            vmax=vmax,
        )


def report2_v4_50hz(ks, on, **overrides):
    """Convenience wrapper running ``Report2OnlineV4`` frame-by-frame at 50 Hz."""
    rep = Report2OnlineV4(on, **overrides)
    times = np.r_[0.0, np.arange(len(ks)) / 50.0 + rep.lat]
    out = np.empty(len(times), dtype=np.float64)
    out[0] = float(on[0]) if len(on) else 0.0
    for f in range(len(ks)):
        rep.push(int(ks[f]))
        out[f + 1] = rep.position()
    return times, out
