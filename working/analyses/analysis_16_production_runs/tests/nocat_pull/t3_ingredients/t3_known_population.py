#!/usr/bin/env python
"""Test 3, consistency check: what the GLASS ramp does to the KNOWN-population no-catalog runs (H0 alone),
which recover the input on the same mergers (runs/known_population/no_catalog/complete/equal_populations).

For realizations 100-105: the production likelihood (this module's core variant) and the ramp variant at the
population inputs on H0 = 52..92 step 4; check core against the run's stored fine grid (lnL, the blob column,
same events, redraw, injections); add the interpolated ramp contribution to the stored fine grid (corrected
ln L = lnL + pe_var/2 - N/(2 n_eff), as the driver) and recompute median and 90% interval per realization and
for the product of the five. Output: results/known_population.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t3lib as T  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

KP = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/runs/"
          "known_population/no_catalog/complete/equal_populations")
H0S = np.arange(52.0, 92.01, 4.0)


def post_summary(h, lnl):
    w = np.exp(lnl - lnl.max())
    hf = np.linspace(h[0], h[-1], 4001)
    wf = np.interp(hf, h, w)
    c = np.cumsum(wf)
    c /= c[-1]
    q = lambda p: float(np.interp(p, c, hf))  # noqa: E731
    return {"median": q(0.5), "ci90": [q(0.05), q(0.95)], "mean": float(np.sum(hf * wf) / np.sum(wf))}


def main():
    out = {"realizations": {}}
    tot = {"core": 0.0, "ramp": 0.0}
    for R in (100, 101, 102, 103, 105):
        with h5py.File(KP / f"realization_{R}" / "grid" / "fine.h5", "r") as f:
            h = f["axis_H0"][:]
            g = {k: f[k][:] for k in ("lnL", "pe_var", "n_eff", "log_mu")}
        corr = g["lnL"] + 0.5 * g["pe_var"] - 500.0 / g["n_eff"]
        ev = T.NE.Evaluator(R, quiet=True)
        lk = T.Likelihood(ev)
        fc, fr = lk.make(), lk.make(extra_z=T.ramp_log_low)
        tr = T.NE.truth(R)
        vc, vr = [], []
        for H in H0S:
            p = dict(tr, H0=float(H))
            vc.append(lk.call(fc, p))
            vr.append(lk.call(fr, p))
        chk = [abs(vc[j]["lnL"] - float(np.interp(H, h, g["lnL"]))) for j, H in enumerate(H0S) if np.any(np.isclose(h, H))]
        d = np.array([b["logl"] - a["logl"] for a, b in zip(vc, vr)])
        spl = CubicSpline(H0S, d)
        corr_r = corr + spl(h)
        sc, sr = post_summary(h, corr), post_summary(h, corr_r)
        tot["core"] = tot["core"] + corr
        tot["ramp"] = tot["ramp"] + corr_r
        out["realizations"][R] = {"core_vs_stored_lnL_max_abs": float(max(chk)), "H0": H0S.tolist(),
                                  "ramp_minus_core": d.tolist(), "posterior_core": sc, "posterior_ramp": sr}
        print(f"R{R}: core vs stored grid max |dlnL| {max(chk):.2e}; ramp - core (rel. 68): "
              + " ".join(f"{H:.0f}:{x - d[4]:+.2f}" for H, x in zip(H0S, d))
              + f"; median {sc['median']:.2f} -> {sr['median']:.2f}", flush=True)
    out["combined"] = {"core": post_summary(h, tot["core"]), "ramp": post_summary(h, tot["ramp"])}
    print("combined:", out["combined"], flush=True)
    T.jdump(out, HERE / "results" / "known_population.json")


if __name__ == "__main__":
    main()
