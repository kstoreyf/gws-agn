#!/usr/bin/env python
"""T1, step 3c: selection terms of sub-samples cut on the OBSERVED SNR, by quadrature (see quad_selection.py).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python quad_bins.py [--res 0.5]

The detected mergers with rho_obs in [a, b) are a sample from p(d | det, bin), normalised by
mu_bin(Lambda) = int p_pop(theta | Lambda) [Phi(b - rho_opt) - Phi(a - rho_opt)] dtheta.  So for every bin the
sum over its mergers of  v . (grad ln Z_i - grad log mu_bin)  has zero mean under a correct model: a split of the
gradient that IS testable bin by bin (a split on true parameters is not).  This script gives log mu_bin and its
gradient in (H0, mu_G, sigma_G) at the inputs (Richardson, steps of score_eval), with realization 100's model
(the population model and cosmology are the same in every realization).
With --mc: bins of the OBSERVED detector-frame chirp mass (rho_obs >= 8 and ln Mc_obs in [ln a, ln b); the
probability integrates the SNR noise, ln Mc_obs ~ N(ln Mc_det, 0.64 / rho_obs)).
    -> results/quad_bins_res<res>.json, results/quad_bins_mc_res<res>.json
"""
import sys
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/"
                   "tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quad_selection as QS  # noqa: E402

RES = HERE / "results"
BINS = [(8, 9), (9, 10), (10, 12), (12, 15), (15, 20), (20, 30), (30, np.inf), (8, np.inf)]
MC_BINS = [(0, 20), (20, 25), (25, 28), (28, 31), (31, 34), (34, 38), (38, 45), (45, np.inf), (0, np.inf)]


def main(res, mc=False):
    t0 = time.time()
    ev = NE.Evaluator(100, limit_events=5, quiet=True)
    x0 = np.array([NE.truth(100)[k] for k in NE.NAMES])
    tmpl = ev.m.inj_store
    out = {"res": res, "x0": x0.tolist(), "bins": []}
    for a, b in (MC_BINS if mc else BINS):
        if mc:
            st, info = QS.grid_store(tmpl, res, lnmc_bin=(np.log(a) if a > 0 else -np.inf, np.log(b)))
        else:
            st, info = QS.grid_store(tmpl, res, rho_bin=(a, b))
        ev.m.bind(events_store=ev.m.events_store, inj_store=st)
        vals = {}

        def lm(x):
            key = tuple(np.round(x, 10))
            if key not in vals:
                vals[key] = ev.at_array(x)["log_mu"]
            return vals[key]

        c = lm(x0)
        G = np.zeros(3)
        for k in range(3):
            e = np.zeros(5); e[k] = QS.STEP[k]
            gh = (lm(x0 + e) - lm(x0 - e)) / (2 * QS.STEP[k])
            gh2 = (lm(x0 + e / 2) - lm(x0 - e / 2)) / QS.STEP[k]
            G[k] = (4 * gh2 - gh) / 3
        rec = {("mc_lo" if mc else "rho_lo"): a, ("mc_hi" if mc else "rho_hi"): None if not np.isfinite(b) else b,
               "log_mu_bin": c,
               "grad_log_mu_bin (H0, mu_G, sigma_G)": G.tolist(), "n_nodes": info["n_nodes"]}
        out["bins"].append(rec)
        print(f"[bins] {'Mc_obs' if mc else 'rho'} in [{a}, {b}): log mu {c:.6f}; grad {np.round(G, 6)} ({time.time() - t0:.0f} s)", flush=True)
        del st
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"quad_bins{'_mc' if mc else ''}_res{res:g}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=0.5)
    ap.add_argument("--mc", action="store_true", help="bins of observed detector-frame chirp mass instead of SNR")
    a = ap.parse_args()
    main(a.res, a.mc)
