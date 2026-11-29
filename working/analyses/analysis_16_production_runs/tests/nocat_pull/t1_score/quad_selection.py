#!/usr/bin/env python
"""T1, step 3b: is the selection term right?  log mu and its gradient by deterministic quadrature, with core's own
population density, against the injection estimate the runs use.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python quad_selection.py R [--res 1.0]

mu(Lambda) = int dm1det dq ddL  p_pop,det(m1det, q, dL | Lambda) P_det(m1det, q, dL),
P_det = Phi(rho_opt - 8), rho_opt = 6.278363879917771 (Mc_det/30)^(5/6) (1000 Mpc/dL)   (the events' and the
injections' own detection rule, sigma_rho = 1).  The integral is done by core: a selection store whose rows are the
nodes of a trapezoid grid in (ln m1det, q, ln dL) with prior_wt = 1/(quadrature weight x P_det) and ndraw = 1, so
core's sum of p_pop,det / prior_wt IS the quadrature.  chi_eff is set to 0 at every node: core's weight then carries
the constant factor p_chi(0 | mu_chi, sigma_chi), which does not depend on H0, mu_G, sigma_G (the selection gradient in
mu_chi, sigma_chi is exactly zero because P_det does not depend on chi_eff; the injection estimate is compared with 0).
The run's model otherwise (nocat_eval.Evaluator(R, limit_events=5)): same cosmology, population, zmax.
Gradient by central differences at h and h/2 (Richardson), steps of score_eval.  --res scales the node counts.
    -> results/quad_sel_R<R>_res<res>.json
"""
import sys
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/"
                   "tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402

import dataclasses  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtr  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
STEP = np.array([1.0, 0.05, 0.03, 0.0005, 0.0006])
SNR_REF = 6.278363879917771


def trap_w(n, a, b):
    x = np.linspace(a, b, n)
    w = np.full(n, (b - a) / (n - 1))
    w[0] *= 0.5; w[-1] *= 0.5
    return x, w


def prob_mc_bin(lnmc, rho_opt, a, b, nq=48):
    """P(rho_obs >= 8, ln Mc_obs in [a, b) | theta): rho_obs = rho_opt + n, n ~ N(0, 1); ln Mc_obs ~ N(ln Mc_det,
    0.08 * 8 / rho_obs) (the events' measurement model); Gauss-Legendre over n in [max(8 - rho_opt, -7), 7]."""
    from numpy.polynomial.legendre import leggauss
    t, wt = leggauss(nq)
    lo = np.maximum(8.0 - rho_opt, -7.0)
    hi = np.full_like(rho_opt, 7.0)
    out = np.zeros_like(rho_opt)
    ok = lo < hi
    half = 0.5 * (hi - lo)
    for tj, wj in zip(t, wt):
        n = lo + (tj + 1.0) * half
        r = rho_opt + n
        sig = 0.64 / r
        pin = ndtr((b - lnmc) / sig) - ndtr((a - lnmc) / sig)
        out += wj * half * np.exp(-0.5 * n * n) / np.sqrt(2 * np.pi) * pin
    return np.where(ok, out, 0.0)


def grid_store(template, res=1.0, pmin=1e-10, rho_bin=None, lnmc_bin=None):
    """rho_bin=(a, b): the probability that the OBSERVED SNR (rho_opt + N(0,1)) falls in [a, b) replaces P_det
    (the selection function of the sub-sample of detected mergers with rho_obs in [a, b); a >= 8)."""
    nm, nq, nd = int(1000 * res), int(200 * res), int(400 * res)
    lm, wm = trap_w(nm, np.log(4.0), np.log(250.0))
    q, wq = trap_w(nq, 0.0, 1.0)
    ld, wd = trap_w(nd, np.log(5.0), np.log(6000.0))
    q, wq = q[1:], wq[1:]                                   # q = 0 carries no mass
    M, Q, D = np.meshgrid(np.exp(lm), q, np.exp(ld), indexing="ij")
    W = (wm[:, None, None] * M) * wq[None, :, None] * (wd[None, None, :] * D)
    M2 = Q * M
    mc = M * Q ** 0.6 / (1 + Q) ** 0.2
    rho = SNR_REF * (mc / 30.0) ** (5.0 / 6.0) * (1000.0 / D)
    if lnmc_bin is not None:
        pdet = prob_mc_bin(np.log(mc), rho, lnmc_bin[0], lnmc_bin[1])
    elif rho_bin is not None:
        pdet = ndtr(rho_bin[1] - rho) - ndtr(rho_bin[0] - rho)
    else:
        pdet = ndtr(rho - 8.0)
    keep = (pdet > pmin) & (M2 >= 4.5)
    m1, m2, dl, w, pd = M[keep], M2[keep], D[keep], W[keep], pdet[keep]
    del M, Q, D, W, M2, mc, rho, pdet
    n = m1.size
    pw = 1.0 / (w * pd)
    cols = {}
    for k, v in template.columns.items():
        if k == "m1det":
            cols[k] = m1
        elif k == "m2det":
            cols[k] = m2
        elif k == "dL":
            cols[k] = dl
        elif k == "chieff":
            cols[k] = np.zeros(n)
        elif k in ("ra", "dec"):
            cols[k] = np.zeros(n)
        elif k == "pdraw":
            cols[k] = pw
        elif k in ("m1src", "m2src", "z"):
            cols[k] = {"m1src": m1, "m2src": m2, "z": np.zeros(n)}[k]          # not used by the likelihood
        else:
            cols[k] = np.zeros(n, dtype=np.asarray(v).dtype)
    st = dataclasses.replace(template, columns=cols, n_injections=int(n), ndraw=1, prior_wt=pw,
                             path=f"quadrature grid res {res}")
    return st, {"n_nodes": int(n), "n_m1det": nm, "n_q": nq - 1, "n_dL": nd, "pmin": pmin}


def main(R, res):
    t0 = time.time()
    ev = NE.Evaluator(R, limit_events=5, quiet=True)
    x0 = np.array([NE.truth(R)[k] for k in NE.NAMES])
    r_inj = ev.at_array(x0)
    tmpl = ev.m.inj_store
    st, info = grid_store(tmpl, res)
    print(f"[quad R{R}] grid {info} built ({time.time() - t0:.0f} s)", flush=True)
    ev.m.bind(events_store=ev.m.events_store, inj_store=st)
    print(f"[quad R{R}] bound ({time.time() - t0:.0f} s)", flush=True)
    vals = {}

    def lm(x):
        key = tuple(np.round(x, 10))
        if key not in vals:
            vals[key] = ev.at_array(x)["log_mu"]
        return vals[key]

    c = lm(x0)
    G, Gh, Gh2 = np.zeros(3), np.zeros(3), np.zeros(3)
    for k in range(3):
        e = np.zeros(5); e[k] = STEP[k]
        Gh[k] = (lm(x0 + e) - lm(x0 - e)) / (2 * STEP[k])
        Gh2[k] = (lm(x0 + e / 2) - lm(x0 - e / 2)) / STEP[k]
        G[k] = (4 * Gh2[k] - Gh[k]) / 3
    lnpchi0 = -0.5 * np.log(2 * np.pi) - np.log(x0[4])       # p_chi(0 | 0, sigma_chi), untruncated
    out = {"R": R, "res": res, "grid": info, "x0": x0.tolist(), "log_mu_quad_raw": c,
           "log_mu_quad_minus_ln_pchi0": c - lnpchi0, "log_mu_injections": r_inj["log_mu"],
           "n_eff_injections": r_inj["n_eff"],
           "N_grad_log_mu_quad (H0, mu_G, sigma_G)": (1000 * G).tolist(),
           "N_grad_log_mu_quad_h": (1000 * Gh).tolist(), "N_grad_log_mu_quad_h2": (1000 * Gh2).tolist(),
           "seconds": time.time() - t0}
    print(json.dumps(out, indent=1), flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"quad_sel_R{R}_res{res:g}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int)
    ap.add_argument("--res", type=float, default=1.0)
    a = ap.parse_args()
    main(a.R, a.res)
