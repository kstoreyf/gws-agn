#!/usr/bin/env python
"""T1, step 4: ln L along the H0 / mu_G degeneracy, with the four nuisances at their conditional maximum.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python ridge_profile.py R [R ...]

For each H0 on a grid (50 to 75 by 2.5, 80 to 100 by 5, and the input 67.74): start on the straight ridge from the inputs,
nuisances = x0_r + v_r (H0 - 67.74) with v = (1, -J_rr^-1 J_r0) from score_analyze (results/score_summary.json),
then Newton steps in the four nuisances with central-difference gradients (steps of score_eval) and the
curvature J_rr at the inputs held fixed, until a step gains less than 0.01 nat (at most 4 steps; a step that
loses is halved).  Kept per H0: the profile value of logl and of its pieces (sum ln_Z, -N log mu, the
corrections), the nuisances, the last nuisance gradient (its quadratic remainder 0.5 g J_rr^-1 g).
    -> results/ridge_R<R>.npz   (resumable per H0 node)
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
RES = HERE / "results"
STEP = np.array([1.0, 0.05, 0.03, 0.0005, 0.0006])
HGRID = np.array([50.0, 52.5, 55.0, 57.5, 60.0, 62.5, 65.0, 67.74, 70.0, 72.5, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0])
N = 1000


def pieces(r):
    return np.array([r["logl"], r["sum_ln_Z"], -N * r["log_mu"], 0.5 * r["pe_var"],
                     N * (N + 3.0) / (2 * r["n_eff"]) - N / (2 * r["n_eff"]), r["pe_var"], r["n_eff"], r["log_mu"]])


PIECE_NAMES = ("logl", "sum_ln_Z", "-N_log_mu", "pe_var/2", "sel_taylor_net", "pe_var", "n_eff", "log_mu")


def run(R):
    summ = json.loads((RES / "score_summary.json").read_text())["realizations"][str(R)]
    J = np.array(summ["J"])
    v = np.array(summ["ridge_v"])
    Jrr = J[1:, 1:]
    x0 = np.array(summ["x0"])
    f = RES / f"ridge_R{R}.npz"
    nH = len(HGRID)
    rec = {"H0": HGRID, "x": np.full((nH, 5), np.nan), "x_lin": np.full((nH, 5), np.nan),
           "p": np.full((nH, len(PIECE_NAMES)), np.nan), "p_lin": np.full((nH, len(PIECE_NAMES)), np.nan),
           "g_r": np.full((nH, 4), np.nan), "quad_rem": np.full(nH, np.nan), "n_newton": np.zeros(nH, int),
           "done": np.zeros(nH, bool)}
    if f.exists():
        z = np.load(f)
        if np.allclose(z["H0"], HGRID):
            rec = {k: z[k].copy() for k in rec}
    if rec["done"].all():
        return
    ev = NE.Evaluator(R, quiet=True)
    print(f"[ridge R{R}] {ev!r}; cpus {NE.CPUS}", flush=True)
    t0 = time.time()
    order = np.argsort(np.abs(HGRID - x0[0]))            # from the inputs outwards
    for j in order:
        if rec["done"][j]:
            continue
        H = HGRID[j]
        x = x0 + v * (H - x0[0])
        r = ev.at_array(x)
        rec["x_lin"][j], rec["p_lin"][j] = x, pieces(r)
        cur = r["logl"]
        cur_p = pieces(r)
        # better start: the nearest finished node on the same side (or the input node), moved along v
        dn = np.where(rec["done"] & ((HGRID - x0[0]) * (H - x0[0]) >= 0))[0]
        if dn.size:
            jn = dn[np.argmin(np.abs(HGRID[dn] - H))]
            xs = rec["x"][jn] + v * (H - HGRID[jn])
            rs = ev.at_array(xs)
            if rs["logl"] > cur:
                x, cur, cur_p = xs, rs["logl"], pieces(rs)
        nn = 0
        g = None
        for it in range(4):
            g = np.zeros(4)
            for k in range(1, 5):
                xp = x.copy(); xp[k] += STEP[k]
                xm = x.copy(); xm[k] -= STEP[k]
                g[k - 1] = (ev.at_array(xp)["logl"] - ev.at_array(xm)["logl"]) / (2 * STEP[k])
            d = np.linalg.solve(Jrr, g)
            gain_pred = 0.5 * g @ d
            lam = 1.0
            while True:
                xn = x.copy(); xn[1:] += lam * d
                rn = ev.at_array(xn)
                if rn["logl"] >= cur or lam < 0.1:
                    break
                lam *= 0.5
            if rn["logl"] < cur:
                break
            gain = rn["logl"] - cur
            x, cur, cur_p = xn, rn["logl"], pieces(rn)
            nn += 1
            if gain < 0.01 or gain_pred < 0.01:
                break
        rec["x"][j], rec["p"][j], rec["g_r"][j] = x, cur_p, g
        rec["quad_rem"][j] = 0.5 * g @ np.linalg.solve(Jrr, g) if g is not None else np.nan
        rec["n_newton"][j] = nn
        rec["done"][j] = True
        print(f"[ridge R{R}] H0 {H:6.2f}: logl {cur:.4f} (straight ridge {rec['p_lin'][j][0]:.4f}, {nn} Newton; "
              f"mu_G {x[1]:.4f} sigma_G {x[2]:.4f} mu_chi {x[3]:+.5f} sigma_chi {x[4]:.5f}; "
              f"remainder {rec['quad_rem'][j]:.4f}) {time.time() - t0:.0f} s", flush=True)
        np.savez(f, **rec, piece_names=np.array(PIECE_NAMES), v=v, x0=x0, R=R)


if __name__ == "__main__":
    for R in sys.argv[1:]:
        run(int(R))
