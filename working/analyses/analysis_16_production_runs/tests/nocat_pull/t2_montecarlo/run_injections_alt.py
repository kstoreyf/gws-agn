#!/usr/bin/env python
"""The Monte Carlo sd of D_sel for the realization's injection sets with OTHER proposals (data/seedR/injections/*.h5
other than the run's), from random halves of their draws, exactly as run_injections.py does for the run's own set
(same capture, same S = -N log_mu + N(N+2)/(2 n_eff)). With it, the inverse-variance combination of all sets.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 <core venv python> run_injections_alt.py R [R ...] [--halves 100]
-> results/injections_alt_r<R>.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import run_injections as RI          # imports nocat_eval first (sets the CPU environment)
import numpy as np

NE = RI.NE
HERE = Path(__file__).resolve().parent


def halves_sd(wl, wi, ndraw, D_full, nh, rng):
    D = np.empty(nh)
    for k in range(nh):
        m = rng.random(wl.size) < 0.5
        a = RI.sel_stats(wl[m], 0.5 * ndraw)
        b = RI.sel_stats(wi[m], 0.5 * ndraw)
        D[k] = RI.S_of(a[0], a[1]) - RI.S_of(b[0], b[1])
    return float(np.sqrt(np.mean((D - D_full) ** 2))), float(D.mean() - D_full), float(D.std(ddof=1) / np.sqrt(nh))


def main(R, nh):
    t0 = time.time()
    X = {nm: json.loads((HERE / "points.json").read_text())[str(R)][nm]["x"] for nm in ("low", "input")}
    own = json.loads((RI.OUT / f"injections_r{R}.json").read_text())["own"]
    cfg = NE.load_config(R)
    own_file = Path(cfg["injections_file"]).resolve()
    files = [p for p in sorted((RI.DATA / f"seed{R}" / "injections").glob("injections_*.h5")) if p.resolve() != own_file]
    rng = np.random.default_rng([20261129, R])
    rec = {"R": R, "own": {"D_sel": own["D_sel"], "mc_sd": own["mc_sd_D_sel_from_halves"]}, "sets": {}}
    for f in files:
        e2 = NE.Evaluator(R, limit_events=5, injections_files=[str(f)], quiet=True)
        RI.install_sel_capture()          # after the first build (darksirens must be imported by the driver), before the first call
        rr = {nm: RI.evaluate(e2, X[nm], True) for nm in X}
        d = RI.S_of(rr["low"]["log_mu"], rr["low"]["n_eff"]) - RI.S_of(rr["input"]["log_mu"], rr["input"]["n_eff"])
        sd, hb, hbe = halves_sd(rr["low"]["ldw"], rr["input"]["ldw"], e2.n_draw, d, nh, rng)
        w1 = np.exp(rr["low"]["ldw"] - RI.lse(rr["low"]["ldw"]))
        w2 = np.exp(rr["input"]["ldw"] - RI.lse(rr["input"]["ldw"]))
        sd1 = float(RI.N * np.sqrt(max(np.sum(w1 * w1) + np.sum(w2 * w2) - 2 * np.sum(w1 * w2), 0.0)))
        # the largest single-injection weight share at either point (heavy tails)
        wmax = float(max(w1.max(), w2.max()))
        rec["sets"][f.stem] = {"D_sel": d, "minus_own": d - own["D_sel"], "mc_sd_halves": sd, "mc_sd_first_order": sd1,
                               "half_bias": hb, "half_bias_sem": hbe, "max_weight_share": wmax,
                               "checks": [rr[nm]["check_log_mu"] for nm in X],
                               "n_eff": [rr[nm]["n_eff"] for nm in X]}
        z = (d - own["D_sel"]) / np.hypot(sd, own["mc_sd_D_sel_from_halves"])
        rec["sets"][f.stem]["z_vs_own"] = float(z)
        print(f"[r{R}] {f.stem}: D_sel {d:+.4f} minus own {d - own['D_sel']:+.4f}; MC sd halves {sd:.4f} first order "
              f"{sd1:.4f}; z vs own {z:+.2f}; largest weight share {wmax:.2e} ({time.time() - t0:.0f} s)", flush=True)
        del e2, rr
    vals = [(own["D_sel"], own["mc_sd_D_sel_from_halves"])] + [(v["D_sel"], v["mc_sd_halves"]) for v in rec["sets"].values()]
    w = np.array([1 / s ** 2 for _, s in vals])
    best = float(np.sum(w * np.array([v for v, _ in vals])) / w.sum())
    rec["ivw_D_sel"] = best
    rec["ivw_sd"] = float(1 / np.sqrt(w.sum()))
    rec["own_minus_ivw"] = own["D_sel"] - best
    chi2 = float(np.sum(w * (np.array([v for v, _ in vals]) - best) ** 2))
    rec["chi2_dof"] = [chi2, len(vals) - 1]
    print(f"[r{R}] inverse-variance mean of {len(vals)} sets {best:+.4f} +- {rec['ivw_sd']:.4f}; own - mean "
          f"{rec['own_minus_ivw']:+.4f}; chi2 {chi2:.2f} / {len(vals) - 1}", flush=True)
    (RI.OUT / f"injections_alt_r{R}.json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int, nargs="+")
    ap.add_argument("--halves", type=int, default=100)
    a = ap.parse_args()
    for R in a.R:
        main(R, a.halves)
