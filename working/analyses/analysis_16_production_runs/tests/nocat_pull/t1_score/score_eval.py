#!/usr/bin/env python
"""T1, step 1: finite-difference gradient and curvature of the production ln L at the inputs, per merger.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python score_eval.py R [R ...] [--redraw 1]

For each realization R, with the run's own model (nocat_eval.Evaluator: events, the production redraw of 8000
samples, the run's injections), evaluate at
    the inputs x0 (summary.json truth),
    x0 +- h_k e_k and x0 +- (h_k/2) e_k         (k = 5 parameters; gradient at two steps, Richardson),
    x0 + s_k h_k e_k + s_l h_l e_l, s = +-1      (all 10 pairs; mixed second derivatives),
and keep, at every point, the scalars (logl, lnL, pe_var, n_eff, log_mu, sel_corr, sum_ln_Z) and per merger
ln_Z and var_ln_Z.  With --redraw K also the centre and x0 +- h_k e_k with the independent production redraw K
(the driver's --redraw-index K) for the Monte Carlo part of the per-merger gradients.  With --nsamp M ONLY the
centre and x0 +- h_k e_k with M samples per merger (the run's 8000 are the first 8000 of them).
    -> results/score_R<R>.npz  (and results/score_R<R>_redraw<K>.npz, results/score_R<R>_nsamp<M>.npz)
Resumable: points already in the npz are not re-evaluated.
"""
import sys
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/"
                   "tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402  (before jax)

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
STEP = np.array([1.0, 0.05, 0.03, 0.0005, 0.0006])     # ~0.1 x the marginal posterior sd of each parameter
SCAL = ("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr", "sum_ln_Z", "logl_unguarded")


def design(x0, h, pairs=True, half=True):
    pts, tags = [x0.copy()], ["c"]
    for k in range(5):
        for s in (+1, -1):
            x = x0.copy(); x[k] += s * h[k]; pts.append(x); tags.append(f"{k}{'+' if s > 0 else '-'}")
        if half:
            for s in (+1, -1):
                x = x0.copy(); x[k] += s * h[k] / 2; pts.append(x); tags.append(f"{k}{'+' if s > 0 else '-'}h")
    if pairs:
        for k in range(5):
            for l in range(k + 1, 5):
                for sk in (+1, -1):
                    for sl in (+1, -1):
                        x = x0.copy(); x[k] += sk * h[k]; x[l] += sl * h[l]; pts.append(x)
                        tags.append(f"{k}{'+' if sk > 0 else '-'}{l}{'+' if sl > 0 else '-'}")
    return np.array(pts), tags


def run(R, redraw=0, nsamp=None):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / (f"score_R{R}.npz" if not redraw else f"score_R{R}_redraw{redraw}.npz")
    if nsamp:
        f = OUT / f"score_R{R}_nsamp{nsamp}.npz"
    x0 = np.array([NE.truth(R)[k] for k in NE.NAMES])
    X, tags = design(x0, STEP, pairs=not (redraw or nsamp), half=not (redraw or nsamp))
    P = len(X)
    rec = {k: np.full(P, np.nan) for k in SCAL}
    rec["ln_Z"] = np.full((P, 1000), np.nan)
    rec["var_ln_Z"] = np.full((P, 1000), np.nan)
    rec["done"] = np.zeros(P, bool)
    if f.exists():
        z = np.load(f)
        if list(z["tags"]) == tags and np.allclose(z["X"], X):
            for k in rec:
                rec[k] = z[k].copy()
            print(f"[R{R}] resuming: {int(rec['done'].sum())}/{P} done", flush=True)
    if rec["done"].all():
        return
    t0 = time.time()
    ev = NE.Evaluator(R, redraw_index=redraw or None, nsamp=nsamp, quiet=True)
    print(f"[R{R} redraw {redraw}] {ev!r}; setup {ev.setup_seconds:.1f} s; cpus {NE.CPUS}", flush=True)
    for j in range(P):
        if rec["done"][j]:
            continue
        r = ev.at_array(X[j])
        for k in SCAL:
            rec[k][j] = r[k]
        rec["ln_Z"][j], rec["var_ln_Z"][j] = r["ln_Z"], r["var_ln_Z"]
        rec["done"][j] = True
        if j == 0 or j % 10 == 0 or j == P - 1:
            print(f"[R{R} redraw {redraw}] {j + 1}/{P} {tags[j]} logl {r['logl']:.6f} ({r['seconds']:.1f} s; "
                  f"{time.time() - t0:.0f} s)", flush=True)
            np.savez(f, X=X, tags=np.array(tags), x0=x0, step=STEP, R=R, redraw=redraw, **rec,
                     meta=json.dumps({"evaluator": repr(ev), "cfg_events": ev.cfg["events_file"],
                                      "cfg_inj": ev.cfg["injections_files"], "redraw_key": ev.cfg["redraw_key"]}))
    np.savez(f, X=X, tags=np.array(tags), x0=x0, step=STEP, R=R, redraw=redraw, **rec,
             meta=json.dumps({"evaluator": repr(ev), "cfg_events": ev.cfg["events_file"],
                              "cfg_inj": ev.cfg["injections_files"], "redraw_key": ev.cfg["redraw_key"]}))
    print(f"[R{R} redraw {redraw}] -> {f} ({time.time() - t0:.0f} s)", flush=True)
    del ev


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int, nargs="+")
    ap.add_argument("--redraw", type=int, default=0, help="also run the gradient with this redraw index")
    ap.add_argument("--nsamp", type=int, default=0, help="ONLY the step-h gradient at this sample number")
    a = ap.parse_args()
    if a.nsamp:
        for R in a.R:
            run(R, nsamp=a.nsamp)
        sys.exit(0)
    for R in a.R:
        run(R)
    if a.redraw:
        for R in a.R:
            run(R, a.redraw)
