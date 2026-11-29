#!/usr/bin/env python
"""Two-dimensional tables c(H0, mu_G) of the NESTED no-catalog runs (29 Nov, second request of the coordinator).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 $PY nc_tables2d.py RUN [RUN ...]

Check (c) of the H0 tables showed that c depends on mu_G at fixed H0 (-0.3 to -1.3 nat per Msun). Here, at each H0 node of the
run's H0 table (50, 52, ..., 100) and at five values of mu_G, c = logl(with W) - logl(production) with the other nuisance
parameters at the same windowed posterior means as the H0 table (nc_lib.nuisance_at). The five mu_G values are
m + d x (-1, -1/2, 0, 1/2, 1): m the windowed posterior-weighted mean (the H0 table's value; its c is reused from the H0 table after
re-evaluating one node to confirm the evaluator gives the same number) and d = max(the distance from m of the posterior-weighted 0.1% and
99.9% quantiles of mu_G in the window, 4 sigma_c), sigma_c the run's posterior sd of mu_G about m(H0) (all samples): the five values span
the stored samples that carry weight at that H0 (the stored points of the first nested iterations, spread over the whole prior with no
weight, are not spanned; the reader holds c constant beyond the span). Output: results/table2d_<run>.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nc_lib as NC  # noqa: E402  (before jax)

import numpy as np  # noqa: E402

OUT = HERE / "results"
FRACS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def window(st, free, h, half=1.0, min_points=20):
    X, L = st["samples"], st["logl"]
    ok = L > -1e299
    iH = free.index("H0")
    w_ = half
    while True:
        sel = ok & (np.abs(X[:, iH] - h) < w_)
        if sel.sum() >= min_points or w_ > 25:
            return sel, w_
        w_ *= 1.5


def table2d(run, force=False):
    out = OUT / f"table2d_{NC.slug(run)}.json"
    if out.exists() and not force:
        print(f"[skip] {out.name} exists", flush=True)
        return
    t0 = time.time()
    t1 = json.loads((OUT / f"table_{NC.slug(run)}.json").read_text())
    ev = NC.RunEval(run)
    st = NC.stored_nested(run)
    free = ev.free
    iG = free.index("mu_G")
    print(f"[{time.strftime('%H:%M:%S')}] {ev}", flush=True)
    # the evaluator gives the H0 table's number at one node (deterministic program)
    r0 = t1["nodes"][len(t1["nodes"]) // 2]
    chk = ev.c(r0["point"])["c"] - r0["c"]
    assert abs(chk) < 1e-9, (run, chk)
    Hn = np.array([r["H0"] for r in t1["nodes"]])
    mn = np.array([r["point"]["mu_G"] for r in t1["nodes"]])
    okw = st["logl"] > -1e299
    wall = np.exp(st["lnw"][okw] - st["lnw"][okw].max())
    wall /= wall.sum()
    resid = st["samples"][okw, iG] - np.interp(st["samples"][okw, free.index("H0")], Hn, mn)
    sig_c = float(np.sqrt(np.sum(wall * (resid - np.sum(wall * resid)) ** 2)))
    rows = []
    for r1 in t1["nodes"]:
        h = r1["H0"]
        sel, w_ = window(st, free, h)
        assert abs(w_ - r1["nuisance_info"]["window"]) < 1e-12, (run, h, w_, r1["nuisance_info"])
        g = st["samples"][sel, iG]
        lw = st["lnw"][sel] - st["lnw"][sel].max()
        wt = np.exp(lw) / np.exp(lw).sum()
        m = float(r1["point"]["mu_G"])
        o = np.argsort(g)
        cw = np.cumsum(wt[o]) - 0.5 * wt[o]
        qlo, qhi = np.interp([0.001, 0.999], cw / cw[-1], g[o])
        d = float(max(m - qlo, qhi - m, 4.0 * sig_c))
        d = float(min(d, m - 20.0, 50.0 - m))                     # inside the prior of mu_G
        vals, cs, terms = [], [], []
        for f in FRACS:
            mu = m + f * d
            if f == 0.0:
                c, tm = float(r1["c"]), None
            else:
                pt = dict(r1["point"], mu_G=float(mu))
                rr = ev.c(pt)
                c, tm = rr["c"], {k: rr[k] for k in ("d_sum_ln_Z", "d_N_log_mu", "d_half_variance", "guarded_prod", "guarded_w")}
            vals.append(float(mu))
            cs.append(c)
            terms.append(tm)
        rows.append({"H0": h, "center": m, "span": d, "mu_G": vals, "c": cs, "terms": terms,
                     "others": {p: float(r1["point"][p]) for p in free if p not in ("H0", "mu_G")},
                     "window": w_, "n_points": int(sel.sum()),
                     "mu_G_weighted_sd": float(np.sqrt(np.sum(wt * (g - np.sum(wt * g)) ** 2))),
                     "mu_G_range": [float(g.min()), float(g.max())]})
        print(f"  H0 {h:5.1f}: mu_G {vals[0]:.2f}..{vals[-1]:.2f}  c " + " ".join(f"{x:+.3f}" for x in cs), flush=True)
    res = {"run": run, "free": free, "fracs": FRACS, "sigma_c": sig_c, "rows": rows, "check_center_reproduced": chk,
           "seconds": time.time() - t0}
    NC.jdump(res, out)
    print(f"[{time.strftime('%H:%M:%S')}] wrote {out.name}; {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for run in [x for x in sys.argv[1:] if not x.startswith("--")]:
        table2d(run, force="--force" in sys.argv)
