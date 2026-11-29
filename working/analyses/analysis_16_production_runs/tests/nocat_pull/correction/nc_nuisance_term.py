#!/usr/bin/env python
"""How much the nuisance dependence of c, which the c(H0) table leaves out, moves a nested run's posterior.

For each run with a check (c) (results/check_c_<run>.json): least-squares fit of the 40 differences c(sample) - c_table(H0)
on the offsets of the nuisance parameters from the table's values at the sample's H0 (linear, with intercept); then the run's
stored samples reweighted (A) by exp(c_table(H0)) as the paper does, (B) by exp(c_table(H0) + slope . offset). Medians and 90%
intervals of H0 and mu_G under A and B, weighted quantiles of the parts' averaged weights. numpy only.
    python nc_nuisance_term.py  ->  results/nuisance_term.json
"""
import glob
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "runs"
NU = ("mu_G", "sigma_G", "mu_chi", "sigma_chi")


def wq(x, w, qs=(0.05, 0.5, 0.95)):
    o = np.argsort(x)
    c = np.cumsum(w[o]) - 0.5 * w[o]
    return np.interp(qs, c / c[-1], x[o])


def stored(run):
    S, W = [], []
    parts = sorted((RUNS / run).glob("nested_[0-9]"))
    for p in parts:
        z = np.load(p / "samples.npz")
        assert [str(x) for x in z["names"]] == ["H0", *NU]
        w = np.asarray(z["weights"], float)
        S.append(np.asarray(z["samples"], float))
        W.append(w / w.sum())
    return np.concatenate(S), np.concatenate(W) / len(W)


out = {}
for f in sorted(glob.glob(str(HERE / "results" / "check_c_*.json"))):
    d = json.loads(Path(f).read_text())
    run = d["run"]
    t = json.loads((HERE / "results" / f"table_{run.replace('/', '__')}.json").read_text())
    H = np.asarray(t["H0_nodes"])
    nu = {p: np.asarray([r["point"][p] for r in t["nodes"]]) for p in NU}
    X = np.array([[r["point"][p] - np.interp(r["point"]["H0"], H, nu[p]) for p in NU] for r in d["rows"]])
    y = np.array([r["diff"] for r in d["rows"]])
    A = np.c_[np.ones(len(y)), X]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    S, W = stored(run)
    sp = CubicSpline(H, t["c"])
    off = np.stack([S[:, 1 + j] - np.interp(S[:, 0], H, nu[p]) for j, p in enumerate(NU)], 1)
    ok = W > 0
    res = {"slopes_per_unit": dict(zip(NU, coef[1:].tolist())), "intercept": float(coef[0]),
           "fit_residual_sd": float(np.std(y - A @ coef, ddof=5)), "diff_sd": float(np.std(y, ddof=1))}
    for tag, lc in (("table", sp(S[:, 0])), ("table_plus_nuisance_term", sp(S[:, 0]) + off @ coef[1:])):
        w = np.where(ok, W * np.exp(lc - lc[ok].max()), 0.0)
        w /= w.sum()
        res[tag] = {p: wq(S[:, j], w).tolist() for j, p in ((0, "H0"), (1, "mu_G"))}
    res["shift_H0_median"] = res["table_plus_nuisance_term"]["H0"][1] - res["table"]["H0"][1]
    res["shift_mu_G_median"] = res["table_plus_nuisance_term"]["mu_G"][1] - res["table"]["mu_G"][1]
    out[run] = res
    print(run, {k: round(v, 3) for k, v in res["slopes_per_unit"].items()}, "resid sd %.3f (diff sd %.3f)" % (res["fit_residual_sd"], res["diff_sd"]),
          "dH0 %+.3f dmuG %+.3f" % (res["shift_H0_median"], res["shift_mu_G_median"]))
(HERE / "results" / "nuisance_term.json").write_text(json.dumps(out, indent=1))
