#!/usr/bin/env python
"""Checks (b) and (c) of the redshift-law tables (nc_tables.py must have written the run's table).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 $PY nc_checks.py b R [R ...]      # check (b), SingleNone realizations
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 $PY nc_checks.py c RUN [RUN ...]  # check (c), nested runs

(b) For realization R of the single population with no catalog on equal-population mergers: c at the two ridge points of the
    independent numpy verification (verify/results/v3_ramp_R<R>.json, points ridge_57 and ridge_67.74, its full five-parameter
    points) with this evaluator, against the verification's own c there (its own PE samples, selection quadrature and cosmology);
    and the table's c(57) - c(67.74) (cubic spline) against the verification's c(ridge_57) - c(ridge_67.74).
(c) For a nested run: 40 stored nested samples drawn by posterior weight (without replacement, seed fixed), c at each sample's own
    point against the run's table interpolated at the sample's H0 (cubic spline): the largest absolute difference.
Output: results/check_b_R<R>.json, results/check_c_<run>.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nc_lib as NC  # noqa: E402  (before jax)

import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

OUT = HERE / "results"
VER = HERE.parent / "verify" / "results"
SINGLE = "single_population/no_catalog/complete/equal_populations/realization_{R}"


def table(run):
    return json.loads((OUT / f"table_{NC.slug(run)}.json").read_text())


def check_b(R):
    run = SINGLE.format(R=R)
    t = table(run)
    sp = CubicSpline(t["H0_nodes"], t["c"])
    v = json.loads((VER / f"v3_ramp_R{R}.json").read_text())
    ev = NC.RunEval(run)
    rows = {}
    for k in ("ridge_57", "ridge_67.74"):
        x = v["points"][k]["x"]
        pt = dict(zip(NC.NE.NAMES, map(float, x)))
        r = ev.c(pt)
        rows[k] = {"point": pt, "c_mine": r["c"], "c_mine_lnL_only": r["c_lnL"], "c_verify": float(v["points"][k]["c"]),
                   "c_table_at_H0": float(sp(pt["H0"]))}
    a, b = rows["ridge_57"], rows["ridge_67.74"]
    res = {"R": R, "run": run, "points": rows,
           "dc_mine_at_verify_points": a["c_mine"] - b["c_mine"],
           "dc_verify": a["c_verify"] - b["c_verify"],
           "dc_table_57_67p74": float(sp(57.0) - sp(67.74)),
           "dc_table_at_verify_H0": a["c_table_at_H0"] - b["c_table_at_H0"],
           "verify_ramp_dD": v.get("ramp_dD")}
    NC.jdump(res, OUT / f"check_b_R{R}.json")
    print(f"R{R}: dc mine at verify's points {res['dc_mine_at_verify_points']:+.4f}, verify {res['dc_verify']:+.4f}; "
          f"table c(57)-c(67.74) {res['dc_table_57_67p74']:+.4f}", flush=True)


def check_c(run, n=40):
    t = table(run)
    sp = CubicSpline(t["H0_nodes"], t["c"])
    st = NC.stored_nested(run)
    ok = np.where(st["logl"] > -1e299)[0]
    w = np.exp(st["lnw"][ok] - st["lnw"][ok].max())
    w /= w.sum()
    rng = np.random.default_rng([20261129, 3])
    pick = rng.choice(ok, n, replace=False, p=w)
    ev = NC.RunEval(run)
    rows = []
    for i in pick:
        pt = dict(zip(st["names"], map(float, st["samples"][i])))
        r = ev.c(pt)
        rows.append({"index": int(i), "part": int(st["part"][i]), "point": pt, "posterior_weight": float(np.exp(st["lnw"][i])),
                     "c_at_sample": r["c"], "c_table": float(sp(pt["H0"])), "diff": r["c"] - float(sp(pt["H0"])),
                     "guarded": r["guarded_prod"] or r["guarded_w"]})
    d = np.array([x["diff"] for x in rows])
    res = {"run": run, "n": n, "rows": rows, "max_abs_diff": float(np.max(np.abs(d))), "mean_diff": float(d.mean()),
           "sd_diff": float(d.std(ddof=1)), "H0_range": [float(min(x["point"]["H0"] for x in rows)), float(max(x["point"]["H0"] for x in rows))],
           "posterior_weighted_mean_diff": float(np.sum([x["posterior_weight"] * x["diff"] for x in rows]) /
                                                 np.sum([x["posterior_weight"] for x in rows]))}
    NC.jdump(res, OUT / f"check_c_{NC.slug(run)}.json")
    print(f"{run}: c at 40 samples vs table: max |diff| {res['max_abs_diff']:.4f}, mean {res['mean_diff']:+.4f}, sd {res['sd_diff']:.4f}; "
          f"H0 {res['H0_range']}", flush=True)


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    for a in args:
        if what == "b":
            check_b(int(a))
        else:
            check_c(a)
