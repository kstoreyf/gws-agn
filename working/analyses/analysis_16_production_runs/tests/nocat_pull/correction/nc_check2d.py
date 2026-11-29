#!/usr/bin/env python
"""Check (c) against the two-dimensional tables (numpy only).

    python nc_check2d.py [DEGREE]   ->  results/check2d_c_<run>.json for every results/check_c_<run>.json with a table2d

c at each of the 40 samples is the number check (c) of the H0 tables computed with the production program (deterministic: the same
program at the same point gives the same number). Here it is compared with the (H0, mu_G) table at the sample, evaluated as the
paper's reader does (per-row polynomial fit in mu_G about the centre, coefficients and centre cubic splines in H0, mu_G - centre held
to the span). The difference is then regressed on the four nuisance offsets from the table's windowed means at the sample's H0;
residual_effect_90 = slope x the 90% range (5% to 95%) of that offset among the 40 samples: what a remaining dependence is worth.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nc_assemble as AS  # noqa: E402  (fit2d)

NU = ("mu_G", "sigma_G", "mu_chi", "sigma_chi")
D = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for f in sorted(glob.glob(str(HERE / "results" / "check_c_*.json"))):
    d = json.loads(Path(f).read_text())
    run = d["run"]
    p2 = HERE / "results" / f"table2d_{run.replace('/', '__')}.json"
    if not p2.exists():
        continue
    t2 = json.loads(p2.read_text())
    fit = AS.fit2d(t2, D)
    H = np.array([r["H0"] for r in t2["rows"]])
    m = CubicSpline(H, fit["center"])
    A = [CubicSpline(H, col) for col in np.asarray(fit["coef"]).T]
    span = np.asarray(fit["span"])

    def c2(h, mu):
        x = np.clip(mu - m(h), -np.interp(h, H, span), np.interp(h, H, span))
        return float(sum(a(h) * x ** k for k, a in enumerate(A)))
    others = {p: np.array([r["others"][p] for r in t2["rows"]]) for p in NU if p != "mu_G"}
    rows, X = [], []
    for r in d["rows"]:
        pt = r["point"]
        diff = r["c_at_sample"] - c2(pt["H0"], pt["mu_G"])
        rows.append({"index": r["index"], "H0": pt["H0"], "mu_G": pt["mu_G"], "c_at_sample": r["c_at_sample"], "diff": diff,
                     "posterior_weight": r["posterior_weight"]})
        X.append([pt["mu_G"] - float(m(pt["H0"]))] + [pt[p] - np.interp(pt["H0"], H, others[p]) for p in NU if p != "mu_G"])
    y = np.array([x["diff"] for x in rows])
    X = np.array(X)
    coef = np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0]
    rng90 = np.percentile(X, 95, axis=0) - np.percentile(X, 5, axis=0)
    res = {"run": run, "degree": D, "n": len(rows), "rows": rows, "max_abs_diff": float(np.max(np.abs(y))),
           "rms_diff": float(np.sqrt(np.mean(y ** 2))), "mean_diff": float(y.mean()),
           "residual_slopes": dict(zip(NU, coef[1:].tolist())), "residual_effect_90": dict(zip(NU, (coef[1:] * rng90).tolist()))}
    # what the remaining (linear) dependence would do: the run's samples reweighted by the 2-D table, and by the table plus the fitted term
    S, Wt = [], []
    for part in sorted((HERE.parents[2] / "runs" / run).glob("nested_[0-9]")):
        z = np.load(part / "samples.npz")
        assert [str(v) for v in z["names"]] == ["H0", *NU]
        w = np.asarray(z["weights"], float)
        S.append(np.asarray(z["samples"], float))
        Wt.append(w / w.sum())
    nparts = len(S)
    S, Wt = np.concatenate(S), np.concatenate(Wt) / nparts
    ok = Wt > 0
    base = np.array([c2(h_, mu_) for h_, mu_ in zip(S[ok, 0], S[ok, 1])])
    off = np.stack([S[ok, 1] - m(S[ok, 0])] + [S[ok, 2 + j] - np.interp(S[ok, 0], H, others[p]) for j, p in enumerate(NU[1:])], 1)

    def wq(x, w, qs=(0.05, 0.5, 0.95)):
        o = np.argsort(x)
        c = np.cumsum(w[o]) - 0.5 * w[o]
        return np.interp(qs, c / c[-1], x[o])
    for tag, lc in (("table2d", base), ("table2d_plus_residual_term", base + off @ coef[1:])):
        w = Wt[ok] * np.exp(lc - lc.max())
        res[tag] = {"H0": wq(S[ok, 0], w).tolist(), "mu_G": wq(S[ok, 1], w).tolist()}
    res["shift_H0_median_residual_term"] = res["table2d_plus_residual_term"]["H0"][1] - res["table2d"]["H0"][1]
    res["shift_mu_G_median_residual_term"] = res["table2d_plus_residual_term"]["mu_G"][1] - res["table2d"]["mu_G"][1]
    print("   the remaining term would move the H0 median by %+.3f and the mu_G median by %+.3f"
          % (res["shift_H0_median_residual_term"], res["shift_mu_G_median_residual_term"]))
    (HERE / "results" / f"check2d_c_{run.replace('/', '__')}.json").write_text(json.dumps(res, indent=1))
    print(run, f"degree {D}: max |diff| {res['max_abs_diff']:.4f}, rms {res['rms_diff']:.4f}, mean {res['mean_diff']:+.4f};",
          "remaining effect over the 90% range:", {k: round(v, 3) for k, v in res["residual_effect_90"].items()})
