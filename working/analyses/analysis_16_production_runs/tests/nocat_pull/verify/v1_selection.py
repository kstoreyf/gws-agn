"""Step 1: my own selection quadrature. Convergence, mass normalisation, and ln mu against the stored blob
log_mu (production injection estimate, which carries a constant 4 pi in its proposal density) at the stored
ridge points of all ten realizations."""
import json, time, sys
import numpy as np
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/verify")
import vlib as V

REAL = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
t0 = time.time()
S32 = V.Selection(32, 32)
S48 = V.Selection(48, 48)
out = {"convergence": [], "points": {}}
for th in [(67.74, 35.0, 5.0), (57.0, 35.6, 5.2), (50.0, 36.0, 5.5), (95.0, 34.0, 4.6)]:
    a, b = S32.terms(*th), S48.terms(*th)
    out["convergence"].append({"theta": th, "lnmu32": float(np.log(a["mu"])), "lnmu48": float(np.log(b["mu"])),
                               "NA32": 1000 * a["A"] / a["mu"], "NA48": 1000 * b["A"] / b["mu"],
                               "massnorm32": a["mass_norm"], "massnorm48": b["mass_norm"]})
    print(out["convergence"][-1], flush=True)
print("setup+conv", time.time() - t0, flush=True)
offs = []
for R in REAL:
    st = V.stored(R)
    rows = []
    for h in (52.0, 57.0, 62.0, 67.74, 72.0, 77.0, 85.0, 95.0):
        i = V.ridge_point(st, h)
        x = st["samples"][i]
        tr = S32.terms(x[0], x[1], x[2])
        lm_blob = st["blob"][i, 3]
        rows.append({"target": h, "x": x.tolist(), "logl": float(st["logl"][i]), "blob": st["blob"][i].tolist(),
                     "lnmu_quad": float(np.log(tr["mu"])), "offset": float(lm_blob - np.log(tr["mu"])),
                     "NA": float(1000 * tr["eps"]), "frac_below": float(tr["frac_below"]),
                     "frac_below_ramp": float(tr["frac_below_ramp"])})
        offs.append(rows[-1]["offset"])
    out["points"][str(R)] = rows
    print(R, [round(r["offset"], 4) for r in rows], [round(r["NA"], 3) for r in rows], flush=True)
offs = np.array(offs)
out["offset_mean"] = float(offs.mean()); out["offset_sd"] = float(offs.std(ddof=1))
out["ln4pi"] = float(np.log(4 * np.pi))
print("offset mean", offs.mean(), "sd", offs.std(ddof=1), "ln 4pi", np.log(4 * np.pi))
json.dump(out, open("/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/verify/results/v1_selection.json", "w"), indent=1)
print("done", time.time() - t0)
