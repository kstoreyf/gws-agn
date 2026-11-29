#!/usr/bin/env python
"""Collect test 3's results into results/summary.json and print the tables of README.md. No jax."""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RS = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)


def load(p):
    return json.loads(Path(p).read_text())


def ms(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else float("nan"),
            "se": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan"), "sum": float(x.sum()),
            "n": int(x.size)}


def main():
    S = {}
    # A. redshift law and B. cosmology tables at the stored ridge points
    rows = []
    for R in RS:
        p = RES / f"redshift_law_R{R}.json"
        if not p.exists():
            continue
        d = load(p)
        D = {v: d["D"][v]["logl"] for v in d["D"]}
        real = RES / f"realized_law_R{R}.json"
        if real.exists():
            D["realized"] = load(real)["D_realized"]
        pts = d["points"]
        i57 = [j for j, q in enumerate(pts) if q["target"] == 57.0][0]
        i67 = [j for j, q in enumerate(pts) if q["target"] == 67.74][0]
        prod_vs_stored = max(abs(d["variants"]["prod"][j]["logl"] - q["stored_logl"]) for j, q in enumerate(pts))
        core_vs_prod = max(abs(d["variants"]["core"][j]["logl"] - d["variants"]["prod"][j]["logl"])
                           for j in range(len(pts)))
        # profile of the ramp's contribution relative to the ridge point at 67.74
        prof = {v: [d["variants"][v][j]["logl"] - d["variants"]["core"][j]["logl"]
                    - (d["variants"][v][i67]["logl"] - d["variants"]["core"][i67]["logl"]) for j in range(len(pts))]
                for v in ("ramp_low", "fine")}
        rows.append({"R": R, "H0_57": pts[i57]["point"]["H0"], "H0_67": pts[i67]["point"]["H0"], "D": D,
                     "prod_vs_stored_max": prod_vs_stored, "core_vs_prod_max": core_vs_prod,
                     "H0_ladder": [q["point"]["H0"] for q in pts], "ramp_profile": prof["ramp_low"],
                     "fine_profile": prof["fine"]})
    S["ridge_points"] = rows
    if rows:
        keys = rows[0]["D"].keys()
        S["ridge_D_stats"] = {k: ms([r["D"][k] for r in rows if k in r["D"]]) for k in keys}
        S["ridge_dD_stats"] = {k: ms([r["D"][k] - r["D"]["core"] for r in rows if k in r["D"]])
                               for k in keys if k != "core"}
        print("ridge points: D per realization (core / ramp_low / realized / fine):")
        for r in rows:
            print(f"  R{r['R']}  H0 {r['H0_57']:.2f} vs {r['H0_67']:.2f}:  {r['D']['core']:+.3f}  {r['D']['ramp_low']:+.3f}  "
                  f"{r['D'].get('realized', float('nan')):+.3f}  {r['D']['fine']:+.3f}   "
                  f"(prod-stored {r['prod_vs_stored_max']:.1e}, core-prod {r['core_vs_prod_max']:.1e})")
        for k, v in S["ridge_D_stats"].items():
            print(f"  D {k:10s} mean {v['mean']:+.3f} sd {v['sd']:.3f} sum {v['sum']:+.3f}")
        for k, v in S["ridge_dD_stats"].items():
            print(f"  D({k}) - D(core): mean {v['mean']:+.3f} se {v['se']:.3f} sum {v['sum']:+.3f}")
        # summed profile of the ramp contribution over the H0 ladder
        lad = np.array([r["ramp_profile"] for r in rows])
        S["ramp_profile_sum"] = {"targets": [52, 57, 62, 67.74, 72, 77, 85, 95], "sum": lad.sum(0).tolist(),
                                 "mean": lad.mean(0).tolist()}
        print("  ramp contribution vs H0 ladder (sum over realizations, rel. to 67.74):",
              " ".join(f"{t}:{v:+.2f}" for t, v in zip(S["ramp_profile_sum"]["targets"], S["ramp_profile_sum"]["sum"])))
    # C/E. selection side
    p = RES / "selection_quadrature.json"
    if p.exists():
        d = load(p)
        sel = []
        for R, rr in d["realizations"].items():
            c = rr["core"]
            j57 = int(np.argmin(np.abs(np.array(c["H0"]) - 57)))
            sel.append(-c["N_times_diff_rel_ref"][j57])
        S["selection_contribution_to_D"] = ms(sel)
        S["selection_contribution_per_R"] = sel
        S["quadrature_convergence"] = d["convergence"]
        print("selection side: contribution to D (injections vs exact quadrature):",
              " ".join(f"{x:+.3f}" for x in sel), "mean %+.3f se %.3f" % (np.mean(sel), np.std(sel, ddof=1) / np.sqrt(len(sel))))
    pd = sorted(glob.glob(str(RES / "pdraw_R*.json")))
    if pd:
        S["pdraw"] = {load(f)["realization"]: {"D_contribution": load(f)["D_contribution"],
                                               "ln_rho": load(f)["ln_rho_stats"],
                                               "stated_reproduced_max_rel": load(f)["stated_mass_reconstruction_smoothness"]}
                      for f in pd}
        print("pdraw:", S["pdraw"])
    # global checks
    real = RES / "real_fixed_points.json"
    if real.exists():
        d = load(real)
        S["real_fixed_points"] = {k: ms([d["realizations"][R]["D"][k] for R in d["realizations"]])
                                  for k in ("core", "core_quad", "ramp_low", "ramp_low_quad")}
        S["real_fixed_points_per_R"] = {R: d["realizations"][R]["D"] for R in d["realizations"]}
    for law in ("volume", "ramp"):
        fs = sorted(glob.glob(str(RES / f"mock_{law}_*.json")))
        if fs:
            ds = [load(f) for f in fs]
            S[f"mock_{law}"] = {k: ms([x["D"][k] for x in ds]) for k in ("core", "core_quad", "ramp_low", "ramp_low_quad")}
            S[f"mock_{law}"]["n_z_lt_0.0457"] = ms([x["n_z_lt_0.0457"] for x in ds])
    print("fixed points P57 = (57, 35.6, 5.2, 0, 0.1), P67 = inputs: mean D (sd, n)")
    for k in ("real_fixed_points", "mock_volume", "mock_ramp"):
        if k in S:
            print(f"  {k:18s} " + "  ".join(f"{m}: {S[k][m]['mean']:+.3f} ({S[k][m]['sd']:.3f}, {S[k][m]['n']})"
                                            for m in ("core", "core_quad", "ramp_low", "ramp_low_quad")))
    p = RES / "noiseless.json"
    if p.exists():
        d = load(p)
        S["noiseless"] = {law: {m: {k: v for k, v in d["laws"][law][m].items() if k != "D_quad_sets"}
                                for m in ("core", "ramp_low")} for law in d["laws"]}
        print("noiseless:", json.dumps(S["noiseless"], indent=1))
    (RES / "summary.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
