#!/usr/bin/env python
"""Test 3, ingredients A (redshift law) and B (cosmology tables), on the production events and injections.

For each realization: ridge points (the stored nested point of largest logl within +-1 of H0 = 52, 57, 62,
67.74, 72, 77, 85, 95), then at every point
  prod      the production likelihood (shared tool; must equal the stored logl)
  core      this module's re-assembly with the production arithmetic (must equal prod)
  ramp_low  p(z) with the GLASS ramp below z = 0.0457 (the catalogs' dN/dz = n dV_c/dz z/0.0457 there)
  ramp_both both GLASS ramps (also z in [0.923, 1.0016], zero beyond)
  fine      production redshift law, but an independent fine flat-LCDM table for z(d_L), dV_c/dz, dd_L/dz
  fine_ramp fine + ramp_both
Output: results/redshift_law_R<R>.json

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 $PY t3_redshift_law.py 100 101 ...
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t3lib as T  # noqa: E402  (before jax)
import numpy as np  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

VARIANTS = {
    "core": dict(extra_z=None, cosmo="core"),
    "ramp_low": dict(extra_z=T.ramp_log_low, cosmo="core"),
    "ramp_both": dict(extra_z=T.ramp_log, cosmo="core"),
    "fine": dict(extra_z=None, cosmo="fine"),
    "fine_ramp": dict(extra_z=T.ramp_log, cosmo="fine"),
}
KEYS = ("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr", "sum_ln_Z", "logl_unguarded")


def main(Rs):
    for R in Rs:
        R = int(R)
        ev = T.NE.Evaluator(R, quiet=True)
        lk = T.Likelihood(ev)
        pts = T.ridge_points(R)
        res = {"realization": R, "points": pts, "variants": {}}
        prod = []
        for p in pts:
            r = ev.at(p["point"])
            prod.append({k: r[k] for k in KEYS})
            print(f"R{R} prod H0={p['point']['H0']:.3f} logl={r['logl']:.6f} stored={p['stored_logl']:.6f} "
                  f"diff={r['logl'] - p['stored_logl']:.2e}", flush=True)
        res["variants"]["prod"] = prod
        lnZ_core = {}
        for name, kw in VARIANTS.items():
            f = lk.make(**kw)
            rows = []
            for j, p in enumerate(pts):
                r = lk.call(f, p["point"])
                rows.append({k: r[k] for k in KEYS})
                if name == "core":
                    lnZ_core[j] = r["ln_Z"]
                else:
                    rows[-1]["max_abs_dlnZ_vs_core"] = float(np.max(np.abs(r["ln_Z"] - lnZ_core[j])))
                print(f"R{R} {name:9s} H0={p['point']['H0']:.3f} logl={r['logl']:.6f} "
                      f"d_vs_prod={r['logl'] - prod[j]['logl']:+.6f} s={r['seconds']:.1f}", flush=True)
            res["variants"][name] = rows
        # D = logl(ridge near 57) - logl(ridge near 67.74), per variant
        i57 = [j for j, p in enumerate(pts) if p["target"] == 57.0][0]
        i67 = [j for j, p in enumerate(pts) if p["target"] == 67.74][0]
        res["D"] = {v: {k: rows[i57][k] - rows[i67][k] for k in ("logl", "lnL", "sum_ln_Z", "sel_corr")}
                    for v, rows in res["variants"].items()}
        T.jdump(res, OUT / f"redshift_law_R{R}.json")
        print(f"R{R} D:", {v: round(d['logl'], 4) for v, d in res["D"].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
