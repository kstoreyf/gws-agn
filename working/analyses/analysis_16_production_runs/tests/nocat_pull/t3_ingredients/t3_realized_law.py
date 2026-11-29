#!/usr/bin/env python
"""Test 3, ingredient A, last step: the production events analysed with each realization's REALISED host
redshift law (results/catalog_dndz.npz: the complete catalogs' true-z dN/dz over n dV_c/dz, 0.7 GAL + 0.3 AGN),
i.e. the GLASS ramp below 0.0457 plus the clipping excess of the biased tracers in the nearest shells plus the
shell-to-shell clustering. Bins: GAL 0.0025 and AGN 0.01 above z = 0.0457; below it the ramp z/0.0457 times each
tracer's realised normalisation on [0, 0.0457) (the counts there are too few to bin finely); 1 beyond z = 0.7.
Evaluated at the ridge points of results/redshift_law_R<R>.json. Output: results/realized_law_R<R>.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t3lib as T  # noqa: E402
import numpy as np  # noqa: E402


def realized_modulation(R):
    d = np.load(HERE / "results" / "catalog_dndz.npz")
    e = d["edges"]
    vb = d["bin_volume_Mpc3"]
    zc = 0.5 * (e[1:] + e[:-1])
    rb = d["ramp_bin"]
    out = {}
    norms = {}
    for t, coarse in (("gal", 1), ("agn", 4)):
        r = d[f"R{t}_{R}"]
        low = zc < T.ZB1
        # below ZB1: ramp shape x realised normalisation of that range (relative to the ramp's expectation)
        norm_low = np.sum(r[low] * vb[low]) / np.sum(rb[low] * vb[low])
        rr = r.copy()
        rr[low] = rb[low] * norm_low
        norms[t] = float(norm_low)
        # above ZB1: merge `coarse` bins (volume-weighted mean)
        hi = np.where(~low)[0]
        for a in range(hi[0], len(rr), coarse):
            sl = slice(a, min(a + coarse, len(rr)))
            rr[sl] = np.sum(r[sl] * vb[sl]) / np.sum(vb[sl])
        out[t] = rr
    mix = 0.7 * out["gal"] + 0.3 * out["agn"]
    # below ZB1 the likelihood uses the continuous ramp z/ZB1 times this normalisation
    return e, mix, 0.7 * norms["gal"] + 0.3 * norms["agn"]


def main(Rs):
    import jax.numpy as jnp
    for R in map(int, Rs):
        e, mix, norm_low = realized_modulation(R)
        zc = 0.5 * (e[1:] + e[:-1])
        low = zc < T.ZB1
        ee = jnp.asarray(e)
        lv = jnp.asarray(np.log(np.where(low, 1.0, mix)))      # above ZB1: binned; below: handled analytically

        def extra(z, ee=ee, lv=lv, norm_low=norm_low):
            i = jnp.clip(jnp.searchsorted(ee, z, side="right") - 1, 0, lv.shape[0] - 1)
            binned = jnp.where(z > ee[-1], 0.0, lv[i])
            ramp = jnp.log(jnp.maximum(z, 1e-300) / T.ZB1) + np.log(norm_low)
            return jnp.where(z < T.ZB1, ramp, binned)

        prev = json.loads((HERE / "results" / f"redshift_law_R{R}.json").read_text())
        pts = prev["points"]
        ev = T.NE.Evaluator(R, quiet=True)
        lk = T.Likelihood(ev)
        f = lk.make(extra_z=extra)
        rows = []
        for j, p in enumerate(pts):
            r = lk.call(f, p["point"])
            rows.append({k: r[k] for k in ("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr", "sum_ln_Z")})
            print(f"R{R} realized H0={p['point']['H0']:.3f} logl={r['logl']:.6f} "
                  f"d_vs_core={r['logl'] - prev['variants']['core'][j]['logl']:+.4f} "
                  f"d_vs_ramp={r['logl'] - prev['variants']['ramp_low'][j]['logl']:+.4f}", flush=True)
        i57 = [j for j, p in enumerate(pts) if p["target"] == 57.0][0]
        i67 = [j for j, p in enumerate(pts) if p["target"] == 67.74][0]
        D = rows[i57]["logl"] - rows[i67]["logl"]
        res = {"realization": R, "norm_low_mix": norm_low,
               "R_mix_ranges": {f"[{lo},{hi})": float(np.mean(mix[(zc >= lo) & (zc < hi)]))
                                for lo, hi in ((0.0457, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.45))},
               "points": pts, "realized": rows, "D_realized": D,
               "D_core": prev["D"]["core"]["logl"], "D_ramp_low": prev["D"]["ramp_low"]["logl"]}
        T.jdump(res, HERE / "results" / f"realized_law_R{R}.json")
        print(f"R{R} D core {res['D_core']:+.4f} ramp {res['D_ramp_low']:+.4f} realized {D:+.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
