#!/usr/bin/env python
"""Test 3, global check with NOISELESS mergers (delta-function posteriors at the true detector-frame values).

40,000 detected mergers per redshift law ("volume": p(z) ~ dV_c/dz (1+z)^-1, the no-catalog model; "ramp": the
same times the GLASS ramp below z = 0.0457, what the catalogs realise), drawn as in t3_mock_check.py (the
generator's draw_source_population, observe_v3, detect_v3: rho_obs = rho_opt + N(0,1) >= 8) but with the true
(m1det, q, d_L, chi) kept as the single posterior sample (prior weight 1). For a delta-function posterior the
merger term is ln p(m1det, q, d_L, chi | Lambda, H0) (core's per-sample weight, production arithmetic), so for a
set of N = 1000
    D = sum_i [ln p_i(P57) - ln p_i(P67)] - N [ln mu(P57) - ln mu(P67)]
with ln mu from realization 100's injections (core) or from the exact quadrature. The 40,000 mergers give 40
independent sets of 1000; the injection term is common to them. P57, P67 as in t3_mock_check.py.
Output: results/noiseless.json
"""
import sys
from collections import namedtuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t3lib as T  # noqa: E402
import numpy as np  # noqa: E402
import t3_selection_quadrature as Q  # noqa: E402
import t3_mock_check as MC  # noqa: E402

Ev = namedtuple("Ev", "m1det q dL chieff pixels prior_wt valid")
ROOT = 3_311_2027


def draw_noiseless(law, n_target, seed):
    import mc_redraw as M
    g = M.generator()
    gmd = g.import_gmd(M.GMD_WORKTREE)
    grids = M.zdl_grids()
    pop = gmd.PopulationConfig(gamma=0.0)
    rng = np.random.default_rng(np.random.SeedSequence([ROOT, seed]))
    rng_c = np.random.default_rng(np.random.SeedSequence([ROOT, seed, 0x4350]))
    cols = {k: [] for k in ("m1det", "q", "dL", "chieff", "z")}
    n = 0
    while n < n_target:
        ntry = 400_000
        z = MC.draw_z(rng, ntry, law)
        ra = rng.uniform(0, 2 * np.pi, ntry)
        dec = np.arcsin(rng.uniform(-1, 1, ntry))
        src = g.draw_source_population(gmd, rng, ntry, pop, np.zeros(ntry, bool), rng_pair_core=rng_c)
        dl = gmd._interp_dl(z, grids)
        obs = g.observe_v3(rng, src["m1"] * (1 + z), src["m2"] * (1 + z), src["chi"], dl, ra, dec, need_sky=False)
        det = (obs["rho"] >= g.SNR_THRESHOLD) & src["in_core_support"]
        cols["m1det"].append((src["m1"] * (1 + z))[det])
        cols["q"].append(src["q"][det])
        cols["dL"].append(dl[det])
        cols["chieff"].append(src["chi"][det])
        cols["z"].append(z[det])
        n += int(det.sum())
    return {k: np.concatenate(v)[:n_target] for k, v in cols.items()}


def main():
    import jax.numpy as jnp
    ev = T.NE.Evaluator(100, quiet=True)
    lk = T.Likelihood(ev)
    mg, cos = Q.MassGrid(), Q.Cosmo()
    MC.draw_z.cos = cos
    fns = {"core": lk.sel_ldw_fn(), "ramp_low": lk.sel_ldw_fn(extra_z=T.ramp_log_low)}
    pts = {"P57": MC.P57, "P67": MC.P67}
    # selection terms (common to every set)
    sel = {}
    n_inj = ev.n_detected
    from scipy.special import logsumexp
    for name, f in fns.items():
        for pn, p in pts.items():
            ldw, _ = f(lk.theta(p), lk.gw_sel)
            ldw = np.asarray(ldw)[:n_inj]
            lmu = float(logsumexp(ldw) - np.log(ev.n_draw))
            w = np.exp(ldw - ldw.max())
            neff = float(w.sum() ** 2 / np.sum(w ** 2))
            law = "none" if name == "core" else "ramp_low"
            sel[f"{name}_{pn}"] = {"ln_mu_inj": lmu, "n_eff_approx": neff,
                                   "ln_mu_quad": Q.ln_mu(mg, cos, p["H0"], p["mu_G"], p["sigma_G"], law=law)}
    print(sel, flush=True)
    out = {"selection": sel, "P57": MC.P57, "P67": MC.P67, "laws": {}}
    N = 1000
    for law, seed in (("volume", 1), ("ramp", 2)):
        d = draw_noiseless(law, 40_000, seed)
        evs = Ev(jnp.asarray(d["m1det"]), jnp.asarray(d["q"]), jnp.asarray(d["dL"]), jnp.asarray(d["chieff"]),
                 jnp.zeros(d["q"].size, dtype=jnp.int32), jnp.ones(d["q"].size), jnp.ones(d["q"].size, bool))
        res = {"n": int(d["q"].size), "frac_z_lt_0.0457": float(np.mean(d["z"] < T.ZB1))}
        for name, f in fns.items():
            lw = {pn: np.asarray(f(lk.theta(p), evs)[0]) for pn, p in pts.items()}
            dl = (lw["P57"] - lw["P67"]).reshape(-1, N)          # 40 sets
            ev_term = dl.sum(axis=1)
            s57, s67 = sel[f"{name}_P57"], sel[f"{name}_P67"]
            D_inj = ev_term - N * (s57["ln_mu_inj"] - s67["ln_mu_inj"])
            D_quad = ev_term - N * (s57["ln_mu_quad"] - s67["ln_mu_quad"])
            res[name] = {"n_nonfinite": int(np.sum(~np.isfinite(lw["P57"])) + np.sum(~np.isfinite(lw["P67"]))),
                         "D_inj_mean": float(D_inj.mean()), "D_inj_sd": float(D_inj.std(ddof=1)),
                         "D_quad_mean": float(D_quad.mean()), "D_quad_sd": float(D_quad.std(ddof=1)),
                         "D_quad_sets": D_quad.tolist()}
            print(law, name, {k: v for k, v in res[name].items() if k != "D_quad_sets"}, flush=True)
        out["laws"][law] = res
        T.jdump(out, HERE / "results" / "noiseless.json")


if __name__ == "__main__":
    main()
