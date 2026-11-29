#!/usr/bin/env python
"""Test 3, global check: fresh merger sets from the STATED generative model, analysed with the production
likelihood at two fixed ridge points.

Each set: 1000 detected mergers. Host redshift from
    law "volume": p(z) ~ dV_c/dz (1+z)^-1 on [0, 1]  (what the no-catalog likelihood assumes), or
    law "ramp":   the same times the GLASS ramp z/0.0457 below 0.0457 (what the catalogs realise);
isotropic sky; (m1, q, chi) from the generator's own draw_source_population (core route); the generator's
observe_v3 / detect_v3 (rho_obs >= 8); PE from the generator's posterior_samples_v3 at 8000 samples and the
production post-processing (mc_redraw.postprocess, load_store). Each set is analysed with realization 100's
model (same injections) at
    P57 = (H0 57.0, mu_G 35.6, sigma_G 5.2, mu_chi 0, sigma_chi 0.1)     (the mean ridge near 57)
    P67 = the inputs (67.74, 35.0, 5.0, 0, 0.1)
with the production redshift law ("core") and with the ramp ("ramp_low"); also with the selection term
replaced by the exact quadrature (t3_selection_quadrature.ln_mu), which removes the injection set altogether.
The real realizations are evaluated at the same two points (mode "real").

    $PY t3_mock_check.py mock <law> <first_set> <n_sets>
    $PY t3_mock_check.py real
Output: results/mock_<law>_<k>.json, results/real_fixed_points.json
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t3lib as T  # noqa: E402
import numpy as np  # noqa: E402
import t3_selection_quadrature as Q  # noqa: E402

P57 = {"H0": 57.0, "mu_G": 35.6, "sigma_G": 5.2, "mu_chi": 0.0, "sigma_chi": 0.1}
P67 = {"H0": 67.74, "mu_G": 35.0, "sigma_G": 5.0, "mu_chi": 0.0, "sigma_chi": 0.1}
NS = 8000
ROOT = 3_311_2026          # this test's stream root


def draw_z(rng, n, law):
    zg = np.linspace(0.0, 1.0, 400001)
    cos = draw_z.cos
    dens = cos.dV(zg, 67.74) / (1 + zg)
    if law == "ramp":
        dens = dens * np.where(zg < T.ZB1, zg / T.ZB1, 1.0)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(zg))])
    cdf /= cdf[-1]
    return np.interp(rng.uniform(size=n), cdf, zg)


def make_set(k, law, nobs=1000):
    import mc_redraw as M
    g = M.generator()
    gmd = g.import_gmd(M.GMD_WORKTREE)
    grids = M.zdl_grids()
    pop = gmd.PopulationConfig(gamma=0.0)
    code = {"volume": 1, "ramp": 2}[law]
    rng = np.random.default_rng(np.random.SeedSequence([ROOT, code, k]))
    rng_c = np.random.default_rng(np.random.SeedSequence([ROOT, code, k, 0x4350]))
    keep = {kk: [] for kk in M.OBS_KEYS}
    ztrue = []
    n = 0
    ntry = 150_000
    while n < nobs:
        z = draw_z(rng, ntry, law)
        ra = rng.uniform(0, 2 * np.pi, ntry)
        dec = np.arcsin(rng.uniform(-1, 1, ntry))
        src = g.draw_source_population(gmd, rng, ntry, pop, np.zeros(ntry, bool), rng_pair_core=rng_c)
        dl = gmd._interp_dl(z, grids)
        obs = g.observe_v3(rng, src["m1"] * (1 + z), src["m2"] * (1 + z), src["chi"], dl, ra, dec)
        det = (obs["rho"] >= g.SNR_THRESHOLD) & src["in_core_support"]
        for kk in M.OBS_KEYS:
            keep[kk].append(obs[kk][det])
        ztrue.append(z[det])
        n += int(det.sum())
    obs = {kk: np.concatenate(v)[:nobs] for kk, v in keep.items()}
    ztrue = np.concatenate(ztrue)[:nobs]
    post = g.posterior_samples_v3(rng, obs, NS)
    post = M.postprocess(post, nobs, NS)
    return post, ztrue


def evaluate(lk, fs, mg, cos, gw_pe=None):
    out = {}
    for name, f in fs.items():
        for pn, p in (("P57", P57), ("P67", P67)):
            r = lk.call(f, p, gw_pe=gw_pe)
            out[f"{name}_{pn}"] = {k: r[k] for k in ("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr",
                                                       "sum_ln_Z", "logl_unguarded")}
    lq = {pn: {law: Q.ln_mu(mg, cos, p["H0"], p["mu_G"], p["sigma_G"], law=law) for law in ("none", "ramp_low")}
          for pn, p in (("P57", P57), ("P67", P67))}
    D = {}
    for name, law in (("core", "none"), ("ramp_low", "ramp_low")):
        a, b = out[f"{name}_P57"], out[f"{name}_P67"]
        D[name] = a["logl"] - b["logl"]
        # selection replaced by the exact quadrature (and no selection Monte Carlo terms); PE half-variance kept
        D[name + "_quad"] = (a["sum_ln_Z"] + 0.5 * a["pe_var"] - 1000 * lq["P57"][law]) - \
                            (b["sum_ln_Z"] + 0.5 * b["pe_var"] - 1000 * lq["P67"][law])
    return out, lq, D


def main():
    mode = sys.argv[1]
    ev = T.NE.Evaluator(100, quiet=True)
    lk = T.Likelihood(ev)
    fs = {"core": lk.make(), "ramp_low": lk.make(extra_z=T.ramp_log_low)}
    mg, cos = Q.MassGrid(), Q.Cosmo()
    draw_z.cos = cos
    if mode == "real":
        res = {"P57": P57, "P67": P67, "realizations": {}}
        for R in T.NE.REALIZATIONS:
            evR = ev if R == 100 else T.NE.Evaluator(R, quiet=True)
            lkR = lk if R == 100 else T.Likelihood(evR)
            fsR = fs if R == 100 else {"core": lkR.make(), "ramp_low": lkR.make(extra_z=T.ramp_log_low)}
            out, lq, D = evaluate(lkR, fsR, mg, cos)
            res["realizations"][R] = {"values": out, "ln_mu_quad": lq, "D": D}
            print(f"real R{R} D:", {k: round(v, 4) for k, v in D.items()}, flush=True)
            if R != 100:
                del evR, lkR, fsR
            T.jdump(res, HERE / "results" / "real_fixed_points.json")
        return
    law, k0, nk = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    import mc_redraw as M
    from darksirens.runtime_binding import bind_analysis
    _, attrs, _, _ = M.read_event_set(ev.cfg["events_file"])
    for k in range(k0, k0 + nk):
        t0 = time.time()
        post, ztrue = make_set(k, law)
        store = M.load_store(ev.m.ds, post, attrs, 1000, NS)
        b = bind_analysis(ev.m.an, events=store, injections=ev.m.inj_store, max_likelihood_variance=20.0,
                          sel_batch_size=5000, pe_event_block=5, selection_neff_soft_guard=False)
        t1 = time.time()
        out, lq, D = evaluate(lk, fs, mg, cos, gw_pe=b.gw_pe)
        res = {"law": law, "set": k, "n_z_lt_0.0457": int(np.sum(ztrue < T.ZB1)), "z_median": float(np.median(ztrue)),
               "values": out, "ln_mu_quad": lq, "D": D, "seconds_make_bind": t1 - t0, "seconds_eval": time.time() - t1}
        T.jdump(res, HERE / "results" / f"mock_{law}_{k:03d}.json")
        print(f"mock {law} set {k}: n(z<0.0457)={res['n_z_lt_0.0457']} D:", {kk: round(v, 4) for kk, v in D.items()},
              f"({t1 - t0:.0f}+{time.time() - t1:.0f} s)", flush=True)
        del store, b, post


if __name__ == "__main__":
    main()
