#!/usr/bin/env python
"""Test 3, ingredient E (injection proposal density): is the stored pdraw the density the injections were
drawn from, and how much does its error move -N ln mu along the ridge?

The generator draws the population and targeted branches' (m1src, q, chi) with legacy darksirens' samplers
(exact rejection samplers) and states their density with legacy _mass_spin_pdf, whose normalisations are
trapezoids: the power law on a 500-node mass grid, the Gaussian likewise, the pairing q^beta S(q m1) per m1
on a 200-node q grid (the peak lanes pair at (1, 0.01), a near-step at q = 1/m1 inside one grid cell). This
script recomputes, per detected injection, the stated mass-spin density (checked against the stored
pdraw_population) and the exact one, forms rho_k = pdraw_stored / pdraw_exact (the uniform branch has no
mass factor), and at each ridge point evaluates
    d ln mu = ln [ sum_k w_k rho_k / sum_k w_k ]
with w_k core's selection weights (production arithmetic). Contribution to D: -N [d ln mu(57) - d ln mu(67.74)].
Output: results/pdraw_R<R>.json.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t3lib as T  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from numpy.polynomial.legendre import leggauss  # noqa: E402
from scipy.special import ndtr, logsumexp  # noqa: E402
from scipy.integrate import quad  # noqa: E402

PEAK_FRAC, ALPHA, MMIN, MMAX, DMMIN, DMMAX, MU, SG, BETA = 0.9, 2.3, 5.0, 80.0, 3.0, 10.0, 35.0, 5.0, 1.0
MGRID = np.linspace(1.0, 200.0, 500)
QGRID = np.linspace(0.0, 1.0, 200)


def sfl(m, mmin, dm):   # legacy _sfilter_low (cap 500)
    m = np.asarray(m, float)
    d = m - mmin
    sd = np.where(d > 0, d, 1.0)
    sdm = np.where(np.asarray(dm) > 0, dm, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e = np.clip(sdm / sd + sdm / (sd - sdm), -500, 500)
        s = 1 / (np.exp(e) + 1)
    s = np.where(m <= mmin, 0.0, s)
    return np.where(m >= mmin + dm, 1.0, s)


def sfh(m, mmax, dm):
    m = np.asarray(m, float)
    d = mmax - m
    sd = np.where(d > 0, d, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e = np.clip(dm / sd + dm / (sd - dm), -500, 500)
        s = 1 / (np.exp(e) + 1)
    s = np.where(m >= mmax, 0.0, s)
    return np.where(m <= mmax - dm, 1.0, s)


def upl(m):
    return sfl(m, MMIN, DMMIN) * sfh(m, MMAX, DMMAX) * np.power(np.asarray(m, float), -ALPHA)


def ug(m):
    return np.exp(-0.5 * ((np.asarray(m, float) - MU) / SG) ** 2)


Z_PL_STATED = np.trapz(upl(MGRID), MGRID)
Z_PL_EXACT = sum(quad(lambda m: float(upl(m)), a, b, limit=400, epsabs=0, epsrel=1e-13)[0]
                 for a, b in ((5, 8), (8, 70), (70, 80)))
Z_G_STATED = np.trapz(ug(MGRID), MGRID)
Z_G_EXACT = SG * np.sqrt(2 * np.pi) * (ndtr((200 - MU) / SG) - ndtr((1 - MU) / SG))
XG, WG = leggauss(64)


def pair_norm_stated(m1, mlo, dm, chunk=50_000):
    out = np.empty(m1.size)
    for a in range(0, m1.size, chunk):
        mm = m1[a:a + chunk, None]
        m2g = QGRID[None, :] * mm
        pg = np.where(QGRID > 0, QGRID ** BETA, 0.0)[None, :] * sfl(m2g, mlo, dm)
        pg = np.where(m2g < mlo, 0.0, pg)
        out[a:a + chunk] = np.trapz(pg, QGRID, axis=1)
    return out


def pair_norm_exact(m1, mlo, dm):
    """int_{mlo/m1}^1 q^beta S(q m1) dq, beta = 1: [int_mlo^min(mlo+dm, m1) m2 S dm2 + (m1^2 - (mlo+dm)^2)/2] / m1^2."""
    top = np.minimum(mlo + dm, m1)
    half = 0.5 * (top - mlo)
    mid = 0.5 * (top + mlo)
    nodes = mid[:, None] + half[:, None] * XG[None, :]
    taper = np.sum(WG[None, :] * nodes * sfl(nodes, mlo, dm), axis=1) * half
    flat = np.where(m1 > mlo + dm, 0.5 * (m1 ** 2 - (mlo + dm) ** 2), 0.0)
    return np.where(m1 > mlo, (taper + flat) / m1 ** 2, 0.0)


def mass_density(m1, q, stated):
    zpl = Z_PL_STATED if stated else Z_PL_EXACT
    zg = Z_G_STATED if stated else Z_G_EXACT
    npl = pair_norm_stated(m1, MMIN, DMMIN) if stated else pair_norm_exact(m1, MMIN, DMMIN)
    ng = pair_norm_stated(m1, 1.0, 0.01) if stated else pair_norm_exact(m1, 1.0, 0.01)
    upair_pl = np.where(q * m1 < MMIN, 0.0, q ** BETA * sfl(q * m1, MMIN, DMMIN))
    upair_g = np.where(q * m1 < 1.0, 0.0, q ** BETA * sfl(q * m1, 1.0, 0.01))
    with np.errstate(divide="ignore", invalid="ignore"):
        ppl = np.where(npl > 0, upair_pl / np.where(npl > 0, npl, 1.0), 0.0)
        pg = np.where(ng > 0, upair_g / np.where(ng > 0, ng, 1.0), 0.0)
    return (1 - PEAK_FRAC) * upl(m1) / zpl * ppl + PEAK_FRAC * ug(m1) / zg * pg


def main(Rs):
    out_all = {}
    for R in map(int, Rs):
        cfg = T.NE.load_config(R)
        path = cfg["injections_file"]
        with h5py.File(path, "r") as f:
            c = {k: f[k][:] for k in ("m1src", "m2src", "chieff", "z", "pdraw", "pdraw_population",
                                      "pdraw_uniform", "pdraw_targeted_agn", "branch")}
            mix = (float(f.attrs["proposal_mix_population"]), float(f.attrs["proposal_mix_uniform"]),
                   float(f.attrs["proposal_mix_targeted_agn"]))
        m1, q = c["m1src"], c["m2src"] / c["m1src"]
        recon = np.maximum(mix[0] * c["pdraw_population"] + mix[1] * c["pdraw_uniform"]
                           + mix[2] * c["pdraw_targeted_agn"], 1e-300)
        chk_mix = float(np.max(np.abs(recon / c["pdraw"] - 1)))
        ms_s = mass_density(m1, q, True)
        ms_e = mass_density(m1, q, False)
        # reconstruct the stored population-branch density: my stated mass density x the legacy spin pdf x
        # the legacy z factor (20000-node grid on [0, 2]: interpolated dV_c/dz over its trapezoid,
        # np.gradient Jacobian) -- checks that the stated density is understood exactly
        zg = np.linspace(0.0, 2.0, 20000)
        ft = np.linspace(0.0, 2.0, 2_000_001)
        ie = 1 / np.sqrt(0.3075 * (1 + ft) ** 3 + 0.6925)
        dc_f = np.concatenate([[0], np.cumsum(0.5 * (ie[1:] + ie[:-1]) * np.diff(ft))]) * T.C_KMS / T.H0_FID
        dc = np.interp(zg, ft, dc_f)
        dl = (1 + zg) * dc
        dvc = 4 * np.pi * (T.C_KMS / T.H0_FID) * dc ** 2 / np.sqrt(0.3075 * (1 + zg) ** 3 + 0.6925)
        pz = np.interp(c["z"], zg, dvc) / np.trapz(dvc, zg)
        ddldz = np.interp(c["z"], zg, np.gradient(dl, zg))
        pchi = np.exp(-0.5 * (c["chieff"] / 0.1) ** 2) / (np.sqrt(2 * np.pi) * 0.1 * (ndtr(10.0) - ndtr(-10.0)))
        p_pop_mine = ms_s * pchi * pz / (ddldz * (1 + c["z"])) / (4 * np.pi)
        pos = c["pdraw_population"] > 1e-250
        recon_pop = np.abs(p_pop_mine[pos] / c["pdraw_population"][pos] - 1)
        smooth = float(np.max(recon_pop))
        print(f"R{R}: stated population-branch density reproduced to max rel {smooth:.2e} "
              f"(median {np.median(recon_pop):.2e})", flush=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_ms = np.where(ms_s > 0, ms_e / ms_s, 1.0)
        pdraw_exact = np.maximum(mix[0] * c["pdraw_population"] * r_ms + mix[1] * c["pdraw_uniform"]
                                 + mix[2] * c["pdraw_targeted_agn"] * r_ms, 1e-300)
        ln_rho = np.log(c["pdraw"] / pdraw_exact)
        print(f"R{R}: mixture check {chk_mix:.2e}; stated-mass reconstruction smoothness (99.9% |d ln| between "
              f"z-neighbours) {smooth:.2e}; ln(pdraw_stored/pdraw_exact): mean {ln_rho.mean():.3e} "
              f"sd {ln_rho.std():.3e} min {ln_rho.min():.3e} max {ln_rho.max():.3e}", flush=True)
        # selection weights at the ridge points
        ev = T.NE.Evaluator(R, quiet=True)
        lk = T.Likelihood(ev)
        gs = lk.gw_sel
        n = c["pdraw"].size
        pw = np.asarray(gs.prior_wt)[:n]
        order_chk = float(np.max(np.abs(pw / c["pdraw"] - 1)))
        f = lk.sel_ldw_fn()
        pts = T.ridge_points(R)
        rows = []
        for p in pts:
            ldw, zz = f(lk.theta(p["point"]), gs)
            ldw = np.asarray(ldw)[:n]
            zz = np.asarray(zz)[:n]
            lmu = logsumexp(ldw) - np.log(ev.n_draw)
            dlmu = logsumexp(ldw + ln_rho) - logsumexp(ldw)
            w = np.exp(ldw - ldw.max())
            w /= w.sum()
            rows.append({"H0": p["point"]["H0"], "target": p["target"], "ln_mu": float(lmu), "d_ln_mu": float(dlmu),
                         "share_by_branch": [float(w[c["branch"] == b].sum()) for b in (0, 1, 2)],
                         "share_z_gt_0.923": float(w[zz > T.ZHI].sum()), "n_z_gt_1.0016": int(np.sum(zz > T.ZEND)),
                         "n_beyond_grid": int(np.sum(~np.isfinite(zz))),
                         "share_z_lt_0.0457": float(w[zz < T.ZB1].sum())})
            print(f"R{R} H0={p['point']['H0']:.2f} ln_mu={lmu:.6f} d_ln_mu={dlmu:+.3e} N*d={1000 * dlmu:+.4f} "
                  f"shares(pop,unif,tgt)={[round(x, 3) for x in rows[-1]['share_by_branch']]} "
                  f"z<0.0457:{rows[-1]['share_z_lt_0.0457']:.4f} z>0.923:{rows[-1]['share_z_gt_0.923']:.2e} "
                  f"beyond grid:{rows[-1]['n_beyond_grid']}", flush=True)
        i57 = [j for j, p in enumerate(pts) if p["target"] == 57.0][0]
        i67 = [j for j, p in enumerate(pts) if p["target"] == 67.74][0]
        res = {"realization": R, "injections_file": path, "mixture_check_max_rel": chk_mix,
               "gw_sel_order_check_max_rel": order_chk, "stated_mass_reconstruction_smoothness": smooth,
               "Z_PL_stated_over_exact_minus_1": float(Z_PL_STATED / Z_PL_EXACT - 1),
               "Z_G_stated_over_exact_minus_1": float(Z_G_STATED / Z_G_EXACT - 1),
               "ln_rho_stats": {"mean": float(ln_rho.mean()), "sd": float(ln_rho.std()), "min": float(ln_rho.min()),
                                "max": float(ln_rho.max())},
               "points": rows,
               "D_contribution": float(-1000 * (rows[i57]["d_ln_mu"] - rows[i67]["d_ln_mu"]))}
        print(f"R{R} contribution of the pdraw error to D = {res['D_contribution']:+.4f}", flush=True)
        T.jdump(res, HERE / "results" / f"pdraw_R{R}.json")
        out_all[R] = res["D_contribution"]
    print(out_all)


if __name__ == "__main__":
    main(sys.argv[1:])
