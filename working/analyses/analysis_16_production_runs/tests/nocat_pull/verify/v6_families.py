"""Step 6: is the deficit of nearby mergers (the GLASS ramp) also in the other two merger families the brief lists
(host-dependent populations; host-dependent with the observed-like spectrum)? Counts of detected mergers by TRUE z
against my quadrature's prediction for each family's own two-class population, volume law and ramp law."""
import json, os, sys
import numpy as np
from scipy.special import ndtr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as V

HERE = os.path.dirname(os.path.abspath(__file__))


def pdet_family(pop, H0, z, nm=32):
    a, mmin, mmax, dmn, dmx, wG, mu, sg, beta = (pop[k] for k in ("alpha", "m_min", "m_max", "dm_min", "dm_max",
                                                                   "wG", "mu_G", "sigma_G", "beta"))
    e = [mmin, mmin + dmn, mmax - dmx, mmax, 200.0] + [mu + k * sg for k in range(-6, 7)] + [8, 10, 15, 20, 30, 50, 70, 120]
    e = np.unique(np.clip(e, mmin, 200.0))
    m1, w1 = V._gl_segments(e, nm)
    pl = m1 ** (-a) * V.s_low(m1, mmin, dmn) * V.s_high(m1, mmax, dmx)
    pl /= np.sum(w1 * pl)
    g = np.exp(-0.5 * ((m1 - mu) / sg) ** 2)
    g /= np.sum(w1 * g)
    pm1 = (1 - wG) * pl + wG * g
    x, w = np.polynomial.legendre.leggauss(nm)
    M1, M2, W = [], [], []
    for mm, ww in zip(m1, w1):
        if mm <= mmin:
            continue
        segs = [(mmin, min(mmin + dmn, mm))] + ([(mmin + dmn, mm)] if mm > mmin + dmn else [])
        xs, ws = [], []
        for lo, hi in segs:
            xs.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo)); ws.append(0.5 * (hi - lo) * w)
        xs, ws = np.concatenate(xs), np.concatenate(ws)
        dens = xs ** beta * V.s_low(xs, mmin, dmn)
        nrm = np.sum(ws * dens)
        if nrm <= 0:
            continue
        M1.append(np.full(xs.size, mm)); M2.append(xs); W.append(ww * pm1[m1 == mm][0] * ws * dens / nrm)
    M1, M2, W = map(np.concatenate, (M1, M2, W))
    mc = (M1 * M2) ** 0.6 / (M1 + M2) ** 0.2
    out = np.array([np.sum(W * ndtr(V.SNR_REF * (mc * (1 + zz) / 30) ** (5 / 6) * 1000 / V.dl_mpc(zz, H0) - 8))
                    for zz in z])
    return out / W.sum()


FAM = {
    "host_dependent": dict(file="events_marked_dmu0p10_dmuG5_corepop.h5",
                           base=dict(alpha=2.3, m_min=5.0, m_max=80.0, dm_min=3.0, dm_max=10.0, wG=0.9, mu_G=35.0,
                                     sigma_G=5.0, beta=1.0), mu_agn=40.0),
    "host_dependent_obslike": dict(file="events_marked_dmu0p10_dmuG5_obslike.h5",
                                   base=dict(alpha=3.5, m_min=5.0, m_max=87.0, dm_min=4.9, dm_max=0.01, wG=0.092,
                                             mu_G=34.0, sigma_G=3.6, beta=1.1), mu_agn=39.0),
    "equal_populations": dict(file="events_corepop.h5",
                              base=dict(alpha=2.3, m_min=5.0, m_max=80.0, dm_min=3.0, dm_max=10.0, wG=0.9, mu_G=35.0,
                                        sigma_G=5.0, beta=1.0), mu_agn=35.0),
}
zf = np.concatenate([np.linspace(1e-5, 0.2, 801), np.linspace(0.2005, 1.1, 1800)])
pz = np.exp(V.log_pz_unnorm(zf))
edges = [0, 0.02, 0.03, V.Z_R, 0.06, 0.08, 0.1, 0.15]
out = {"edges": edges}
for name, fam in FAM.items():
    gal = pdet_family(fam["base"], 67.74, zf)
    agn = pdet_family(dict(fam["base"], mu_G=fam["mu_agn"]), 67.74, zf)
    dens = pz * (0.7 * gal + 0.3 * agn)
    res = {}
    for law, r in (("volume", np.ones_like(zf)), ("ramp", V.ramp(zf))):
        d = dens * r
        cdf = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(zf))]); cdf /= cdf[-1]
        res[law] = (1000 * np.diff(np.interp(edges, zf, cdf))).tolist() + [1000 * (1 - np.interp(edges[-1], zf, cdf))]
    obs = []
    for s in list(range(100, 104)) + list(range(105, 121)):
        fn = f"{V.ROOT}/data/seed{s}/events/{fam['file']}"
        if os.path.exists(fn):
            import h5py
            with h5py.File(fn, "r") as f:
                z = f["truth/z"][:]
            obs.append(np.histogram(z, edges + [10])[0])
    obs = np.array(obs)
    n = len(obs)
    tot = obs.sum(0)
    below = int(tot[:3].sum())
    pv, pr = np.array(res["volume"]), np.array(res["ramp"])
    out[name] = dict(n_sets=n, observed_total=tot.tolist(), below_zr_observed=below,
                     below_zr_volume=float(n * pv[:3].sum()), below_zr_ramp=float(n * pr[:3].sum()),
                     z_volume=float((below - n * pv[:3].sum()) / np.sqrt(n * pv[:3].sum())),
                     z_ramp=float((below - n * pr[:3].sum()) / np.sqrt(n * pr[:3].sum())),
                     pred_volume_per1000=pv.round(3).tolist(), pred_ramp_per1000=pr.round(3).tolist())
    print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[name].items()
                 if k in ("n_sets", "below_zr_observed", "below_zr_volume", "below_zr_ramp", "z_volume", "z_ramp")}, flush=True)
json.dump(out, open(HERE + "/results/v6_families.json", "w"), indent=1)
