#!/usr/bin/env python
"""Test 3, ingredients C-E (selection side): the detected fraction mu(Lambda, H0) by deterministic quadrature,
independent of the injection set, its proposal density and core's selection code.

    mu(Lambda, H0) = int_0^zcut dz p_V(z) (1+z)^(gamma-1) e^{x(z)} int dm1 dm2 p(m1, m2 | Lambda)
                         Phi( rho_opt(Mc_src (1+z), d_L(z; H0)) - 8 )

with the generator's detection rule (rho_obs = rho_opt + N(0,1) >= 8, rho_opt = 6.27836 (Mc_det/30)^(5/6)
(1000 Mpc/d_L)), core's powerlaw+peak density written out in numpy with exact normalisations (power law
m^-2.3 with Planck tapers on [5, 80] widths 3 and 10; Gaussian on [1, 200]; pairing q^beta S(q m1; 5, 3) on
(5/m1, 1] normalised per m1; spin integrates out because detection does not depend on spin), flat LCDM
(Om0 0.3075), zcut = 1.1 (core's grid end) and x(z) = 0 (the production redshift law) or the GLASS ramps.

Gauss-Legendre on segments: m1 [5, 8, 70, 80, 200] (taper edges), m2 in [5, min(8, m1)] and [8, m1], z on
[0, 0.0457, 0.1, 0.2, 0.3, 0.45, 0.7, 1.1]; convergence checked by doubling every rule.

Input: results/redshift_law_R<R>.json (the ridge points and core's injection log_mu at each, per variant).
Output: results/selection_quadrature.json: per realization and point ln mu_quad, ln mu_inj, and
    N [ (ln mu_inj - ln mu_quad)(P) - (ln mu_inj - ln mu_quad)(P_ref) ]  (P_ref the ridge point at 67.74)
the selection-side error of -N ln mu relative to the ridge point at the input.
No jax.
"""
import json
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
C = 299792.458
OM0 = 0.3075
SNR_REF = 6.278363879917771
ZB1, ZHI, ZEND = 0.04567907205566146, 0.9230328747190797, 1.001641516391505
FIX = dict(v1=0.1, alpha=2.3, m_min=5.0, m_max=80.0, dm_min=3.0, dm_max=10.0, beta=1.0)


def sfl(m, mmin, dm):
    """core's sfilter_low (Planck taper, exponent cap 130)."""
    m = np.asarray(m, float)
    d = m - mmin
    sd = np.where(d > 0, np.maximum(d, 1e-140), 1.0)
    x = sd - dm
    mag = np.maximum(np.abs(x), 1e-140)
    xf = np.where(x < 0, -mag, mag)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        e = np.clip(dm / sd + dm / xf, -130, 130)
        s = 1 / (np.exp(e) + 1)
    s = np.where(m <= mmin, 0.0, s)
    return np.where(m >= mmin + dm, 1.0, s)


def sfh(m, mmax, dm):
    return sfl(2 * mmax - np.asarray(m, float), mmax, dm)   # mirror image of the low taper


def gl(a, b, n):
    x, w = leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def gl_segments(edges, n):
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            x, w = gl(a, b, n)
            xs.append(x)
            ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


class MassGrid:
    """Nodes (m1, m2) and weights of int dm1 dm2 p(m1, m2 | mu_G, sigma_G) (exactly normalised density)."""

    def __init__(self, n1=96, n2=48):
        self.n1, self.n2 = n1, n2
        self.m1, self.w1 = gl_segments([5.0, 8.0, 70.0, 80.0, 200.0], n1)
        # the power law (fixed): exact normalisation
        mm, ww = gl_segments([5.0, 8.0, 70.0, 80.0], 4 * n1)
        upl = lambda m: sfl(m, 5, 3) * sfh(m, 80, 10) * m ** -2.3  # noqa: E731
        self.Zpl = float(np.sum(ww * upl(mm)))
        self.pl = upl(self.m1) / self.Zpl
        # pairing nodes per m1: m2 in [5, min(8, m1)] and [8, m1]; density q^beta S(m2) / (m1 N(m1))
        rows_m2, rows_w = [], []
        for m1 in self.m1:
            segs = [5.0, 8.0, m1] if m1 > 8.0 else [5.0, 0.5 * (5.0 + m1), m1]
            x, w = gl_segments(segs, n2)
            rows_m2.append(x)
            rows_w.append(w)
        self.m2 = np.array(rows_m2)              # (n_m1, 2 n2) (one segment duplicated as empty if m1 <= 8)
        wq = np.array(rows_w)
        u = (self.m2 / self.m1[:, None]) ** FIX["beta"] * sfl(self.m2, 5, 3)
        norm = np.sum(wq * u, axis=1)            # int dm2 q^beta S = m1 N(m1)
        self.pair_w = wq * u / norm[:, None]     # sums to 1 over m2 for every m1
        q = self.m2 / self.m1[:, None]
        self.mc = self.m1[:, None] * q ** 0.6 / (1 + q) ** 0.2

    def weights(self, mu_G, sigma_G):
        g = np.exp(-0.5 * ((self.m1 - mu_G) / sigma_G) ** 2) / (
            sigma_G * np.sqrt(2 * np.pi) * (ndtr((200 - mu_G) / sigma_G) - ndtr((1 - mu_G) / sigma_G)))
        pm1 = 0.1 * self.pl + 0.9 * g
        return (self.w1 * pm1)[:, None] * self.pair_w


class Cosmo:
    def __init__(self, zmax=1.3, n=1_300_000):
        z = np.linspace(0, zmax, n + 1)
        ie = 1 / np.sqrt(OM0 * (1 + z) ** 3 + 1 - OM0)
        self.z = z
        self.chi = np.concatenate([[0], np.cumsum(0.5 * (ie[1:] + ie[:-1]) * np.diff(z))])  # in c/H0 units

    def r(self, z, H0):
        return np.interp(z, self.z, self.chi) * C / H0

    def dV(self, z, H0):   # per steradian; shape only matters
        return C * self.r(z, H0) ** 2 / (H0 * np.sqrt(OM0 * (1 + z) ** 3 + 1 - OM0))


def xlaw(z, kind):
    z = np.asarray(z, float)
    if kind == "none":
        return np.ones_like(z)
    out = np.where(z < ZB1, z / ZB1, 1.0)
    if kind == "ramp_both":
        out = out * np.where(z > ZHI, np.clip((ZEND - z) / (ZEND - ZHI), 0, 1), 1.0)
    return out


def ln_mu(mg, cos, H0, mu_G, sigma_G, law="none", nz=48, zcut=1.1, gamma=0.0):
    edges = [0.0, ZB1, 0.1, 0.2, 0.3, 0.45, 0.7, 0.9, ZHI, ZEND, zcut]
    edges = sorted(set(e for e in edges if e <= zcut))
    z, wz = gl_segments(edges, nz)
    W = mg.weights(mu_G, sigma_G)
    mc56 = (mg.mc / 30.0) ** (5.0 / 6.0)
    dl = (1 + z) * cos.r(z, H0)
    k = SNR_REF * (1 + z) ** (5.0 / 6.0) * 1000.0 / dl
    pdet = np.array([np.sum(W * ndtr(kk * mc56 - 8.0)) for kk in k])
    f = cos.dV(z, H0) * (1 + z) ** (gamma - 1) * xlaw(z, law) * pdet
    # normalise p_V on [0, 1.1] (core's grid) -- an H0-independent constant in shape
    zn, wn = gl_segments([0, 0.1, 0.3, 0.6, 1.1], 64)
    norm = np.sum(wn * cos.dV(zn, H0))
    return float(np.log(np.sum(wz * f) / norm))


def main():
    cos = Cosmo()
    mg = MassGrid()
    mg2 = MassGrid(n1=192, n2=96)
    out = {"convergence": {}, "realizations": {}}
    # convergence at two points
    for (H0, mu, sg) in ((57.0, 35.6, 5.3), (67.74, 35.0, 5.0), (95.0, 34.0, 5.0)):
        a = ln_mu(mg, cos, H0, mu, sg)
        b = ln_mu(mg2, cos, H0, mu, sg, nz=96)
        out["convergence"][f"{H0},{mu},{sg}"] = {"ln_mu": a, "ln_mu_doubled": b, "diff": b - a}
        print("convergence", H0, mu, sg, a, b, b - a, flush=True)
    N = 1000
    variants = {"core": "none", "ramp_low": "ramp_low", "ramp_both": "ramp_both"}
    for f in sorted((HERE / "results").glob("redshift_law_R*.json")):
        d = json.loads(f.read_text())
        R = d["realization"]
        pts = d["points"]
        iref = [j for j, p in enumerate(pts) if p["target"] == 67.74][0]
        rr = {}
        for v, law in variants.items():
            rows = d["variants"][v]
            lq = [ln_mu(mg, cos, p["point"]["H0"], p["point"]["mu_G"], p["point"]["sigma_G"], law=law) for p in pts]
            li = [r["log_mu"] for r in rows]
            diff = np.array(li) - np.array(lq)
            rr[v] = {"H0": [p["point"]["H0"] for p in pts], "ln_mu_quad": lq, "ln_mu_inj": li,
                     "inj_minus_quad": diff.tolist(),
                     "N_times_diff_rel_ref": (N * (diff - diff[iref])).tolist(),
                     "n_eff": [r["n_eff"] for r in rows]}
            print(R, v, " ".join(f"{p['point']['H0']:.1f}:{N * (diff[j] - diff[iref]):+.3f}"
                                 for j, p in enumerate(pts)), flush=True)
        out["realizations"][R] = rr
    (HERE / "results" / "selection_quadrature.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
