"""Independent re-implementation (numpy only, no jax, no darksirens, no nocat_eval, no t1/t2/t3 code) of the
no-catalog single-population likelihood, used by the skeptic's verification.

Model (from the events metadata and core's documented density, data/corepop/README.md):
  p(m1, q, chi, z) = [0.1 PL(m1) + 0.9 G(m1; mu_G, sigma_G on [1, 200])] q S_low(q m1; 5, 3) / N(m1)
                     * TN(chi; mu_chi, sigma_chi, [-1, 1]) * dVc/dz (1+z)^-1      on z in [0, 1.1]
  PL = m^-2.3 S_low(m; 5, 3) S_high(m; 80, 10), Planck tapers.
  Detection: Phi(rho_opt - 8), rho_opt = 6.278363879917771 (Mc_det/30)^(5/6) (1000 Mpc / dL).
  PE: Gaussian in (ln Mc_det, ln q, rho, chi) centred on the observed values (flat PE prior there), so
  1/p_pe in (m1det, q, dL, chi) is dL m1det q / rho.
Flat LCDM, Om0 = 0.3075, no radiation.

The ramp: catalogs' dN/dz = n dVc/dz * r(z), r = min(1, z / z_r), z_r = 0.04567907205566146 (GLASS first node).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "6")

import json
import numpy as np
import h5py
from scipy.special import ndtr, logsumexp, log_ndtr
from scipy.integrate import cumulative_trapezoid

C_KMS = 299792.458
OM0 = 0.3075
ZMAX = 1.1
Z_R = 0.04567907205566146
SNR_REF = 6.278363879917771
THRESH = 8.0
N_EV = 1000
FIX = dict(v1=0.1, alpha=2.3, m_min=5.0, m_max=80.0, dm_min=3.0, dm_max=10.0, beta=1.0)
ROOT = "/hildafs/projects/phy230014p/magana/gws-agn/working"
RUNS = (ROOT + "/analyses/analysis_16_production_runs/runs/single_population/no_catalog/complete/"
        "equal_populations/realization_{R}")

# ---------------------------------------------------------------- cosmology (H0 = 1 units: distances in c/H0)
_ZT = np.linspace(0.0, 2.0, 400001)
_ET = np.sqrt(OM0 * (1 + _ZT) ** 3 + 1 - OM0)
_CHIT = cumulative_trapezoid(1.0 / _ET, _ZT, initial=0.0)
_DLT = (1 + _ZT) * _CHIT


def E(z):
    return np.sqrt(OM0 * (1 + z) ** 3 + 1 - OM0)


def chi_u(z):
    return np.interp(z, _ZT, _CHIT)


def z_of_dlu(dlu):
    return np.interp(dlu, _DLT, _ZT)


def dl_mpc(z, H0):
    return (C_KMS / H0) * (1 + z) * chi_u(z)


def log_pz_unnorm(z):
    """ln[dVc/dz (1+z)^-1] up to the (c/H0)^3 4 pi constant (cancels between merger and selection terms)."""
    c = chi_u(z)
    return 2 * np.log(np.maximum(c, 1e-300)) - np.log(E(z)) - np.log1p(z)


def ramp(z):
    return np.minimum(1.0, z / Z_R)


# ---------------------------------------------------------------- mass model
def s_low(m, mmin, dm):
    d = m - mmin
    out = np.zeros_like(m, dtype=float)
    inside = (d > 0) & (d < dm)
    dd = d[inside]
    ex = dm / dd + dm / (dd - dm)
    ex = np.clip(ex, -700, 700)
    out[inside] = 1.0 / (np.exp(ex) + 1.0)
    out[d >= dm] = 1.0
    return out


def s_high(m, mmax, dm):
    d = mmax - m
    out = np.zeros_like(m, dtype=float)
    inside = (d > 0) & (d < dm)
    dd = d[inside]
    ex = dm / dd + dm / (dd - dm)
    ex = np.clip(ex, -700, 700)
    out[inside] = 1.0 / (np.exp(ex) + 1.0)
    out[d >= dm] = 1.0
    return out


def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def _gl_segments(edges, n):
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        x, w = _gl(a, b, n)
        xs.append(x)
        ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


# PL normaliser on [5, 80] (fixed parameters) -- GL with many nodes on segments
_xm, _wm = _gl_segments(np.array([5, 5.5, 6, 6.5, 7, 7.5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 72, 74, 76, 78, 79, 80.]), 200)
Z_PL = float(np.sum(_wm * _xm ** (-FIX["alpha"]) * s_low(_xm, 5, 3) * s_high(_xm, 80, 10)))
# I(m) = int_5^m x S_low(x) dx on [5, 8]; beyond 8 it is I8 + (m^2 - 64)/2
_XI = np.linspace(5.0, 8.0, 300001)
_II = cumulative_trapezoid(_XI * s_low(_XI, 5, 3), _XI, initial=0.0)
I8 = float(_II[-1])


def I_pair(m1):
    m1 = np.asarray(m1, float)
    out = np.where(m1 >= 8.0, I8 + 0.5 * (m1 ** 2 - 64.0), np.interp(np.minimum(m1, 8.0), _XI, _II))
    return np.where(m1 > 5.0, out, 0.0)


def log_pm1(m1, mu_G, sigma_G):
    pl = m1 ** (-FIX["alpha"]) * s_low(m1, 5, 3) * s_high(m1, 80, 10) / Z_PL
    gn = ndtr((200 - mu_G) / sigma_G) - ndtr((1 - mu_G) / sigma_G)
    g = np.exp(-0.5 * ((m1 - mu_G) / sigma_G) ** 2) / (np.sqrt(2 * np.pi) * sigma_G * gn)
    g = np.where((m1 >= 1) & (m1 <= 200), g, 0.0)
    with np.errstate(divide="ignore"):
        return np.log(FIX["v1"] * pl + (1 - FIX["v1"]) * g)


def log_ptn(chi, mu, sig):
    nrm = ndtr((1 - mu) / sig) - ndtr((-1 - mu) / sig)
    out = -0.5 * ((chi - mu) / sig) ** 2 - np.log(np.sqrt(2 * np.pi) * sig * nrm)
    return np.where(np.abs(chi) <= 1, out, -np.inf)


# ---------------------------------------------------------------- selection quadrature
class Selection:
    """mu(theta) = int p(m1, m2, z) Phi(rho_opt - 8); A(theta) = same with (1 - r(z)) on z < z_r.
    p normalised: mass density to 1 (checked), p_z to 1 on [0, ZMAX]."""

    def __init__(self, nm=32, nz=32):
        m1e = np.array([5, 6, 7, 8, 10, 12, 15, 20, 24, 27, 30, 32, 34, 36, 38, 40, 43, 47, 52, 60, 70, 75, 80,
                        90, 110, 140, 200.])
        self.m1, self.w1 = _gl_segments(m1e, nm)
        M1, M2, W = [], [], []
        x8, w8 = _gl(-1, 1, nm)
        for m1, w1 in zip(self.m1, self.w1):
            segs = [(5.0, min(8.0, m1))] + ([(8.0, m1)] if m1 > 8 else [])
            for a, b in segs:
                if b - a <= 0:
                    continue
                x = 0.5 * (b - a) * x8 + 0.5 * (b + a)
                w = 0.5 * (b - a) * w8
                M1.append(np.full(nm, m1))
                M2.append(x)
                W.append(w * w1)
        self.M1 = np.concatenate(M1)
        self.M2 = np.concatenate(M2)
        self.Wq = np.concatenate(W)
        self.mc = (self.M1 * self.M2) ** 0.6 / (self.M1 + self.M2) ** 0.2
        self.pair = self.M2 * s_low(self.M2, 5, 3) / I_pair(self.M1)   # p(m2 | m1)
        ze = np.concatenate([np.linspace(0, Z_R, 5), [0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7,
                                                       0.8, 0.9, 1.0, 1.1]])
        self.z, self.wz = _gl_segments(ze, nz)
        lpz = log_pz_unnorm(self.z)
        self.pz = np.exp(lpz) * self.wz
        self.pz /= self.pz.sum()
        self.below = self.z < Z_R
        self.def_w = np.where(self.below, 1.0 - self.z / Z_R, 0.0)   # 1 - r(z)

    def mass_weights(self, mu_G, sigma_G):
        return np.exp(log_pm1(self.M1, mu_G, sigma_G)) * self.pair * self.Wq

    def pdet_z(self, H0, mu_G, sigma_G, zsel=None):
        """mass-averaged detection probability at each z node."""
        wm = self.mass_weights(mu_G, sigma_G)
        z = self.z if zsel is None else zsel
        out = np.empty(z.size)
        mc23 = (self.mc / 30.0) ** (5.0 / 6.0)
        for k, zz in enumerate(z):
            rho = SNR_REF * mc23 * (1 + zz) ** (5.0 / 6.0) * 1000.0 / dl_mpc(zz, H0)
            out[k] = np.sum(wm * ndtr(rho - THRESH))
        return out, wm.sum()

    def terms(self, H0, mu_G, sigma_G):
        pd, mnorm = self.pdet_z(H0, mu_G, sigma_G)
        mu = np.sum(self.pz * pd)
        A = np.sum(self.pz * pd * self.def_w)
        n_below = np.sum(self.pz * pd * self.below)          # detected share below z_r, volume law
        n_below_r = np.sum(self.pz * pd * self.below * (1 - self.def_w))
        return dict(mu=mu, A=A, eps=A / mu, mass_norm=mnorm, frac_below=n_below / mu,
                    frac_below_ramp=n_below_r / (mu - A))


# ---------------------------------------------------------------- events and PE samples
def load_events(R, suffix="_corepop"):
    f = h5py.File(f"{ROOT}/data/seed{R}/events/events{suffix}.h5", "r")
    t = f["truth"]
    ev = {k: t[k][:] for k in ("obs_lnmc", "obs_lnq", "obs_rho", "obs_chieff", "obs_sig_lnmc", "obs_sig_lnq",
                               "obs_sigma_rho", "obs_sig_chieff", "z", "dl", "obs_dL", "snr_obs")}
    f.close()
    return ev


def draw_pe(ev, idx, K, rng):
    """K samples per merger in idx from the analytic PE posterior (untruncated; support enforced by weights)."""
    n = len(idx)
    lnmc = ev["obs_lnmc"][idx, None] + ev["obs_sig_lnmc"][idx, None] * rng.standard_normal((n, K))
    lnq = ev["obs_lnq"][idx, None] + ev["obs_sig_lnq"][idx, None] * rng.standard_normal((n, K))
    rho = ev["obs_rho"][idx, None] + ev["obs_sigma_rho"][idx, None] * rng.standard_normal((n, K))
    chi = ev["obs_chieff"][idx, None] + ev["obs_sig_chieff"][idx, None] * rng.standard_normal((n, K))
    ok = (lnq <= 0) & (rho > 0) & (np.abs(chi) <= 1)
    mc = np.exp(lnmc)
    q = np.exp(np.minimum(lnq, 0.0))
    m1det = mc * (1 + q) ** 0.2 * q ** (-0.6)
    dL = 1000.0 * SNR_REF * (mc / 30.0) ** (5.0 / 6.0) / np.where(rho > 0, rho, 1.0)
    base = np.log(dL) + np.log(m1det) + np.log(q) - np.log(np.where(rho > 0, rho, 1.0))   # ln 1/p_pe
    base = np.where(ok, base, -np.inf)
    return dict(m1det=m1det, q=q, dL=dL, chi=chi, base=base, K=K)


def log_w(s, H0, mu_G, sigma_G, mu_chi, sigma_chi):
    """per-sample ln w = ln p_pop(m1src, q, z, chi) - ln[(1+z) ddL/dz] + ln 1/p_pe, and z."""
    dlu = s["dL"] * H0 / C_KMS
    z = z_of_dlu(dlu)
    m1s = s["m1det"] / (1 + z)
    q = s["q"]
    m2s = q * m1s
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = (log_pm1(m1s, mu_G, sigma_G) + np.log(q) + np.log(s_low(m2s, 5, 3)) + 2 * np.log(m1s)
              - np.log(I_pair(m1s)) + log_ptn(s["chi"], mu_chi, sigma_chi) + log_pz_unnorm(z))
        ddl = (C_KMS / H0) * (chi_u(z) + (1 + z) / E(z))
        lw = lp - np.log1p(z) - np.log(ddl) + s["base"]
    lw = np.where((z <= ZMAX) & np.isfinite(lw), lw, -np.inf)
    return lw, z


def merger_terms(s, theta):
    """ln Z_i (up to constants) and ln <r>_i for each merger in the sample block."""
    lw, z = log_w(s, *theta)
    lnZ = logsumexp(lw, axis=1) - np.log(s["K"])
    with np.errstate(divide="ignore"):
        lr = logsumexp(lw + np.log(ramp(z)), axis=1) - logsumexp(lw, axis=1)
    return lnZ, lr


# ---------------------------------------------------------------- stored nested points
def stored(R):
    out = {}
    for part in (1, 2):
        d = np.load(RUNS.format(R=R) + f"/nested_{part}/samples.npz", allow_pickle=True)
        for k in ("samples", "logl", "blob"):
            out.setdefault(k, []).append(d[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def ridge_point(st, h0, half=1.0):
    m = (np.abs(st["samples"][:, 0] - h0) < half) & (st["logl"] > -1e299)
    i = np.where(m)[0][np.argmax(st["logl"][m])]
    return i
