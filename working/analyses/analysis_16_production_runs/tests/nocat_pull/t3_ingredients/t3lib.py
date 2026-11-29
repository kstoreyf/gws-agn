"""Test 3 (ingredients): a re-assembly of the production no-catalog likelihood with swappable ingredients.

Import this module before anything imports jax (it imports the shared tool nocat_eval first, which pins
JAX to the CPU and the process to 6 cores).

    import t3lib as T
    ev = T.NE.Evaluator(R, quiet=True)            # the production model of realization R (shared tool)
    lk = T.Likelihood(ev)                         # re-assembled likelihood on the same bound arrays
    f = lk.make(extra_z=T.ramp_log, cosmo="core") # a compiled variant
    r = lk.call(f, point)                         # dict: lnL, pe_var, n_eff, log_mu, sel_corr, logl, ln_Z, var_ln_Z

Variants (make() keywords):
  extra_z(z) -> additive ln-density in TRUE redshift, applied to the PE samples and to the injections alike
               (the population's redshift law becomes p_V(z) exp(extra_z(z)) (1+z)^(gamma-1));
  cosmo      "core" (core's 500-node distance table, its 1000-node ln dV_c/dz interpolation and its
               analytic dd_L/dz: the production arithmetic) or "fine" (an independent 1.2e6-interval table of
               the flat LCDM comoving distance, ln dV_c/dz = ln[c r^2/(H0 E)] and dd_L/dz = r + (1+z) c/(H0 E)
               from it);
  gw_sel     another bound injection array (e.g. with corrected pdraw), default the run's own.
With extra_z=None, cosmo="core" the result equals the production likelihood (checked in t3_validate.py).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

TOOL = "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool"
if TOOL not in sys.path:
    sys.path.insert(0, TOOL)
import nocat_eval as NE  # noqa: E402  (sets the CPU environment before jax)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")
C_KMS = 299792.458
H0_FID = 67.74
OM0 = 0.3075

# GLASS shell edges of the catalogs (META.json stages.catalogs.shell_edges; the same for every seed: they
# depend only on the cosmology and the 200 Mpc shell thickness). dN/dz = n dV_c/dz exactly on
# [ZB1, ZHI]; linear ramps (glass.linear_windows) on [0, ZB1] and [ZHI, ZEND].
ZB1 = 0.04567907205566146
ZHI = 0.9230328747190797
ZEND = 1.001641516391505


def shell_edges(seed):
    m = json.loads((DATA / f"seed{seed}" / "META.json").read_text())
    return np.asarray(m["stages"]["catalogs"]["shell_edges"], float)


# ----------------------------------------------------------------------------- redshift-law variants
def ramp_log_low(z):
    """ln of the low-z GLASS ramp: ln(z/ZB1) below ZB1, 0 above."""
    import jax.numpy as jnp
    zz = jnp.maximum(z, 1e-300)
    return jnp.where(z < ZB1, jnp.log(zz / ZB1), 0.0)


def ramp_log_high(z):
    """ln of the high-z ramp: ln((ZEND - z)/(ZEND - ZHI)) on [ZHI, ZEND], -inf beyond ZEND."""
    import jax.numpy as jnp
    d = jnp.maximum(ZEND - z, 0.0)
    v = jnp.where(d > 0, jnp.log(jnp.maximum(d, 1e-300) / (ZEND - ZHI)), -jnp.inf)
    return jnp.where(z > ZHI, v, 0.0)


def ramp_log(z):
    return ramp_log_low(z) + ramp_log_high(z)


def binned_log(edges, logvals):
    """A piecewise-constant ln-density modulation on z bins (beyond the bins: the end values)."""
    import jax.numpy as jnp
    e = jnp.asarray(edges)
    v = jnp.asarray(logvals)

    def f(z):
        i = jnp.clip(jnp.searchsorted(e, z, side="right") - 1, 0, v.shape[0] - 1)
        return v[i]
    return f


# ----------------------------------------------------------------------------- fine cosmology table
_FINE = {}


def fine_table(zmax=1.25, n=1_250_000, every=10):
    """Flat LCDM (Om0 0.3075, no radiation) comoving distance at H0_FID on [0, zmax]: cumulative trapezoid on
    n intervals (relative error ~1e-13), kept every `every`-th node."""
    if "z" in _FINE:
        return _FINE
    z = np.linspace(0.0, zmax, n + 1)
    inv_e = 1.0 / np.sqrt(OM0 * (1 + z) ** 3 + 1.0 - OM0)
    r = np.concatenate([[0.0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(z))]) * C_KMS / H0_FID
    _FINE.update(z=z[::every].copy(), r=r[::every].copy())
    _FINE["dL"] = (1 + _FINE["z"]) * _FINE["r"]
    return _FINE


# ----------------------------------------------------------------------------- the likelihood
class Likelihood:
    def __init__(self, ev):
        self.ev = ev
        self.m = ev.m
        self.an = ev.m.an
        self.N = ev.n_events
        self.nsamp = ev.nsamp
        self.n_draw = ev.n_draw
        cfg = ev.cfg
        self.max_var = float(cfg["max_var"])
        self.peb = int(cfg["pe_event_block"])
        self.sel_batch = int(cfg["sel_batch"])
        self.gw_pe = ev.m.b.gw_pe
        self.gw_sel = ev.m.b.gw_selection

    def theta(self, point):
        return self.m.theta({k: float(point[k]) for k in NE.NAMES})

    def make(self, extra_z=None, cosmo="core", extra_z_sel=None, extra_z_pe=None):
        """A compiled variant; extra_z applies to both terms unless extra_z_pe / extra_z_sel are given."""
        import jax
        import jax.numpy as jnp
        from darksirens.cosmology.distances import threads_distance_table, dL_of_z, z_of_dL_precomputed, \
            ddL_of_z, zgrid as distance_zgrid, E
        from darksirens.cosmology.volume import log_comoving_volume_prior, normalized_comoving_volume_grid
        from darksirens.cosmology._grid import zgrid as vol_zgrid
        from darksirens.likelihood.event import reduce_pe_events
        from darksirens.selection.gw import compute_selection_term, selection_log_correction
        from darksirens.population.registry import pop_model_parser
        from darksirens.runtime_binding import _decode_theta

        an = self.an
        pop = an.population
        log_p_pop = pop_model_parser(pop_model=pop.model_name, shared_beta=pop.shared_beta,
                                     shared_spin=pop.shared_spin, shared_gamma=pop.shared_gamma)
        N, nsamp, n_draw = self.N, self.nsamp, self.n_draw
        peb, sel_batch, max_var = self.peb, self.sel_batch, self.max_var
        ez_pe = extra_z_pe if extra_z_pe is not None else extra_z
        ez_sel = extra_z_sel if extra_z_sel is not None else extra_z

        if cosmo == "fine":
            ft = fine_table()
            zf = jnp.asarray(ft["z"])
            rf = jnp.asarray(ft["r"])
            dLf = jnp.asarray(ft["dL"])
            # the same normalisation as core's normalised volume grid: trapz of dV_c/dz over core's
            # redshift grid, which scales as H0^-3 (so p_V(z) is H0-independent); a constant at each H0
            # that cancels between the merger and selection terms anyway
            from darksirens.cosmology.distances import dV_of_z
            dv_raw = np.asarray(dV_of_z(vol_zgrid, H0_FID, OM0, -1.0, 0.0))
            lognorm = float(np.log(np.trapz(dv_raw, np.asarray(vol_zgrid))))

        def weight_fn(extra, cosmology, population, dL_grid):
            H0, Om0, w0, wa = cosmology.H0, cosmology.Om0, cosmology.w0, cosmology.wa
            dL_lo, dL_hi = dL_grid[0], dL_grid[-1]

            def fn(m1det, q, dL, chieff, pix, prior_wt, *args, **kw):
                supported = (dL >= dL_lo) & (dL <= dL_hi)
                dLc = jnp.clip(dL, dL_lo, dL_hi)
                if cosmo == "core":
                    z = z_of_dL_precomputed(dLc, dL_grid)
                    lz = log_comoving_volume_prior(z, cosmology)
                    lj = jnp.log(ddL_of_z(z, dLc, H0, Om0, w0, wa)) + jnp.log1p(z)
                else:
                    s = H0 / H0_FID
                    z = jnp.interp(dLc * s, dLf, zf)
                    r = jnp.interp(z, zf, rf) / s
                    ez = E(z, Om0, w0, wa)
                    lz = jnp.log(C_KMS * r ** 2 / (H0 * ez)) - lognorm - 3.0 * jnp.log(H0_FID / H0)
                    lj = jnp.log(r + (1 + z) * C_KMS / (H0 * ez)) + jnp.log1p(z)
                m1src = m1det / (1.0 + z)
                lp = log_p_pop(m1src, q, z, chieff, population)
                ldw = lp + lz - lj - jnp.log(prior_wt)
                if extra is not None:
                    ldw = ldw + extra(z)
                return jnp.where(supported & jnp.isfinite(ldw), ldw, -jnp.inf)
            return fn

        @threads_distance_table()
        def diag(theta, gw_pe, gw_sel, distance_table=None):
            cosmology, population, _, _ = _decode_theta(an, theta, z_depth=None)
            dL_grid = dL_of_z(distance_zgrid, cosmology.H0, cosmology.Om0, cosmology.w0, cosmology.wa)
            wpe = weight_fn(ez_pe, cosmology, population, dL_grid)
            wsel = weight_fn(ez_sel, cosmology, population, dL_grid)
            log_mu, n_eff, _ = compute_selection_term(gw_sel, None, wsel, n_draw, N, sel_batch_size=sel_batch)
            lls, vars_ = reduce_pe_events(gw_pe, N, nsamp, wpe, pe_event_block=peb)
            sc = selection_log_correction(log_mu, n_eff, N, soft_guard=False, max_likelihood_variance=max_var,
                                          pe_variance_sum=jnp.sum(vars_))
            raw = sc + jnp.sum(lls)
            total = jnp.where(jnp.isfinite(raw), raw, -jnp.inf)
            return total, jnp.sum(vars_), n_eff, log_mu, sc, lls, vars_

        return jax.jit(diag)

    def sel_ldw_fn(self, extra_z=None):
        """A compiled function theta -> (ln w_k, z_k) for every detected injection (production arithmetic:
        core's tables, -inf outside the grid), so selection-side corrections can be applied offline:
        ln mu = logsumexp(ln w) - ln N_draw."""
        import jax
        import jax.numpy as jnp
        from darksirens.cosmology.distances import threads_distance_table, dL_of_z, z_of_dL_precomputed, \
            ddL_of_z, zgrid as distance_zgrid
        from darksirens.cosmology.volume import log_comoving_volume_prior
        from darksirens.population.registry import pop_model_parser
        from darksirens.runtime_binding import _decode_theta
        an = self.an
        pop = an.population
        log_p_pop = pop_model_parser(pop_model=pop.model_name, shared_beta=pop.shared_beta,
                                     shared_spin=pop.shared_spin, shared_gamma=pop.shared_gamma)

        @threads_distance_table()
        def f(theta, gw_sel, distance_table=None):
            cosmology, population, _, _ = _decode_theta(an, theta, z_depth=None)
            H0, Om0, w0, wa = cosmology.H0, cosmology.Om0, cosmology.w0, cosmology.wa
            dL_grid = dL_of_z(distance_zgrid, H0, Om0, w0, wa)
            dL = gw_sel.dL
            supported = (dL >= dL_grid[0]) & (dL <= dL_grid[-1])
            dLc = jnp.clip(dL, dL_grid[0], dL_grid[-1])
            z = z_of_dL_precomputed(dLc, dL_grid)
            ldw = (log_p_pop(gw_sel.m1det / (1 + z), gw_sel.q, z, gw_sel.chieff, population)
                   + log_comoving_volume_prior(z, cosmology)
                   - jnp.log(ddL_of_z(z, dLc, H0, Om0, w0, wa)) - jnp.log1p(z) - jnp.log(gw_sel.prior_wt))
            if extra_z is not None:
                ldw = ldw + extra_z(z)
            ok = supported & jnp.isfinite(ldw) & gw_sel.valid & (gw_sel.prior_wt > 0)
            return jnp.where(ok, ldw, -jnp.inf), jnp.where(supported, z, jnp.inf)
        return jax.jit(f)

    def call(self, f, point, gw_sel=None, gw_pe=None):
        t0 = time.time()
        r = f(self.theta(point), self.gw_pe if gw_pe is None else gw_pe, self.gw_sel if gw_sel is None else gw_sel)
        lnL, pv, ne, lmu, sc = (float(x) for x in r[:5])
        N = self.N
        hv = 0.5 * pv - 0.5 * N / ne
        lnZ = np.asarray(r[5], float)
        out = {"lnL": lnL, "pe_var": pv, "n_eff": ne, "log_mu": lmu, "sel_corr": sc,
               "logl": lnL + hv if np.isfinite(lnL) else NE.NEGINF_TO,
               "lnL_unguarded": float(lnZ.sum() + sc), "logl_unguarded": float(lnZ.sum() + sc + hv),
               "sum_ln_Z": float(lnZ.sum()), "ln_Z": lnZ, "var_ln_Z": np.asarray(r[6], float),
               "seconds": time.time() - t0}
        return out


# ----------------------------------------------------------------------------- ridge points
def ridge_points(R, targets=(52.0, 57.0, 62.0, 67.74, 72.0, 77.0, 85.0, 95.0), half=1.0):
    """For each H0 target: the stored nested point (both parts) with the largest logl within +-half of it."""
    s = [NE.stored(R, k) for k in (1, 2)]
    X = np.concatenate([a["samples"] for a in s])
    L = np.concatenate([a["logl"] for a in s])
    ok = L > -1e299
    X, L = X[ok], L[ok]
    out = []
    for h in targets:
        hw = half
        while True:
            w = np.abs(X[:, 0] - h) < hw
            if w.sum() >= 20 or hw > 4:
                break
            hw *= 1.5
        j = int(np.argmax(np.where(w, L, -np.inf)))
        out.append({"target": h, "window": hw, "n_in_window": int(w.sum()),
                    "point": dict(zip(NE.NAMES, map(float, X[j]))), "stored_logl": float(L[j])})
    return out


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))
