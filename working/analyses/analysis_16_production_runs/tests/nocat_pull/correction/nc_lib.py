"""The production likelihood of ANY no-catalog run of Analysis 16, with and without the catalogs' redshift law W(z).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python script.py

    import sys; sys.path.insert(0, ".../tests/nocat_pull/correction")
    import nc_lib as NC                                    # import before anything imports jax
    ev = NC.RunEval("single_population/no_catalog/complete/host_dependent/realization_100")
    p = ev.production(point)                               # the stored likelihood (W = 1): logl, lnL, pe_var, n_eff, ...
    q = ev.with_w(point)                                   # the same with W(z) in the population's redshift law
    ev.c(point)                                            # logl_W - logl_prod (unguarded, see below) and both rows

What this extends. tool/nocat_eval.py builds the production model of one analysis (single population, no catalog,
equal populations). Here the model is built the same way (prod_driver.setup_model on the run's own config.json:
its events, nsamp, redraw key, --redraw-mixture option, injection file(s) or pooled sets, population values, free
parameters) for every run whose catalogs are "none"; nocat_eval is imported only for its CPU environment (JAX on
the CPU, NOCAT_EVAL_THREADS cores, default 6) and its paths. Nothing of A16/scripts or A16/runs is edited.

W(z). The catalogs' dN/dz is n dV_c/dz W(z) with W = z/z1 for z < z1 and W = 1 above (z1 = the second GLASS
shell edge, META.json stages.catalogs.shell_edges[1] of the seed, 0.04567907205566146 for every seed). The no-catalog
likelihood's redshift law is core's log_comoving_volume_prior(z) (+ the population's (1+z)^(gamma-1)), used for the
posterior samples and the injections alike through one closure (likelihood.hierarchical.spectral_siren_log_likelihood
-> _log_prior_z). The variant replaces that module-level name in darksirens.likelihood.hierarchical by
log_comoving_volume_prior(z) + ln W(z) while ITS program is traced; each program is compiled ahead of time
(jax.jit(...).lower(...).compile()), so the production program is compiled with the original function and the
variant with the replacement, and neither can be re-traced later. W is a function of redshift: z = z(d_L; H0) of each
sample and each injection at the trial H0 (core's distance table), exactly where the production law is evaluated.
p_V(z) W(z) is not renormalised: its normalisation does not depend on H0 (p_V is normalised in z, flat LCDM) and
cancels between sum_i ln Z_i and N ln mu.

The likelihood compared. logl = lnL + pe_var/2 - N/(2 n_eff) (the driver's half-variance correction; what the nested
runs sampled and what the grids' corrected ln L is), for each variant with ITS OWN pe_var and n_eff. c uses the
unguarded values (sum_i ln Z_i + sel_corr + the correction), finite where core's variance guard returns -inf; the
rows record whether either variant is guarded there.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent / "tool"
if str(TOOL) not in sys.path:
    sys.path.insert(0, str(TOOL))
import nocat_eval as NE  # noqa: E402  (CPU environment before jax; prod_common on the path)

P = NE.P
A16 = NE.A16
RUNS = A16 / "runs"
DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")
NEGINF_TO = NE.NEGINF_TO


def z1_of_seed(seed):
    """z1 of a seed: the second shell edge of its GLASS catalogs (META.json)."""
    m = json.loads((DATA / f"seed{int(seed)}" / "META.json").read_text())
    return float(m["stages"]["catalogs"]["shell_edges"][1])


# ----------------------------------------------------------------------------- the W(z) switch
_W = {"on": False, "z1": None, "installed": False, "orig": None}


def _install():
    if _W["installed"]:
        return
    import jax.numpy as jnp
    import darksirens.likelihood.hierarchical as HL
    orig = HL.log_comoving_volume_prior
    _W["orig"] = orig

    def log_prior_with_switch(z, cosmology):
        v = orig(z, cosmology)
        if _W["on"]:                                    # decided at trace time
            z1 = float(_W["z1"])
            v = v + jnp.where(z < z1, jnp.log(jnp.maximum(z, 1e-300) / z1), 0.0)
        return v

    HL.log_comoving_volume_prior = log_prior_with_switch
    _W["installed"] = True


# ----------------------------------------------------------------------------- run records
def run_dir(run):
    return RUNS / run


def load_config(run):
    d = run_dir(run)
    p = d / "nested_1" / "config.json"
    if not p.exists():
        p = d / "config.json"
    return json.loads(p.read_text())


def mode_of(run):
    return json.loads((run_dir(run) / "config.json").read_text())["mode"]


def lse(x):
    x = np.asarray(x, float)
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


def stored_nested(run):
    """Both finished parts of a nested run: samples (columns cfg free), logl, blob, ln posterior weight of each
    point with each part normalised to 1 and the parts averaged (run_posteriors.chain_samples' merge), part index."""
    S, L, B, LW, PT = [], [], [], [], []
    names = None
    for k, part in enumerate(sorted(run_dir(run).glob("nested_[0-9]"))):
        rj = part / "result.json"
        if not (rj.exists() and json.loads(rj.read_text()).get("finished")):
            continue
        z = np.load(part / "samples.npz")
        nm = [str(x) for x in z["names"]]
        names = names or nm
        assert nm == names, (run, nm, names)
        w = np.asarray(z["weights"], float)
        lw = np.asarray(z["logwt"], float)
        lw = lw - lse(lw)
        ok = w > 0
        assert np.allclose(np.exp(lw[ok]), w[ok] / w.sum(), rtol=1e-6, atol=1e-300), run   # logwt is the stored weight
        S.append(np.asarray(z["samples"], float))
        L.append(np.asarray(z["logl"], float))
        B.append(np.asarray(z["blob"], float))
        LW.append(lw)
        PT.append(np.full(len(w), k + 1))
    n = len(S)
    return {"names": names, "samples": np.concatenate(S), "logl": np.concatenate(L), "blob": np.concatenate(B),
            "lnw": np.concatenate(LW) - np.log(n), "part": np.concatenate(PT), "n_parts": n}


# ----------------------------------------------------------------------------- the evaluator
class RunEval:
    """The production likelihood of one no-catalog run (prod_driver.setup_model on its config), compiled twice:
    as stored (W = 1) and with W(z) in the redshift law."""

    def __init__(self, run, quiet=True):
        cfg = load_config(run)
        if cfg["catalogs"] != "none":
            raise ValueError(f"{run}: catalogs {cfg['catalogs']!r}, not a no-catalog run")
        if cfg["run_name"] != run:
            raise ValueError(f"{run}: config run_name {cfg['run_name']}")
        self.run, self.cfg = run, cfg
        self.free = list(cfg["free"])
        self.seed = int(cfg["realization"])
        self.z1 = z1_of_seed(self.seed)
        t0 = time.time()
        import prod_driver as PD
        if quiet:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                m = PD.setup_model(cfg)
        else:
            m = PD.setup_model(cfg)
        import prod_model as PM
        from darksirens.analysis import SpectralRedshift
        if type(m) is not PM.Model or not isinstance(m.an.redshift, SpectralRedshift):
            raise TypeError(f"{run}: model {type(m).__name__} / {type(m.an.redshift).__name__}, expected core's spectral Model")
        self.m = m
        self.N, self.nsamp, self.n_draw = m.n_events, m.nsamp, m.n_draw
        self.n_detected = int(m.inj_store.n_injections)
        self.setup_seconds = time.time() - t0
        _install()
        import jax
        th0 = m.theta(self.default_point())
        t1 = time.time()
        _W["on"] = False
        self._prod = m.diag.lower(th0, *m.ops).compile()
        _W["on"], _W["z1"] = True, self.z1
        try:
            dW = PM.make_diag(m.an, m.n_events, m.nsamp, m.n_draw, int(cfg["pe_event_block"]), int(cfg["sel_batch"]),
                              float(cfg["max_var"]))
            self._withw = dW.lower(th0, *m.ops).compile()
        finally:
            _W["on"] = False
        self.compile_seconds = time.time() - t1
        del jax

    def default_point(self):
        """The inputs of the free parameters (driver's truth_coords)."""
        import prod_driver as PD
        t = PD.truth_coords(self.cfg)
        return {k: float(t[k]) for k in self.free}

    def __repr__(self):
        return (f"RunEval({self.run}: free {self.free}, N {self.N}, nsamp {self.nsamp}, n_detected {self.n_detected}, "
                f"n_draw {self.n_draw:g}, z1 {self.z1})")

    def _call(self, prog, point):
        point = {k: float(point[k]) for k in self.free}
        t0 = time.time()
        r = prog(self.m.theta(point), *self.m.ops)
        lnL, pv, ne, lmu, sc = (float(x) for x in r[:5])
        lnZ = np.asarray(r[5], float)
        N = self.N
        hv = 0.5 * pv - 0.5 * N / ne
        return {"point": point, "lnL": lnL, "pe_var": pv, "n_eff": ne, "log_mu": lmu, "sel_corr": sc,
                "logl": lnL + hv if np.isfinite(lnL) else NEGINF_TO, "guarded": bool(not np.isfinite(lnL)),
                "sum_ln_Z": float(lnZ.sum()), "lnL_unguarded": float(lnZ.sum() + sc),
                "logl_unguarded": float(lnZ.sum() + sc + hv), "ln_Z": lnZ, "seconds": time.time() - t0}

    def production(self, point):
        return self._call(self._prod, point)

    def with_w(self, point):
        return self._call(self._withw, point)

    def c(self, point):
        a, b = self.production(point), self.with_w(point)
        return {"c": b["logl_unguarded"] - a["logl_unguarded"],
                "c_lnL": b["lnL_unguarded"] - a["lnL_unguarded"],
                "d_sum_ln_Z": b["sum_ln_Z"] - a["sum_ln_Z"], "d_N_log_mu": self.N * (b["log_mu"] - a["log_mu"]),
                "d_half_variance": (0.5 * b["pe_var"] - 0.5 * self.N / b["n_eff"]) - (0.5 * a["pe_var"] - 0.5 * self.N / a["n_eff"]),
                "guarded_prod": a["guarded"], "guarded_w": b["guarded"],
                "prod": {k: a[k] for k in ("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr")},
                "w": {k: b[k] for k in ("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr")}}


# ----------------------------------------------------------------------------- nuisance values along H0
def nuisance_at(st, free, h, half=1.0, min_points=20):
    """Posterior-weighted mean of the free parameters other than H0 among the stored nested points with
    |H0 - h| < window (window = half, widened by 1.5 until it holds min_points finite points). -> (values, info)."""
    X, lnw, L = st["samples"], st["lnw"], st["logl"]
    ok = L > -1e299
    iH = free.index("H0")
    w_ = half
    while True:
        sel = ok & (np.abs(X[:, iH] - h) < w_)
        if sel.sum() >= min_points or w_ > 25:
            break
        w_ *= 1.5
    lw = lnw[sel] - np.max(lnw[sel])
    wt = np.exp(lw)
    wt /= wt.sum()
    vals = {p: float(np.sum(wt * X[sel, j])) for j, p in enumerate(free) if p != "H0"}
    info = {"window": float(w_), "n_points": int(sel.sum()), "n_eff_points": float(1.0 / np.sum(wt ** 2)),
            "H0_mean_in_window": float(np.sum(wt * X[sel, iH]))}
    return vals, info


def jdump(obj, path):
    def conv(o):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))


def slug(run):
    return run.replace("/", "__")
