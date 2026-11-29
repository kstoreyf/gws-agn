#!/usr/bin/env python
"""CPU evaluator of the production likelihood of "single population, no catalog, equal populations".

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python script.py

    import sys; sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/"
                                   "analysis_16_production_runs/tests/nocat_pull/tool")
    import nocat_eval as NE
    ev = NE.Evaluator(106)                          # the run's own model: events, redraw, injections, priors
    r = ev(57.0, 35.6, 5.1, 0.0, 0.09)              # or ev.at(dict) / ev.at_array([H0, mu_G, sigma_G, mu_chi, sigma_chi])
    r["logl"], r["blob"], r["ln_Z"], r["var_ln_Z"], r["ess"], r["selection"]
    NE.truth(106)                                   # the inputs of the five free parameters (summary.json)
    NE.stored(106, nested=1)                        # the stored nested samples (samples.npz as a dict)

What a call returns (dict; N = 1000 mergers, n = posterior samples per merger, N_draw = injections drawn):
    logl      the value the nested runs stored and sampled (samples.npz "logl"):
                  logl = lnL + pe_var / 2 - N / (2 n_eff)          (the driver's half-variance correction)
              and -1e300 where core's variance guard returns -inf (the driver's floor).
    lnL       core's ln L (blob column 0), guard included:
                  lnL = sum_i ln_Z[i]  -  N log_mu  +  N (N + 3) / (2 n_eff)
              (-inf when n_eff <= max(5 N, N^2 / max(max_var - pe_var, 1e-12)), max_var = 20).
              So: the stored logl contains BOTH corrections of the selection estimate (core's
              N(N+3)/(2 n_eff) and the driver's -N/(2 n_eff): net N(N+2)/(2 n_eff)) and the PE
              correction +sum_i sigma_i^2 / 2; the blob's lnL contains only core's N(N+3)/(2 n_eff).
              The nested "weights" are the posterior of logl; "weights_uncorrected" reweight them to
              blob lnL (= without pe_var/2 - N/(2 n_eff)). Neither contains any higher-order term.
    pe_var, n_eff, log_mu, sel_corr     the other blob columns (sel_corr = -N log_mu + N(N+3)/(2 n_eff))
    blob      np.array([lnL, pe_var, n_eff, log_mu, sel_corr]) in the stored order
    ln_Z      (N,) ln of the posterior-sample mean of each merger: ln (1/n) sum_j w_ij, with
              w_ij = p_pop(m1det/(1+z), q, chi | Lambda) p_V(z) / [(1+z) dd_L/dz p_pe,ij], z = z(d_L; H0),
              where core normalises p_pe to SUM 1 over each merger's n samples (gw/samples.py), so every
              ln_Z carries a constant + ln n (r["ln_n"]): comparing different nsamp, use ln_Z - ln_n
              (sum over mergers: N ln(n2/n1) = 693.1 nats between 16000 and 8000). Constant in theta.
    var_ln_Z  (N,) core's delta-method variance of ln_Z: sum_j w^2 / (sum_j w)^2 - 1/n
    ess       (N,) effective sample number (sum w)^2 / sum w^2 = 1 / (var_ln_Z + 1/n)  (exact identity of
              core's formula; with per_sample=True it is also computed from the captured weights)
    selection dict: log_mu (ln of the detected fraction, (1/N_draw) sum_k w_k over detected injections),
              n_eff (1 / [sum w^2/(sum w)^2 - 1/N_draw]), N_log_mu, taylor_core = N(N+3)/(2 n_eff),
              hv_sel = -N/(2 n_eff), hv_pe = pe_var/2, sel_corr, sigma2_sel = N^2/n_eff,
              sigma2_total = pe_var + N^2/n_eff, guard_threshold, guarded, n_draw, n_detected
    sum_ln_Z, lnL_unguarded (= sum_ln_Z + sel_corr, finite even where the guard trips),
    logl_unguarded (= lnL_unguarded + pe_var/2 - N/(2 n_eff)), seconds
    ldw       (only with per_sample=True in both the constructor and the call) (N, n) per-sample
              log weights ln w_ij as core computes them (-inf for masked samples)

Options of Evaluator (all go through the production code path unchanged: prod_model.Model reads them
from the configuration; nothing of scripts/ is copied or edited):
    nsamp=N            posterior samples per merger (multiple of 2000). The redraw is common-random-number
                       nested in blocks of 2000 (block b from SeedSequence(redraw_key + [b])), so the
                       first 8000 of a 16000-sample redraw are the run's 8000 (p_pe renormalised per merger
                       over all n, as core always does).
    redraw_index=k     an independent production redraw (the driver's --redraw-index k: last entry of
                       the key; 0 is the run's own stream); redraw_key=[...] sets the key directly.
    injections_files=[...]  other injection file(s) (several are pooled as one set of the summed draws,
                       as the driver's --pool-injections); limit_injections=K keeps the first K detected
                       injections (then the total does not match the stored one; per-merger terms do).
    limit_events=K     the first K mergers only (the redraw is then of those K: the same samples).
    per_sample=True    attach a host callback to core's per-sample PE weights (needed for "ldw").
    nested=1|2         which part's config.json to read (they are identical apart from the sampler seed).

Threads: on import this module sets JAX_PLATFORMS=cpu and (unless already set) OMP/BLAS thread counts,
and restricts the process' CPU affinity to NOCAT_EVAL_THREADS (default 6) of the least-busy cores before
jax is imported (XLA's CPU thread pool follows the affinity mask). Set NOCAT_EVAL_THREADS=0 to skip.
Import this module before anything imports jax.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

A16 = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs")
SCRIPTS = A16 / "scripts"
SET_DIR = A16 / "runs" / "single_population" / "no_catalog" / "complete" / "equal_populations"
NAMES = ("H0", "mu_G", "sigma_G", "mu_chi", "sigma_chi")
REALIZATIONS = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
BLOB_NAMES = ("lnL", "pe_var", "n_eff", "log_mu", "sel_corr")
NEGINF_TO = -1e300          # the driver's floor for a guarded (-inf) point


# ----------------------------------------------------------------------------- environment
def _busy_fraction(cpus, dt=0.25):
    def read():
        out = {}
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu") and line[3].isdigit():
                    p = line.split()
                    v = [int(x) for x in p[1:]]
                    out[int(p[0][3:])] = (sum(v), v[3] + (v[4] if len(v) > 4 else 0))
        return out
    a = read()
    time.sleep(dt)
    b = read()
    busy = {}
    for c in cpus:
        if c in a and c in b:
            tot = b[c][0] - a[c][0]
            idle = b[c][1] - a[c][1]
            busy[c] = 1.0 - idle / tot if tot > 0 else 1.0
        else:
            busy[c] = 1.0
    return busy


def limit_cpus(n=None):
    """Restrict this process to n CPUs (the least busy of its current set); returns the set in force."""
    n = int(os.environ.get("NOCAT_EVAL_THREADS", "6") if n is None else n)
    if n <= 0 or not hasattr(os, "sched_getaffinity"):
        return None
    cur = sorted(os.sched_getaffinity(0))
    if len(cur) <= n:
        return cur
    if "jax" in sys.modules:
        print("[nocat_eval] warning: jax already imported; the CPU limit may not reach XLA's thread pool",
              flush=True)
    busy = _busy_fraction(cur)
    # cores idle within a quarter are equal; among equals a pid-dependent rotation, so that processes
    # started together on an idle node pick different cores
    off = (os.getpid() * 7) % len(cur)
    rank = {c: (int(busy[c] * 4), (j - off) % len(cur)) for j, c in enumerate(cur)}
    pick = sorted(sorted(cur, key=lambda c: rank[c])[:n])
    os.sched_setaffinity(0, pick)
    return pick


def _setup_env():
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    n = os.environ.get("NOCAT_EVAL_THREADS", "6")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, n if int(n) > 0 else "6")
    return limit_cpus()


CPUS = _setup_env()
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import prod_common as P  # noqa: E402

P.ensure_paths()            # analysis 14's mc_redraw (the production redraw)


# ----------------------------------------------------------------------------- run records
def run_dir(R):
    return SET_DIR / f"realization_{int(R):03d}"


def load_config(R, nested=1):
    """The run's resolved configuration as the driver wrote it (nested_<k>/config.json)."""
    p = run_dir(R) / f"nested_{int(nested)}" / "config.json"
    if not p.exists():
        p = run_dir(R) / "config.json"
    return json.loads(p.read_text())


def summary(R):
    return json.loads((run_dir(R) / "summary.json").read_text())


def truth(R):
    """The inputs of the five free parameters, from summary.json ("truth"), as an ordered dict."""
    t = summary(R)["truth"]
    return {k: float(t[k]) for k in NAMES}


def fixed_population(R):
    """The population values held fixed in the run (config.json "population_fixed")."""
    return {k: float(v) for k, v in load_config(R)["population_fixed"].items()}


def stored(R, nested=1):
    """samples.npz of nested_<k> as a dict of arrays (samples columns = NAMES)."""
    z = np.load(run_dir(R) / f"nested_{int(nested)}" / "samples.npz")
    out = {k: z[k] for k in z.files}
    if tuple(str(x) for x in out["names"]) != NAMES:
        raise RuntimeError(f"unexpected sample columns {out['names']}")
    if tuple(str(x) for x in out["blob_names"]) != BLOB_NAMES:
        raise RuntimeError(f"unexpected blob columns {out['blob_names']}")
    return out


def stored_logl_from_blob(blob, n_events=1000):
    """The stored logl from blob rows (the driver's rule): lnL + pe_var/2 - N/(2 n_eff), floor -1e300."""
    b = np.atleast_2d(np.asarray(blob, float))
    v = b[:, 0] + 0.5 * b[:, 1] - 0.5 * n_events / b[:, 2]
    return np.where(np.isfinite(b[:, 0]), v, NEGINF_TO)


# ----------------------------------------------------------------------------- per-sample capture
_CAP = {"installed": False, "on": False, "blocks": {}}


def _cb(start, ldw):
    if _CAP["on"]:
        _CAP["blocks"][int(start)] = np.array(ldw, dtype=float)


def install_capture():
    """Host callback on core's per-sample PE log weights (darksirens.likelihood.event._masked_log_weights,
    whose output reduce_pe_events reduces per merger); affects traces made after the call, this process only.
    The callback stores nothing unless a call asks for per_sample."""
    if _CAP["installed"]:
        return
    import jax
    import jax.numpy as jnp
    import darksirens.likelihood.event as E
    orig = E._masked_log_weights

    def patched(event, start, size, log_weight_fn, sky_log_weight_fn=None):
        ldw = orig(event, start, size, log_weight_fn, sky_log_weight_fn)
        jax.debug.callback(_cb, jnp.asarray(start), ldw)
        return ldw

    E._masked_log_weights = patched
    _CAP["installed"] = True


def _lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


# ----------------------------------------------------------------------------- the evaluator
class Evaluator:
    """The production likelihood of one realization of the analysis, built by prod_driver.setup_model
    from the run's own config.json (optionally with the Monte Carlo settings changed)."""

    def __init__(self, R, nsamp=None, redraw_index=None, redraw_key=None, injections_files=None,
                 limit_injections=None, limit_events=None, per_sample=False, nested=1, quiet=False):
        cfg = load_config(R, nested)
        if cfg["analysis"] != "single_population" or cfg["catalogs"] != "none" \
                or cfg["events_kind"] != "equal_populations" or tuple(cfg["free"]) != NAMES:
            raise ValueError(f"realization {R}: not the single-population no-catalog run ({cfg['run_name']})")
        base_key = list(cfg["redraw_key"])
        if list(P.redraw_key(cfg["realization"], cfg["events_kind"], cfg["events_suffix"], 0)) != base_key:
            raise RuntimeError(f"stored redraw key {base_key} is not the production key of realization {R}")
        self.overrides = {}
        if nsamp is not None and int(nsamp) != int(cfg["nsamp"]):
            if int(nsamp) % P.REDRAW_BLOCK:
                raise ValueError(f"nsamp must be a multiple of {P.REDRAW_BLOCK}")
            cfg["nsamp"] = self.overrides["nsamp"] = int(nsamp)
        if redraw_key is not None:
            cfg["redraw_key"] = self.overrides["redraw_key"] = [int(x) for x in redraw_key]
        elif redraw_index:
            cfg["redraw_key"] = self.overrides["redraw_key"] = list(
                P.redraw_key(cfg["realization"], cfg["events_kind"], cfg["events_suffix"], int(redraw_index)))
        if injections_files is not None:
            files = [str(f) for f in ([injections_files] if isinstance(injections_files, (str, Path))
                                      else injections_files)]
            for f in files:
                if not Path(f).exists():
                    raise FileNotFoundError(f)
            cfg["injections_files"] = self.overrides["injections_files"] = files
            cfg["injections_file"] = files[0]
        if limit_injections:
            cfg["limit_injections"] = self.overrides["limit_injections"] = int(limit_injections)
        if limit_events:
            cfg["limit_events"] = self.overrides["limit_events"] = int(limit_events)
        self.R = int(R)
        self.cfg = cfg
        self.per_sample = bool(per_sample)
        t0 = time.time()
        import prod_driver as PD
        if per_sample:
            os.environ["DARKSIRENS_ZMAX"] = repr(float(cfg["zmax"]))   # (setup_model sets it too)
        if quiet:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                m = PD.setup_model(cfg)
        else:
            m = PD.setup_model(cfg)
        if per_sample:
            install_capture()          # before the first call traces the program
        self.m = m
        self.setup_seconds = time.time() - t0
        self.n_events, self.nsamp, self.n_draw = m.n_events, m.nsamp, m.n_draw
        self.n_detected = int(m.inj_store.n_injections)
        self.max_var = float(cfg["max_var"])
        from darksirens.selection.gw import _MIN_VARIANCE_BUDGET
        self._min_budget = float(_MIN_VARIANCE_BUDGET)
        self.truth = truth(R)
        self.priors = {k: tuple(cfg["priors"][k]) for k in NAMES}
        self.ncalls = 0

    def __repr__(self):
        return (f"Evaluator(R={self.R}, n_events={self.n_events}, nsamp={self.nsamp}, n_detected={self.n_detected}, "
                f"n_draw={self.n_draw:g}, overrides={self.overrides})")

    # ------------------------------------------------------------------ calls
    def __call__(self, H0, mu_G, sigma_G, mu_chi, sigma_chi, per_sample=False):
        return self.at({"H0": H0, "mu_G": mu_G, "sigma_G": sigma_G, "mu_chi": mu_chi, "sigma_chi": sigma_chi},
                       per_sample=per_sample)

    def at_array(self, x, per_sample=False):
        return self.at(dict(zip(NAMES, map(float, x))), per_sample=per_sample)

    def at(self, point, per_sample=False):
        point = {k: float(point[k]) for k in NAMES}
        if per_sample and not self.per_sample:
            raise RuntimeError("per_sample needs Evaluator(..., per_sample=True)")
        _CAP["blocks"] = {}
        _CAP["on"] = bool(per_sample)
        t0 = time.time()
        try:
            r = self.m.evaluate_events(point)
        finally:
            _CAP["on"] = False
        dt = time.time() - t0
        self.ncalls += 1
        N, n = self.n_events, self.nsamp
        lnL, pv, ne, lmu, sc = r["lnL"], r["pe_var"], r["n_eff"], r["log_mu"], r["sel_corr"]
        hv = 0.5 * pv - 0.5 * N / ne
        logl = lnL + hv if np.isfinite(lnL) else NEGINF_TO
        lnZ = np.asarray(r["event_log_evidence"], float)
        var = np.asarray(r["event_mc_variance"], float)
        budget = max(self.max_var - pv, self._min_budget)
        thr = max(5.0 * N, N * N / budget)
        out = {
            "point": point, "logl": float(logl), "lnL": float(lnL), "pe_var": float(pv), "n_eff": float(ne),
            "log_mu": float(lmu), "sel_corr": float(sc), "blob": np.array([lnL, pv, ne, lmu, sc], float),
            "ln_Z": lnZ, "var_ln_Z": var, "ess": 1.0 / (var + 1.0 / n),
            "sum_ln_Z": float(np.sum(lnZ)), "ln_n": float(np.log(n)),
            "lnL_unguarded": float(np.sum(lnZ) + sc), "logl_unguarded": float(np.sum(lnZ) + sc + hv),
            "selection": {"log_mu": float(lmu), "n_eff": float(ne), "N_log_mu": float(N * lmu),
                          "taylor_core": float(N * (N + 3.0) / (2.0 * ne)), "hv_sel": float(-0.5 * N / ne),
                          "hv_pe": float(0.5 * pv), "sel_corr": float(sc), "sigma2_sel": float(N * N / ne),
                          "sigma2_total": float(pv + N * N / ne), "guard_threshold": float(thr),
                          "guarded": bool(not (ne > thr)), "n_draw": float(self.n_draw),
                          "n_detected": self.n_detected},
            "n_events": N, "nsamp": n, "seconds": dt,
        }
        if per_sample:
            ldw = np.full(N * n, np.nan)
            for s, v in _CAP["blocks"].items():
                ldw[s:s + v.size] = v
            _CAP["blocks"] = {}
            if np.isnan(ldw).any():
                raise RuntimeError(f"{int(np.isnan(ldw).sum())} per-sample weights not captured")
            ldw = ldw.reshape(N, n)
            out["ldw"] = ldw
            out["ess_from_weights"] = np.exp(2 * _lse(ldw) - _lse(2 * ldw))
            out["ln_Z_from_weights_max_abs_diff"] = float(np.max(np.abs(_lse(ldw) - np.log(n) - lnZ)))
        return out

    def many(self, X, keys=("logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr", "sum_ln_Z")):
        """Rows of X (columns NAMES) -> dict of arrays of the scalar keys, plus ln_Z (len(X), N)."""
        X = np.atleast_2d(np.asarray(X, float))
        out = {k: np.full(len(X), np.nan) for k in keys}
        out["ln_Z"] = np.full((len(X), self.n_events), np.nan)
        out["var_ln_Z"] = np.full((len(X), self.n_events), np.nan)
        for j, x in enumerate(X):
            r = self.at_array(x)
            for k in keys:
                out[k][j] = r[k]
            out["ln_Z"][j], out["var_ln_Z"][j] = r["ln_Z"], r["var_ln_Z"]
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="one evaluation; prints the scalar pieces as JSON")
    ap.add_argument("R", type=int)
    ap.add_argument("x", nargs="*", type=float, help="H0 mu_G sigma_G mu_chi sigma_chi (default: the inputs)")
    ap.add_argument("--nsamp", type=int, default=None)
    ap.add_argument("--redraw-index", type=int, default=None)
    ap.add_argument("--inj", default=None, help="comma list of injection files")
    ap.add_argument("--limit-injections", type=int, default=None)
    a = ap.parse_args()
    ev = Evaluator(a.R, nsamp=a.nsamp, redraw_index=a.redraw_index,
                   injections_files=a.inj.split(",") if a.inj else None, limit_injections=a.limit_injections)
    x = a.x if a.x else [ev.truth[k] for k in NAMES]
    r = ev.at_array(x)
    print(json.dumps({"evaluator": repr(ev), "setup_seconds": ev.setup_seconds, "cpus": CPUS,
                      **{k: r[k] for k in ("point", "logl", "lnL", "pe_var", "n_eff", "log_mu", "sel_corr", "sum_ln_Z",
                                           "lnL_unguarded", "seconds")},
                      "selection": r["selection"], "ess_min": float(r["ess"].min()),
                      "ess_median": float(np.median(r["ess"]))}, indent=1))
