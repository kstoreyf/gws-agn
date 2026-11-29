#!/usr/bin/env python
"""T1, step 2b: the Monte Carlo covariance of the selection term's gradient, N grad log mu_hat, at the inputs.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python sel_capture.py own R [R ...]
    ... sel_capture.py sets 100        (the run's own set and mc_accuracy inj_set1..5 of seed 100)

A selection-only evaluator (nocat_eval.Evaluator(R, limit_events=5): the run's injections, the run's model) with,
in this process only, darksirens.likelihood.hierarchical.compute_selection_term wrapped: the original runs unchanged
(its log_mu, n_eff are what the call returns), and the wrapper additionally maps the SAME weight function over the
same padded batches and hands the per-injection ln w_k (-inf where core masks them) to a host callback.  Checks:
logsumexp(ln w) - ln N_draw against the returned log_mu.

At the centre x0 and x0 +- h_k e_k: s_k = d ln w_k / d theta (central differences), R = sum w s / sum w
(= grad log mu_hat), and the delta-method covariance of R, sum_k w_k^2 (s_k - R)(s_k - R)^T / (sum w)^2.
The selection term of ln L is -N log mu_hat, so its Monte Carlo covariance is N^2 Cov(R).
    -> results/sel_own_R<R>.json, results/sel_sets_R100.json
"""
import sys
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/"
                   "tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
STEP = np.array([1.0, 0.05, 0.03, 0.0005, 0.0006])
CAP = {"L": None}
DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")


def _cb(L):
    CAP["L"] = np.array(L, dtype=float).ravel()


def install():
    import jax
    import jax.numpy as jnp
    from jax import lax
    import darksirens.likelihood.hierarchical as Hh
    from darksirens.gw.runtime import pad_gw_event_to_multiple
    if getattr(Hh, "_t1_sel_capture", False):
        return
    orig = Hh.compute_selection_term

    def patched(gw_sel, em_catalog_sel, log_weight_fn, Ndraw, nEvents, sel_batch_size=None, sky_log_weight_fn=None):
        out = orig(gw_sel, em_catalog_sel, log_weight_fn, Ndraw, nEvents, sel_batch_size=sel_batch_size,
                   sky_log_weight_fn=sky_log_weight_fn)
        bs = int(sel_batch_size)
        gp, _ = pad_gw_event_to_multiple(gw_sel, bs)
        nb = gp.dL.shape[0] // bs

        def body(bi):
            start = bi * bs
            sl = lambda a: lax.dynamic_slice_in_dim(a, start, bs)  # noqa: E731
            args = (sl(gp.m1det), sl(gp.q), sl(gp.dL), sl(gp.chieff), sl(gp.pixels), sl(gp.prior_wt), em_catalog_sel)
            ldw = log_weight_fn(*args) if gp.spin is None else log_weight_fn(*args, spin=sl(gp.spin))
            if sky_log_weight_fn is not None:
                ldw = ldw + sky_log_weight_fn(sl(gp.nx), sl(gp.ny), sl(gp.nz), sl(gp.dL))
            valid = sl(gp.valid) & (sl(gp.prior_wt) > 0.0)
            return jnp.where(valid & jnp.isfinite(ldw), ldw, -jnp.inf)

        L = lax.map(body, jnp.arange(nb))
        jax.debug.callback(_cb, L)
        return out

    Hh.compute_selection_term = patched
    Hh._t1_sel_capture = True


def lse(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


def analyse(ev, x0, label):
    t0 = time.time()
    N = 1000                                     # the merger count of the full analysis
    pts = [x0.copy()]
    for k in range(5):
        for s in (+1, -1):
            x = x0.copy(); x[k] += s * STEP[k]; pts.append(x)
    Ls, lm, ne = [], [], []
    for x in pts:
        r = ev.at_array(x)
        L = CAP["L"]
        L = L[:ev.n_detected]
        lm.append(r["log_mu"]); ne.append(r["n_eff"])
        chk = lse(L) - np.log(ev.n_draw) - r["log_mu"]
        if abs(chk) > 1e-9:
            raise RuntimeError(f"captured weights give log_mu off by {chk}")
        Ls.append(L)
    L0 = Ls[0]
    fin = np.isfinite(L0)
    for L in Ls[1:]:
        if not np.array_equal(np.isfinite(L), fin):
            print(f"[{label}] warning: the finite mask changes between points "
                  f"({int(np.sum(np.isfinite(L) != fin))} injections)", flush=True)
    fin = np.all([np.isfinite(L) for L in Ls], axis=0)
    w = np.exp(L0[fin] - L0[fin].max())
    W = w / w.sum()
    S = np.stack([(Ls[1 + 2 * k][fin] - Ls[2 + 2 * k][fin]) / (2 * STEP[k]) for k in range(5)], axis=1)
    Rg = W @ S
    D = S - Rg
    C = (W[:, None] * D).T @ (W[:, None] * D)              # sum w^2 (s-R)(s-R)^T / (sum w)^2
    g_fd = np.array([(lm[1 + 2 * k] - lm[2 + 2 * k]) / (2 * STEP[k]) for k in range(5)])
    rec = {"label": label, "x0": x0.tolist(), "step": STEP.tolist(), "n_detected": ev.n_detected,
           "n_draw": ev.n_draw, "log_mu_c": lm[0], "n_eff_c": ne[0],
           "grad_log_mu_fd": g_fd.tolist(), "grad_log_mu_weighted": Rg.tolist(),
           "cov_grad_log_mu_delta": C.tolist(),
           "sd_N_grad_log_mu_delta": (N * np.sqrt(np.diag(C))).tolist(),
           "N2_cov_grad_log_mu_delta": (N * N * C).tolist(),
           "kish_neff_check": float(1.0 / np.sum(W * W)), "seconds": time.time() - t0}
    print(f"[{label}] log_mu {lm[0]:.8f} n_eff {ne[0]:.0f}; N grad log mu {np.round(N * g_fd, 4)}; "
          f"MC sd of N grad log mu {np.round(rec['sd_N_grad_log_mu_delta'], 4)} ({rec['seconds']:.0f} s)", flush=True)
    return rec


def own(R):
    ev = NE.Evaluator(R, limit_events=5, quiet=True)
    install()
    x0 = np.array([NE.truth(R)[k] for k in NE.NAMES])
    rec = analyse(ev, x0, f"R{R} own")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sel_own_R{R}.json").write_text(json.dumps(rec, indent=1))


def sets(R=100):
    x0 = np.array([NE.truth(R)[k] for k in NE.NAMES])
    files = [None] + [str(DATA / f"seed{R}/mc_accuracy/inj_set{j}/seed{R}/injections/injections_targeted.h5")
                      for j in range(1, 6)]
    out = []
    for f in files:
        ev = NE.Evaluator(R, limit_events=5, injections_files=[f] if f else None, quiet=True)
        install()
        out.append(analyse(ev, x0, f"R{R} {'own' if f is None else Path(f).parts[-4]}"))
        del ev
    G = np.array([r["grad_log_mu_fd"] for r in out]) * 1000.0
    summ = {"sets": out, "N_grad_log_mu_by_set": G.tolist(), "sd_over_sets": G.std(0, ddof=1).tolist(),
            "mean_delta_sd": np.mean([r["sd_N_grad_log_mu_delta"] for r in out], axis=0).tolist()}
    print(f"[sets] sd over the six sets of N grad log mu: {np.round(summ['sd_over_sets'], 4)}; "
          f"delta-method sd (mean): {np.round(summ['mean_delta_sd'], 4)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sel_sets_R{R}.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "own":
        for R in sys.argv[2:]:
            own(int(R))
    elif mode == "sets":
        sets(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
