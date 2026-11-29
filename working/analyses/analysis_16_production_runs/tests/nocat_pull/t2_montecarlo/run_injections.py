#!/usr/bin/env python
"""The selection part of D = ln L(low) - ln L(input) against the injection set (CPU only).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 <core venv python> run_injections.py R [--subsets 400]

D_sel = S(low) - S(input), S = -N log_mu + N (N + 2) / (2 n_eff), N = 1000: the selection part of the stored logl
(core's N(N+3)/(2 n_eff) plus the driver's -N/(2 n_eff)); it is the same for every set of posterior samples.

1. The run's own injection set: every detected injection's log weight is captured as core computes it (a host
   callback, ordered, on the log_weight_fn that darksirens.likelihood.hierarchical passes to compute_selection_term;
   this process only); log_mu and n_eff recomputed from the captured weights are checked against core's. Then in
   numpy: random subsets of the draws (each draw kept with probability f = 1/2, 1/4, 1/8, 1/16; N_draw -> f N_draw),
   --subsets of each: D_sel per subset, its mean (bias against the number of draws) and scatter (the scatter of
   D_sel(1/2) about the full value equals the full set's Monte Carlo sd of D_sel to first order). Higher cumulants
   of the per-injection weights give the next order of -N ln mu_hat.
2. Every other injection set of the realization on disk (data/seedR/injections/*.h5 with other proposals, and
   data/seedR/mc_accuracy/inj_setJ, same proposal as the run's), each alone; the same-proposal sets also pooled with
   the run's (prod_model's pooling). Their D_sel against the run's.
The mergers enter through limit_events=5 only to make the evaluator fast; nothing here depends on them.
-> results/injections_r<R>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")
N = 1000
_SEL = {"on": False, "chunks": [], "installed": False}


def _cb(ldw):
    if _SEL["on"]:
        _SEL["chunks"].append(np.array(ldw, dtype=float))


def install_sel_capture():
    if _SEL["installed"]:
        return
    import jax
    import darksirens.likelihood.hierarchical as H
    orig = H.compute_selection_term

    def patched(gw_sel, em_catalog_sel, log_weight_fn, Ndraw, nEvents, sel_batch_size=None, sky_log_weight_fn=None):
        if sky_log_weight_fn is not None:
            raise RuntimeError("an angular selection weight is present; the capture would miss it")

        def lw(*a, **k):
            ldw = log_weight_fn(*a, **k)
            jax.debug.callback(_cb, ldw, ordered=True)
            return ldw
        return orig(gw_sel, em_catalog_sel, lw, Ndraw, nEvents, sel_batch_size=sel_batch_size,
                    sky_log_weight_fn=sky_log_weight_fn)

    H.compute_selection_term = patched
    _SEL["installed"] = True


def lse(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m))) if np.isfinite(m) else -np.inf


def S_of(log_mu, n_eff):
    return -N * log_mu + 0.5 * N * (N + 2) / n_eff


def sel_stats(ldw, ndraw):
    """log_mu, n_eff (core's formulas) and the relative cumulants of the estimate mu_hat from log weights."""
    a1, a2, a3, a4 = lse(ldw), lse(2 * ldw), lse(3 * ldw), lse(4 * ldw)
    log_mu = a1 - np.log(ndraw)
    inv = np.exp(a2 - 2 * a1) - 1.0 / ndraw
    # X = mu_hat/mu - 1: E X^2 ~ sum w^2/(sum w)^2 (= 1/n_eff), E X^3 ~ sum w^3/(sum w)^3 - 3 (sum w^2)/(sum w)^2 / ndraw...
    k3 = np.exp(a3 - 3 * a1)        # leading term of the third relative moment of mu_hat
    k4 = np.exp(a4 - 4 * a1)
    return log_mu, 1.0 / inv, k3, k4


def evaluate(ev, x, capture):
    _SEL["chunks"] = []
    _SEL["on"] = capture
    try:
        r = ev.at_array(x)
    finally:
        _SEL["on"] = False
    out = {"log_mu": r["log_mu"], "n_eff": r["n_eff"]}
    if capture:
        ldw = np.concatenate(_SEL["chunks"])
        _SEL["chunks"] = []
        n_det = ev.n_detected
        tail = ldw[n_det:]
        ldw = ldw[:n_det]
        ldw = np.where(np.isfinite(ldw), ldw, -np.inf)
        lm, ne, k3, k4 = sel_stats(ldw, ev.n_draw)
        out.update({"ldw": ldw, "check_log_mu": lm - r["log_mu"], "check_n_eff_rel": ne / r["n_eff"] - 1,
                    "n_padded": int(tail.size), "k3": k3, "k4": k4})
    return out


def main(R, nsub, seed):
    t0 = time.time()
    P = json.loads((HERE / "points.json").read_text())[str(R)]
    X = {nm: P[nm]["x"] for nm in ("low", "input")}
    rec = {"R": R, "points": X, "sets": {}}
    ev = NE.Evaluator(R, limit_events=5, quiet=True)
    install_sel_capture()
    own = {nm: evaluate(ev, X[nm], True) for nm in X}
    ndraw = ev.n_draw
    for nm in X:
        print(f"[r{R}] own set {nm}: log_mu {own[nm]['log_mu']:.8f} n_eff {own[nm]['n_eff']:.1f} | from captured weights:"
              f" log_mu diff {own[nm]['check_log_mu']:+.1e}, n_eff rel diff {own[nm]['check_n_eff_rel']:+.1e},"
              f" padded rows {own[nm]['n_padded']}", flush=True)
    Sl, Si = S_of(own["low"]["log_mu"], own["low"]["n_eff"]), S_of(own["input"]["log_mu"], own["input"]["n_eff"])
    D_own = Sl - Si
    rec["own"] = {"file": ev.cfg["injections_file"], "n_detected": ev.n_detected, "n_draw": ndraw, "D_sel": D_own,
                  **{f"{k}_{nm}": float(own[nm][k]) for nm in X for k in ("log_mu", "n_eff", "check_log_mu",
                                                                          "check_n_eff_rel", "k3", "k4")}}
    # next order of the selection estimate: E[-N ln(1+X)] = N/2 E X^2 - N/3 E X^3 + N/4 E X^4 ...; the stored logl
    # removes N(N+2)/(2 n_eff). The third-moment term of the likelihood estimator mu_hat^-N itself:
    # E[(1+X)^-N] = 1 + N(N+1)/2 E X^2 - N(N+1)(N+2)/6 E X^3 + ...
    for nm in X:
        rec["own"][f"third_order_N3_EX3_over_6_{nm}"] = float(N * (N + 1) * (N + 2) / 6 * own[nm]["k3"])
    rec["own"]["third_order_term_D"] = rec["own"]["third_order_N3_EX3_over_6_low"] - \
        rec["own"]["third_order_N3_EX3_over_6_input"]
    print(f"[r{R}] own set D_sel {D_own:+.4f}; N^3 E[X^3]/6 low/in {rec['own']['third_order_N3_EX3_over_6_low']:.2e}/"
          f"{rec['own']['third_order_N3_EX3_over_6_input']:.2e}", flush=True)

    # ------------------------------------------------------------- random subsets of the draws
    rng = np.random.default_rng([20261128, R, seed])
    wl, wi = own["low"]["ldw"], own["input"]["ldw"]
    nd = wl.size
    sub = {}
    for f in (0.5, 0.25, 0.125, 0.0625):
        D = np.empty(nsub)
        for k in range(nsub):
            m = rng.random(nd) < f
            lml, nel, _, _ = sel_stats(wl[m], f * ndraw)
            lmi, nei, _, _ = sel_stats(wi[m], f * ndraw)
            D[k] = S_of(lml, nel) - S_of(lmi, nei)
        sub[str(f)] = {"n": nsub, "mean_minus_full": float(D.mean() - D_own), "sd": float(D.std(ddof=1)),
                       "sem": float(D.std(ddof=1) / np.sqrt(nsub)),
                       "rms_about_full": float(np.sqrt(np.mean((D - D_own) ** 2))),
                       "quantiles_5_50_95_minus_full": (np.quantile(D, [0.05, 0.5, 0.95]) - D_own).tolist()}
        print(f"[r{R}] subsets f={f}: D_sel mean - full {D.mean() - D_own:+.4f} +- {sub[str(f)]['sem']:.4f}, "
              f"sd {D.std(ddof=1):.4f}, median - full {sub[str(f)]['quantiles_5_50_95_minus_full'][1]:+.4f}", flush=True)
    rec["subsets"] = sub
    # the full set's MC sd of D_sel: scatter of the half subsets about the full value
    rec["own"]["mc_sd_D_sel_from_halves"] = sub["0.5"]["rms_about_full"]
    # first-order prediction of that sd: Var(N dlog_mu) = N^2 [1/neff_l + 1/neff_i - 2 cov]; cov from the weights
    w1 = np.exp(wl - lse(wl))
    w2 = np.exp(wi - lse(wi))
    cov = float(np.sum(w1 * w2))                                    # sum w1 w2 / (sum w1 sum w2)
    v1 = float(np.sum(w1 * w1))
    v2 = float(np.sum(w2 * w2))
    rec["own"]["mc_sd_D_sel_first_order"] = float(N * np.sqrt(max(v1 + v2 - 2 * cov, 0.0)))
    rec["own"]["corr_low_input"] = float(cov / np.sqrt(v1 * v2))
    print(f"[r{R}] full-set MC sd of D_sel: from halves {rec['own']['mc_sd_D_sel_from_halves']:.4f}, first-order "
          f"{rec['own']['mc_sd_D_sel_first_order']:.4f} (correlation of the two points' estimates "
          f"{rec['own']['corr_low_input']:.4f})", flush=True)
    del own, wl, wi, w1, w2
    _SEL["chunks"] = []

    # ------------------------------------------------------------- other injection sets
    seedd = DATA / f"seed{R}"
    own_file = Path(ev.cfg["injections_file"])
    others = [p for p in sorted((seedd / "injections").glob("injections_*.h5")) if p.resolve() != own_file.resolve()]
    same = sorted((seedd / "mc_accuracy").glob(f"inj_set*/seed{R}/injections/injections_targeted.h5"))
    jobs = [(p.parent.parent.parent.name if p in same else p.stem, [p]) for p in others + same]
    if same:
        jobs.append(("pooled_own_plus_" + str(len(same)), [own_file] + same))
    del ev
    for label, files in jobs:
        tt = time.time()
        try:
            e2 = NE.Evaluator(R, limit_events=5, injections_files=[str(f) for f in files], quiet=True)
        except Exception as exc:  # noqa: BLE001
            rec["sets"][label] = {"error": repr(exc)}
            print(f"[r{R}] {label}: error {exc!r}", flush=True)
            continue
        rr = {nm: evaluate(e2, X[nm], False) for nm in X}
        d = S_of(rr["low"]["log_mu"], rr["low"]["n_eff"]) - S_of(rr["input"]["log_mu"], rr["input"]["n_eff"])
        rec["sets"][label] = {"files": [str(f) for f in files], "n_detected": e2.n_detected, "n_draw": e2.n_draw,
                              "D_sel": d, "D_sel_minus_own": d - D_own,
                              **{f"{k}_{nm}": float(rr[nm][k]) for nm in X for k in ("log_mu", "n_eff")}}
        print(f"[r{R}] {label}: n_det {e2.n_detected} n_draw {e2.n_draw:.3g} n_eff low/in {rr['low']['n_eff']:.3g}/"
              f"{rr['input']['n_eff']:.3g} D_sel {d:+.4f} (minus own {d - D_own:+.4f}) ({time.time() - tt:.0f} s)",
              flush=True)
        del e2
    rec["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"injections_r{R}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(f"[r{R}] done in {rec['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int, nargs="+")
    ap.add_argument("--subsets", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for R in a.R:
        main(R, a.subsets, a.seed)
