#!/usr/bin/env python
"""Pre-flight of the sixteen-parameter fit ("everything free"; owner, 6 Dec 2026), on CPU, before anything is submitted.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= <core venv python> tests/allfree_preflight.py \
        --family corepop|obslike [--realization 100] [--limit-events 100] [--nodes 7] [--n-random 60] [--out FILE]

The fit samples every parameter of the population with H0 and f_AGN: the eight of the paper's host-dependent analysis
(H0, f_agn, mu_G, sigma_G, mu_chi, sigma_chi, dmu_G, dmu_chi) and the eight it holds at their inputs (v1, alpha, m_min,
m_max, dm_min, dm_max, beta, gamma). The driver and the model already pass any population parameter that is free to core;
only prod_common.PRIORS lacks the eight names. This test adds them IN THIS PROCESS ONLY (NEW_PRIORS below, the proposal)
and answers, with the run's own model (both catalogs, every detected injection of the realization's set, the first
--limit-events mergers):

  closure   the sixteen-parameter model at the inputs returns the eight-parameter model's ln L, log mu, n_eff, pe_var
            (same mergers, same injections);
  scans     each new parameter across its proposed prior (--nodes points, the others at their inputs): the selection
            term's effective number of injections n_eff, log mu, ln L (is the injection set usable over the whole
            range? where does N^2/n_eff, for N = 1000 mergers, pass the paper's limits?);
  random    --n-random points drawn from the sixteen priors: the same quantities over the prior box.

Nothing in scripts/ or runs/ is written; scripts/ modules are imported only. Output: one JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

A16 = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("A16_SCRIPTS", str(A16 / "scripts")))     # A16_SCRIPTS: a copy of scripts/ under test
RUNS = A16 / "runs"

# the proposal: uniform priors of the eight parameters the paper holds at their inputs (inputs: peak-dominated / observed-like)
NEW_PRIORS = {
    "Om0": (0.2075, 0.4075),   # matter density: core's supported prior range (owner, 6 Dec: seventeen parameters, Om0 too)
    "v1": (0.0, 1.0),          # weight of the power law; the peak holds 1 - v1 (0.10 / 0.908)
    "alpha": (1.0, 6.0),       # index of the power law (2.3 / 3.5)
    "m_min": (4.0, 8.0),       # lower mass limit [Msun] (5.0 / 5.0)
    "m_max": (60.0, 120.0),    # upper mass limit [Msun] (80 / 87)
    "dm_min": (1.0, 10.0),     # width of the taper at the lower limit [Msun] (3.0 / 4.9)
    "dm_max": (0.01, 20.0),    # width of the taper at the upper limit [Msun] (10 / 0.01)
    "beta": (-2.0, 6.0),       # index of the mass-ratio law (1.0 / 1.1)
    "gamma": (-3.0, 6.0),      # rate evolution, (1+z)^(gamma-1) (0 / 0)
}
EIGHT = ["H0", "f_agn", "mu_G", "sigma_G", "mu_chi", "sigma_chi", "dmu_G", "dmu_chi"]
SIXTEEN = ["H0", "Om0", "f_agn", "v1", "alpha", "m_min", "m_max", "dm_min", "dm_max", "mu_G", "sigma_G", "beta", "mu_chi", "sigma_chi",
           "gamma", "dmu_G", "dmu_chi"]
BASE = {"corepop": "host_dependent_populations/both_catalogs/complete/host_dependent/realization_{R}_unif_then_rslice",
        "obslike": "host_dependent_populations/both_catalogs/complete/host_dependent_obslike/realization_{R}_unif_then_rslice"}
N_PROD = 1000        # mergers of a production run: N^2/n_eff is quoted for this number


def runlist_args(name):
    import yaml
    doc = yaml.safe_load((RUNS / "RUNLIST.yaml").read_text())
    for st in doc["stages"]:
        for r in st["runs"]:
            if r["name"] == name:
                return list(r["args"])
    raise SystemExit(f"[fatal] {name} is not in RUNLIST.yaml")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def build(cfg):
    os.environ["DARKSIRENS_ZMAX"] = repr(float(cfg["zmax"]))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import prod_model as PM
    m = PM.make_model(cfg)
    m.import_core()
    import jax
    jax.config.update("jax_enable_x64", True)
    m.build()
    m.bind()
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=list(BASE), required=True)
    ap.add_argument("--realization", type=int, default=100)
    ap.add_argument("--limit-events", type=int, default=100)
    ap.add_argument("--limit-injections", type=int, default=None)
    ap.add_argument("--nodes", type=int, default=7)
    ap.add_argument("--n-random", type=int, default=60)
    ap.add_argument("--skip-closure", action="store_true")
    ap.add_argument("--scan", action="append", default=[], metavar="P=v1,v2,...", help="nodes of one parameter (replaces its default scan)")
    ap.add_argument("--only-scans", default=None, help="comma list: scan only these parameters")
    ap.add_argument("--prior", action="append", default=[], metavar="P=lo,hi", help="override a proposed prior (this process only)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import prod_common as P
    import prod_driver as PD
    for k, v in NEW_PRIORS.items():                       # in this process only
        P.PRIORS[k] = v
    for s in a.prior:
        k, v = s.split("=")
        P.PRIORS[k] = tuple(float(x) for x in v.split(","))
    for k in SIXTEEN:
        if k not in P.PARAM_ORDER:
            P.PARAM_ORDER.append(k)
    name = BASE[a.family].format(R=a.realization)
    args8 = runlist_args(name)
    args16 = list(args8) + ["--free", ",".join(SIXTEEN)]
    out = {"family": a.family, "realization": a.realization, "base_run": name, "args8": args8, "args16": args16,
           "new_priors": {k: list(v) for k, v in NEW_PRIORS.items()}, "limit_events": a.limit_events,
           "limit_injections": a.limit_injections, "N_prod": N_PROD}
    cfgs = {}
    for tag, args in (("8", args8), ("16", args16)):
        cfg = PD.resolve(PD.parse_args(args))
        cfg["limit_events"] = a.limit_events
        if a.limit_injections:
            cfg["limit_injections"] = a.limit_injections
        cfgs[tag] = cfg
    c16 = cfgs["16"]
    assert c16["free"] == SIXTEEN and not c16["population_fixed"], (c16["free"], c16["population_fixed"])
    pv, off = c16["population_values"], c16["agn_offsets_truth"]
    truth16 = {"H0": 67.74, "Om0": float(P.OM0), "f_agn": float(c16["planted_f_agn"]), **{k: float(pv[k]) for k in P.POP_NAMES},
               "dmu_G": float(off["dmu_G"]), "dmu_chi": float(off["dmu_chi"])}
    truth16 = {k: truth16[k] for k in SIXTEEN}
    out["truth"] = truth16
    out["priors16"] = {k: list(map(float, c16["priors"][k])) for k in SIXTEEN}
    log(f"{a.family} realization {a.realization}: free {c16['free']}")
    log(f"priors {out['priors16']}")
    log(f"inputs {truth16}")
    inside = {k: c16["priors"][k][0] <= truth16[k] <= c16["priors"][k][1] for k in SIXTEEN}
    assert all(inside.values()), inside

    def pack(r, coords, secs):
        ne = r["n_eff"]
        return {"coords": {k: float(v) for k, v in coords.items()}, "lnL": r["lnL"], "pe_var": r["pe_var"], "n_eff": ne,
                "log_mu": r["log_mu"], "sel_corr": r["sel_corr"], "N2_over_neff_prod": (N_PROD ** 2 / ne if ne and ne > 0 else None),
                "seconds": secs}

    t0 = time.time()
    m16 = build(c16)
    log(f"sixteen-parameter model built and bound in {time.time() - t0:.0f} s; core labels {m16.labels}; mergers {m16.n_events} x "
        f"{m16.nsamp}; injections {m16.info.get('n_detected_injections')}")
    out["core_labels_16"] = list(m16.labels)
    tc = time.time()
    r16 = m16.evaluate(truth16)
    r16 = pack(r16, truth16, time.time() - tc)
    log(f"at the inputs (16): lnL {r16['lnL']:.6f} log_mu {r16['log_mu']:.8f} n_eff {r16['n_eff']:.1f} pe_var {r16['pe_var']:.6f} "
        f"({r16['seconds']:.1f} s, first call with compilation)")
    tc = time.time()
    r16b = pack(m16.evaluate(truth16), truth16, time.time() - tc)
    log(f"second call: {r16b['seconds']:.1f} s")
    out["inputs_16"] = r16
    out["seconds_per_call_cpu"] = r16b["seconds"]
    if not a.skip_closure:
        t0 = time.time()
        m8 = build(cfgs["8"])
        truth8 = {k: truth16[k] for k in EIGHT}
        tc = time.time()
        r8 = pack(m8.evaluate(truth8), truth8, time.time() - tc)
        log(f"eight-parameter model built in {time.time() - t0:.0f} s; at the inputs (8): lnL {r8['lnL']:.6f} log_mu {r8['log_mu']:.8f} "
            f"n_eff {r8['n_eff']:.1f} pe_var {r8['pe_var']:.6f}")
        out["inputs_8"] = r8
        out["closure"] = {k: abs(r16[k] - r8[k]) for k in ("lnL", "log_mu", "n_eff", "pe_var", "sel_corr")}
        log(f"CLOSURE |16 - 8| at the inputs: {out['closure']}")
        del m8
    # scans of each new parameter, the others at their inputs
    scans = {}
    given = {s.split("=")[0]: [float(x) for x in s.split("=")[1].split(",")] for s in a.scan}
    which = a.only_scans.split(",") if a.only_scans else list(NEW_PRIORS)
    for p in which:
        lo, hi = c16["priors"][p]
        xs = np.array(given[p]) if p in given else np.linspace(lo, hi, a.nodes)
        rows = []
        for x in xs:
            c = dict(truth16)
            c[p] = float(x)
            tc = time.time()
            rows.append(pack(m16.evaluate(c), c, time.time() - tc))
        scans[p] = rows
        log(f"scan {p:7s} " + "  ".join(f"{r['coords'][p]:.3g}: n_eff {r['n_eff']:.3g} log_mu {r['log_mu']:+.3f} lnL "
                                        f"{r['lnL'] - r16['lnL']:+.1f}" if np.isfinite(r["lnL"]) else
                                        f"{r['coords'][p]:.3g}: n_eff {r['n_eff']:.3g} lnL -inf" for r in rows))
    out["scans"] = scans
    # random points of the sixteen priors
    rng = np.random.default_rng(20261206)
    rows = []
    for i in range(a.n_random):
        c = {k: float(rng.uniform(*c16["priors"][k])) for k in SIXTEEN}
        tc = time.time()
        rows.append(pack(m16.evaluate(c), c, time.time() - tc))
    out["random"] = rows
    if rows:
        ne = np.array([r["n_eff"] for r in rows], float)
        fin = np.array([np.isfinite(r["lnL"]) for r in rows])
        q = np.nanpercentile(ne, [0, 5, 25, 50, 75, 95, 100])
        log(f"random prior points ({len(rows)}): n_eff min/5/25/50/75/95/max {' '.join(f'{v:.3g}' for v in q)}; "
            f"n_eff < 5 N ({5 * N_PROD}): {np.mean(ne < 5 * N_PROD):.2f}; N^2/n_eff > 20: {np.mean(N_PROD ** 2 / ne > 20):.2f}; "
            f"lnL finite: {fin.mean():.2f}")
    outp = Path(a.out or A16 / "tests" / "results" / f"allfree_preflight_{a.family}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1))
    log(f"-> {outp}")


if __name__ == "__main__":
    main()
