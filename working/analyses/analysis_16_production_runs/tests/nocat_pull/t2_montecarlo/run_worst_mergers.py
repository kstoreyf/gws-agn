#!/usr/bin/env python
"""The most poorly sampled mergers of one realization at up to ~1M posterior samples each (CPU only).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 <core venv python> run_worst_mergers.py R [BLOCKS] [K]

The K lowest-ESS mergers of results/samples_r<R>_n128000.npz ("lowest_ess"). Their samples are the production redraw's:
block b (2000 samples) is drawn for the WHOLE set from SeedSequence(redraw_key + [b]) exactly as prod_model.load_events
does, and the K mergers' rows kept (as tests/obslike_steps_merger.py 'single'); BLOCKS blocks (default 512 = 1,024,000
samples). They are post-processed (mc_redraw.postprocess) and loaded with darksirens' own loader, bound to the run's model
(prod_model, its own config; limit_injections 5000: the per-merger terms do not involve the injections) and evaluated at
both ridge points with core's per-sample log weights captured (nocat_eval's capture). Blocks 0-3 are checked against
the 128000-sample run's production terms. Then per merger: g = ln_Z + var/2 for disjoint subsets of 8000, 32000,
128000, 512000 and all samples; D_i = g(low) - g(input) against the number of samples.
-> results/worst_r<R>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
BLOCK = 2000


def lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def main(R, nblocks, K):
    t0 = time.time()
    import prod_common as P
    import mc_redraw as M
    Z = np.load(RES / f"samples_r{R}_n128000.npz")
    idx = np.asarray(Z["lowest_ess"][:K], int)
    pts = json.loads((HERE / "points.json").read_text())[str(R)]
    cfg = NE.load_config(R)
    cfg["limit_injections"] = 5000
    obs, attrs, nobs, _ = M.read_event_set(cfg["events_file"])
    g = M.generator()
    raw = {}
    for b in range(nblocks):
        rng = np.random.default_rng(np.random.SeedSequence(list(cfg["redraw_key"]) + [b]))
        p = g.posterior_samples_v3(rng, obs, P.REDRAW_BLOCK)
        for k, v in p.items():
            raw.setdefault(k, []).append(np.asarray(v).reshape(nobs, P.REDRAW_BLOCK)[idx])
        if b % 64 == 63:
            print(f"[r{R}] redraw block {b + 1}/{nblocks} ({time.time() - t0:.0f} s)", flush=True)
    ns = nblocks * BLOCK
    post = {k: np.concatenate(v, axis=1).ravel() for k, v in raw.items()}
    del raw
    post = M.postprocess(post, K, ns)
    sub = {k: v for k, v in post.items() if k in M.STORE_COLUMNS}
    import prod_model as PM
    os.environ["DARKSIRENS_ZMAX"] = repr(float(cfg["zmax"]))
    m = PM.make_model(cfg)
    m.import_core()
    import jax
    jax.config.update("jax_enable_x64", True)
    m.build()
    store = M.load_store(m.ds, sub, attrs, K, ns)
    m.bind(events_store=store)
    NE.install_capture()
    pw = np.asarray(m.b.gw_pe.prior_wt, float).reshape(K, ns)
    lp = np.log(pw)
    out = {"R": R, "mergers": idx.tolist(), "nsamp": ns, "points": {nm: pts[nm]["x"] for nm in ("low", "input")}}
    G = {}
    for j, nm in enumerate(("low", "input")):
        x = pts[nm]["x"]
        NE._CAP["blocks"] = {}
        NE._CAP["on"] = True
        try:
            r = m.evaluate_events(dict(zip(NE.NAMES, map(float, x))))
        finally:
            NE._CAP["on"] = False
        ldw = np.full(K * ns, np.nan)
        for s, v in NE._CAP["blocks"].items():
            ldw[s:s + v.size] = v
        NE._CAP["blocks"] = {}
        ldw = ldw.reshape(K, ns)
        chk = float(np.max(np.abs(lse(ldw) - np.log(ns) - np.asarray(r["event_log_evidence"]))))
        L1 = lse(ldw.reshape(K, nblocks, BLOCK), -1)
        L2 = lse(2 * ldw.reshape(K, nblocks, BLOCK), -1)
        LP = lse(lp.reshape(K, nblocks, BLOCK), -1)
        G[nm] = (L1, L2, LP)
        # production check: blocks 0-3 renormalised as core does, against the 128000-sample run's production terms
        c = lse(LP[:, :4], -1) - lse(LP, -1)
        lnz8 = lse(L1[:, :4], -1) + c - np.log(8000)
        ref = Z["lnZ_8000"][j, 0, idx]
        out[f"check_{nm}"] = {"capture_vs_core": chk, "production_lnZ_max_abs_diff": float(np.max(np.abs(lnz8 - ref)))}
        print(f"[r{R}] {nm}: capture check {chk:.1e}; blocks 0-3 vs the production terms max |diff| "
              f"{out[f'check_{nm}']['production_lnZ_max_abs_diff']:.1e}", flush=True)

    def gsub(nm, blocks):
        L1, L2, _ = G[nm]
        s = len(blocks) * BLOCK
        a1, a2 = lse(L1[:, blocks], -1), lse(L2[:, blocks], -1)
        var = np.exp(a2 - 2 * a1) - 1.0 / s
        return a1 - np.log(s) + 0.5 * var, var

    lad = {}
    for sb in (4, 16, 64, 256, nblocks):
        if sb > nblocks:
            continue
        Kk = nblocks // sb
        Di = np.array([gsub("low", list(range(k * sb, (k + 1) * sb)))[0] - gsub("input", list(range(k * sb, (k + 1) * sb)))[0]
                       for k in range(Kk)])                         # (Kk, K)
        ess = np.array([1.0 / (gsub(nm, list(range(0, sb)))[1] + 1.0 / (sb * BLOCK)) for nm in ("low", "input")])
        lad[str(sb * BLOCK)] = {"streams": Kk, "D_i_mean": Di.mean(0).tolist(),
                                "D_i_sd": (Di.std(0, ddof=1) if Kk > 1 else np.zeros(K)).tolist(),
                                "D_sum_mean": float(Di.sum(1).mean()),
                                "D_sum_sd": float(Di.sum(1).std(ddof=1)) if Kk > 1 else None,
                                "ess_first_stream_low_input": ess.tolist()}
        print(f"[r{R}] n={sb * BLOCK:8d} streams {Kk:3d}: sum D_i mean {Di.sum(1).mean():+.4f}"
              + (f" sd {Di.sum(1).std(ddof=1):.4f}" if Kk > 1 else "")
              + " | per merger " + " ".join(f"{a:+.3f}" for a in Di.mean(0))
              + " | ESS(1st) low " + " ".join(f"{e:.0f}" for e in ess[0]), flush=True)
    out["ladder"] = lad
    allD = lad[str(nblocks * BLOCK)]["D_i_mean"]
    out["bias_of_D_at_8000_vs_all"] = float(lad["8000"]["D_sum_mean"] - sum(allD))
    out["bias_of_D_at_128000_vs_all"] = float(lad["128000"]["D_sum_mean"] - sum(allD)) if "128000" in lad else None
    out["seconds"] = time.time() - t0
    (RES / f"worst_r{R}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[r{R}] bias of sum D_i at 8000 vs {ns}: {out['bias_of_D_at_8000_vs_all']:+.4f}; at 128000: "
          f"{out['bias_of_D_at_128000_vs_all']:+.4f} ({out['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 512, int(sys.argv[3]) if len(sys.argv) > 3 else 6)
