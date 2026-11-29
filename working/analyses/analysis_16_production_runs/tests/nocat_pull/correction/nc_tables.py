#!/usr/bin/env python
"""c(H0) = logl(with W) - logl(production) of no-catalog runs on H0 = 50, 52, ..., 100, plus the check that the
evaluator reproduces the stored likelihood (W = 1) and c at the odd nodes 51, ..., 99 (interpolation check).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 $PY nc_tables.py RUN [RUN ...]

RUN = run name under A16/runs. Output: results/table_<run with / -> __>.json (skipped when present, --force redoes).
Nested runs: the nuisance parameters at each H0 are the posterior-weighted mean of the stored points within a
window of H0 (nc_lib.nuisance_at). Grid runs: the run's population is fixed, the point is H0 alone.
Check (a): grids, the stored lnL, pe_var, n_eff, log_mu, sel_corr of three fine-pass nodes and one coarse-pass node;
nested runs, the stored logl and blob of three stored points (the largest logl and two drawn by posterior weight).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nc_lib as NC  # noqa: E402  (before jax)

import numpy as np  # noqa: E402

NODES = np.arange(50.0, 100.01, 2.0)
ODD = np.arange(51.0, 99.01, 2.0)
OUT = HERE / "results"
BLOB = ("lnL", "pe_var", "n_eff", "log_mu", "sel_corr")


def check_grid(ev):
    import h5py
    rows = []
    d = NC.run_dir(ev.run) / "grid"
    for nm, picks in (("fine", "three"), ("coarse", "one")):
        p = d / f"{nm}.h5"
        if nm == "fine" and (d / "fine_widened.h5").exists():
            p = d / "fine_widened.h5"
        with h5py.File(p, "r") as h:
            ax = np.asarray(h["axis_H0"][()], float)
            g = {k: np.asarray(h[k][()], float) for k in BLOB}
        fin = np.where(np.isfinite(g["lnL"]))[0]
        idx = [fin[0], fin[len(fin) // 2], fin[-1]] if picks == "three" else [fin[len(fin) // 3]]
        for i in idx:
            r = ev.production({"H0": float(ax[i])})
            st = {k: float(g[k][i]) for k in BLOB}
            corr_st = st["lnL"] + 0.5 * st["pe_var"] - 0.5 * ev.N / st["n_eff"]
            rows.append({"file": p.name, "H0": float(ax[i]), "stored": st, "mine": {k: r[k] for k in BLOB},
                         "abs_diff": {**{k: abs(r[k] - st[k]) for k in BLOB}, "logl": abs(r["logl"] - corr_st)},
                         "rel_diff_n_eff": abs(r["n_eff"] - st["n_eff"]) / st["n_eff"]})
    return rows


def check_nested(ev, st, rng):
    ok = np.where(st["logl"] > -1e299)[0]
    w = np.exp(st["lnw"][ok] - st["lnw"][ok].max())
    w /= w.sum()
    pick = [int(ok[np.argmax(st["logl"][ok])])] + [int(x) for x in rng.choice(ok, 2, replace=False, p=w)]
    rows = []
    for i in pick:
        pt = dict(zip(st["names"], map(float, st["samples"][i])))
        r = ev.production(pt)
        b = st["blob"][i]
        rows.append({"index": i, "part": int(st["part"][i]), "point": pt, "stored_logl": float(st["logl"][i]),
                     "stored_blob": dict(zip(BLOB, map(float, b))), "mine_logl": r["logl"],
                     "abs_diff": {"logl": abs(r["logl"] - float(st["logl"][i])),
                                  **{k: abs(r[k] - float(b[j])) for j, k in enumerate(BLOB)}},
                     "rel_diff_n_eff": abs(r["n_eff"] - float(b[2])) / float(b[2])})
    return rows


def table(run, force=False):
    out = OUT / f"table_{NC.slug(run)}.json"
    if out.exists() and not force:
        print(f"[skip] {out.name} exists", flush=True)
        return
    t0 = time.time()
    ev = NC.RunEval(run)
    print(f"[{time.strftime('%H:%M:%S')}] {ev}; setup {ev.setup_seconds:.0f}s, compile {ev.compile_seconds:.0f}s", flush=True)
    mode = NC.mode_of(run)
    rng = np.random.default_rng(20261129)
    res = {"run": run, "mode": mode, "free": ev.free, "z1": ev.z1, "seed": ev.seed, "N": ev.N, "nsamp": ev.nsamp,
           "n_detected_injections": ev.n_detected, "n_draw": ev.n_draw,
           "injections_files": ev.cfg.get("injections_files") or [ev.cfg["injections_file"]],
           "redraw_key": ev.cfg["redraw_key"], "redraw_mixture": ev.cfg.get("redraw_mixture", "off"),
           "events_file": ev.cfg["events_file"], "population_values": ev.cfg["population_values"]}
    if mode == "grid":
        assert ev.free == ["H0"], ev.free
        res["check_a"] = check_grid(ev)
        st = None
    else:
        st = NC.stored_nested(run)
        assert st["names"] == ev.free, (st["names"], ev.free)
        res["check_a"] = check_nested(ev, st, rng)
    res["check_a_max_abs_diff"] = {k: max(r["abs_diff"][k] for r in res["check_a"]) for k in res["check_a"][0]["abs_diff"]}
    print(f"  check (a): {res['check_a_max_abs_diff']}", flush=True)
    for tag, hs in (("nodes", NODES), ("odd", ODD)):
        rows = []
        for h in hs:
            if st is None:
                pt, info = {"H0": float(h)}, {"fixed_population": True}
            else:
                nu, info = NC.nuisance_at(st, ev.free, float(h))
                pt = {"H0": float(h), **nu}
            r = ev.c(pt)
            rows.append({"H0": float(h), "point": pt, "nuisance_info": info, **r})
        res[tag] = rows
        print(f"  {tag}: c = " + " ".join(f"{r['c']:+.3f}" for r in rows), flush=True)
    res["H0_nodes"] = [r["H0"] for r in res["nodes"]]
    res["c"] = [r["c"] for r in res["nodes"]]
    from scipy.interpolate import CubicSpline
    sp = CubicSpline(res["H0_nodes"], res["c"])
    res["odd_minus_spline"] = [r["c"] - float(sp(r["H0"])) for r in res["odd"]]
    res["odd_minus_spline_max_abs"] = float(np.max(np.abs(res["odd_minus_spline"])))
    res["n_guarded_nodes"] = int(sum(r["guarded_prod"] or r["guarded_w"] for r in res["nodes"] + res["odd"]))
    res["seconds"] = time.time() - t0
    res["setup_seconds"], res["compile_seconds"] = ev.setup_seconds, ev.compile_seconds
    NC.jdump(res, out)
    print(f"[{time.strftime('%H:%M:%S')}] wrote {out.name}: odd-node spline residual max {res['odd_minus_spline_max_abs']:.4f}; "
          f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    for run in a:
        table(run, force="--force" in sys.argv)
