#!/usr/bin/env python
"""T1, step 2c: the gradient at the inputs on ten NEW realizations of the same analysis (seeds 111-120).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 \
        /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python new_realizations.py S [S ...]

data/seedS/events/events_corepop.h5 and data/seedS/injections/injections_targeted.h5 exist for S = 111..120 (made by
the same generator settings as seeds 100-110; the events metadata differ only in the seed, the date and the
generator file hash).  No nested runs exist on them.  The model is realization 100's resolved configuration with
ONLY the realization-specific keys replaced (events_file, injections_file(s), realization, redraw_key = the production
key of seed S, run_name), built by prod_driver.setup_model exactly as nocat_eval does.  At the inputs: the centre and
x0 +- h_k e_k, x0 +- (h_k/2) e_k (score_eval.design without the mixed pairs).
    -> results/score_new_S<S>.npz  (same layout as score_R<R>.npz)
"""
import sys
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/"
                   "tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402

import contextlib  # noqa: E402
import copy  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_eval as SE  # noqa: E402

DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")
OUT = HERE / "results"
N = 1000


def cfg_for(S):
    cfg = copy.deepcopy(NE.load_config(100))
    ev = DATA / f"seed{S}" / "events" / "events_corepop.h5"
    inj = DATA / f"seed{S}" / "injections" / "injections_targeted.h5"
    for p in (ev, inj):
        if not p.exists():
            raise FileNotFoundError(p)
    cfg["realization"] = int(S)
    cfg["events_file"] = str(ev)
    cfg["injections_file"] = str(inj)
    cfg["injections_files"] = [str(inj)]
    cfg["redraw_key"] = list(NE.P.redraw_key(int(S), cfg["events_kind"], cfg["events_suffix"], 0))
    cfg["run_name"] = f"single_population/no_catalog/complete/equal_populations/realization_{S}"
    meta = json.loads((DATA / f"seed{S}" / "events" / "events_meta_corepop.json").read_text())
    pop = meta["population"]
    want = {"alpha": 2.3, "mmin": 5.0, "mmax": 80.0, "dm_min": 3.0, "dm_max": 10.0, "peak_fraction": 0.9,
            "peak_mu": 35.0, "peak_sigma": 5.0, "beta": 1.0, "chi_mu": 0.0, "chi_sigma": 0.1, "gamma": 0.0}
    if any(abs(float(pop[k]) - v) > 1e-12 for k, v in want.items()):
        raise RuntimeError(f"seed {S}: population {pop} differs from the inputs")
    return cfg


def run(S):
    f = OUT / f"score_new_S{S}.npz"
    x0 = np.array([NE.truth(100)[k] for k in NE.NAMES])
    X, tags = SE.design(x0, SE.STEP, pairs=False, half=True)
    if f.exists() and np.load(f)["done"].all():
        return
    t0 = time.time()
    cfg = cfg_for(S)
    import prod_driver as PD
    with contextlib.redirect_stdout(io.StringIO()):
        m = PD.setup_model(cfg)
    print(f"[new S{S}] built in {time.time() - t0:.0f} s: n_events {m.n_events}, nsamp {m.nsamp}, "
          f"n_detected {int(m.inj_store.n_injections)}, n_draw {m.n_draw:g}, key {cfg['redraw_key']}", flush=True)
    P = len(X)
    rec = {k: np.full(P, np.nan) for k in SE.SCAL}
    rec["ln_Z"] = np.full((P, N), np.nan)
    rec["var_ln_Z"] = np.full((P, N), np.nan)
    rec["done"] = np.zeros(P, bool)
    for j in range(P):
        point = dict(zip(NE.NAMES, map(float, X[j])))
        r = m.evaluate_events(point)
        lnL, pv, ne, lmu, sc = r["lnL"], r["pe_var"], r["n_eff"], r["log_mu"], r["sel_corr"]
        lnZ = np.asarray(r["event_log_evidence"], float)
        rec["logl"][j] = lnL + 0.5 * pv - 0.5 * N / ne if np.isfinite(lnL) else NE.NEGINF_TO
        rec["lnL"][j], rec["pe_var"][j], rec["n_eff"][j], rec["log_mu"][j], rec["sel_corr"][j] = lnL, pv, ne, lmu, sc
        rec["sum_ln_Z"][j] = lnZ.sum()
        rec["logl_unguarded"][j] = lnZ.sum() + sc + 0.5 * pv - 0.5 * N / ne
        rec["ln_Z"][j], rec["var_ln_Z"][j] = lnZ, np.asarray(r["event_mc_variance"], float)
        rec["done"][j] = True
    np.savez(f, X=X, tags=np.array(tags), x0=x0, step=SE.STEP, R=S, redraw=0, **rec,
             meta=json.dumps({"events_file": cfg["events_file"], "injections_files": cfg["injections_files"],
                              "redraw_key": cfg["redraw_key"], "base_config": "realization_100 nested_1"}))
    print(f"[new S{S}] logl at inputs {rec['logl'][0]:.6f}; -> {f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    for S in sys.argv[1:]:
        run(int(S))
