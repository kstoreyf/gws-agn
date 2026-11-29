#!/usr/bin/env python
"""T1, step 3d: the gradient along the degeneracy split by OBSERVED SNR, each bin against its own selection term.

    <core venv python> snr_split.py      (reads results/score_R*.npz, score_new_S*.npz, quad_bins_res0.5.json,
                                           score_summary.json; the events files for rho_obs)
    <core venv python> snr_split.py mc   (the same with bins of the observed detector-frame chirp mass)
    -> results/snr_split.json (results/mc_split.json), printed table

For a bin B of observed SNR: T_B = sum_{i in B} v . g_i  -  N_B v . grad log mu_B, with g_i the per-merger gradient
of ln_Z_i + var_i/2 at the inputs (score_eval stencil, Richardson), v the common ridge direction (score_summary),
mu_B by quadrature (quad_bins.py).  Under a correct model E[T_B] = 0 for every bin; sd from the per-merger scatter,
sqrt(N_B var_i(v . g_i)).  The bin [8, inf) is the whole sample with the quadrature selection term in place of the
injection one (and without the Taylor terms, which contribute 0.001 along v).
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tool"))
import score_analyze as SA  # noqa: E402

DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")


def obs_var(path, which):
    with h5py.File(path, "r") as f:
        if which == "rho":
            return np.asarray(f["truth"]["obs_rho"][()])[:1000]
        return np.exp(np.asarray(f["truth"]["obs_lnmc"][()])[:1000])          # observed detector-frame chirp mass


def main(which="rho"):
    summ = json.loads((RES / "score_summary.json").read_text())
    v = np.array(summ["combined"]["common_ridge_v"])[:3]
    qb = json.loads((RES / ("quad_bins_res0.5.json" if which == "rho" else "quad_bins_mc_res0.5.json")).read_text())
    lo_k, hi_k = ("rho_lo", "rho_hi") if which == "rho" else ("mc_lo", "mc_hi")
    bins = [(b[lo_k], b[hi_k] if b[hi_k] is not None else np.inf,
             v @ np.array(b["grad_log_mu_bin (H0, mu_G, sigma_G)"])) for b in qb["bins"]]
    sets = {"original": [], "new": []}
    import nocat_eval as NE
    for R in SA.REAL:
        z = SA.load(R)
        if z is not None:
            sets["original"].append((R, z, NE.load_config(R)["events_file"]))
    for f in sorted(RES.glob("score_new_S*.npz")):
        z = dict(np.load(f))
        if z["done"].all():
            S = int(z["R"])
            sets["new"].append((S, z, str(DATA / f"seed{S}" / "events" / "events_corepop.h5")))
    out = {"v_H0_muG_sigG": v.tolist(), "bins": []}
    per = {}
    for name, lst in sets.items():
        for R, z, evf in lst:
            F, _ = SA.fields(z)
            ix = SA.idx(z["tags"])
            g = SA.grad(F["c"], ix, z["step"])[0][:, :3] @ v
            per[(name, R)] = (g, obs_var(evf, which))
    for a, b, vg in bins:
        row = {"rho_lo": a, "rho_hi": None if not np.isfinite(b) else b, "v_grad_log_mu_bin": float(vg)}
        for name in sets:
            T, var, n = 0.0, 0.0, 0
            Ts = []
            for (nm, R), (g, rho) in per.items():
                if nm != name:
                    continue
                m = (rho >= a) & (rho < b)
                t = float(g[m].sum() - m.sum() * vg)
                Ts.append(t)
                T += t
                var += m.sum() * g[m].var(ddof=1)
                n += int(m.sum())
            if Ts:
                row[name] = {"n_realizations": len(Ts), "n_mergers": n, "T_sum": T, "sd": float(np.sqrt(var)),
                             "z": T / np.sqrt(var), "T_per_realization": Ts}
        out["bins"].append(row)
    out["variable"] = "observed SNR" if which == "rho" else "observed detector-frame chirp mass"
    (RES / ("snr_split.json" if which == "rho" else "mc_split.json")).write_text(json.dumps(out, indent=1))
    print(f"{which} bin      v.grad log mu_B   original: n   T_sum +- sd (z)          new: n   T_sum +- sd (z)")
    for r in out["bins"]:
        s = f"[{r['rho_lo']:g},{r['rho_hi'] if r['rho_hi'] else 'inf'})".ljust(14) + f"{r['v_grad_log_mu_bin']:+.6f}   "
        for name in ("original", "new"):
            if name in r:
                q = r[name]
                s += f"{q['n_mergers']:6d} {q['T_sum']:+8.3f} +- {q['sd']:.3f} ({q['z']:+.2f})   "
        print(s)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rho")
