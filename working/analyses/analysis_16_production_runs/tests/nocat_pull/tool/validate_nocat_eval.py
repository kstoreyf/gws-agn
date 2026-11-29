#!/usr/bin/env python
"""Validate nocat_eval against the stored nested samples (CPU).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 <core venv python> validate_nocat_eval.py stored R
    ... validate_nocat_eval.py options R          (the optional settings: per-sample capture, nsamp, redraw, injections)
    ... validate_nocat_eval.py injsets R          (log_mu of the own and further injection sets: scatter vs 1/sqrt(n_eff))

stored R: points of both nested parts spread over H0 50..100: per 2-unit H0 bin the finite point of largest logl
(alternating parts) plus, every other bin, a random finite point; plus 3 guarded points (logl = -1e300). Each is
evaluated and compared with the stored logl and the five blob columns; identities checked: stored logl = blob lnL +
pe_var/2 - N/(2 n_eff); lnL = sum ln_Z + sel_corr. The run-list resolution of the run (prod_driver.resolve of the
run list's arguments) is compared with the config.json the tool reads.
-> validation_stored_r<R>.json, validation_stored_r<R>.npz (per point ln_Z, var_ln_Z)

options R: (a) Evaluator(R, per_sample=True) at 3 stored points: totals against stored; ln_Z and ess from the
captured per-sample weights against core's; (b) nsamp=16000 with capture: ln_Z of the first 8000 samples (p_pe
renormalised over them, ldw_S = ldw + ln sum_S p_pe) against the 8000-sample ln_Z; (c) redraw_index=1; (d) another
injection set of the realization (mc_accuracy inj_set1) alone and pooled with the run's own.
-> validation_options_r<R>.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nocat_eval as NE  # noqa: E402  (sets the CPU environment before jax)

import numpy as np  # noqa: E402

KEYS = ("logl",) + NE.BLOB_NAMES


def runlist_check(R):
    import yaml
    import prod_driver as PD
    name = f"single_population/no_catalog/complete/equal_populations/realization_{R:03d}"
    doc = yaml.safe_load((NE.A16 / "runs" / "RUNLIST.yaml").read_text())
    args = next(r["args"] for st in doc["stages"] for r in st["runs"] if r["name"] == name)
    cfg = PD.resolve(PD.parse_args(list(args)))
    sc = NE.load_config(R, 1)
    skip = {"nested", "mode"}
    diff = {k: (sc.get(k), cfg.get(k)) for k in set(sc) | set(cfg) if k not in skip and sc.get(k) != cfg.get(k)}
    return {"run_list_args": list(args), "keys_compared": len(set(sc) | set(cfg)) - len(skip), "differences": diff}


def pick_points(R, seed=0):
    rng = np.random.default_rng(seed + R)
    parts = {k: NE.stored(R, k) for k in (1, 2)}
    rows = []
    edges = np.arange(50.0, 100.0 + 1e-9, 2.0)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        k = 1 + b % 2
        z = parts[k]
        h = z["samples"][:, 0]
        fin = (z["logl"] > -1e299) & (h >= lo) & (h < hi)
        if not fin.any():
            k = 3 - k
            z = parts[k]
            h = z["samples"][:, 0]
            fin = (z["logl"] > -1e299) & (h >= lo) & (h < hi)
        idx = np.where(fin)[0]
        if idx.size:
            rows.append((k, int(idx[np.argmax(z["logl"][idx])]), "bin_max"))
            if b % 2 == 0 and idx.size > 1:
                rows.append((k, int(rng.choice(idx)), "bin_random"))
    for k in (1, 2):
        z = parts[k]
        g = np.where(z["logl"] <= -1e299)[0]
        for i in rng.choice(g, size=2 if k == 1 else 1, replace=False):
            rows.append((k, int(i), "guarded"))
    return parts, rows


def stored_mode(R):
    t0 = time.time()
    chk = runlist_check(R)
    print(f"[validate] r{R}: run-list resolution vs config.json: {len(chk['differences'])} differing keys "
          f"{sorted(chk['differences'])}", flush=True)
    ev = NE.Evaluator(R)
    print(f"[validate] {ev!r}: setup {ev.setup_seconds:.1f} s; cpus {NE.CPUS}", flush=True)
    parts, rows = pick_points(R)
    rec = []
    lnZ, varZ = [], []
    for j, (k, i, kind) in enumerate(rows):
        z = parts[k]
        x = z["samples"][i]
        r = ev.at_array(x)
        st = {"logl": float(z["logl"][i]), **{c: float(z["blob"][i, q]) for q, c in enumerate(NE.BLOB_NAMES)}}
        mine = {c: r[c] for c in KEYS}
        d = {}
        for c in KEYS:
            a, b = mine[c], st[c]
            d[c] = 0.0 if (a == b) else (abs(a - b) if (np.isfinite(a) and np.isfinite(b)) else float("inf"))
        ident = {"stored_logl_from_blob": float(NE.stored_logl_from_blob(z["blob"][i])[0] - z["logl"][i]),
                 "lnL_minus_sumlnZ_plus_selcorr": (float(r["lnL"] - (r["sum_ln_Z"] + r["sel_corr"]))
                                                    if np.isfinite(r["lnL"]) else None)}
        rec.append({"part": k, "index": i, "kind": kind, "point": dict(zip(NE.NAMES, map(float, x))),
                    "stored": st, "mine": mine, "abs_diff": d, "identities": ident, "seconds": r["seconds"],
                    "guarded_mine": r["selection"]["guarded"], "ess_min": float(r["ess"].min())})
        lnZ.append(r["ln_Z"])
        varZ.append(r["var_ln_Z"])
        print(f"[validate] r{R} {j + 1}/{len(rows)} part {k} #{i} {kind:10s} H0 {x[0]:7.3f} mu_G {x[1]:6.3f}: "
              f"logl {mine['logl']:.8f} stored {st['logl']:.8f} | max|d| over logl+blob "
              f"{max(d.values()):.2e} ({r['seconds']:.1f} s)", flush=True)
    fin = [x for x in rec if x["kind"] != "guarded"]
    summ = {"realization": R, "n_points": len(rec), "n_finite": len(fin), "n_guarded": len(rec) - len(fin),
            "H0_range": [min(x["point"]["H0"] for x in rec), max(x["point"]["H0"] for x in rec)],
            "max_abs_diff": {c: max(x["abs_diff"][c] for x in rec) for c in KEYS},
            "max_rel_diff": {c: max((x["abs_diff"][c] / abs(x["stored"][c]) if np.isfinite(x["stored"][c]) and
                                     x["stored"][c] != 0 else 0.0) for x in rec) for c in KEYS},
            "max_abs_identity_lnL_sum": max(abs(x["identities"]["lnL_minus_sumlnZ_plus_selcorr"]) for x in fin),
            "max_abs_identity_stored_logl": max(abs(x["identities"]["stored_logl_from_blob"]) for x in rec),
            "guard_flag_agrees": all(x["guarded_mine"] == (x["kind"] == "guarded") for x in rec),
            "seconds_per_call": {"first (includes compilation)": rec[0]["seconds"],
                                 "median of the rest": float(np.median([x["seconds"] for x in rec[1:]]))},
            "setup_seconds": ev.setup_seconds, "cpus": NE.CPUS, "runlist_check": chk,
            "wall_seconds": time.time() - t0}
    out = {"summary": summ, "points": rec}
    (HERE / f"validation_stored_r{R}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(HERE / f"validation_stored_r{R}.npz", X=np.array([[x["point"][k] for k in NE.NAMES] for x in rec]),
                        logl=np.array([x["mine"]["logl"] for x in rec]), ln_Z=np.array(lnZ), var_ln_Z=np.array(varZ))
    print(json.dumps(summ, indent=1, default=float), flush=True)


def options_mode(R):
    t0 = time.time()
    out = {"realization": R}
    parts, rows = pick_points(R)
    sel = [rows[0], rows[len(rows) // 2], rows[-4]]          # low H0, middle, high H0 (finite)
    pts = [(parts[k]["samples"][i], float(parts[k]["logl"][i]), parts[k]["blob"][i]) for k, i, _ in sel]
    # (a) capture on, 8000 samples
    ev = NE.Evaluator(R, per_sample=True, quiet=True)
    base = []
    a = []
    for x, sl, sb in pts:
        r = ev.at_array(x, per_sample=True)
        base.append(r)
        a.append({"H0": float(x[0]), "logl_minus_stored": r["logl"] - sl,
                  "blob_max_abs_diff": float(np.max(np.abs(r["blob"] - sb))),
                  "ln_Z_from_weights_max_abs_diff": r["ln_Z_from_weights_max_abs_diff"],
                  "ess_identity_max_rel_diff": float(np.max(np.abs(r["ess_from_weights"] / r["ess"] - 1))),
                  "ess_min": float(r["ess"].min()), "seconds": r["seconds"]})
        print(f"[options] (a) capture H0 {x[0]:.3f}: {a[-1]}", flush=True)
    r_plain = ev.at_array(pts[0][0])      # capture installed but off
    a_off = float(r_plain["logl"] - pts[0][1])
    pw8 = np.asarray(ev.m.b.gw_pe.prior_wt, float).reshape(ev.n_events, ev.nsamp)
    out["a_per_sample"] = {"points": a, "capture_installed_but_off_logl_minus_stored": a_off,
                           "prior_wt_sum_per_merger_range": [float(pw8.sum(1).min()), float(pw8.sum(1).max())]}
    del ev
    # (b) 16000 samples: the first 8000 reproduce the run's ln_Z
    ev = NE.Evaluator(R, nsamp=16000, per_sample=True, quiet=True)
    pw = np.asarray(ev.m.b.gw_pe.prior_wt, float).reshape(ev.n_events, ev.nsamp)
    b = []
    for (x, sl, sb), r8 in zip(pts, base):
        r = ev.at_array(x, per_sample=True)
        ldw = r["ldw"][:, :8000] + np.log(pw[:, :8000].sum(1, keepdims=True))
        lnz8 = NE._lse(ldw) - np.log(8000)
        b.append({"H0": float(x[0]), "first8000_ln_Z_max_abs_diff_vs_8000_run": float(np.max(np.abs(lnz8 - r8["ln_Z"]))),
                  "sum_ln_Z_16000_minus_8000": r["sum_ln_Z"] - r8["sum_ln_Z"], "pe_var_16000": r["pe_var"],
                  "pe_var_8000": r8["pe_var"], "logl_16000_minus_8000": r["logl"] - r8["logl"],
                  "log_mu_diff": r["log_mu"] - r8["log_mu"], "seconds": r["seconds"]})
        print(f"[options] (b) nsamp 16000 H0 {x[0]:.3f}: {b[-1]}", flush=True)
    out["b_nsamp_16000"] = {"points": b, "setup_seconds": ev.setup_seconds}
    del ev
    # (c) an independent redraw stream
    ev = NE.Evaluator(R, redraw_index=1, quiet=True)
    c = []
    for (x, sl, sb), r8 in zip(pts, base):
        r = ev.at_array(x)
        c.append({"H0": float(x[0]), "redraw_key": ev.cfg["redraw_key"], "sum_ln_Z_minus_run": r["sum_ln_Z"] - r8["sum_ln_Z"],
                  "pe_var": r["pe_var"], "log_mu_diff": r["log_mu"] - r8["log_mu"], "logl_minus_run": r["logl"] - r8["logl"]})
        print(f"[options] (c) redraw 1 H0 {x[0]:.3f}: {c[-1]}", flush=True)
    out["c_redraw_index_1"] = {"points": c}
    del ev
    # (d) other injection sets
    own = NE.load_config(R)["injections_files"][0]
    other = str(NE.P.DATA / f"seed{R}" / "mc_accuracy" / "inj_set1" / f"seed{R}" / "injections" / "injections_targeted.h5")
    d = {}
    if Path(other).exists():
        for tag, files in (("inj_set1_alone", [other]), ("own_plus_inj_set1", [own, other])):
            ev = NE.Evaluator(R, injections_files=files, quiet=True)
            rows_d = []
            for (x, sl, sb), r8 in zip(pts, base):
                r = ev.at_array(x)
                rows_d.append({"H0": float(x[0]), "n_draw": ev.n_draw, "n_detected": ev.n_detected,
                               "log_mu_minus_run": r["log_mu"] - r8["log_mu"], "n_eff": r["n_eff"],
                               "N_log_mu_minus_run": 1000 * (r["log_mu"] - r8["log_mu"]),
                               "sum_ln_Z_minus_run": r["sum_ln_Z"] - r8["sum_ln_Z"],
                               "logl_minus_run": r["logl"] - r8["logl"], "seconds": r["seconds"]})
                print(f"[options] (d) {tag} H0 {x[0]:.3f}: {rows_d[-1]}", flush=True)
            d[tag] = {"files": files, "points": rows_d}
            del ev
    else:
        d["missing"] = other
    out["d_injections"] = d
    out["wall_seconds"] = time.time() - t0
    (HERE / f"validation_options_r{R}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[options] -> {HERE / f'validation_options_r{R}.json'} ({out['wall_seconds']:.0f} s)", flush=True)


def injsets_mode(R):
    """log_mu, n_eff of the run's own injection set and of the realization's further sets (mc_accuracy
    inj_set1..5, independent seeds, same proposal) at 3 points; the scatter of log_mu across sets against the
    1/sqrt(n_eff) the selection variance assumes. limit_events=5 (the selection term does not involve the mergers)."""
    t0 = time.time()
    parts, rows = pick_points(R)
    sel = [rows[0], rows[len(rows) // 2], rows[-4]]
    X = [NE.truth(R)] + [dict(zip(NE.NAMES, map(float, parts[k]["samples"][i]))) for k, i, _ in sel]
    own = NE.load_config(R)["injections_files"][0]
    sets = [("own", own)] + [(f"inj_set{j}", str(p)) for j in range(1, 10)
                             for p in [NE.P.DATA / f"seed{R}" / "mc_accuracy" / f"inj_set{j}" / f"seed{R}" / "injections"
                                       / "injections_targeted.h5"] if p.exists()]
    lm = np.full((len(sets), len(X)), np.nan)
    ne = np.full((len(sets), len(X)), np.nan)
    nd = []
    for s, (tag, f) in enumerate(sets):
        ev = NE.Evaluator(R, injections_files=[f], limit_events=5, quiet=True)
        nd.append(ev.n_detected)
        for j, x in enumerate(X):
            r = ev.at(x)
            lm[s, j], ne[s, j] = r["log_mu"], r["n_eff"]
        print(f"[injsets] {tag}: n_detected {ev.n_detected}; log_mu {np.round(lm[s], 6).tolist()}; n_eff "
              f"{np.round(ne[s]).tolist()}", flush=True)
        del ev
    sd_obs = lm.std(axis=0, ddof=1)
    sd_pred = np.sqrt(np.mean(1.0 / ne, axis=0))
    out = {"realization": R, "sets": [t for t, _ in sets], "files": [f for _, f in sets], "n_detected": nd,
           "points": X, "log_mu": lm.tolist(), "n_eff": ne.tolist(),
           "sd_log_mu_across_sets": sd_obs.tolist(), "sd_predicted_1_over_sqrt_neff": sd_pred.tolist(),
           "ratio_observed_over_predicted": (sd_obs / sd_pred).tolist(),
           "N_times_sd_observed": (1000 * sd_obs).tolist(), "N_times_sd_predicted": (1000 * sd_pred).tolist(),
           "wall_seconds": time.time() - t0}
    (HERE / f"validation_injsets_r{R}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("sets", "sd_log_mu_across_sets", "sd_predicted_1_over_sqrt_neff",
                                          "ratio_observed_over_predicted", "wall_seconds")}, indent=1), flush=True)


if __name__ == "__main__":
    mode, R = sys.argv[1], int(sys.argv[2])
    {"stored": stored_mode, "options": options_mode, "injsets": injsets_mode}[mode](R)
