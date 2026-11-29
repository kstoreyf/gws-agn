#!/usr/bin/env python
"""Collect the redshift-law tables of every no-catalog run the paper reads into ONE tracked file,
paper_prd/values/nocat_redshift_law.json, with checks (a), (b), (c) and the mock numbers of the innermost shell.

    nice -n 10 /hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python nc_assemble.py

Reads results/table_*.json (nc_tables.py), results/check_b_R*.json and results/check_c_*.json (nc_checks.py), runs_all.txt
(the run list), each seed's META.json (z1), the galaxy catalog of the reference realization and the detected mergers of the
event sets. No jax.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
W = Path("/hildafs/projects/phy230014p/magana/gws-agn/working")
REPO = W.parent
A16 = W / "analyses" / "analysis_16_production_runs"
RUNS = A16 / "runs"
DATA = W / "data"
TARGET = W / "paper_prd" / "values" / "nocat_redshift_law.json"
C_KMS, OM0, H0_FID = 299792.458, 0.3075, 67.74
Z_CAL = 0.20

KINDS = (  # (prefix, key or macro the paper reads it through, kind)
    ("known_population/no_catalog/complete/equal_populations/", "KnownNone", "grid: population known, equal-population mergers"),
    ("single_population/no_catalog/complete/equal_populations/", "SingleNone", "nested: single population, equal-population mergers"),
    ("single_population/no_catalog/complete/host_dependent/", "HDNone", "nested: single population, host-dependent mergers (peak lane)"),
    ("single_population/no_catalog/complete/host_dependent_obslike/", "ObsNone", "nested: single population, observed-like host-dependent "
                                                                               "mergers (mixture redraw, observed-like lane)"),
    ("mass_spectrum_alone/no_catalog/complete/peak_f0p00_s0/", "HWNone", "grid: mass spectrum alone (population known), experiment's f = 0 set, peak lane"),
    ("mass_spectrum_alone/no_catalog/complete/obslike_f0p00_s0/", "HWObsNone", "grid: mass spectrum alone (population known), observed-like f = 0 "
                                                                              "set, mixture redraw (stage E2M)"),
)


def slug(run):
    return run.replace("/", "__")


def kind_of(run):
    for pre, key, kind in KINDS:
        if run.startswith(pre):
            return key, kind
    raise KeyError(run)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()


def comoving_r(z, n=200001):
    """Flat LCDM comoving distance in c/H0 units on [0, z] (trapezoid on n nodes)."""
    zz = np.linspace(0.0, z, n)
    f = 1.0 / np.sqrt(OM0 * (1 + zz) ** 3 + 1 - OM0)
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(zz)))


def catalog_counts(seed, z1, chunk=10_000_000):
    p = DATA / f"seed{seed}" / "catalogs" / "catalog_gal_complete.h5"
    n_in = n_cal = n_tot = 0
    with h5py.File(p, "r") as h:
        d = h["z"]
        for i in range(0, d.shape[0], chunk):
            z = d[i:i + chunk]
            n_in += int(np.count_nonzero(z < z1))
            n_cal += int(np.count_nonzero((z >= z1) & (z < Z_CAL)))
            n_tot += z.size
    r1, r2 = comoving_r(z1), comoving_r(Z_CAL)
    vr = r1 ** 3 / (r2 ** 3 - r1 ** 3)
    exp_in = n_cal * vr
    return {"file": str(p.relative_to(W)), "column": "z (true redshift)", "n_objects": n_tot, "n_inside_z1": n_in,
            "n_calibration": n_cal, "calibration_range": [z1, Z_CAL],
            "volume_ratio_inside_over_calibration": vr, "expected_inside_constant_density": exp_in, "deficit": n_in / exp_in,
            "how": "constant comoving density calibrated on z1 <= z < 0.20: expected inside = N(z1 <= z < 0.20) r(z1)^3 / (r(0.20)^3 - "
                   "r(z1)^3), r the flat-LCDM comoving distance (Om0 0.3075; H0 cancels); deficit = N(z < z1) / expected"}


def merger_counts(runs, z1):
    out = {}
    for run in runs:
        cfg = json.loads((RUNS / run / "config.json").read_text())
        f = cfg["events_file"]
        with h5py.File(f, "r") as h:
            z = np.asarray(h["truth/z"][()], float)
        out[run] = {"events_file": str(Path(f).relative_to(W)), "n_mergers": int(z.size), "n_inside_z1": int(np.count_nonzero(z < z1))}
    return out


DEGREE = None          # set in main from the data (fit_degree)


def fit2d(t2, D):
    """Per H0 row: least squares of c on x = mu_G - centre, polynomial of degree D; the coefficients a_0..a_D, the span, the residuals."""
    coef, res = [], []
    for r in t2["rows"]:
        x = np.asarray(r["mu_G"], float) - r["center"]
        V = np.vander(x, D + 1, increasing=True)
        a = np.linalg.lstsq(V, np.asarray(r["c"], float), rcond=None)[0]
        coef.append(a.tolist())
        res.append(float(np.max(np.abs(V @ a - np.asarray(r["c"], float)))))
    return {"degree": D, "x": "mu_G - center(H0)", "center": [r["center"] for r in t2["rows"]], "span": [r["span"] for r in t2["rows"]],
            "coef": coef, "max_abs_residual_at_nodes": res,
            "evaluation": ("c(H0, mu_G) = sum_k a_k(H0) x^k, x = clip(mu_G - center(H0), -span(H0), span(H0)); center and every a_k cubic "
                           "splines (not-a-knot) through the H0 nodes, span linear in H0; c constant in mu_G beyond the span")}


def fit_degree(runs):
    """The lowest degree (1..3) whose largest residual at the nodes, over all nested rows, is below 0.02 nat."""
    best = None
    for D in (1, 2, 3):
        worst = 0.0
        for run in runs:
            t2 = json.loads((OUT / f"table2d_{slug(run)}.json").read_text())
            worst = max(worst, max(fit2d(t2, D)["max_abs_residual_at_nodes"]))
        print(f"degree {D}: largest residual at the nodes {worst:.4f}")
        best = best or (D if worst < 0.02 else None)
        FITRES[D] = worst
    return best or 3


FITRES = {}


def main():
    runs = [r for r in (HERE / "runs_all.txt").read_text().split() if r]
    seeds = sorted({json.loads((RUNS / r / "config.json").read_text())["realization"] for r in runs})
    z1s = {s: float(json.loads((DATA / f"seed{s}" / "META.json").read_text())["stages"]["catalogs"]["shell_edges"][1]) for s in seeds}
    assert len(set(z1s.values())) == 1, z1s
    z1 = z1s[seeds[0]]
    head = git("rev-parse", "--short", "HEAD")
    st = git("status", "--porcelain", "--", str(HERE.relative_to(REPO)))
    scripts = {p.name: sha(p) for p in sorted(HERE.glob("nc_*.py"))}
    scripts["../tool/nocat_eval.py"] = sha(HERE.parent / "tool" / "nocat_eval.py")
    commit = head + ("" if not st else " (HEAD at the computation; the scripts of tests/nocat_pull/correction were not yet committed: "
                                       "their sha256 in code.scripts)")
    global DEGREE
    nested = [r for r in runs if json.loads((RUNS / r / "config.json").read_text())["mode"] == "nested"]
    DEGREE = fit_degree(nested)
    checks_c2 = {}
    for p in OUT.glob("check2d_c_*.json"):
        d = json.loads(p.read_text())
        checks_c2[d["run"]] = d
    checks_c = {}
    for p in OUT.glob("check_c_*.json"):
        d = json.loads(p.read_text())
        checks_c[d["run"]] = d
    ntp = OUT / "nuisance_term.json"
    NT = json.loads(ntp.read_text()) if ntp.exists() else {}
    checks_b = {}
    for p in sorted(OUT.glob("check_b_R*.json")):
        d = json.loads(p.read_text())
        checks_b[d["R"]] = d
    R = {}
    by_kind = {}
    worst_a = {}
    for run in runs:
        t = json.loads((OUT / f"table_{slug(run)}.json").read_text())
        key, kind = kind_of(run)
        assert t["z1"] == z1 and t["run"] == run
        assert t["H0_nodes"] == [50.0 + 2 * i for i in range(26)], run
        nu = None
        if t["mode"] == "nested":
            names = [p for p in t["free"] if p != "H0"]
            nu = {p: [r["point"][p] for r in t["nodes"]] for p in names}
            nu["window_halfwidth"] = [r["nuisance_info"]["window"] for r in t["nodes"]]
            nu["n_points_in_window"] = [r["nuisance_info"]["n_points"] for r in t["nodes"]]
            nu["how"] = ("posterior-weighted mean of the stored nested points (both parts, each normalised) with |H0 - node| < window "
                         "(window 1, widened by 1.5 until it holds 20 finite points)")
        a = t["check_a_max_abs_diff"]
        rec = {"key": key, "kind": kind, "mode": t["mode"], "free": t["free"], "H0": t["H0_nodes"], "c": t["c"],
               "nuisance": nu if nu else "none: the population is fixed (the run's population_values)",
               "terms": {"d_sum_ln_Z": [r["d_sum_ln_Z"] for r in t["nodes"]], "d_N_log_mu": [r["d_N_log_mu"] for r in t["nodes"]],
                         "d_half_variance": [r["d_half_variance"] for r in t["nodes"]]},
               "guarded_nodes": t["n_guarded_nodes"],
               "check_a_max_abs_diff": a,
               "odd_nodes_H0": [r["H0"] for r in t["odd"]], "odd_nodes_c": [r["c"] for r in t["odd"]],
               "odd_nodes_minus_spline_max_abs": t["odd_minus_spline_max_abs"],
               "run_settings": {k: t[k] for k in ("seed", "N", "nsamp", "n_detected_injections", "n_draw", "injections_files", "redraw_key",
                                                  "redraw_mixture", "events_file")},
               "git_commit": commit}
        if run in checks_c:
            rec["check_c_max_abs_diff"] = checks_c[run]["max_abs_diff"]
            rec["check_c_n_samples"] = checks_c[run]["n"]
        sp = CubicSpline(t["H0_nodes"], t["c"])
        rec["c57_minus_c67p74"] = float(sp(57.0) - sp(67.74))
        if t["mode"] == "nested":
            # 29 Nov (second request): nested runs carry a two-dimensional table in (H0, mu_G); the H0 values above are its centre column
            t2 = json.loads((OUT / f"table2d_{slug(run)}.json").read_text())
            assert [r["H0"] for r in t2["rows"]] == t["H0_nodes"], run
            assert all(abs(r["c"][2] - c0) == 0.0 for r, c0 in zip(t2["rows"], t["c"])), run
            rec["table"] = "H0,mu_G"
            rec["c_at_center"] = rec.pop("c")
            rec["mu_G_nodes"] = [r["mu_G"] for r in t2["rows"]]
            rec["c_mu_G_nodes"] = [r["c"] for r in t2["rows"]]
            rec["mu_G_fit"] = fit2d(t2, DEGREE)
            rec["table2d_sigma_c"] = t2["sigma_c"]
            rec["table2d_check_center_reproduced"] = t2["check_center_reproduced"]
            if run in checks_c:
                rec["check_c_max_abs_diff_H0_table"] = rec.pop("check_c_max_abs_diff")
                rec["check_c_max_abs_diff"] = checks_c2.get(run, {}).get("max_abs_diff")
        else:
            rec["table"] = "H0"
        R[run] = rec
        by_kind.setdefault(key, []).append(run)
        for k_, v_ in a.items():
            worst_a[(key, k_)] = max(worst_a.get((key, k_), 0.0), v_)
    single = [r for r in runs if r.startswith("single_population/no_catalog/complete/equal_populations/")]
    t0 = time.time()
    cat = catalog_counts(100, z1)
    mg = merger_counts(single, z1)
    mg_other = merger_counts([r for r in runs if r.startswith(("single_population/no_catalog/complete/host_dependent/",
                                                                 "single_population/no_catalog/complete/host_dependent_obslike/"))], z1)
    n_in = sum(v["n_inside_z1"] for v in mg.values())
    n_all = sum(v["n_mergers"] for v in mg.values())
    doc = {
        "_what": ("The redshift law of the no-catalog analyses (29 Nov 2026, owner-approved): per no-catalog run the paper reads, the "
                  "correction c(H0) = ln L(with W) - ln L(production) of its stored likelihood, on H0 = 50, 52, ..., 100. The paper's "
                  "chain (scripts/run_posteriors.redshift_law_c) adds a cubic spline of c to a grid's corrected ln L and multiplies a nested "
                  "run's sample weights by exp(c(H0 of the sample)); the audit does the same by its own code."),
        "z1": z1,
        "z1_source": "data/seed<R>/META.json stages.catalogs.shell_edges[1] (the second GLASS shell edge); the same for every seed of these runs: "
                     + ", ".join(map(str, seeds)),
        "W": ("W(z) = z / z1 for z < z1, W = 1 for z >= z1: the mock catalogs' dN/dz is n dV_c/dz W(z) (glass.linear_windows is a partition "
              "of unity only from the second shell edge; data/generate_dataset.py near line 1240); the mergers sit in catalog objects and "
              "inherit it. W is a function of redshift: it multiplies each posterior sample's weight at z(d_L; H0) and each injection's "
              "weight at z(d_L; H0) for the trial H0. Not renormalised (its normalisation is H0-independent and cancels)."),
        "c": ("c(H0) = logl_W - logl_production, logl = ln L + sum_i sigma_i^2/2 - N/(2 N_eff) (the half-variance correction the runs "
              "applied), each variant with its own sigma_i^2 and N_eff, unguarded (finite where core's variance guard returns -inf); "
              "the production likelihood of each run (its events, nsamp, redraw key and redraw-mixture option, injection file(s), "
              "population), evaluated on the CPU with prod_driver.setup_model on the run's own config.json; the variant is the same "
              "program with core's log_comoving_volume_prior + ln W in the redshift law. Grid runs: population fixed. Nested runs: "
              "nuisance parameters at each node from the stored samples (runs.<run>.nuisance). Only differences of c in H0 matter."),
        "interpolation": ("grid runs (population fixed): table in H0, a cubic spline through the 26 nodes (not-a-knot), never outside "
                          "[50, 100]. NESTED runs: the tables are TWO-DIMENSIONAL in (H0, mu_G) (runs.<run>.table = 'H0,mu_G'): at each H0 "
                          "node c at five mu_G values spanning the stored samples that carry weight, the other nuisances at their windowed "
                          "means; a polynomial fit in mu_G per node (runs.<run>.mu_G_fit), its coefficients cubic splines in H0"),
        "code": {"repo_head": head, "uncommitted_scripts": bool(st), "scripts": scripts, "darksirens_core": "e7c3007",
                 "location": str(HERE.relative_to(W)), "python": "/hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python",
                 "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "n_runs": len(R),
        "runs_by_key": {k: v for k, v in by_kind.items()},
        "checks": {
            "a_reproduce_stored": {f"{k}/{q}": v for (k, q), v in sorted(worst_a.items())},
            "a_how": ("W = 1: the evaluator against the stored likelihood: grids, lnL, pe_var, n_eff, log_mu, sel_corr of three fine-pass "
                      "nodes and one coarse-pass node; nested, logl and the blob of three stored points; largest absolute difference per "
                      "key and quantity"),
            "b_verify": {str(k): {kk: v[kk] for kk in ("dc_mine_at_verify_points", "dc_verify", "dc_table_57_67p74", "dc_table_at_verify_H0",
                                                       "verify_ramp_dD")} for k, v in checks_b.items()},
            "c_samples_H0_table": {k: {"max_abs_diff": v["max_abs_diff"], "mean_diff": v["mean_diff"], "sd_diff": v["sd_diff"], "n": v["n"],
                                       "H0_range": v["H0_range"],
                                       "nuisance_dependence": (NT.get(k) or {})} for k, v in checks_c.items()},
            "c_samples": {k: {kk: v[kk] for kk in ("max_abs_diff", "rms_diff", "mean_diff", "n", "residual_slopes", "residual_effect_90")}
                          for k, v in checks_c2.items()},
            "c2d_how": ("check (c) against the two-dimensional tables: the same 40 samples (c at each sample is the deterministic number of "
                        "check (c) of the H0 tables, re-read) minus the (H0, mu_G) table at the sample; residual_slopes: least squares of that "
                        "difference on the four nuisance offsets from the table's values at the sample's H0; residual_effect_90: slope times the "
                        "90% range of the offsets among the 40 samples, in nat"),
            "fit_degree": {"chosen": DEGREE, "largest_residual_at_nodes_by_degree": FITRES,
                           "rule": "the lowest degree whose largest residual at the five mu_G nodes, over every row of every nested run, is below 0.02 nat"},
            "c_how": ("40 stored nested samples drawn by posterior weight: c at the sample's own five-parameter point minus the table at its "
                      "H0. nuisance_dependence (nc_nuisance_term.py): least-squares slopes of that difference on the nuisance offsets from "
                      "the table's values at the sample's H0, and the medians/90% intervals of H0 and mu_G of the run reweighted by the "
                      "table alone (the paper's correction) and by the table plus the fitted linear nuisance term"),
        },
        "mock": {"catalog_reference_realization": cat,
                 "detected_mergers_equal_populations": {"per_run": mg, "n_inside_z1": n_in, "n_mergers": n_all, "n_sets": len(mg),
                                                        "percent_inside_z1": 100.0 * n_in / n_all},
                 "detected_mergers_host_dependent_sets": mg_other, "seconds": time.time() - t0},
        "runs": R,
    }
    if checks_b:
        bm = [v["dc_mine_at_verify_points"] for v in checks_b.values()]
        bv_ = [v["dc_verify"] for v in checks_b.values()]
        bt = [v["dc_table_57_67p74"] for v in checks_b.values()]
        doc["checks"]["b_summary"] = {
            "n": len(bm), "mine_at_verify_points_mean": float(np.mean(bm)), "verify_mean": float(np.mean(bv_)),
            "mine_minus_verify_mean": float(np.mean(np.subtract(bm, bv_))), "mine_minus_verify_sd": float(np.std(np.subtract(bm, bv_), ddof=1)),
            "mine_minus_verify_max_abs": float(np.max(np.abs(np.subtract(bm, bv_)))),
            "correlation": float(np.corrcoef(bm, bv_)[0, 1]), "table_57_67p74_mean": float(np.mean(bt)),
            "table_57_67p74_se": float(np.std(bt, ddof=1) / np.sqrt(len(bt)))}
    TARGET.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {TARGET} ({len(R)} runs; z1 {z1}; catalog deficit {cat['deficit']:.4f} = {cat['n_inside_z1']} / "
          f"{cat['expected_inside_constant_density']:.1f}; mergers inside z1 {n_in} of {n_all})")
    print(json.dumps(doc["checks"], indent=1)[:4000])


if __name__ == "__main__":
    sys.exit(main())
