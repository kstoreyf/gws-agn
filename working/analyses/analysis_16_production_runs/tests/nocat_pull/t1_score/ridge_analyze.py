#!/usr/bin/env python
"""T1, step 4: shape of ln L along the degeneracy; would zero-mean tilts still pile realizations at the lower edge?

    <core venv python> ridge_analyze.py     (reads results/ridge_R*.npz, results/score_summary.json, the nested runs)
    -> results/ridge_summary.json, printed tables

(a) Profile l_r(H) along the ridge (ridge_profile.py), relative to its value at the input 67.74.  De-tilted shape
    k_r(H) = l_r(H) - l_r(67.74) - s_r (H - 67.74), s_r = the efficient score at the inputs (score_analyze).
    Asymmetry: k_r(67.74 - D) - k_r(67.74 + D); third derivative from a quartic fit on [50, 100].
(b) Occam term from the nested runs: ln(marginal posterior density of H0 in a bin) - max logl in that bin.
(c) Toy: l(H) = k(H) + s (H - 67.74) with s ~ N(0, var_r) (var_r = the J-based profile information, and the
    V-based one), flat prior [50, 100], posterior ~ exp(l) [+ Occam term]; per realization the median and the
    density at 50 relative to the maximum; products of ten (shapes cycled over the measured ones): median of the
    product and the posterior probability below the input.  Compared with the same quantities built from the
    measured profiles themselves (the actual tilts).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parent / "tool"))
HT = 67.74
HG = np.linspace(50, 100, 2001)


def interp_profile(H, L):
    from scipy.interpolate import CubicSpline
    o = np.argsort(H)
    return CubicSpline(H[o], L[o])(HG)


def post_stats(l):
    p = np.exp(l - l.max())
    c = np.cumsum(p); c /= c[-1]
    med = float(np.interp(0.5, c, HG))
    below = float(np.interp(HT, HG, c))
    lo5, hi95 = float(np.interp(0.05, c, HG)), float(np.interp(0.95, c, HG))
    return {"median": med, "P_below_input": below, "q05": lo5, "q95": hi95, "dens50_rel": float(p[0])}


def nested_occam(R, edges):
    import nocat_eval as NE
    X, L, W = [], [], []
    for k in (1, 2):
        s = NE.stored(R, k)
        X.append(s["samples"]); L.append(s["logl"]); W.append(s["weights"])
    X, L, W = np.vstack(X), np.concatenate(L), np.concatenate(W)
    W = W / W.sum()
    ok = L > -1e299
    occ, prof, dens = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (X[:, 0] >= lo) & (X[:, 0] < hi)
        pm = W[m].sum() / (hi - lo)
        mx = L[m].max() if m.any() else np.nan
        dens.append(np.log(pm) if pm > 0 else np.nan); prof.append(mx)
    dens, prof = np.array(dens), np.array(prof)
    occ = dens - prof
    return dens - np.nanmax(dens), prof - np.nanmax(prof), occ - np.nanmax(occ)


def main():
    S = json.loads((RES / "score_summary.json").read_text())["realizations"]
    out = {"per_realization": {}}
    shapes, var_J, var_V, ell = {}, {}, {}, {}
    for f in sorted(RES.glob("ridge_R*.npz")):
        z = np.load(f)
        R = int(z["R"])
        d = z["done"]
        if d.sum() < 8:
            continue
        H, L = z["H0"][d], z["p"][d][:, 0]
        l0 = float(L[np.argmin(np.abs(H - HT))])
        lr = interp_profile(H, L - l0)
        s = S[str(R)]["s_eff"]
        k = lr - s * (HG - HT)
        rec = {"nodes_H0": H.tolist(), "profile_rel_input": (L - l0).tolist(),
               "mu_G": z["x"][d][:, 1].tolist(), "sigma_G": z["x"][d][:, 2].tolist(),
               "mu_chi": z["x"][d][:, 3].tolist(), "sigma_chi": z["x"][d][:, 4].tolist(),
               "quad_remainder_max": float(np.nanmax(z["quad_rem"][d])),
               "pieces_rel_input": {n: (z["p"][d][:, i] - z["p"][d][np.argmin(np.abs(H - HT)), i]).tolist()
                                    for i, n in enumerate(z["piece_names"])},
               "s_eff_FD": s, "slope_from_profile_at_input": float(np.gradient(lr, HG)[np.argmin(np.abs(HG - HT))]),
               "curv_from_profile_at_input": float(-np.gradient(np.gradient(lr, HG), HG)[np.argmin(np.abs(HG - HT))]),
               "info_eff_J": S[str(R)]["info_eff_J"]}
        # asymmetry of the de-tilted shape
        asym = {}
        for D in (5.0, 10.0, 15.0, 17.74):
            a = float(np.interp(HT - D, HG, k)); b = float(np.interp(HT + D, HG, k))
            asym[f"{D:g}"] = {"k_low": a, "k_high": b, "k_low_minus_k_high": a - b}
        rec["asymmetry"] = asym
        c = np.polyfit(HG - HT, k, 4)
        rec["quartic_fit_of_shape"] = {"c4..c0": c.tolist(), "second_deriv": float(2 * c[2]),
                                       "third_deriv": float(6 * c[1]),
                                       "skew_scale_kms (=|l''|/|l'''|)": float(abs(2 * c[2]) / abs(6 * c[1]))}
        rec["posterior_from_profile"] = post_stats(lr)
        out["per_realization"][str(R)] = rec
        shapes[R] = k; ell[R] = lr
        var_J[R] = S[str(R)]["info_eff_J"]; var_V[R] = S[str(R)]["sd_eff_V"] ** 2
    if not shapes:
        print("no ridge profiles yet")
        return
    # (b) Occam terms from the nested runs (all ten)
    edges = np.arange(50, 100.1, 5.0)
    occ = {}
    for R in (100, 101, 102, 103, 105, 106, 107, 108, 109, 110):
        dn, pr, oc = nested_occam(R, edges)
        occ[str(R)] = {"centres": (0.5 * (edges[:-1] + edges[1:])).tolist(), "ln_marg_density": dn.tolist(),
                       "max_logl": pr.tolist(), "occam": oc.tolist()}
    out["nested_occam"] = occ
    oc_all = np.array([occ[k]["occam"] for k in occ])
    out["nested_occam_mean"] = np.nanmean(oc_all - oc_all[:, [3]], axis=0).tolist()   # relative to the 65-70 bin
    # (c) toy
    rng = np.random.default_rng(20261128)
    Rs = sorted(shapes)
    toy = {}
    for lab, var in (("J", var_J), ("V", var_V)):
        meds, d50, below = [], [], []
        prod_med, prod_below = [], []
        T = 4000
        for t in range(T):
            ls = []
            for i in range(10):
                R = Rs[(t * 10 + i) % len(Rs)]
                s = rng.normal(0, np.sqrt(var[R]))
                l = shapes[R] + s * (HG - HT)
                ls.append(l)
                st = post_stats(l)
                meds.append(st["median"]); d50.append(st["dens50_rel"]); below.append(st["P_below_input"])
            st = post_stats(np.sum(ls, axis=0))
            prod_med.append(st["median"]); prod_below.append(st["P_below_input"])
        meds, d50, prod_med, prod_below = map(np.array, (meds, d50, prod_med, prod_below))
        toy[lab] = {"single_median_mean": float(meds.mean()), "single_median_median": float(np.median(meds)),
                    "frac_single_median_below_input": float(np.mean(meds < HT)),
                    "frac_single_dens50_gt_0.5": float(np.mean(d50 > 0.5)),
                    "frac_single_dens50_gt_0.2": float(np.mean(d50 > 0.2)),
                    "product_median_mean": float(prod_med.mean()), "product_median_sd": float(prod_med.std()),
                    "frac_product_median_le_57": float(np.mean(prod_med <= 57.0)),
                    "product_P_below_input_mean": float(prod_below.mean()),
                    "frac_product_P_below_input_ge_0.997": float(np.mean(prod_below >= 0.997)),
                    "frac_product_P_below_input_ge_0.95": float(np.mean(prod_below >= 0.95))}
    out["toy"] = toy
    # the same with the measured tilts (the realizations' own profiles), and with zero tilts
    lsum = np.sum([ell[R] for R in Rs], axis=0)
    ksum = np.sum([shapes[R] for R in Rs], axis=0)
    out["measured_product_of_ridge_profiles"] = {"realizations": Rs, "with_tilts": post_stats(lsum),
                                                 "zero_tilts": post_stats(ksum)}
    (RES / "ridge_summary.json").write_text(json.dumps(out, indent=1, default=float))
    for R in Rs:
        r = out["per_realization"][str(R)]
        print(f"R{R}: s_eff {r['s_eff_FD']:+.4f}, profile slope at input {r['slope_from_profile_at_input']:+.4f}, "
              f"curv {r['curv_from_profile_at_input']:.4f} (J {r['info_eff_J']:.4f}); "
              f"third {r['quartic_fit_of_shape']['third_deriv']:+.2e}; post median {r['posterior_from_profile']['median']:.1f}")
        print("   nodes   ", " ".join(f"{h:7.2f}" for h in r["nodes_H0"]))
        print("   profile ", " ".join(f"{v:7.2f}" for v in r["profile_rel_input"]))
        print("   mu_G    ", " ".join(f"{v:7.3f}" for v in r["mu_G"]))
        print("   asym    ", {k: round(v["k_low_minus_k_high"], 3) for k, v in r["asymmetry"].items()})
    print("nested Occam (mean, rel. to 65-70):", np.round(out["nested_occam_mean"], 2))
    print(json.dumps(out["toy"], indent=1))
    print(json.dumps(out["measured_product_of_ridge_profiles"], indent=1))


if __name__ == "__main__":
    main()
