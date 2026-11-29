#!/usr/bin/env python
"""T1, steps 1-3: gradient (score) of ln L at the inputs, its covariance, the curvature, the tests, the split.

    <core venv python> score_analyze.py            (reads results/score_R*.npz, results/sel_own_R*.json)
    -> results/score_summary.json, results/score_permerger.npz, printed tables

Conventions.  logl = the sampled value = M + Sel with
    M   = sum_i [ln_Z_i + var_i/2]                       (merger term, with the driver's +pe_var/2)
    Sel = -N log_mu + N(N+3)/(2 n_eff) - N/(2 n_eff)     (selection term with both corrections)
g_i = grad (ln_Z_i + var_i/2) per merger (Richardson from steps h and h/2), S = sum_i g_i + grad Sel.
V = N Cov_i(g_i) + N^2 Cov_MC(grad log mu_hat) (the second from sel_capture.py), J = -Hess(logl).
Efficient (profile) score for H0: s_eff = S_0 - J_0r J_rr^-1 S_r = d(profile ln L)/dH0 at the inputs to quadratic
order; v = (1, -J_rr^-1 J_r0) is the ridge direction (nuisances moving with H0 at their conditional maximum).
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parent / "tool"))
NAMES = ("H0", "mu_G", "sigma_G", "mu_chi", "sigma_chi")
REAL = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
N = 1000
NS = 8000


def load(R, redraw=0):
    f = RES / (f"score_R{R}.npz" if not redraw else f"score_R{R}_redraw{redraw}.npz")
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    if not z["done"].all():
        return None
    return {k: z[k] for k in z.files}


def fields(z):
    """Per point: logl, M (merger term), Sel (selection term), and per merger c_i = ln_Z_i + var_i/2."""
    lnZ, var = z["ln_Z"], z["var_ln_Z"]
    ne, lmu = z["n_eff"], z["log_mu"]
    Sel = -N * lmu + N * (N + 3.0) / (2 * ne) - N / (2 * ne)
    c = lnZ + 0.5 * var
    M = c.sum(1)
    chk = np.max(np.abs(M + Sel - z["logl"]))
    return {"logl": z["logl"], "lnL_blob": z["lnL"], "M": M, "Sel": Sel, "NlogMu": -N * lmu,
            "taylor": N * (N + 3.0) / (2 * ne) - N / (2 * ne), "hv_pe": 0.5 * z["pe_var"],
            "sumlnZ": lnZ.sum(1), "c": c, "lnZ": lnZ, "var": var}, chk


def idx(tags):
    return {str(t): j for j, t in enumerate(tags)}


def grad(F, ix, h, richardson=True):
    """Central differences at h (and h/2); returns (G, G_h, G_h2) with the parameter axis last."""
    Gh = np.stack([(F[ix[f"{k}+"]] - F[ix[f"{k}-"]]) / (2 * h[k]) for k in range(5)], axis=-1)
    if not richardson or f"0+h" not in ix:
        return Gh, Gh, None
    Gh2 = np.stack([(F[ix[f"{k}+h"]] - F[ix[f"{k}-h"]]) / h[k] for k in range(5)], axis=-1)
    return (4 * Gh2 - Gh) / 3, Gh, Gh2


def hess(F, ix, h):
    """Second derivatives (diagonal Richardson from h and h/2, mixed from the four-corner stencil at h)."""
    c = F[ix["c"]]
    H = np.zeros(np.shape(c) + (5, 5))
    for k in range(5):
        d1 = (F[ix[f"{k}+"]] - 2 * c + F[ix[f"{k}-"]]) / h[k] ** 2
        d2 = (F[ix[f"{k}+h"]] - 2 * c + F[ix[f"{k}-h"]]) / (h[k] / 2) ** 2
        H[..., k, k] = (4 * d2 - d1) / 3
        for l in range(k + 1, 5):
            v = (F[ix[f"{k}+{l}+"]] - F[ix[f"{k}+{l}-"]] - F[ix[f"{k}-{l}+"]] + F[ix[f"{k}-{l}-"]]) / (4 * h[k] * h[l])
            H[..., k, l] = H[..., l, k] = v
    return H


def third_diag(F, ix, h):
    """Third derivative along each axis from the four on-axis points (h, h/2): f''' ~ [f(2a)-2f(a)+2f(-a)-f(-2a)]/(2a^3)."""
    out = []
    for k in range(5):
        a = h[k] / 2
        out.append((F[ix[f"{k}+"]] - 2 * F[ix[f"{k}+h"]] + 2 * F[ix[f"{k}-h"]] - F[ix[f"{k}-"]]) / (2 * a ** 3))
    return np.array(out)


def merger_props(R):
    import nocat_eval as NE
    cfg = NE.load_config(R)
    with h5py.File(cfg["events_file"], "r") as f:
        t = f["truth"]
        d = {k: np.asarray(t[k][()])[:N] for k in ("m1src", "q", "z", "chieff", "snr_obs", "snr_true", "obs_rho",
                                                  "m1det", "dl")}
    return d


def p_peak(m1):
    """Approximate P(peak | m1src) at the inputs (power law alpha 2.3 with smooth tapers at 5(+3) and 80(+10),
    weight 0.1; Gaussian 35, 5, weight 0.9). A soft label for the split only."""
    m = np.linspace(1, 200, 40000)

    def taper_lo(x):
        y = np.clip((x - 5.0) / 3.0, 0, 1)
        return np.where(y <= 0, 0, np.where(y >= 1, 1, 1 / (np.exp(1 / np.maximum(y, 1e-12) + 1 / (y - 1 - 1e-12)) + 1)))

    def taper_hi(x):
        y = np.clip((80.0 + 10.0 - x) / 10.0, 0, 1)
        return np.where(x <= 80, 1, np.where(y <= 0, 0, 1 / (np.exp(1 / np.maximum(y, 1e-12) + 1 / (y - 1 - 1e-12)) + 1)))

    pl = m ** -2.3 * taper_lo(m) * taper_hi(m)
    pl /= np.trapz(pl, m)
    g = np.exp(-0.5 * ((m - 35) / 5) ** 2)
    g /= np.trapz(g, m)
    pk = 0.9 * g / (0.9 * g + 0.1 * pl + 1e-300)
    return np.interp(m1, m, pk)


def main():
    import nocat_eval as NE
    summ = {"realizations": {}, "definitions": __doc__}
    per = {}
    rows = []
    for R in REAL:
        z = load(R)
        if z is None:
            print(f"R{R}: not finished")
            continue
        F, chk = fields(z)
        ix = idx(z["tags"])
        h = z["step"]
        G = {k: grad(F[k], ix, h) for k in ("logl", "M", "Sel", "NlogMu", "taylor", "hv_pe", "sumlnZ", "lnL_blob")}
        gi, gi_h, gi_h2 = grad(F["c"], ix, h)            # (N, 5) per merger (corrected)
        gl, _, _ = grad(F["lnZ"], ix, h)                 # raw ln_Z
        Hl = hess(F["logl"], ix, h)
        Hi = hess(F["c"], ix, h)                         # (N, 5, 5)
        Hsel = hess(F["Sel"], ix, h)
        T3 = third_diag(F["logl"], ix, h)
        S = G["logl"][0]
        J = -Hl
        # covariance from per-merger gradients
        Cg = np.cov(gi.T, ddof=1)
        Vm = N * Cg
        sel = json.loads((RES / f"sel_own_R{R}.json").read_text()) if (RES / f"sel_own_R{R}.json").exists() else None
        Vs = np.array(sel["N2_cov_grad_log_mu_delta"]) if sel else np.zeros((5, 5))
        V = Vm + Vs
        # ridge (profile) direction and efficient score
        Jrr, Jr0 = J[1:, 1:], J[1:, 0]
        b = np.linalg.solve(Jrr, Jr0)
        v = np.concatenate([[1.0], -b])
        s_eff = float(v @ S)
        var_eff_V = float(v @ V @ v)
        var_eff_Vm = float(v @ Vm @ v)
        info_eff_J = float(J[0, 0] - Jr0 @ b)           # profile curvature = 1/(J^-1)_00
        # least-curvature direction in the correlation scaling of J
        dsc = 1 / np.sqrt(np.diag(J))
        Jc = J * np.outer(dsc, dsc)
        ev_, evec = np.linalg.eigh(Jc)
        u = evec[:, 0] * dsc
        u = u / u[0]
        D_u = float(u @ S)
        # split of the efficient score: merger part, selection part
        sM = float(v @ G["M"][0]); sS = float(v @ G["Sel"][0])
        sNl = float(v @ G["NlogMu"][0]); sTay = float(v @ G["taylor"][0]); sHv = float(v @ G["hv_pe"][0])
        s_blob = float(v @ G["lnL_blob"][0])
        # per-merger efficient-score contributions (selection spread evenly): sum = s_eff
        u_i = gi @ v + sS / N
        # step check
        stepchk = {k: (np.abs(G[k][1] - G[k][2]) if G[k][2] is not None else None) for k in ("logl",)}
        # information matrix comparison along v (data part needs the PE Monte Carlo part removed)
        zr = load(R, 1)
        mc = {}
        if zr is not None:
            Fr, _ = fields(zr)
            ixr = idx(zr["tags"])
            gr, _, _ = grad(Fr["c"], ixr, h, richardson=False)
            g0h = gi_h                                    # the same stencil (step h) on redraw 0
            d = g0h - gr
            Vmc = 0.5 * d.T @ d                           # sum_i Cov_MC(g_i)  (N Cov_MC)
            Sr = grad(Fr["logl"], ixr, h, richardson=False)[0]
            S0h = G["logl"][1]
            mc = {"V_mc_pe": Vmc.tolist(), "veff_mc_pe": float(v @ Vmc @ v),
                  "S_redraw1_minus_S_redraw0_steph": (Sr - S0h).tolist(),
                  "s_eff_redraw1": float(v @ Sr), "s_eff_redraw0_steph": float(v @ S0h),
                  "s_eff_merger_redraw1": float(v @ grad(Fr["M"], ixr, h, False)[0]),
                  "logl_c_redraw1": float(Fr["logl"][ixr["c"]])}
        f16 = RES / f"score_R{R}_nsamp16000.npz"
        if f16.exists() and np.load(f16)["done"].all():
            z16 = dict(np.load(f16))
            F16, _ = fields(z16)
            ix16 = idx(z16["tags"])
            S16 = grad(F16["logl"], ix16, h, richardson=False)[0]
            Sb16 = grad(F16["lnL_blob"], ix16, h, richardson=False)[0]
            mc["nsamp16000"] = {"s_eff_16000": float(v @ S16), "s_eff_8000_steph": float(v @ G["logl"][1]),
                                "diff_16000_minus_8000": float(v @ S16 - v @ G["logl"][1]),
                                "s_eff_blob_16000": float(v @ Sb16), "s_eff_blob_8000_steph": float(v @ G["lnL_blob"][1]),
                                "pe_var_c_16000": float(z16["pe_var"][ix16["c"]]),
                                "pe_var_c_8000": float(z["pe_var"][ix["c"]])}
        rec = {"x0": z["x0"].tolist(), "step": h.tolist(), "identity_check_max_abs": float(chk),
               "logl_c": float(F["logl"][ix["c"]]),
               "S": S.tolist(), "S_h": G["logl"][1].tolist(), "S_h2": G["logl"][2].tolist(),
               "step_check_abs": stepchk["logl"].tolist(),
               "S_merger": G["M"][0].tolist(), "S_sel": G["Sel"][0].tolist(), "S_NlogMu": G["NlogMu"][0].tolist(),
               "S_taylor": G["taylor"][0].tolist(), "S_hv_pe": G["hv_pe"][0].tolist(), "S_blob": G["lnL_blob"][0].tolist(),
               "J": J.tolist(), "J_sel": (-Hsel).tolist(), "J_merger_sum": (-Hi.sum(0)).tolist(),
               "third_diag": T3.tolist(),
               "V_merger": Vm.tolist(), "V_sel_mc": Vs.tolist(), "V": V.tolist(),
               "z_per_param": (S / np.sqrt(np.diag(V))).tolist(),
               "ridge_v": v.tolist(), "s_eff": s_eff, "sd_eff_V": float(np.sqrt(var_eff_V)),
               "sd_eff_Vmerger": float(np.sqrt(var_eff_Vm)), "info_eff_J": info_eff_J,
               "sd_eff_J": float(np.sqrt(info_eff_J)),
               "s_eff_parts": {"merger": sM, "selection": sS, "-N_log_mu": sNl, "taylor_sel": sTay, "pe_var/2": sHv,
                               "blob_lnL_total": s_blob},
               "least_curv_dir_physical_H0norm": u.tolist(), "least_curv_eig_corrscale": ev_.tolist(),
               "D_least_curv": D_u, "mean_g_i": gi.mean(0).tolist(), "grad_log_mu_x_N": (-G["NlogMu"][0]).tolist(),
               "mc": mc}
        summ["realizations"][str(R)] = rec
        per[R] = {"u_i": u_i, "g_i": gi, "g_raw": gl, "var_c": F["var"][ix["c"]], "lnZ_c": F["lnZ"][ix["c"]],
                  "H_i": Hi, "v": v}
        rows.append((R, s_eff, np.sqrt(var_eff_V), np.sqrt(info_eff_J), sM, sS, S[0], S[1], b[0]))
    # ---------------------------------------------------------------- combination over realizations
    Rs = [int(r) for r in summ["realizations"]]
    if not Rs:
        return
    rr = [summ["realizations"][str(R)] for R in Rs]
    S_all = np.array([r["S"] for r in rr]); V_all = np.array([r["V"] for r in rr]); J_all = np.array([r["J"] for r in rr])
    Ssum, Vsum, Jsum = S_all.sum(0), V_all.sum(0), J_all.sum(0)
    chi2 = float(Ssum @ np.linalg.solve(Vsum, Ssum))
    chi2J = float(Ssum @ np.linalg.solve(Jsum, Ssum))
    se = np.array([r["s_eff"] for r in rr]); sdV = np.array([r["sd_eff_V"] for r in rr])
    sdJ = np.array([r["sd_eff_J"] for r in rr])
    # common ridge from the summed curvature
    b_c = np.linalg.solve(Jsum[1:, 1:], Jsum[1:, 0]); v_c = np.concatenate([[1.0], -b_c])
    s_eff_c = float(v_c @ Ssum); sd_c_V = float(np.sqrt(v_c @ Vsum @ v_c)); sd_c_J = float(np.sqrt(Jsum[0, 0] - Jsum[1:, 0] @ b_c))
    from scipy import stats
    comb = {"n": len(Rs), "S_sum": Ssum.tolist(), "sd_S_sum_V": np.sqrt(np.diag(Vsum)).tolist(),
            "sd_S_sum_J": np.sqrt(np.diag(Jsum)).tolist(),
            "z_per_param_V": (Ssum / np.sqrt(np.diag(Vsum))).tolist(),
            "z_per_param_J": (Ssum / np.sqrt(np.diag(Jsum))).tolist(),
            "chi2_5dof_V": chi2, "p_chi2_V": float(stats.chi2.sf(chi2, 5)),
            "chi2_5dof_J": chi2J, "p_chi2_J": float(stats.chi2.sf(chi2J, 5)),
            "s_eff_sum": float(se.sum()), "sd_s_eff_sum_V": float(np.sqrt((sdV ** 2).sum())),
            "sd_s_eff_sum_J": float(np.sqrt((sdJ ** 2).sum())),
            "z_s_eff_V": float(se.sum() / np.sqrt((sdV ** 2).sum())),
            "z_s_eff_J": float(se.sum() / np.sqrt((sdJ ** 2).sum())),
            "mean_s_eff_per_realization": float(se.mean()),
            "sem_s_eff_V": float(np.sqrt((sdV ** 2).sum()) / len(Rs)),
            "sem_s_eff_empirical": float(se.std(ddof=1) / np.sqrt(len(Rs))),
            "sd_s_eff_empirical_across_realizations": float(se.std(ddof=1)),
            "rms_sd_eff_V": float(np.sqrt((sdV ** 2).mean())), "rms_sd_eff_J": float(np.sqrt((sdJ ** 2).mean())),
            "common_ridge_v": v_c.tolist(), "s_eff_common_ridge": s_eff_c, "sd_common_V": sd_c_V,
            "sd_common_J": sd_c_J, "z_common_V": s_eff_c / sd_c_V, "z_common_J": s_eff_c / sd_c_J,
            "profile_max_shift_estimate_kms": s_eff_c / sd_c_J ** 2,
            "info_matrix_ratio_eff_V_over_J": float((sdV ** 2).sum() / (sdJ ** 2).sum())}
    # MC (redraw) part
    mcs = [r["mc"] for r in rr if r["mc"]]
    if mcs:
        vmc = np.array([m["veff_mc_pe"] for m in mcs])
        comb["veff_mc_pe_mean"] = float(vmc.mean())
        comb["veff_merger_mean"] = float(np.mean([r["sd_eff_Vmerger"] ** 2 for r in rr]))
        comb["veff_J_mean"] = float(np.mean(sdJ ** 2))
        comb["veff_data_mean (Vmerger - Vmc)"] = comb["veff_merger_mean"] - comb["veff_mc_pe_mean"]
        d1 = np.array([m["s_eff_redraw1"] - m["s_eff_redraw0_steph"] for m in mcs])
        comb["s_eff_redraw1_minus_redraw0"] = d1.tolist()
        comb["s_eff_redraw1_sum"] = float(np.sum([m["s_eff_redraw1"] for m in mcs]))
    n16 = [r["mc"]["nsamp16000"] for r in rr if r["mc"] and "nsamp16000" in r["mc"]]
    if n16:
        d = np.array([m["diff_16000_minus_8000"] for m in n16])
        db = np.array([m["s_eff_blob_16000"] - m["s_eff_blob_8000_steph"] for m in n16])
        comb["nsamp16000"] = {"n": len(n16), "diff_s_eff_per_realization": d.tolist(), "mean_diff": float(d.mean()),
                              "sem_diff": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                              "mean_diff_uncorrected_blob": float(db.mean()),
                              "s_eff_16000_sum": float(np.sum([m["s_eff_16000"] for m in n16]))}
    # per-realization efficient score along the common ridge (for the comparison with the new seeds)
    comb["s_eff_common_ridge_per_realization"] = (S_all @ v_c).tolist()
    comb["sd_common_ridge_V_per_realization"] = [float(np.sqrt(v_c @ Vr @ v_c)) for Vr in V_all]
    # ---------------------------------------------------------------- new realizations (seeds 111-120)
    Vsel_mean = np.mean([np.array(r["V_sel_mc"]) for r in rr], axis=0)
    new = {}
    for f in sorted(RES.glob("score_new_S*.npz")):
        z = dict(np.load(f))
        if not z["done"].all():
            continue
        S_ = int(z["R"])
        F, chk = fields(z)
        ix = idx(z["tags"])
        h = z["step"]
        Gl = grad(F["logl"], ix, h)
        gi_n = grad(F["c"], ix, h)[0]
        Vn = N * np.cov(gi_n.T, ddof=1) + Vsel_mean
        Sn = Gl[0]
        new[str(S_)] = {"S": Sn.tolist(), "S_h_minus_S_h2": (Gl[1] - Gl[2]).tolist(), "identity_check": float(chk),
                        "s_eff_common_ridge": float(v_c @ Sn), "sd_V": float(np.sqrt(v_c @ Vn @ v_c)),
                        "s_eff_merger": float(v_c @ grad(F["M"], ix, h)[0]),
                        "s_eff_selection": float(v_c @ grad(F["Sel"], ix, h)[0]),
                        "logl_c": float(F["logl"][ix["c"]])}
    if new:
        se_n = np.array([new[k]["s_eff_common_ridge"] for k in new])
        sd_n = np.array([new[k]["sd_V"] for k in new])
        comb_n = {"seeds": [int(k) for k in new], "s_eff": se_n.tolist(), "sum": float(se_n.sum()),
                  "sd_sum_V": float(np.sqrt((sd_n ** 2).sum())), "z": float(se_n.sum() / np.sqrt((sd_n ** 2).sum())),
                  "mean": float(se_n.mean()), "sem_V": float(np.sqrt((sd_n ** 2).sum()) / len(se_n)),
                  "sem_empirical": float(se_n.std(ddof=1) / np.sqrt(len(se_n))) if len(se_n) > 1 else None,
                  "predicted_profile_max_shift_kms (sum / summed info of the original ten x n/10)":
                      float(se_n.sum() / (sd_c_J ** 2 * len(se_n) / len(Rs)))}
        se_o = np.array(comb["s_eff_common_ridge_per_realization"])
        sd_o = np.array(comb["sd_common_ridge_V_per_realization"])
        allv = np.concatenate([se_o, se_n]); alls = np.concatenate([sd_o, sd_n])
        comb_n["all_twenty"] = {"n": int(allv.size), "mean": float(allv.mean()),
                                "sem_V": float(np.sqrt((alls ** 2).sum()) / allv.size),
                                "z": float(allv.sum() / np.sqrt((alls ** 2).sum()))}
        summ["new_realizations"] = {"per_seed": new, "combined": comb_n}
    summ["combined"] = comb
    # ---------------------------------------------------------------- per-merger split
    props = {R: merger_props(R) for R in per}
    U = np.concatenate([per[R]["u_i"] for R in per])
    P = {k: np.concatenate([props[R][k] for R in per]) for k in props[Rs[0]]}
    P["p_peak"] = p_peak(P["m1src"])
    P["ess"] = np.concatenate([1.0 / (per[R]["var_c"] + 1.0 / NS) for R in per])
    split = {}

    def bins_of(x, edges, name):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() < 5:
                continue
            tot = float(U[m].sum())
            sd = float(np.sqrt(m.sum() * U[m].var(ddof=1)))
            out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "sum_u": tot, "sd_sum_u": sd,
                        "mean_u_per_merger": float(U[m].mean()), "sd_u": float(U[m].std(ddof=1))})
        return out

    split["m1src"] = bins_of(P["m1src"], [0, 15, 25, 30, 35, 40, 45, 55, 200], "m1src")
    split["q"] = bins_of(P["q"], [0, 0.5, 0.7, 0.8, 0.9, 1.01], "q")
    split["z"] = bins_of(P["z"], [0, 0.05, 0.1, 0.15, 0.2, 0.25, 1], "z")
    split["snr_obs"] = bins_of(P["snr_obs"], [8, 9, 10, 12, 15, 20, 30, 1000], "snr_obs")
    split["chieff"] = bins_of(P["chieff"], [-1, -0.1, -0.05, 0, 0.05, 0.1, 1], "chieff")
    split["ess"] = bins_of(P["ess"], [0, 50, 100, 300, 1000, 3000, 9000], "ess")
    split["p_peak"] = bins_of(P["p_peak"], [0, 0.1, 0.5, 0.9, 0.99, 1.01], "p_peak")
    summ["split_u_i"] = split
    summ["u_total_check"] = {"sum_u": float(U.sum()), "sum_s_eff": float(se.sum())}
    np.savez(RES / "score_permerger.npz", R=np.repeat(list(per), N), u_i=U, **{f"p_{k}": v for k, v in P.items()},
             g_i=np.concatenate([per[R]["g_i"] for R in per]))
    (RES / "score_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    # ---------------------------------------------------------------- print
    np.set_printoptions(precision=4, suppress=False, linewidth=160)
    print("R    s_eff    sd(V)   sd(J)   merger   select   S_H0     S_muG    dmuG/dH0(ridge)")
    for r in rows:
        print(f"{r[0]}  {r[1]:+.4f}  {r[2]:.4f}  {r[3]:.4f}  {r[4]:+9.3f} {r[5]:+9.3f} {r[6]:+8.3f} {r[7]:+8.3f}  {-r[8]:+.4f}")
    for k, v_ in comb.items():
        print(f"  {k}: {v_}")
    if "new_realizations" in summ:
        print("new realizations:", json.dumps(summ["new_realizations"]["combined"], indent=1))
    for k, lst in split.items():
        print(f"split by {k}:")
        for b in lst:
            print(f"   [{b['lo']:g},{b['hi']:g}) n {b['n']:5d}  sum u {b['sum_u']:+.4f} +- {b['sd_sum_u']:.4f}  "
                  f"mean {b['mean_u_per_merger']:+.2e}")


if __name__ == "__main__":
    main()
