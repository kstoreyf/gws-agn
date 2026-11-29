#!/usr/bin/env python
"""Aggregate results/samples_r<R>_n128000.{json,npz}, results/injections_r<R>.json (and results/redraw_keys.json if
present) into results/summary.json and print the tables used in README.md. numpy only.

D = ln L(low) - ln L(input point) with ln L the stored logl (lnL + pe_var/2 - N/(2 n_eff)); positive D = the low
point is preferred. D = D_pe + D_sel, D_pe = sum_i [g_i(low) - g_i(input)], g_i = ln_Z_i + var_ln_Z_i / 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REALS = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
BLOCK = 2000
NB = 64
NBOOT = 300


def lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def g_of(bs, name, blocks):
    """per-merger corrected term g = ln_Z + var/2 (up to a constant per merger) of the union of blocks"""
    s = len(blocks) * BLOCK
    a1 = lse(bs[f"bs_{name}_L1"][:, blocks], -1)
    a2 = lse(bs[f"bs_{name}_L2"][:, blocks], -1)
    var = np.exp(a2 - 2 * a1) - 1.0 / s
    return a1 - np.log(s) + 0.5 * var, var


def Dpe(bs, blocks):
    gl, vl = g_of(bs, "low", blocks)
    gi, vi = g_of(bs, "input", blocks)
    return float((gl - gi).sum()), float(0.5 * (vl - vi).sum())


def main():
    out = {"per_realization": {}}
    rng = np.random.default_rng(20261128)
    rk = json.loads((RES / "redraw_keys.json").read_text()) if (RES / "redraw_keys.json").exists() else {}
    for R in REALS:
        pj = RES / f"samples_r{R}_n128000.json"
        if not pj.exists():
            continue
        J = json.loads(pj.read_text())
        Z = np.load(RES / f"samples_r{R}_n128000.npz")
        bs = {k: Z[k] for k in Z.files if k.startswith("bs_")}
        Dsel = J["D_sel"]
        row = {"D_stored": J["D_stored"], "D_production_recomputed": J["D_production_recomputed"], "D_sel_own": Dsel}
        bn = J["by_nsamp"]
        for s in ("2000", "8000", "32000", "128000"):
            row[f"D_{s}_mean"] = bn[s]["D_mean"]
            row[f"D_{s}_sd"] = bn[s]["D_sd"]
        D8 = np.array(bn["8000"]["D"])
        row["D_8000_streams"] = D8.tolist()
        row["stream0_minus_mean_of_others"] = float(D8[0] - D8[1:].mean())
        row["stream0_z"] = float((D8[0] - D8[1:].mean()) / D8[1:].std(ddof=1))
        row["ladder_mean"] = {s: bn[s]["D_mean"] for s in bn}
        row["ladder_sd"] = {s: bn[s]["D_sd"] for s in bn}
        row["hv_pe_8000_mean"] = bn["8000"]["hv_pe_mean"]
        row["hv_pe_production"] = float(0.5 * (np.asarray(Z["var_8000"])[0, 0].sum() - np.asarray(Z["var_8000"])[1, 0].sum()))
        row["hv_pe_128000"] = bn["128000"]["hv_pe_mean"]
        row["sel_parts"] = J["D_sel_parts"]
        # empirical bias of D at n samples (stream mean at n minus the 128000 value), bootstrap over blocks
        emp = {}
        for sb in (1, 2, 4, 8, 16):
            K = NB // sb
            emp[str(sb * BLOCK)] = bn[str(sb * BLOCK)]["D_mean"] - bn["128000"]["D_mean"]
        boot = {str(sb * BLOCK): [] for sb in (1, 4)}
        for _ in range(NBOOT):
            idx = rng.integers(0, NB, NB)
            full = sum(Dpe(bs, list(idx)))
            for sb in (1, 4):
                K = NB // sb
                m = np.mean([sum(Dpe(bs, list(idx[k * sb:(k + 1) * sb]))) for k in range(K)])
                boot[str(sb * BLOCK)].append(m - full)
        row["empirical_bias"] = emp
        row["empirical_bias_boot_sd"] = {k: float(np.std(v, ddof=1)) for k, v in boot.items()}
        row["empirical_bias_boot_mean"] = {k: float(np.mean(v)) for k, v in boot.items()}
        row["second_order"] = dict(J["second_order"])
        ea = Z["ess_all"].min(0)
        for c in (20, 50, 200):
            ok = ea >= c
            row["second_order"][f"cumulant_bias_of_D_at_8000_ess_all_ge_{c}"] = float((Z["b2_all"][0, ok] - Z["b2_all"][1, ok]).sum())
            row["second_order"][f"n_mergers_ess_all_lt_{c}"] = int((~ok).sum())
        row["empirical_bias_8000_by_merger_ess_all_lt_50"] = float((Z["emp"][0, ea < 50] - Z["emp"][1, ea < 50]).sum())
        # per-merger: lowest ESS, support changes
        ess8 = Z["ess8"]
        essmin = np.minimum(ess8[0], ess8[1])
        g8 = Z["h_8000"] + 0.5 * Z["var_8000"]                 # (2, 16, n)
        Di = g8[0] - g8[1]                                      # (16, n)
        Dtot = Di.sum(1)
        nflip = Z["nflip"]
        grp = {}
        order = np.argsort(essmin)
        for name, sel in (("ess8_lt_20", essmin < 20), ("ess8_lt_50", essmin < 50), ("ess8_lt_100", essmin < 100),
                          ("lowest_10", np.isin(np.arange(essmin.size), order[:10])),
                          ("with_support_flips", nflip > 0), ("flips_gt_100", nflip > 100),
                          ("no_flips_ess8_ge_100", (nflip == 0) & (essmin >= 100))):
            part = Di[:, sel].sum(1)
            rest = Dtot - part
            grp[name] = {"n": int(sel.sum()), "D_production": float(Di[0, sel].sum()), "D_stream_mean": float(part.mean()),
                         "D_net_production": float(Di[0, sel].sum() + sel.sum() * Dsel / 1000.0),
                         "D_stream_sd": float(part.std(ddof=1)),
                         "var_share": float(np.cov(part, Dtot)[0, 1] / Dtot.var(ddof=1)),
                         "stream_sd_rest": float(rest.std(ddof=1))}
        row["groups"] = grp
        row["support"] = {k: v for k, v in J["support"].items()}
        row["n_ess8_lt"] = J["mergers"]["n_ess8_lt"]
        row["ess8_min_quantiles_1_5_50"] = J["mergers"]["quantiles_ess8_min_1_5_50pct"]
        row["lowest_ess_mergers"] = J["mergers"]["lowest_ess_mergers"][:6]
        # weight fractions in the edge regions, summed over mergers, and their change low - input
        wf = {}
        for k in ("z_gt_1.0", "z_gt_1.1", "m1s_70_80", "m1s_ge_80", "m2s_lt_8", "m2s_lt_5"):
            a, b = Z[f"sup_low_wfrac_{k}"], Z[f"sup_input_wfrac_{k}"]
            wf[k] = {"sum_low": float(a.sum()), "sum_input": float(b.sum()), "n_mergers_gt_1pct_either": int(((a > 0.01) | (b > 0.01)).sum())}
        row["edge_weight_fractions"] = wf
        inj = RES / f"injections_r{R}.json"
        if inj.exists():
            I = json.loads(inj.read_text())
            o = I["own"]
            same = [v["D_sel_minus_own"] for k, v in I["sets"].items() if k.startswith("inj_set") and "D_sel_minus_own" in v]
            other = {k: v["D_sel_minus_own"] for k, v in I["sets"].items() if k.startswith("injections_") and "D_sel_minus_own" in v}
            pooled = [v for k, v in I["sets"].items() if k.startswith("pooled")]
            row["injections"] = {
                "D_sel_own": o["D_sel"], "check_D_sel_vs_samples_run": o["D_sel"] - Dsel,
                "mc_sd_from_halves": o["mc_sd_D_sel_from_halves"], "mc_sd_first_order": o["mc_sd_D_sel_first_order"],
                "corr_low_input": o["corr_low_input"], "third_order_term_D": o["third_order_term_D"],
                "same_proposal_sets_minus_own": same,
                "same_proposal_mean_minus_own": float(np.mean(same)) if same else None,
                "same_proposal_sd": float(np.std(same, ddof=1)) if len(same) > 1 else None,
                "pooled_minus_own": pooled[0]["D_sel_minus_own"] if pooled else None,
                "other_proposals_minus_own": other,
                "n_eff_other": {k: [v["n_eff_low"], v["n_eff_input"]] for k, v in I["sets"].items() if "n_eff_low" in v},
                "subsets": {f: {"mean_minus_full": v["mean_minus_full"], "sem": v["sem"], "sd": v["sd"],
                                # the drift expected from core's N(N+3)/(2 n_eff) alone: (1/f - 1) x its difference at full size
                                "predicted_from_core_taylor": (1 / float(f) - 1) * J["D_sel_parts"]["taylor_core_N(N+3)/2neff"]}
                            for f, v in I["subsets"].items()},
            }
            # best selection estimate: the pooled same-proposal set when present, else the inverse-variance mean
            # over the own set and the other-proposal sets (variance ~ 1/n_eff)
            ests = [(o["D_sel"], 1.0)]
            for k, v in I["sets"].items():
                if k.startswith("injections_") and "D_sel" in v:
                    ests.append((v["D_sel"], min(v["n_eff_low"], v["n_eff_input"]) / min(o["n_eff_low"], o["n_eff_input"])))
            if pooled:
                best = pooled[0]["D_sel"]
                best_from = "pooled"
            else:
                w = np.array([e[1] for e in ests])
                best = float(np.sum(w * np.array([e[0] for e in ests])) / w.sum())
                best_from = "ivw_own_and_other_proposals"
            best_sd = o["mc_sd_D_sel_from_halves"] / (np.sqrt(1 + len(same)) if pooled else 1.0)
            altp = RES / f"injections_alt_r{R}.json"
            if altp.exists():
                # inverse-variance mean of the pooled same-proposal set (or the own set) and every other-proposal set,
                # each with its Monte Carlo sd measured from random halves
                A = json.loads(altp.read_text())
                vals = [(best if pooled else o["D_sel"], best_sd)] + [(v["D_sel"], v["mc_sd_halves"]) for v in A["sets"].values()]
                w = np.array([1 / sd ** 2 for _, sd in vals])
                best = float(np.sum(w * np.array([v for v, _ in vals])) / w.sum())
                best_sd = float(1 / np.sqrt(w.sum()))
                best_from = ("pooled+" if pooled else "own+") + "other_proposals_ivw"
            row["injections"]["D_sel_best"] = best
            row["injections"]["D_sel_best_sd"] = best_sd
            row["injections"]["D_sel_best_from"] = best_from
            row["injections"]["own_minus_best"] = o["D_sel"] - best
            alt = RES / f"injections_alt_r{R}.json"
            if alt.exists():
                A = json.loads(alt.read_text())
                row["injections"]["alt_sets"] = {k: {"minus_own": v["minus_own"], "mc_sd": v["mc_sd_halves"], "z_vs_own": v["z_vs_own"]}
                                                 for k, v in A["sets"].items()}
                row["injections"]["ivw_all_other_proposals_and_own"] = A["ivw_D_sel"]
                row["injections"]["own_minus_ivw_other_proposals"] = A["own_minus_ivw"]
                row["injections"]["chi2_dof_other_proposals"] = A["chi2_dof"]
        if str(R) in rk:
            row["redraw_keys"] = {"D_mean": rk[str(R)]["D_mean"], "D_sd": rk[str(R)]["D_sd"], "n": rk[str(R)]["n"],
                                  "D": [x["D"] for x in rk[str(R)]["rows"]]}
        wj = RES / f"worst_r{R}.json"
        if wj.exists():
            W = json.loads(wj.read_text())
            row["worst_mergers"] = {"mergers": W["mergers"], "nsamp": W["nsamp"], "checks": [W["check_low"], W["check_input"]],
                                    "ladder_sum": {k: [v["D_sum_mean"], v["D_sum_sd"]] for k, v in W["ladder"].items()},
                                    "bias_8000_vs_all": W["bias_of_D_at_8000_vs_all"],
                                    "bias_128000_vs_all": W["bias_of_D_at_128000_vs_all"],
                                    "ess_first_stream": {k: v["ess_first_stream_low_input"][0] for k, v in W["ladder"].items()}}
        out["per_realization"][str(R)] = row

    P = out["per_realization"]
    Rs = [R for R in P]
    tot = {}
    tot["n_realizations"] = len(Rs)
    tot["D_stored_sum"] = float(sum(P[R]["D_stored"] for R in Rs))
    tot["D_8000_stream_mean_sum"] = float(sum(P[R]["D_8000_mean"] for R in Rs))
    tot["D_128000_sum"] = float(sum(P[R]["D_128000_mean"] for R in Rs))
    tot["stream0_minus_others_sum"] = float(sum(P[R]["stream0_minus_mean_of_others"] for R in Rs))
    tot["sd_8000_rms"] = float(np.sqrt(np.mean([P[R]["D_8000_sd"] ** 2 for R in Rs])))
    tot["empirical_bias_8000_sum"] = float(sum(P[R]["empirical_bias"]["8000"] for R in Rs))
    tot["empirical_bias_8000_sum_boot_sd"] = float(np.sqrt(sum(P[R]["empirical_bias_boot_sd"]["8000"] ** 2 for R in Rs)))
    tot["empirical_bias_2000_sum"] = float(sum(P[R]["empirical_bias"]["2000"] for R in Rs))
    tot["hv_pe_production_sum"] = float(sum(P[R]["hv_pe_production"] for R in Rs))
    tot["hv_sel_and_taylor_sum"] = float(sum(P[R]["sel_parts"]["taylor_core_N(N+3)/2neff"] + P[R]["sel_parts"]["hv_sel_-N/2neff"] for R in Rs))
    for k in ("jackknife_bias_of_D_at_8000_(production)", "cumulant_bias_of_D_at_8000_(moments_from_all)",
              "cumulant_bias_of_D_at_8000_ess_all_ge_50"):
        tot[k + "_sum"] = float(sum(P[R]["second_order"][k] for R in Rs))
    withinj = [R for R in Rs if "injections" in P[R]]
    if withinj:
        tot["inj_realizations"] = len(withinj)
        tot["inj_mc_sd_from_halves_rms"] = float(np.sqrt(np.mean([P[R]["injections"]["mc_sd_from_halves"] ** 2 for R in withinj])))
        tot["inj_own_minus_best_sum"] = float(sum(P[R]["injections"]["own_minus_best"] for R in withinj))
        tot["inj_half_bias_sum"] = float(sum(P[R]["injections"]["subsets"]["0.5"]["mean_minus_full"] for R in withinj))
        tot["inj_half_bias_sum_sem"] = float(np.sqrt(sum(P[R]["injections"]["subsets"]["0.5"]["sem"] ** 2 for R in withinj)))
        tot["inj_third_order_sum"] = float(sum(P[R]["injections"]["third_order_term_D"] for R in withinj))
        for f in ("0.5", "0.25", "0.125", "0.0625"):
            m = sum(P[R]["injections"]["subsets"][f]["mean_minus_full"] for R in withinj)
            pr = sum(P[R]["injections"]["subsets"][f]["predicted_from_core_taylor"] for R in withinj)
            e = np.sqrt(sum(P[R]["injections"]["subsets"][f]["sem"] ** 2 for R in withinj))
            tot[f"inj_subset_drift_f{f}"] = {"measured_sum": float(m), "sem": float(e), "predicted_core_taylor_sum": float(pr),
                                             "residual": float(m - pr)}
        # own set against the other sets: z of own - mean(same-proposal sets), and of own - each other-proposal set
        zs = []
        for R in withinj:
            ij = P[R]["injections"]
            if ij["same_proposal_sets_minus_own"]:
                k = len(ij["same_proposal_sets_minus_own"])
                d = -ij["same_proposal_mean_minus_own"]
                zs.append(d / (ij["mc_sd_from_halves"] * np.sqrt(1 + 1 / k)))
        tot["own_minus_same_proposal_mean_z"] = [float(z) for z in zs]
        tot["own_minus_same_proposal_combined_z"] = float(np.sum(zs) / np.sqrt(len(zs))) if zs else None
        alt = [R for R in withinj if "own_minus_ivw_other_proposals" in P[R]["injections"]]
        if alt:
            tot["own_minus_ivw_other_proposals"] = {R: P[R]["injections"]["own_minus_ivw_other_proposals"] for R in alt}
            tot["own_minus_ivw_other_proposals_sum"] = float(sum(P[R]["injections"]["own_minus_ivw_other_proposals"] for R in alt))
    # the Monte Carlo part of the production D: production minus the best estimate (128000 PE samples, best
    # selection), and its uncertainty (sd of the best estimate: PE stream sd at 128000 ~ sd(8000)/4; selection)
    mc = {}
    for R in Rs:
        best_sel = P[R]["injections"]["D_sel_best"] if "injections" in P[R] else P[R]["D_sel_own"]
        best = P[R]["D_128000_mean"] - P[R]["D_sel_own"] + best_sel
        sd_pe_best = P[R]["D_8000_sd"] / 4.0
        sd_sel_best = P[R]["injections"]["D_sel_best_sd"] if "injections" in P[R] else 0.05
        mc[R] = {"D_production": P[R]["D_production_recomputed"], "D_best": best,
                 "mc_part": P[R]["D_production_recomputed"] - best, "sd_best": float(np.hypot(sd_pe_best, sd_sel_best))}
    out["mc_part"] = mc
    tot["mc_part_sum"] = float(sum(v["mc_part"] for v in mc.values()))
    tot["mc_part_sum_sd"] = float(np.sqrt(sum(v["sd_best"] ** 2 for v in mc.values())))
    tot["D_best_sum"] = float(sum(v["D_best"] for v in mc.values()))
    # expected MC noise of the production D (one stream, one injection set): per realization and for the sum
    noise = [np.hypot(P[R]["D_8000_sd"], P[R]["injections"]["mc_sd_from_halves"] if "injections" in P[R] else 0.05) for R in Rs]
    tot["expected_mc_sd_per_realization_rms"] = float(np.sqrt(np.mean(np.square(noise))))
    tot["expected_mc_sd_of_sum"] = float(np.sqrt(np.sum(np.square(noise))))
    tot["D_production_sd_across_realizations"] = float(np.std([P[R]["D_production_recomputed"] for R in Rs], ddof=1))
    out["totals"] = tot
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float))

    # ------------------------------------------------------------- tables
    print("R    D_stored  D8000 mean+-sd(16)  st0-others  D32000 mean+-sd(4)  D128000  bias8000(boot sd)   hv_pe(prod)  D_sel_own  inj_sd  own-best")
    for R in Rs:
        p = P[R]
        ij = p.get("injections", {})
        print(f"{R}  {p['D_stored']:+7.3f}  {p['D_8000_mean']:+7.3f} +- {p['D_8000_sd']:.3f}   {p['stream0_minus_mean_of_others']:+6.3f}    "
              f"{p['D_32000_mean']:+7.3f} +- {p['D_32000_sd']:.3f}   {p['D_128000_mean']:+7.3f}  {p['empirical_bias']['8000']:+.4f} ({p['empirical_bias_boot_sd']['8000']:.4f})"
              f"   {p['hv_pe_production']:+.4f}    {p['D_sel_own']:+8.3f}  {ij.get('mc_sd_from_halves', float('nan')):.3f}  {ij.get('own_minus_best', float('nan')):+.3f}")
    print(json.dumps(tot, indent=1))
    print("redraw keys / worst mergers:")
    for R in Rs:
        if "redraw_keys" in P[R]:
            print(R, "keys", json.dumps(P[R]["redraw_keys"]))
        if "worst_mergers" in P[R]:
            print(R, "worst", json.dumps(P[R]["worst_mergers"]))
    print("second order per realization:")
    for R in Rs:
        print(R, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in P[R]["second_order"].items()}))
    print("injections per realization:")
    for R in Rs:
        if "injections" in P[R]:
            ij = P[R]["injections"]
            print(R, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ij.items() if k not in ("n_eff_other", "subsets")}),
                  json.dumps({f: (round(v["mean_minus_full"], 4), round(v["sem"], 4)) for f, v in ij["subsets"].items()}))
    print("groups (D carried, stream sd):")
    for R in Rs:
        g = P[R]["groups"]
        print(R, " | ".join(f"{k}: n={v['n']} D={v['D_production']:+.2f} net={v['D_net_production']:+.2f} sd={v['D_stream_sd']:.3f} share={v['var_share']:.2f}" for k, v in g.items()))


if __name__ == "__main__":
    main()
