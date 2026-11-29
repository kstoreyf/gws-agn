#!/usr/bin/env python
"""D = ln L(low) - ln L(input) against the number of posterior samples per merger, for one realization (CPU only).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 <core venv python> run_samples.py R [NS]

The run's production redraw (key [161002026, R, 2, 233592, 0]) at NS samples per merger (default 128000 = 64 blocks
of 2000; block b from SeedSequence(key + [b]), so blocks 0-3 are the run's own 8000 samples). Both ridge points of
points.json are evaluated with core's per-sample PE log weights captured (nocat_eval per_sample). Per merger and
block of 2000 the sufficient statistics lse(k ldw), k = 1..4, and ln sum p_pe are kept; from them any union of
blocks gives core's ln_Z and var_ln_Z exactly as core computes them for that sample set (p_pe renormalised over the
subset, as core does). Disjoint unions are independent sample streams: 64 x 2000, 32 x 4000, 16 x 8000, 8 x 16000,
4 x 32000, 2 x 64000, 1 x 128000.

Also per merger and point: effective sample number, weight fractions near the edges of the population's support
(z > 1.0 and > 1.1, m1src in the power law's taper 70-80 and above 80, m2src below 8), samples that switch between
finite and -inf between the two points; the per-sample rows of the most poorly sampled mergers.

-> results/samples_r<R>_n<NS>.npz and .json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool")
import nocat_eval as NE  # noqa: E402  (before jax)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BLOCK = 2000
N = 1000


def lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def block_stats(ldw, lp, nb):
    """(n, nb) arrays: lse over each block of k*ldw for k = 1..4, ln sum p_pe, finite count."""
    n = ldw.shape[0]
    l3 = ldw.reshape(n, nb, BLOCK)
    out = {f"L{k}": lse(k * l3, -1) for k in (1, 2, 3, 4)}
    out["LP"] = lse(lp.reshape(n, nb, BLOCK), -1)
    out["nfin"] = np.isfinite(l3).sum(-1)
    return out


def subset(bs, blocks):
    """core's ln_Z, var_ln_Z of the union of the given blocks, plus the relative-weight moments V, K3."""
    s = len(blocks) * BLOCK
    A = {k: lse(bs[f"L{k}"][:, blocks], -1) for k in (1, 2, 3, 4)}
    c = lse(bs["LP"][:, blocks], -1) - lse(bs["LP"], -1)
    lnZ = A[1] + c - np.log(s)            # core's (p_pe renormalised over the subset: carries + ln sum_S p)
    h = A[1] - np.log(s)                    # the same up to a constant common to all subsets (for size comparisons)
    er2 = s * np.exp(A[2] - 2 * A[1])
    er3 = s * s * np.exp(A[3] - 3 * A[1])
    var = er2 / s - 1.0 / s
    V = er2 - 1.0
    K3 = er3 - 3.0 * er2 + 2.0
    return lnZ, var, V, K3, h


def main(R, NS):
    t0 = time.time()
    P = json.loads((HERE / "points.json").read_text())[str(R)]
    ev = NE.Evaluator(R, nsamp=NS, per_sample=True, quiet=True)
    print(f"[r{R}] {ev} setup {ev.setup_seconds:.0f} s cpus {NE.CPUS}", flush=True)
    gw = ev.m.b.gw_pe
    n, ns = ev.n_events, ev.nsamp
    nb = ns // BLOCK
    pw = np.asarray(gw.prior_wt, float).reshape(n, ns)
    lp = np.log(pw)
    m1det = np.asarray(gw.m1det, float).reshape(n, ns)
    q = np.asarray(gw.q, float).reshape(n, ns)
    dL = np.asarray(gw.dL, float).reshape(n, ns)
    chi = np.asarray(gw.chieff, float).reshape(n, ns)
    om0 = float(ev.cfg["Om0"])
    import jax.numpy as jnp
    from darksirens.cosmology.distances import z_of_dL

    rec = {"R": R, "nsamp": ns, "blocks": nb, "points": {}, "sel": {}}
    BS, LDW, Z = {}, {}, {}
    for name in ("low", "input"):
        x = P[name]["x"]
        r = ev.at_array(x, per_sample=True)
        ldw = r["ldw"]
        LDW[name] = ldw
        BS[name] = block_stats(ldw, lp, nb)
        rec["points"][name] = {"x": x, "logl_all": r["logl"], "lnL_all": r["lnL"], "pe_var_all": r["pe_var"],
                               "seconds": r["seconds"], "capture_check": r["ln_Z_from_weights_max_abs_diff"]}
        rec["sel"][name] = {k: r["selection"][k] for k in ("log_mu", "n_eff", "N_log_mu", "sel_corr", "guarded")}
        z = np.empty(n * ns)
        flat = dL.ravel()
        for a in range(0, flat.size, 8_000_000):
            z[a:a + 8_000_000] = np.asarray(z_of_dL(jnp.asarray(flat[a:a + 8_000_000]), float(x[0]), om0))
        Z[name] = z.reshape(n, ns)
        print(f"[r{R}] {name} H0 {x[0]:.3f}: logl({ns}) {r['logl']:.4f} pe_var {r['pe_var']:.4f} "
              f"({r['seconds']:.0f} s, capture check {r['ln_Z_from_weights_max_abs_diff']:.1e})", flush=True)

    # ---------------------------------------------------------------- selection part of D (same for every sample set)
    sl, si = rec["sel"]["low"], rec["sel"]["input"]
    D_sel = (sl["sel_corr"] - si["sel_corr"]) - 0.5 * N * (1 / sl["n_eff"] - 1 / si["n_eff"])
    rec["D_sel"] = D_sel
    rec["D_sel_parts"] = {"minus_N_dlog_mu": -(sl["N_log_mu"] - si["N_log_mu"]),
                          "taylor_core_N(N+3)/2neff": 0.5 * N * (N + 3) * (1 / sl["n_eff"] - 1 / si["n_eff"]),
                          "hv_sel_-N/2neff": -0.5 * N * (1 / sl["n_eff"] - 1 / si["n_eff"])}

    # ---------------------------------------------------------------- subsets
    fam = {}
    sizes = [b for b in (1, 2, 4, 8, 16, 32, 64) if b <= nb]
    for sb in sizes:
        K = nb // sb
        arr = {k: np.zeros((2, K, n)) for k in ("lnZ", "var", "V", "K3", "h")}
        for j, name in enumerate(("low", "input")):
            for k in range(K):
                o = subset(BS[name], list(range(k * sb, (k + 1) * sb)))
                for a, v in zip(("lnZ", "var", "V", "K3", "h"), o):
                    arr[a][j, k] = v
        fam[sb * BLOCK] = arr
    # production check: blocks 0-3 at both points
    a8 = fam[8000]
    D8_0 = float((a8["lnZ"][0, 0] - a8["lnZ"][1, 0]).sum() + 0.5 * (a8["var"][0, 0] - a8["var"][1, 0]).sum() + D_sel)
    rec["D_production_recomputed"] = D8_0
    rec["D_stored"] = P["D_stored"]
    rec["D_production_minus_stored"] = D8_0 - P["D_stored"]
    print(f"[r{R}] production D recomputed {D8_0:+.6f} stored {P['D_stored']:+.6f} diff {D8_0 - P['D_stored']:+.1e}",
          flush=True)

    tab = {}
    for s, arr in fam.items():
        raw = (arr["lnZ"][0] - arr["lnZ"][1]).sum(1)            # (K,)
        hv = 0.5 * (arr["var"][0] - arr["var"][1]).sum(1)
        D = raw + hv + D_sel
        tab[s] = {"K": int(raw.size), "D": D.tolist(), "D_mean": float(D.mean()),
                  "D_sd": float(D.std(ddof=1)) if raw.size > 1 else None,
                  "D_sem": float(D.std(ddof=1) / np.sqrt(raw.size)) if raw.size > 1 else None,
                  "D_uncorrected_mean": float((raw + D_sel).mean()), "hv_pe_mean": float(hv.mean()),
                  "pe_var_low_mean": float(arr["var"][0].sum(1).mean()),
                  "pe_var_input_mean": float(arr["var"][1].sum(1).mean())}
        print(f"[r{R}] n={s:6d} K={raw.size:2d}: D mean {D.mean():+.4f} sd {tab[s]['D_sd'] if raw.size > 1 else 0:.4f}"
              f" | uncorrected mean {(raw + D_sel).mean():+.4f} | hv_pe mean {hv.mean():+.4f}"
              f" | pe_var low/in {tab[s]['pe_var_low_mean']:.3f}/{tab[s]['pe_var_input_mean']:.3f}", flush=True)
    rec["by_nsamp"] = tab

    # ---------------------------------------------------------------- per merger
    g8 = a8["h"] + 0.5 * a8["var"]                                # corrected per-merger term, (2, 16, n)
    full = fam[ns]
    g_all = full["h"][:, 0] + 0.5 * full["var"][:, 0]             # (2, n)
    Di_8 = g8[0] - g8[1]                                          # (16, n)
    Di_all = g_all[0] - g_all[1]
    ess8 = 1.0 / (a8["var"][:, 0] + 1.0 / 8000)                   # production subset, (2, n)
    ess_all = 1.0 / (full["var"][:, 0] + 1.0 / ns)
    # jackknife of the production 8000 (4 blocks of 2000) on the corrected term g = lnZ + var/2
    jk = np.zeros((2, n))
    for j, name in enumerate(("low", "input")):
        gfull = g8[j, 0]
        loo = []
        for b in range(4):
            o = subset(BS[name], [c for c in range(4) if c != b])
            loo.append(o[4] + 0.5 * o[1])
        jk[j] = 3.0 * (np.mean(loo, 0) - gfull)                    # jackknife bias estimate of g (8000)
    # third-cumulant formula of the residual bias of g at n = 8000: (-2 K3/3 + 3 V^2/4 - V/2) / n^2,
    # with V, K3 of the relative weights from all NS samples and from the production 8000
    def b2(V, K3, nn):
        return (-2.0 * K3 / 3.0 + 0.75 * V * V - 0.5 * V) / nn ** 2
    b2_all = b2(full["V"][:, 0], full["K3"][:, 0], 8000.0)
    b2_prod = b2(a8["V"][:, 0], a8["K3"][:, 0], 8000.0)
    # empirical bias of g at 8000: mean over the 16 streams minus the NS-sample value
    emp = g8.mean(1) - g_all                                       # (2, n)
    rec["second_order"] = {
        "empirical_bias_of_D_at_8000_(mean16_minus_all)": float((emp[0] - emp[1]).sum()),
        "jackknife_bias_of_D_at_8000_(production)": float((jk[0] - jk[1]).sum()),
        "cumulant_bias_of_D_at_8000_(moments_from_all)": float((b2_all[0] - b2_all[1]).sum()),
        "cumulant_bias_of_D_at_8000_(moments_from_production)": float((b2_prod[0] - b2_prod[1]).sum()),
        "cumulant_bias_of_g_at_8000_sum_low": float(b2_all[0].sum()),
        "cumulant_bias_of_g_at_8000_sum_input": float(b2_all[1].sum()),
        "jackknife_sum_low": float(jk[0].sum()), "jackknife_sum_input": float(jk[1].sum()),
    }

    # ---------------------------------------------------------------- support diagnostics
    sup = {}
    for name in ("low", "input"):
        ldw = LDW[name]
        z = Z[name]
        m1s = m1det / (1.0 + z)
        m2s = q * m1s
        mx = np.max(ldw, axis=1, keepdims=True)
        w = np.exp(ldw - np.where(np.isfinite(mx), mx, 0.0))
        W = w.sum(1)
        regions = {"z_gt_1.0": z > 1.0, "z_gt_1.1": z > 1.1, "m1s_70_80": (m1s > 70) & (m1s < 80),
                   "m1s_ge_80": m1s >= 80, "m2s_lt_8": m2s < 8, "m2s_lt_5": m2s < 5, "chi_abs_gt_0.3": np.abs(chi) > 0.3}
        d = {"n_inf": (~np.isfinite(ldw)).sum(1), "ess_all": ess_all[0 if name == "low" else 1],
             "ess_8000": ess8[0 if name == "low" else 1]}
        for k, msk in regions.items():
            d["wfrac_" + k] = (w * msk).sum(1) / W
            d["n_" + k] = msk.sum(1)
            d["n_inf_and_" + k] = (msk & ~np.isfinite(ldw)).sum(1)
        sup[name] = d
        del w, m1s, m2s
    flips = np.isfinite(LDW["low"]) != np.isfinite(LDW["input"])
    nflip = flips.sum(1)
    nflip8 = flips[:, :8000].sum(1)
    rec["support"] = {
        "mergers_with_any_inf_low": int((sup["low"]["n_inf"] > 0).sum()),
        "mergers_with_any_inf_input": int((sup["input"]["n_inf"] > 0).sum()),
        "total_inf_low": int(sup["low"]["n_inf"].sum()), "total_inf_input": int(sup["input"]["n_inf"].sum()),
        "mergers_with_flips": int((nflip > 0).sum()), "total_flips": int(nflip.sum()),
        "mergers_with_flips_in_production_8000": int((nflip8 > 0).sum()),
        "inf_samples_by_region": {nm: {k[len("n_inf_and_"):]: int(sup[nm][k].sum()) for k in sup[nm]
                                       if k.startswith("n_inf_and_")} for nm in sup},
        "wfrac_sum_over_mergers": {nm: {k[len("wfrac_"):]: float(sup[nm][k].sum()) for k in sup[nm]
                                        if k.startswith("wfrac_")} for nm in sup},
    }

    # ---------------------------------------------------------------- the most poorly sampled mergers
    ess_min8 = np.minimum(ess8[0], ess8[1])
    sd_Di = Di_8.std(0, ddof=1)
    order_ess = np.argsort(ess_min8)
    order_sd = np.argsort(-sd_Di)
    D8_prod_i = Di_8[0]
    sl_ = {"D_total_8000_stream_mean": float(Di_8.sum(1).mean() + D_sel)}
    for kk in (5, 10, 20, 50):
        lo = order_ess[:kk]
        sl_[f"lowest{kk}_ess"] = {
            "ess_max_in_group": float(ess_min8[lo].max()),
            "D_production_sum": float(D8_prod_i[lo].sum()),
            "D_stream_mean_sum": float(Di_8[:, lo].sum(1).mean()),
            "D_all_samples_sum": float(Di_all[lo].sum()),
            "D_stream_sd_of_sum": float(Di_8[:, lo].sum(1).std(ddof=1)),
            "share_of_stream_variance": float(Di_8[:, lo].sum(1).var(ddof=1) / Di_8.sum(1).var(ddof=1)),
        }
    sl_["stream_sd_total_pe_part"] = float(Di_8.sum(1).std(ddof=1))
    sl_["quantiles_ess8_min_1_5_50pct"] = np.quantile(ess_min8, [0.01, 0.05, 0.5]).tolist()
    sl_["n_ess8_lt"] = {str(c): int((ess_min8 < c).sum()) for c in (5, 10, 20, 50, 100)}
    rows = []
    for i in order_ess[:12]:
        rows.append({"i": int(i), "ess8_low": float(ess8[0, i]), "ess8_input": float(ess8[1, i]),
                     "ess_all_low": float(ess_all[0, i]), "ess_all_input": float(ess_all[1, i]),
                     "D_i_production": float(D8_prod_i[i]), "D_i_stream_mean": float(Di_8[:, i].mean()),
                     "D_i_stream_sd": float(sd_Di[i]), "D_i_all": float(Di_all[i]),
                     "n_flip": int(nflip[i]), "n_inf_low": int(sup["low"]["n_inf"][i]),
                     "n_inf_input": int(sup["input"]["n_inf"][i]),
                     **{f"{k}_{nm}": float(sup[nm][k][i]) for nm in ("low", "input")
                        for k in ("wfrac_z_gt_1.0", "wfrac_m1s_70_80", "wfrac_m1s_ge_80", "wfrac_m2s_lt_8")}})
    sl_["lowest_ess_mergers"] = rows
    sl_["largest_stream_sd_mergers"] = [{"i": int(i), "D_i_stream_sd": float(sd_Di[i]), "ess8_min": float(ess_min8[i]),
                                         "D_i_stream_mean": float(Di_8[:, i].mean()), "D_i_all": float(Di_all[i])}
                                        for i in order_sd[:12]]
    rec["mergers"] = sl_
    # per-sample rows of the 8 lowest-ESS mergers (samples within 30 nats of the merger's best at either point)
    keep = {}
    for i in order_ess[:8]:
        rel = np.maximum(LDW["low"][i] - LDW["low"][i].max(), LDW["input"][i] - LDW["input"][i].max())
        k = np.where(rel > -30)[0]
        keep[f"m{i}_idx"] = k
        keep[f"m{i}_ldw_low"] = LDW["low"][i, k]
        keep[f"m{i}_ldw_input"] = LDW["input"][i, k]
        keep[f"m{i}_cols"] = np.stack([m1det[i, k], q[i, k], dL[i, k], chi[i, k], pw[i, k], Z["low"][i, k],
                                       Z["input"][i, k]])
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"samples_r{R}_n{ns}"
    np.savez_compressed(OUT / f"{stem}.npz", **{f"{a}_{s}": v for s, arr in fam.items() for a, v in arr.items()},
                        **{f"bs_{nm}_{k}": v for nm in BS for k, v in BS[nm].items()},
                        ess8=ess8, ess_all=ess_all, jk=jk, b2_all=b2_all, b2_prod=b2_prod, emp=emp, nflip=nflip,
                        **{f"sup_{nm}_{k}": v for nm in sup for k, v in sup[nm].items()},
                        lowest_ess=order_ess[:8], **keep)
    rec["seconds_total"] = time.time() - t0
    (OUT / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(f"[r{R}] second order: {json.dumps(rec['second_order'])}", flush=True)
    print(f"[r{R}] support: {json.dumps({k: v for k, v in rec['support'].items() if not isinstance(v, dict)})}",
          flush=True)
    print(f"[r{R}] lowest ESS: " + json.dumps({k: v for k, v in sl_.items() if k.startswith('lowest') and k != 'lowest_ess_mergers'}),
          flush=True)
    print(f"[r{R}] done in {rec['seconds_total']:.0f} s -> {OUT / stem}.json", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 128000)
