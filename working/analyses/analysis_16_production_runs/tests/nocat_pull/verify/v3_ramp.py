"""Step 3: the ramp's contribution to D by my own route.

For each realization: my own PE samples (K per merger, drawn from the analytic v3 posterior with my own RNG),
my own population density and Jacobians, my own selection quadrature. At the stored ridge points (largest stored
logl within +-1 of each H0 target) I compute
  - the full no-catalog likelihood difference D_mine = sum_i dlnZ_i - N d ln mu  (validation against the stored
    blob: D_blob_raw = d(sum ln Z) - N d log_mu = dlnL - d[N(N+3)/(2 n_eff)])
  - the ramp correction c(theta) = sum_i ln<r>_i - N ln(1 - A/mu)  (ln L_ramp - ln L_prod)
and along the common ridge through the inputs, theta_in + t v (t = -3, 0, +3; v = (1, -0.0463, -0.0163, 0, 0)),
the ramp's contribution to the score at the inputs.
Usage: v3_ramp.py R [K] [--lowonly]
"""
import json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as V

R = int(sys.argv[1])
K = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 32000
lowonly = "--lowonly" in sys.argv
t0 = time.time()
ev = V.load_events(R)
S = V.Selection(32, 32)
truth = np.array([67.74, 35.0, 5.0, 0.0, 0.1])
v = np.array([1.0, -0.0463, -0.0163, 0.0, 0.0])
pts = {}
if not lowonly:
    st = V.stored(R)
    for h in (52.0, 57.0, 62.0, 67.74, 72.0, 77.0):
        i = V.ridge_point(st, h)
        pts[f"ridge_{h:g}"] = dict(x=st["samples"][i].tolist(), logl=float(st["logl"][i]), blob=st["blob"][i].tolist())
for t in (-3.0, 0.0, 3.0):
    pts[f"in_{t:+g}"] = dict(x=(truth + t * v).tolist())
names = list(pts)
X = np.array([pts[k]["x"] for k in names])

# which mergers can have samples below z_r at any point: z < z_r needs dL < dL(z_r; H0) <= dL(z_r; 50)
dl_cut = V.dl_mpc(np.array([V.Z_R]), float(X[:, 0].min()))[0]
low = np.where(ev["obs_dL"] < 3.0 * dl_cut)[0]
full_pts = [k for k in names if k in ("ridge_57", "ridge_67.74")]
rng = np.random.default_rng([20261128, R])
lnZ = {k: np.zeros(V.N_EV) for k in full_pts}
lnr = {k: np.zeros(V.N_EV) for k in names}
min_dl_out = np.inf
idx_all = np.arange(V.N_EV)
B = 50
for b0 in range(0, len(idx_all), B):
    idx = idx_all[b0:b0 + B]
    s = V.draw_pe(ev, idx, K, rng)
    is_low = np.isin(idx, low)
    if (~is_low).any():
        min_dl_out = min(min_dl_out, float(s["dL"][~is_low].min()))
    for k, x in zip(names, X):
        if lowonly and not is_low.any():
            break
        if k not in full_pts and not is_low.any():
            continue
        if k in full_pts:
            a, r = V.merger_terms(s, x)
            lnZ[k][idx] = a
            lnr[k][idx] = r
        else:
            sl = {kk: (vv[is_low] if isinstance(vv, np.ndarray) else vv) for kk, vv in s.items()}
            a, r = V.merger_terms(sl, x)
            lnr[k][idx[is_low]] = r
print(R, "mergers done", time.time() - t0, "n_low", len(low), "min sample dL outside low set", min_dl_out,
      "dL(z_r;50)", dl_cut, flush=True)
assert min_dl_out > dl_cut, "a merger outside the low set has samples below z_r"

res = {"R": R, "K": K, "n_low_candidates": int(len(low)), "n_true_z_below_zr": int((ev["z"] < V.Z_R).sum()),
       "points": {}}
for k, x in zip(names, X):
    tr = S.terms(x[0], x[1], x[2])
    M = float(lnr[k].sum())
    Ssel = float(-V.N_EV * np.log1p(-tr["eps"]))
    row = dict(x=x.tolist(), M=M, S=Ssel, c=M + Ssel, lnmu=float(np.log(tr["mu"])), NA=float(V.N_EV * tr["eps"]),
               n_lnr_lt0=int((lnr[k] < -1e-12).sum()))
    if k in lnZ:
        row["sum_lnZ"] = float(lnZ[k].sum())
        row["lnL_mine"] = float(lnZ[k].sum() - V.N_EV * np.log(tr["mu"]))
    row.update({kk: pts[k][kk] for kk in ("logl", "blob") if kk in pts[k]})
    res["points"][k] = row
P = res["points"]
if "ridge_57" in P and "sum_lnZ" in P["ridge_57"]:
    a, b = P["ridge_57"], P["ridge_67.74"]
    N = V.N_EV
    tay = lambda bl: N * (N + 3) / (2 * bl[2])
    res["D_stored"] = a["logl"] - b["logl"]
    res["D_blob_raw"] = (a["blob"][0] - tay(a["blob"])) - (b["blob"][0] - tay(b["blob"]))
    res["D_mine"] = a["lnL_mine"] - b["lnL_mine"]
    res["dsum_lnZ_mine"] = a["sum_lnZ"] - b["sum_lnZ"]
    res["dsum_lnZ_blob"] = (a["blob"][0] - a["blob"][4]) - (b["blob"][0] - b["blob"][4])
    res["N_dlogmu_blob"] = N * (a["blob"][3] - b["blob"][3])
    res["N_dlnmu_mine"] = N * (a["lnmu"] - b["lnmu"])
    res["ramp_dD"] = a["c"] - b["c"]
    res["ramp_dM"] = a["M"] - b["M"]
    res["ramp_dS"] = a["S"] - b["S"]
    print(R, "D_stored %.3f D_blob_raw %.3f D_mine %.3f | dsumlnZ mine %.3f blob %.3f | N dlnmu mine %.3f blob %.3f"
          % (res["D_stored"], res["D_blob_raw"], res["D_mine"], res["dsum_lnZ_mine"], res["dsum_lnZ_blob"],
             res["N_dlnmu_mine"], res["N_dlogmu_blob"]), flush=True)
    print(R, "ramp: dD %.3f (dM %.3f, dS %.3f)" % (res["ramp_dD"], res["ramp_dM"], res["ramp_dS"]), flush=True)
cm, c0, cp = P["in_-3"]["c"], P["in_+0"]["c"], P["in_+3"]["c"]
res["ramp_score_at_input"] = (cp - cm) / 6.0          # d(lnL_ramp - lnL_prod)/dt along the ridge
res["ramp_curv_at_input"] = (cp - 2 * c0 + cm) / 9.0
print(R, "ramp score at input %.4f, curvature %.5f" % (res["ramp_score_at_input"], res["ramp_curv_at_input"]))
fn = os.path.dirname(os.path.abspath(__file__)) + f"/results/v3_ramp_R{R}{'_low' if lowonly else ''}.json"
json.dump(res, open(fn, "w"), indent=1)
print("wrote", fn, time.time() - t0)
