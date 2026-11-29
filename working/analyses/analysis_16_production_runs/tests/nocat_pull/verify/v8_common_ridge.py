"""Step 8: the ramp term c = lnL_ramp - lnL_prod on the common ridge through the inputs (theta_in + (H0 - 67.74) v),
for all twenty seeds (100-110 analysed, 111-120 not): its expected size on ramp-law data."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as V
S = V.Selection(32, 32)
truth = np.array([67.74, 35.0, 5.0, 0.0, 0.1]); v = np.array([1.0, -0.0463, -0.0163, 0.0, 0.0])
H = [52.0, 57.0, 62.0, 67.74, 72.0, 77.0, 85.0]
Ssel = {h: float(-V.N_EV * np.log1p(-S.terms(*(truth + (h - 67.74) * v)[:3])["eps"])) for h in H}
out = {"H": H, "S": Ssel, "seeds": {}}
for R in list(range(100, 104)) + list(range(105, 121)):
    ev = V.load_events(R)
    dl_cut = V.dl_mpc(np.array([V.Z_R]), min(H) - 1)[0]
    rng = np.random.default_rng([20261128, R, 8])
    blocks = []
    for b0 in range(0, V.N_EV, 100):
        s = V.draw_pe(ev, np.arange(b0, b0 + 100), 32000, rng)
        m = (s["dL"] < dl_cut).any(axis=1)
        if m.any():
            blocks.append({k: (vv[m] if isinstance(vv, np.ndarray) else vv) for k, vv in s.items()})
    sl = {k: (np.concatenate([b[k] for b in blocks]) if k != "K" else 32000) for k in blocks[0]}
    c = {h: float(V.merger_terms(sl, truth + (h - 67.74) * v)[1].sum() + Ssel[h]) for h in H}
    out["seeds"][R] = dict(c=c, n_low=int((ev["z"] < V.Z_R).sum()))
    print(R, out["seeds"][R]["n_low"], {h: round(c[h] - c[67.74], 3) for h in H}, flush=True)
for lab, Rs in (("100-110", [R for R in out["seeds"] if R <= 110]), ("111-120", [R for R in out["seeds"] if R > 110]),
                ("all", list(out["seeds"]))):
    arr = np.array([[out["seeds"][R]["c"][h] - out["seeds"][R]["c"][67.74] for h in H] for R in Rs])
    out[lab] = dict(mean=arr.mean(0).tolist(), se=(arr.std(0, ddof=1) / np.sqrt(len(Rs))).tolist())
    print(lab, "mean c(H)-c(67.74):", dict(zip(H, np.round(arr.mean(0), 3))), "se", np.round(arr.std(0, ddof=1) / np.sqrt(len(Rs)), 3))
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/results/v8_common_ridge.json", "w"), indent=1)
