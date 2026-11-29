"""Step 7: the ramp's pull where the population is known (mu_G = 35, sigma_G = 5, spins fixed): partial derivative
of c = lnL_ramp - lnL_prod in H0 at the inputs, and the implied shift of the five-run combined H0."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as V
S = V.Selection(32, 32)
out = {}
for R in (100, 101, 102, 103, 105):
    ev = V.load_events(R)
    dl_cut = V.dl_mpc(np.array([V.Z_R]), 55.0)[0]
    rng = np.random.default_rng([20261128, R, 7])
    blocks = []
    for b0 in range(0, V.N_EV, 100):
        s = V.draw_pe(ev, np.arange(b0, b0 + 100), 32000, rng)
        m = (s["dL"] < dl_cut).any(axis=1)
        if m.any():
            blocks.append({k: (vv[m] if isinstance(vv, np.ndarray) else vv) for k, vv in s.items()})
    sl = {k: (np.concatenate([b[k] for b in blocks]) if k != "K" else 32000) for k in blocks[0]}
    c = {}
    for h in (56.0, 64.74, 67.74, 70.74):
        x = np.array([h, 35.0, 5.0, 0.0, 0.1])
        M = V.merger_terms(sl, x)[1].sum()
        tr = S.terms(h, 35.0, 5.0)
        c[h] = float(M - V.N_EV * np.log1p(-tr["eps"]))
    out[R] = dict(c=c, cprime=(c[70.74] - c[64.74]) / 6, cpp=(c[70.74] - 2 * c[67.74] + c[64.74]) / 9,
                  c56_minus_c68=c[56.0] - c[67.74])
    print(R, out[R], flush=True)
cp = sum(v["cprime"] for v in out.values()); cpp = sum(v["cpp"] for v in out.values())
J = 1 / (2.70 / 1.645) ** 2          # five-run combined, 90% half-width 2.70 (68.31 [65.62, 71.03])
out["sum_cprime"] = cp; out["sum_cpp"] = cpp; out["J_comb"] = J
out["shift_linear"] = cp / (J - cpp)
print("sum c' %.3f, sum c'' %.4f, J %.3f -> combined H0 shift %+.2f km/s/Mpc" % (cp, cpp, J, out["shift_linear"]))
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/results/v7_known_pop.json", "w"), indent=1)
