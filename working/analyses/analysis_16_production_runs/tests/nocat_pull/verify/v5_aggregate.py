"""Step 5: aggregate. My ramp contribution to D against t3's, validation of my likelihood against the stored D,
and the ramp's contribution to the score at the inputs against t1's production scores (original and new seeds)."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
T1 = HERE + "/../t1_score/results/score_summary.json"
ORIG = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
NEW = tuple(range(111, 121))
# t3's table (README, "ramp - prod") and its n(z < 0.0457)
T3 = dict(zip(ORIG, (-1.221, -2.310, -0.083, -1.829, -1.323, -0.693, -1.700, -1.053, -0.125, -0.784)))
T3_D = dict(zip(ORIG, (-0.640, -0.114, 0.895, 0.162, 0.816, 1.881, -0.478, 0.510, 0.510, 1.364)))
t1 = json.load(open(T1))
s_prod = {int(R): v["s_eff"] for R, v in t1["realizations"].items()}
_nc = t1["new_realizations"]["combined"]
assert tuple(_nc["seeds"]) == NEW
s_prod.update(dict(zip(NEW, _nc["s_eff"])))
J_prod = {int(R): v["info_eff_J"] for R, v in t1["realizations"].items()}

rows = {}
for R in ORIG:
    rows[R] = json.load(open(f"{HERE}/results/v3_ramp_R{R}.json"))
for R in NEW:
    rows[R] = json.load(open(f"{HERE}/results/v3_ramp_R{R}_low.json"))
out = {}
mine = np.array([rows[R]["ramp_dD"] for R in ORIG]); t3 = np.array([T3[R] for R in ORIG])
dS = np.array([rows[R]["D_stored"] for R in ORIG]); dM = np.array([rows[R]["D_mine"] for R in ORIG])
nlow = np.array([rows[R]["n_true_z_below_zr"] for R in ORIG])
se = lambda a: float(np.std(a, ddof=1) / np.sqrt(len(a)))
out["ramp_dD"] = dict(per_R=dict(zip(map(str, ORIG), mine.round(4).tolist())), mean=float(mine.mean()), se=se(mine),
                      sum=float(mine.sum()), t3_mean=float(t3.mean()), mine_minus_t3_mean=float((mine - t3).mean()),
                      mine_minus_t3_sd=float((mine - t3).std(ddof=1)), corr_with_t3=float(np.corrcoef(mine, t3)[0, 1]),
                      corr_with_nlow=float(np.corrcoef(mine, nlow)[0, 1]),
                      dM_mean=float(np.mean([rows[R]["ramp_dM"] for R in ORIG])),
                      dS_mean=float(np.mean([rows[R]["ramp_dS"] for R in ORIG])))
out["validation_D"] = dict(D_stored=dS.round(4).tolist(), D_mine=dM.round(4).tolist(),
                           mine_minus_stored_mean=float((dM - dS).mean()), mine_minus_stored_sd=float((dM - dS).std(ddof=1)),
                           D_stored_mean=float(dS.mean()), D_mine_mean=float(dM.mean()),
                           same_points_as_t3=bool(np.allclose(dS, [T3_D[R] for R in ORIG], atol=2e-3)))
out["D_after_ramp"] = dict(per_R=(dS + mine).round(4).tolist(), mean=float((dS + mine).mean()), se=se(dS + mine))
# score at the inputs along the ridge
cp = {R: rows[R]["ramp_score_at_input"] for R in rows}
cpp = {R: rows[R]["ramp_curv_at_input"] for R in rows}
sc = {}
for lab, Rs in (("original", ORIG), ("new", NEW), ("all", ORIG + NEW)):
    a = np.array([s_prod[R] for R in Rs]); c = np.array([cp[R] for R in Rs]); b = a + c
    nl = np.array([rows[R]["n_true_z_below_zr"] for R in Rs])
    sc[lab] = dict(s_prod_mean=float(a.mean()), s_prod_se=se(a), ramp_cprime_mean=float(c.mean()), ramp_cprime_se=se(c),
                   s_ramp_mean=float(b.mean()), s_ramp_se=se(b), s_ramp_sd=float(b.std(ddof=1)), s_prod_sd=float(a.std(ddof=1)),
                   n_low_mean=float(nl.mean()), corr_cprime_nlow=float(np.corrcoef(c, nl)[0, 1]),
                   corr_sprod_cprime=float(np.corrcoef(a, c)[0, 1]), ramp_curv_mean=float(np.mean([cpp[R] for R in Rs])))
out["score_at_input"] = sc
out["score_per_seed"] = {str(R): dict(s_prod=s_prod[R], ramp_cprime=cp[R], s_ramp=s_prod[R] + cp[R],
                                      ramp_curv=cpp[R], n_low=rows[R]["n_true_z_below_zr"]) for R in ORIG + NEW}
json.dump(out, open(HERE + "/results/v5_aggregate.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("ramp_dD", "validation_D", "D_after_ramp", "score_at_input")}, indent=1))
