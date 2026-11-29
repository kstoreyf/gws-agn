"""Step 2: counts of detected mergers by TRUE z against my quadrature's predictions (volume law and ramp law),
on the ten analysed sets (seeds 100-110) and ten more (111-120, never used by t3); plus the generator's recorded
detected fraction per proposal against the prediction for a catalog-drawn proposal."""
import json, sys, os
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as V
S = V.Selection(32, 32)
H0, MU, SG = 67.74, 35.0, 5.0
pd, _ = S.pdet_z(H0, MU, SG)
w = S.pz * pd
mu = w.sum()
# predicted distribution of true z of detected mergers, volume and ramp law, as CDF on a fine grid
zf = np.linspace(0, 0.6, 6001)
pdf_f = np.interp(zf, S.z, pd) * np.exp(V.log_pz_unnorm(zf))
pdf_f[0] = 0
cdf_v = np.cumsum(pdf_f); cdf_v /= cdf_v[-1]
pr = pdf_f * V.ramp(zf); cdf_r = np.cumsum(pr); cdf_r /= cdf_r[-1]
edges = [0, 0.02, 0.03, V.Z_R, 0.06, 0.08, 0.1, 0.15, 0.2, 0.6]
pv = np.diff(np.interp(edges, zf, cdf_v)); prr = np.diff(np.interp(edges, zf, cdf_r))
out = {"edges": edges, "pred_volume_per1000": (1000 * pv).tolist(), "pred_ramp_per1000": (1000 * prr).tolist(), "seeds": {}}
for s in list(range(100, 104)) + list(range(105, 121)):
    fn = f"{V.ROOT}/data/seed{s}/events/events_corepop.h5"
    if not os.path.exists(fn):
        print("missing", s); continue
    with h5py.File(fn, "r") as f:
        z = f["truth/z"][:]
        meta = json.loads(f.attrs["metadata_json"]) if "metadata_json" in f.attrs else {}
    h = np.histogram(z, edges)[0]
    rl = meta.get("realised", {})
    out["seeds"][s] = {"n_below_zr": int((z < V.Z_R).sum()), "hist": h.tolist(),
                       "n_proposed": rl.get("n_proposed"), "n_detected_total": rl.get("n_detected_total"),
                       "detected_fraction": rl.get("detected_fraction"), "z_mean": float(z.mean())}
    print(s, out["seeds"][s]["n_below_zr"], h.tolist(), rl.get("detected_fraction"), rl.get("n_proposed"), flush=True)
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/results/v2_counts.json", "w"), indent=1)
print("pred vol", np.round(1000 * pv, 2)); print("pred ramp", np.round(1000 * prr, 2))
A = np.array([out["seeds"][s]["hist"] for s in out["seeds"]])
for lab, sel in (("100-110", [s for s in out["seeds"] if s <= 110]), ("111-120", [s for s in out["seeds"] if s > 110])):
    Hs = np.array([out["seeds"][s]["hist"] for s in sel]).sum(0); n = len(sel)
    print(lab, "observed per set", np.round(Hs / n, 2), "below zr total", Hs[:3].sum(), "of", n,
          "sets; volume expects", round(n * 1000 * pv[:3].sum(), 1), "ramp expects", round(n * 1000 * prr[:3].sum(), 1))
    print("   chi2 vs volume", round(float((((Hs - n * 1000 * pv) ** 2) / (n * 1000 * pv)).sum()), 1),
          "vs ramp", round(float((((Hs - n * 1000 * prr) ** 2) / (n * 1000 * prr)).sum()), 1), "bins", len(pv))
