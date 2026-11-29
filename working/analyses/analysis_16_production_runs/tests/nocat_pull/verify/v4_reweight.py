"""Step 4: does the ramp, and only the ramp, move the product of the ten H0 marginals from ~57 to the input?

Each realization's stored nested posterior (both parts, equal weight) is importance-reweighted by exp(c), with
c = ln L_ramp - ln L_prod = M + S evaluated at every stored sample:
  S_k = -N ln(1 - A(theta_k)/mu_k); mu_k from the stored blob log_mu minus the constant 1.9807 measured in step 1
        (blob vs my quadrature, sd 0.0012 over 80 points); A from my low-z quadrature, tabulated on
        (H0, mu_G, sigma_G) and interpolated.
  M_k = sum_i ln<r>_i, tabulated along H0 at the realization's ridge (nuisance dependence checked).
Then the product of the ten marginals, production and ramp-corrected, on a fine H0 grid.
"""
import json, sys, os, time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as V

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
OFFSET = json.load(open(HERE + "/results/v1_selection.json"))["offset_mean"]
K = 32000
t0 = time.time()

# ---- A(H0, mu_G, sigma_G) on z < z_r only
class LowSel(V.Selection):
    def __init__(self):
        super().__init__(32, 32)
        keep = self.z < V.Z_R
        self.z, self.pz, self.def_w = self.z[keep], self.pz[keep], self.def_w[keep]

    def A(self, H0, mu_G, sigma_G):
        pd, _ = self.pdet_z(H0, mu_G, sigma_G)
        return float(np.sum(self.pz * pd * self.def_w))

LS = LowSel()
gH = np.arange(50.0, 100.01, 2.5); gM = np.arange(30.0, 41.01, 1.0); gS = np.arange(2.0, 9.01, 1.0)
tabfile = HERE + "/results/v4_A_table.npz"
if os.path.exists(tabfile):
    Atab = np.load(tabfile)["A"]
else:
    Atab = np.array([[[LS.A(h, m, s) for s in gS] for m in gM] for h in gH])
    np.savez(tabfile, A=Atab, gH=gH, gM=gM, gS=gS)
Ainterp = RegularGridInterpolator((gH, gM, gS), np.log(Atab), bounds_error=False, fill_value=None)
print("A table", Atab.shape, "range", Atab.min(), Atab.max(), time.time() - t0, flush=True)
# check interpolation at off-grid points against direct quadrature
chk = []
for th in [(57.3, 35.55, 5.23), (67.9, 34.9, 5.4), (83.1, 34.2, 4.7), (51.2, 36.4, 6.1)]:
    chk.append((th, float(np.exp(Ainterp([th]))[0]), LS.A(*th)))
print("A interp check", chk, flush=True)

truth = np.array([67.74, 35.0, 5.0, 0.0, 0.1]); vdir = np.array([1.0, -0.0463, -0.0163, 0.0, 0.0])
hgrid = np.arange(50.0, 100.01, 1.0)
out = {"offset": OFFSET, "A_check": chk, "real": {}}
Hfine = np.linspace(50, 100, 2001)


def marginal(h, w, bw=1.5):
    """weighted Gaussian KDE with reflection at both prior edges, on Hfine."""
    d = np.zeros_like(Hfine)
    for refl in (h, 100 - (h - 100), 50 - (h - 50)):
        d += np.sum(w[None, :] * np.exp(-0.5 * ((Hfine[:, None] - refl[None, :]) / bw) ** 2), axis=1)
    return d / np.trapz(d, Hfine)


def summarize(p):
    c = np.cumsum(p); c /= c[-1]
    q = lambda a: float(np.interp(a, c, Hfine))
    return dict(median=q(0.5), lo90=q(0.05), hi90=q(0.95), cdf_at_input=float(np.interp(67.74, Hfine, c)),
                mode=float(Hfine[np.argmax(p)]))


logprod = {"prod": np.zeros_like(Hfine), "ramp": np.zeros_like(Hfine)}
for R in REAL:
    ev = V.load_events(R)
    dl_cut = V.dl_mpc(np.array([V.Z_R]), 50.0)[0]
    rng = np.random.default_rng([20261128, R, 4])
    # mergers that can have samples below z_r at H0 >= 50: draw all, keep those with any sample dL < cut
    keep_idx, blocks = [], []
    for b0 in range(0, V.N_EV, 100):
        idx = np.arange(b0, min(b0 + 100, V.N_EV))
        s = V.draw_pe(ev, idx, K, rng)
        m = (s["dL"] < dl_cut).any(axis=1)
        if m.any():
            blocks.append({k: (vv[m] if isinstance(vv, np.ndarray) else vv) for k, vv in s.items()})
            keep_idx.extend(idx[m].tolist())
    sl = {k: (np.concatenate([b[k] for b in blocks]) if k != "K" else K) for k in blocks[0]}
    Mtab = []
    for h in hgrid:
        x = truth + (h - 67.74) * vdir
        _, r = V.merger_terms(sl, x)
        Mtab.append(float(r.sum()))
    Mtab = np.array(Mtab)
    # nuisance dependence of M at fixed H0
    nd = []
    for h in (57.0, 67.74):
        x0 = truth + (h - 67.74) * vdir
        base = V.merger_terms(sl, x0)[1].sum()
        for dx in ([0, 0.5, 0, 0, 0], [0, -0.5, 0, 0, 0], [0, 0, 0.7, 0, 0], [0, 0, 0, 0.02, 0.02]):
            nd.append(float(V.merger_terms(sl, x0 + np.array(dx))[1].sum() - base))
    st = {}
    for part in (1, 2):
        d = np.load(V.RUNS.format(R=R) + f"/nested_{part}/samples.npz", allow_pickle=True)
        w = d["weights"] / d["weights"].sum() / 2
        for k, val in (("x", d["samples"]), ("w", w), ("logl", d["logl"]), ("blob", d["blob"])):
            st.setdefault(k, []).append(val)
    st = {k: np.concatenate(v) for k, v in st.items()}
    ok = (st["logl"] > -1e299) & (st["w"] > 0)
    x, w, bl = st["x"][ok], st["w"][ok], st["blob"][ok]
    mu = np.exp(bl[:, 3] - OFFSET)
    A = np.exp(Ainterp(x[:, :3]))
    S = -V.N_EV * np.log1p(-A / mu)
    M = np.interp(x[:, 0], hgrid, Mtab)
    c = M + S
    lw = np.log(w) + c
    w2 = np.exp(lw - lw.max()); w2 /= w2.sum()
    ess = 1.0 / np.sum(w2 ** 2); ess0 = 1.0 / np.sum(w ** 2 / w.sum() ** 2)
    pP = marginal(x[:, 0], w / w.sum()); pR = marginal(x[:, 0], w2)
    logprod["prod"] += np.log(pP + 1e-300); logprod["ramp"] += np.log(pR + 1e-300)
    sP, sR = summarize(pP), summarize(pR)
    wq = lambda ww, a: float(np.interp(a, np.cumsum(ww[np.argsort(x[:, 0])]) / ww.sum(), np.sort(x[:, 0])))
    out["real"][R] = dict(n_low_mergers=len(keep_idx), M_table=Mtab.tolist(), M_nuisance_dep=nd,
                          ess_prod=float(ess0), ess_ramp=float(ess), single_prod=sP, single_ramp=sR,
                          median_prod_samples=wq(w, 0.5), median_ramp_samples=wq(w2, 0.5),
                          muG_median_ramp=float(np.interp(0.5, np.cumsum(w2[np.argsort(x[:, 1])]), np.sort(x[:, 1]))),
                          c_range=[float(c.min()), float(c.max())])
    print(R, "n_low", len(keep_idx), "M(57)-M(67.74) %.3f" % (np.interp(57, hgrid, Mtab) - np.interp(67.74, hgrid, Mtab)),
          "M nuisance dep", np.round(nd, 3), "ESS %.0f -> %.0f" % (ess0, ess),
          "median %.2f -> %.2f" % (wq(w, 0.5), wq(w2, 0.5)), time.time() - t0, flush=True)

for k in logprod:
    p = np.exp(logprod[k] - logprod[k].max()); p /= np.trapz(p, Hfine)
    out[f"product_{k}"] = summarize(p)
    print("product", k, out[f"product_{k}"])
json.dump(out, open(HERE + "/results/v4_reweight.json", "w"), indent=1)
print("done", time.time() - t0)
