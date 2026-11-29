#!/usr/bin/env python
"""Test 3, ingredient A (redshift law of the hosts): the realised dN/dz of each realization's complete
catalogs (TRUE redshifts, the column the host draw uses), relative to n dV_c/dz.

Hosts are drawn uniformly within a tracer (GAL with probability 0.7, AGN 0.3) and accepted with (1+z)^-1,
so the mergers' true redshift law is p(z) ~ [0.7 h_gal(z)/N_gal + 0.3 h_agn(z)/N_agn] (1+z)^-1, h = counts
per unit z. The no-catalog likelihood uses p(z) ~ dV_c/dz (1+z)^-1. This script tabulates
    R_t(z) = h_t(z) / [ (N_t / V_shells) dV_c/dz ]      (t = gal, agn; V_shells = sum_i int W_i dV_c/dz)
on bins of width 0.0025 to z = 0.70 (the mergers' posterior samples stay below z ~ 0.65 at every H0) and the
host mixture R(z) = 0.7 R_gal + 0.3 R_agn. With the ramp alone (no clustering), R = z/0.0457 below 0.0457
and 1 above. Output: results/catalog_dndz.npz and .json (per realization).

No jax; reads 1.5e8 GAL redshifts per seed (gzip, ~1 min per seed).
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("/hildafs/projects/phy230014p/magana/gws-agn/working/data")
C = 299792.458
H0, OM0 = 67.74, 0.3075
EDGES = np.round(np.arange(0.0, 0.7000001, 0.0025), 10)
ZB1 = 0.04567907205566146


def dvc_dz_fullsky(z):
    zz = np.linspace(0, z.max() * 1.0 + 1e-9, 200001)
    inv_e = 1 / np.sqrt(OM0 * (1 + zz) ** 3 + 1 - OM0)
    r = np.concatenate([[0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(zz))]) * C / H0
    rz = np.interp(z, zz, r)
    return 4 * np.pi * C / H0 * rz ** 2 / np.sqrt(OM0 * (1 + z) ** 3 + 1 - OM0)


def bin_volumes(edges, n=200):
    out = np.empty(len(edges) - 1)
    for i in range(len(edges) - 1):
        zz = np.linspace(edges[i], edges[i + 1], n + 1)
        out[i] = np.trapz(dvc_dz_fullsky(zz), zz)
    return out


def counts(path, edges, chunk=20_000_000):
    h = np.zeros(len(edges) - 1)
    with h5py.File(path, "r") as f:
        d = f["z"]
        n = d.shape[0]
        for a in range(0, n, chunk):
            z = d[a:min(a + chunk, n)]
            h += np.histogram(z, bins=edges)[0]
    return h, n


def main(seeds):
    vb = bin_volumes(EDGES)
    meta = json.loads((DATA / "seed100" / "META.json").read_text())["stages"]["catalogs"]["number_density"]
    v_shells = float(np.sum(meta["shell_volume_integrals_Mpc^3"]))
    zc = 0.5 * (EDGES[1:] + EDGES[:-1])
    ramp = np.where(zc < ZB1, zc / ZB1, 1.0)
    # bin-averaged ramp (volume-weighted) for comparison
    ramp_bin = np.empty_like(zc)
    for i in range(len(zc)):
        zz = np.linspace(EDGES[i], EDGES[i + 1], 201)
        w = dvc_dz_fullsky(zz)
        ramp_bin[i] = np.trapz(w * np.where(zz < ZB1, zz / ZB1, 1.0), zz) / np.trapz(w, zz)
    res = {"edges": EDGES, "bin_volume_Mpc3": vb, "ramp_bin": ramp_bin}
    summ = {}
    for s in seeds:
        s = int(s)
        out = {}
        for t in ("gal", "agn"):
            h, n = counts(DATA / f"seed{s}" / "catalogs" / f"catalog_{t}_complete.h5", EDGES)
            nbar = n / v_shells
            out[t] = h / (nbar * vb)
            out[t + "_counts"] = h
            out[t + "_N"] = n
            print(f"seed {s} {t}: N={n:,} realised/expected below z=0.0457: "
                  f"{h[zc < ZB1].sum() / (nbar * (vb * ramp_bin)[zc < ZB1].sum()):.4f}; "
                  f"z<0.0457 R_mean={np.sum(h[zc < ZB1]) / np.sum(nbar * vb[zc < ZB1]):.4f}", flush=True)
        mix = 0.7 * out["gal"] + 0.3 * out["agn"]
        res[f"R_{s}"] = mix
        res[f"Rgal_{s}"] = out["gal"]
        res[f"Ragn_{s}"] = out["agn"]
        res[f"Ngal_{s}"] = out["gal_N"]
        res[f"Nagn_{s}"] = out["agn_N"]
        sel = lambda lo, hi: (zc >= lo) & (zc < hi)  # noqa: E731
        summ[s] = {f"R_mix[{lo},{hi})": float(np.average(mix[sel(lo, hi)], weights=vb[sel(lo, hi)]))
                   for lo, hi in ((0, 0.0457), (0.0457, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.45))}
        summ[s]["N_gal"], summ[s]["N_agn"] = out["gal_N"], out["agn_N"]
        print(s, summ[s], flush=True)
    np.savez(HERE / "results" / "catalog_dndz.npz", **res)
    (HERE / "results" / "catalog_dndz.json").write_text(json.dumps(
        {"what": "realised host dN/dz over n dV_c/dz, volume-weighted means in z ranges (0.7 GAL + 0.3 AGN)",
         "ramp_expected": {"[0,0.0457)": 0.75, "elsewhere": 1.0}, "per_seed": summ}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or [100, 101, 102, 103, 105, 106, 107, 108, 109, 110])
