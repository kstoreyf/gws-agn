#!/usr/bin/env python
"""Posteriors of Analysis 16's production runs, one run or several combined: the machinery of the long paper's
production results (scripts/production.py) and of the experiment's numbers (scripts/classes.py).

Until 17 Nov this code lived in the letter's scripts (results.py, now archived with the letter), from which
production.py imported it; the letter is archived and the long paper stands alone. The functions below are
that code, unchanged in what they compute (so that every production number is the same), without the letter's
map and expected values, plus three additions: `combined` (the letter's 'combined' evaluation), `kde1` (the
kernel of make_figures.kde1, copied here so that nothing imports the figure script), and `factor_summary` (the
median and 90% interval of one host class's factor of a host-class-known grid, by the run summaries' own method).

Single-run intervals are never read from a run's grid/result.json: that file holds the driver's node-based
summary; the run's summary.json (prod_summary.refined_grid_summary: Akima interpolation of ln L onto a lattice 16
times denser than the nodes) is the source of every single-run median and interval. grid/result.json is read for
two things only: the names of the free parameters and whether the fine pass was widened (which file to load).

Grids: the corrected ln L (ln L + sum sigma_i^2/2 - N/(2 N_eff), Analysis 14's correction, when the run applied
it), fine pass first, coarse pass outside it. Combinations sum the corrected ln L of the realizations on a common
mesh (cubic splines of each fine pass, linear in the coarse pass; since 26 Nov a fine pass with non-finite cells is
splined too, filled at the floor, when its mass near them is below SPLINE_GUARD = 1e-12, _spline_ready). Nested runs: the finished parts' weighted
samples, resampled systematically to equal weight; combinations multiply kernel densities of the marginals.

29 Nov 2026 (owner-approved): the redshift law of the no-catalog analyses. The mock catalogs' dN/dz is n dV_c/dz W(z), W = z/z1 below
z1 = 0.0457 (the second GLASS shell edge) and 1 above; the mergers sit in catalog objects and inherit it, while the likelihood of every
run WITHOUT a catalog assumed W = 1. Every posterior of such a run (a run name containing "no_catalog") is formed here with the
catalogs' law, by the tables c(H0) = ln L(with W) - ln L(production) of values/nocat_redshift_law.json (computed with each run's own
production likelihood on H0 = 50, 52, ..., 100, nuisance parameters of nested runs at their posterior mean along H0; analysis_16
tests/nocat_pull/correction): redshift_law_c (one function, cubic spline of the table in H0) is added to a grid's ln L in _grid_parts and
multiplies a nested run's sample weights by exp(c(H0 of the sample)) in nested_weights / chain_samples; summary() is the run's summary.json
with its posterior block recomputed from the corrected likelihood by the summaries' own method (the stored block kept as
"posterior_production"). Every reader of a run's posterior goes through these. A no-catalog run without a table raises
(NoCatalogTableMissing). uniform_law() (a context manager) gives the stored, uncorrected posteriors for the macros that quote them.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import build_values as bv  # noqa: E402

A16 = bv.AN / "analysis_16_production_runs"
RUNS = A16 / "runs"
if str(A16 / "scripts") not in sys.path:
    sys.path.insert(1, str(A16 / "scripts"))
import prod_common as P  # noqa: E402  (PRIORS, half_variance_corrected, summarize_1d: the run summaries' own statistics)

H0_IN = 67.74
REFINE = 16          # lattice points per stored grid step (prod_summary.REFINE)
# 8 Dec (notes/MACRO_REQUESTS.md R1, macros CombKernel...): the width of the Gaussian kernel of kde1, in standard deviations of a run's
# (weighted) samples, named so that the paper's macro reads it (unchanged: 0.3 since the letter's make_figures.kde1); and the widths of the
# stability test of chain_marginal_product (2 Dec: the combined H0 of key HDHost recomputed for each, MACRO_REQUESTS O)
KDE_BW_SD = 0.3
KDE_BW_TEST = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


@lru_cache(None)
def read_json(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------- the redshift law of the no-catalog runs (29 Nov 2026)
NOCAT_TABLE = HERE.parent / "values" / "nocat_redshift_law.json"
# "catalogs": every no-catalog posterior with the catalogs' redshift law (the paper's results); "uniform": the stored likelihood
# (W = 1), used only inside uniform_law() for the macros that quote the uncorrected analysis, or for a diagnostic build
# (PAPER_NOCAT_LAW=uniform, never the paper's build).
_LAW = {"mode": os.environ.get("PAPER_NOCAT_LAW", "catalogs")}
assert _LAW["mode"] in ("catalogs", "uniform"), _LAW
if _LAW["mode"] != "catalogs":
    print(f"[run_posteriors] WARNING: PAPER_NOCAT_LAW={_LAW['mode']}: the no-catalog posteriors are the stored (uncorrected) ones", flush=True)


class NoCatalogTableMissing(KeyError):
    pass


def law_mode():
    return _LAW["mode"]


@contextlib.contextmanager
def uniform_law():
    """Within the block every no-catalog posterior is the stored one (hosts uniform in comoving volume, W = 1)."""
    old = _LAW["mode"]
    _LAW["mode"] = "uniform"
    try:
        yield
    finally:
        _LAW["mode"] = old


def run_name_of(run_dir):
    """The run name (path under analysis_16's runs/) of a run directory (the full path for a directory elsewhere)."""
    p = Path(run_dir).resolve()
    try:
        return p.relative_to(RUNS.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def is_no_catalog(run_dir):
    return "no_catalog" in run_name_of(run_dir)


@lru_cache(None)
def _nocat_doc(mtime_ns):
    return json.loads(NOCAT_TABLE.read_text())


def nocat_doc():
    """values/nocat_redshift_law.json (re-read when the file changes)."""
    if not NOCAT_TABLE.exists():
        raise NoCatalogTableMissing(f"{bv.rel(NOCAT_TABLE)} does not exist")
    return _nocat_doc(NOCAT_TABLE.stat().st_mtime_ns)


@lru_cache(None)
def _c_table(name, mtime_ns):
    """The interpolant of a run's table: ("H0", spline of c) for a grid run (population fixed); ("H0,mu_G", spline of the centre m(H0),
    [splines of the coefficients a_k(H0)]) for a nested run, c(H0, mu_G) = sum_k a_k(H0) (mu_G - m(H0))^k (the table's polynomial fit in
    mu_G at each H0 node, its coefficients and centre cubic splines in H0; mu_G - m(H0) held to the table's span, linear in H0, beyond it)."""
    from scipy.interpolate import CubicSpline
    t = _nocat_doc(mtime_ns)["runs"][name]
    H = np.asarray(t["H0"], float)
    if t.get("table") == "H0,mu_G":
        f = t["mu_G_fit"]
        A = np.asarray(f["coef"], float)
        span = np.asarray(f["span"], float)
        return "H0,mu_G", CubicSpline(H, np.asarray(f["center"], float)), ([CubicSpline(H, A[:, k]) for k in range(A.shape[1])], H, span)
    assert t.get("table", "H0") == "H0", (name, t.get("table"))
    return "H0", CubicSpline(H, np.asarray(t["c"], float)), None


def redshift_law_c(run_dir):
    """THE correction of a run's posterior for the catalogs' redshift law: a function c(H0, mu_G=None) = ln L(with W) - ln L(production)
    from the run's table in values/nocat_redshift_law.json (grid runs: a cubic spline in H0; nested runs: two-dimensional in (H0, mu_G),
    _c_table; inside the table's H0 nodes only), or None for a run with a catalog (or inside uniform_law()). A run whose name contains
    "no_catalog" and has no table raises NoCatalogTableMissing; a nested run whose table is not two-dimensional raises as well."""
    if not is_no_catalog(run_dir) or _LAW["mode"] == "uniform":
        return None
    name = run_name_of(run_dir)
    doc = nocat_doc()
    if name not in doc["runs"]:
        raise NoCatalogTableMissing(f"no-catalog run {name} has no redshift-law table in {bv.rel(NOCAT_TABLE)}")
    kind, sp, coef = _c_table(name, NOCAT_TABLE.stat().st_mtime_ns)
    if not is_grid(run_dir) and kind != "H0,mu_G":
        raise NoCatalogTableMissing(f"nested no-catalog run {name}: its table is not two-dimensional (H0, mu_G)")
    lo, hi = float(sp.x[0]), float(sp.x[-1])

    def c(h, mu_G=None):
        h = np.asarray(h, float)
        if np.any((h < lo - 1e-9) | (h > hi + 1e-9)):
            raise ValueError(f"{name}: H0 outside the redshift-law table [{lo}, {hi}]")
        h = np.clip(h, lo, hi)
        if kind == "H0":
            return sp(h)
        if mu_G is None:
            raise ValueError(f"{name}: a two-dimensional table needs mu_G")
        A, Hn, span = coef
        d = np.interp(h, Hn, span)
        x = np.clip(np.asarray(mu_G, float) - sp(h), -d, d)     # constant beyond the span of the table (samples there carry no weight)
        return sum(a(h) * x ** k for k, a in enumerate(A))
    c.kind = kind
    return c


def input_of(summary, param):
    t = summary.get("truth", {})
    if param in t:
        return float(t[param])
    return H0_IN if param == "H0" else None


def half_width(block):
    return 0.5 * (block["ci90"][1] - block["ci90"][0])


# ---------------------------------------------------------------- grids of one run
def fine_name(run_dir):
    """The final fine pass of a grid run: fine_widened.h5 when the driver widened it, fine.h5 otherwise."""
    res = read_json(Path(run_dir) / "grid" / "result.json")
    return "fine_widened" if (res.get("outside_mass_check") or {}).get("widened") else "fine"


def _grid_parts(run_dir, factor=None):
    """Corrected log-likelihood of a grid run, fine pass first then coarse: [(names, axes, lnc)]."""
    import h5py
    run_dir = Path(run_dir)
    res = read_json(run_dir / "grid" / "result.json")
    cfg = read_json(run_dir / "config.json")
    names = list(res["free"])
    out = []
    for nm in (fine_name(run_dir), "coarse"):
        p = run_dir / "grid" / f"{nm}.h5"
        if not p.exists():
            continue
        with h5py.File(p, "r") as h:
            axes = [np.asarray(h[f"axis_{n}"][()], float) for n in names]
            d = {k: np.asarray(h[k][()], float) for k in h.keys() if not k.startswith("axis_")}
            n = int(h.attrs["n_events"])
        if factor:
            lnL, pv, ne = d[f"lnL_{factor}"], d[f"pe_var_{factor}"], d[f"n_eff_{factor}"]
            n = int((res.get("model_info") or {})["n_events_by_class"][factor])
        else:
            lnL, pv, ne = d["lnL"], d["pe_var"], d["n_eff"]
        lnc = np.asarray(P.half_variance_corrected(lnL, pv, ne, n) if cfg.get("half_variance_correction") else lnL, float)
        cz = redshift_law_c(run_dir)
        if cz is not None:
            # 29 Nov: the catalogs' redshift law (no-catalog runs): + c(H0) along the H0 axis (-inf cells stay -inf)
            i = names.index("H0")
            shape = [1] * lnc.ndim
            shape[i] = -1
            lnc = lnc + np.reshape(cz(axes[i]), shape)
        out.append((names, axes, lnc))
    if not out:
        raise FileNotFoundError(f"{run_dir}/grid: no fine or coarse pass on disk")
    return out


def _eval_parts(parts, pts):
    """Evaluate the corrected ln L at points (M, d): the fine pass where it covers them, the coarse elsewhere."""
    from scipy.interpolate import RegularGridInterpolator
    val = np.full(len(pts), np.nan)
    for names, axes, lnc in parts:
        ok = np.isfinite(lnc)
        fill = np.where(ok, lnc, np.min(lnc[ok]) - 200.0)
        inside = np.all([(pts[:, i] >= a[0]) & (pts[:, i] <= a[-1]) for i, a in enumerate(axes)], axis=0)
        todo = inside & np.isnan(val)
        if todo.any():
            val[todo] = RegularGridInterpolator(tuple(axes), fill)(pts[todo])
    return np.where(np.isnan(val), -np.inf, val)


def _common_axes(all_parts, n2=(401, 801), n1=4001):
    """A grid spanning the union of the fine passes, widened by 30% on each side (cut at the coarse range)."""
    names = all_parts[0][0][0]
    axes = []
    for i, nm in enumerate(names):
        lo = min(p[0][1][i][0] for p in all_parts)
        hi = max(p[0][1][i][-1] for p in all_parts)
        clo = min(p[-1][1][i][0] for p in all_parts)
        chi = max(p[-1][1][i][-1] for p in all_parts)
        w = hi - lo
        lo, hi = max(clo, lo - 0.3 * w), min(chi, hi + 0.3 * w)
        n = n1 if len(names) == 1 else (n2[0] if i == 0 else n2[1])
        axes.append(np.linspace(lo, hi, n))
    return names, axes


# 26 Nov: a fine pass with non-finite cells (the variance cap) is splined like any other, its non-finite cells filled with _eval_parts'
# floor (lowest finite value - 200), when the run's own posterior mass near them is negligible: guard = sum of exp(lnL - max) over the
# finite cells within GUARD_CELLS cells (in every axis) of a non-finite cell over the sum over all finite cells, below SPLINE_GUARD (1e-12: essentially no mass, so every pass with more keeps its linear rule);
# otherwise the pass keeps the linear interpolation of _eval_parts. One rule for marginals, combinations and joint regions.
SPLINE_GUARD = 1e-12
GUARD_CELLS = 3


def nonfinite_guard(lnc, k=GUARD_CELLS):
    """Share of the pass's posterior mass (exp(lnL - max), finite cells) within k cells in every axis of a non-finite cell (0 when none)."""
    from scipy.ndimage import maximum_filter
    lnc = np.asarray(lnc, float)
    ok = np.isfinite(lnc)
    if ok.all():
        return 0.0
    w = np.where(ok, np.exp(lnc - np.max(lnc[ok])), 0.0)
    near = maximum_filter((~ok).astype(np.uint8), size=2 * k + 1, mode="constant", cval=0).astype(bool)
    return float(w[near].sum() / w.sum())


def _spline_ready(lnc):
    """The fine pass's ln L to spline: as it is when finite; with its non-finite cells at _eval_parts' floor when nonfinite_guard is
    below SPLINE_GUARD; None (keep the linear fallback) otherwise."""
    ok = np.isfinite(lnc)
    if ok.all():
        return lnc
    if nonfinite_guard(lnc) < SPLINE_GUARD:
        return np.where(ok, lnc, np.min(lnc[ok]) - 200.0)
    return None


def _spline_parts(parts):
    """Cubic splines of the corrected ln L of a 2-D grid run's fine pass (the coarse pass stays linear); a pass with non-finite
    cells is splined only when its mass near them is negligible (_spline_ready), else None (linear)."""
    from scipy.interpolate import RectBivariateSpline
    names, axes, lnc = parts[0]
    lf = _spline_ready(lnc) if len(axes) == 2 else None
    if lf is None:
        return None
    return RectBivariateSpline(axes[0], axes[1], lf, kx=3, ky=3, s=0), axes


def grid_joint(run_dirs, n=(401, 321), pad=0.0):
    """Joint posterior of the two free parameters of one or more 2-D grid runs, their log-likelihoods
    summed (uniform priors): dict(names, x, y, P (density, normalised on the mesh), level90 (the density
    above which 90% of the mass lies), edge (largest density on the mesh border over the peak), runs).
    The mesh spans the intersection of the runs' fine passes (widened by `pad` of its width, where the
    coarse passes are used); ln L is a cubic spline of each fine pass and linear in the coarse pass (a fine pass with
    non-finite cells by the rule of _spline_ready, the same as for marginals and combinations)."""
    all_parts = [_grid_parts(Path(d)) for d in run_dirs]
    names = all_parts[0][0][0]
    lo = [max(p[0][1][i][0] for p in all_parts) for i in range(2)]
    hi = [min(p[0][1][i][-1] for p in all_parts) for i in range(2)]
    w = [hi[i] - lo[i] for i in range(2)]
    lo = [lo[i] - pad * w[i] for i in range(2)]
    hi = [hi[i] + pad * w[i] for i in range(2)]
    x, y = np.linspace(lo[0], hi[0], n[0]), np.linspace(lo[1], hi[1], n[1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], -1)
    tot = np.zeros(X.shape)
    for parts in all_parts:
        val = _eval_parts(parts, pts).reshape(X.shape)          # fine (linear) or coarse
        sp = _spline_parts(parts)
        if sp is not None:
            spl, (ax0, ax1) = sp
            inside = (X >= ax0[0]) & (X <= ax0[-1]) & (Y >= ax1[0]) & (Y <= ax1[-1])
            val = np.where(inside, spl.ev(X, Y), val)
        tot = tot + val
    Pm = np.exp(tot - np.max(tot))
    Pm /= np.trapz(np.trapz(Pm, y, axis=1), x)
    d = np.sort(Pm.ravel())[::-1]
    c = np.cumsum(d) / d.sum()
    lev = float(d[np.searchsorted(c, 0.9)])
    edge = float(max(Pm[0].max(), Pm[-1].max(), Pm[:, 0].max(), Pm[:, -1].max()) / Pm.max())
    return {"names": names, "x": x, "y": y, "P": Pm, "level90": lev, "edge": edge, "runs": [str(r) for r in run_dirs]}


def _eval_parts_spline(parts, pts):
    """As _eval_parts, but the fine pass evaluated with cubic splines of ln L (as grid_joint): linear
    interpolation leaves dips of up to (step^2/8) |d^2 lnL/dx^2| between nodes, which add up over realizations
    (0.3 nats at the 0.025 f_AGN step of the 2-D grids summed over ten realizations). A cubic spline rings where
    ln L jumps by tens of nats between two nodes (audit_values.py K2 fails for any grid of the paper with such a
    jump where the posterior has mass). A fine pass with non-finite cells is splined by the rule of _spline_ready
    (filled at the floor when its mass near them is below SPLINE_GUARD), else left linear."""
    from scipy.interpolate import CubicSpline
    val = _eval_parts(parts, pts)
    names, axes, lnc = parts[0]
    lf = _spline_ready(lnc)
    if lf is None:
        return val
    inside = np.all([(pts[:, i] >= a[0]) & (pts[:, i] <= a[-1]) for i, a in enumerate(axes)], axis=0)
    if len(axes) == 1:
        val[inside] = CubicSpline(axes[0], lf)(pts[inside, 0])
    else:
        spl, _ = _spline_parts(parts)
        val[inside] = spl.ev(pts[inside, 0], pts[inside, 1])
    return val


def grid_marginal(run_dirs, param, factor=None):
    """Posterior of `param` from one or more grid runs with their log-likelihoods summed: (x, p). ln L is a
    cubic spline of each run's fine pass and linear in its coarse pass (as grid_joint)."""
    all_parts = [_grid_parts(d, factor) for d in run_dirs]
    names, axes = _common_axes(all_parts)
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(names))
    tot = sum(_eval_parts_spline(p, mesh) for p in all_parts).reshape([len(a) for a in axes])
    w = np.exp(tot - np.max(tot[np.isfinite(tot)]))
    i = names.index(param)
    x = axes[i]
    other = tuple(j for j in range(len(names)) if j != i)
    p = w
    for j in sorted(other, reverse=True):
        p = np.trapz(p, axes[j], axis=j)
    return x, p / np.trapz(p, x)


def interior_maximum(run_dir, param="H0"):
    """The rule of \\KnownAGNNoPeak (classes.interior), for a grid run of one or two parameters: the node with the largest corrected
    ln L over the fine and the coarse pass (every parameter; for two, the joint maximum) lies at a prior edge of `param` (PRIORS) -> the
    posterior of `param` has no interior maximum in the prior range. -> {"argmax": {name: value}, "lnL", "at_edge", "edges"}."""
    lo_p, hi_p = P.PRIORS[param]
    best = (-np.inf, None)
    for names, axes, lnc in _grid_parts(run_dir):
        ok = np.isfinite(lnc)
        idx = np.unravel_index(int(np.argmax(np.where(ok, lnc, -np.inf))), lnc.shape)
        if lnc[idx] > best[0]:
            best = (float(lnc[idx]), {n: float(a[i]) for n, a, i in zip(names, axes, idx)})
    v = best[1][param]
    return {"argmax": best[1], "lnL": best[0], "at_edge": bool(abs(v - lo_p) < 1e-9 or abs(v - hi_p) < 1e-9), "edges": [float(lo_p), float(hi_p)]}


def factor_summary(run_dir, factor):
    """Median and 90% interval of H0 from one host class's factor (lnL_<factor>) of a host-class-known grid run, by
    the method of the run summaries (prod_summary.refined_grid_summary): the corrected factor (its own pe_var,
    n_eff and number of mergers) on the final fine pass, Akima-interpolated onto a lattice REFINE times denser
    than the nodes, then prod_common.summarize_1d. -> (summary dict, info)."""
    from scipy.interpolate import Akima1DInterpolator
    names, axes, lnc = _grid_parts(run_dir, factor)[0]
    assert len(names) == 1, (run_dir, names)
    a = axes[0]
    ok = np.isfinite(lnc)
    lf = np.where(ok, lnc, np.min(lnc[ok]) - 300.0)
    lat = np.linspace(a[0], a[-1], (len(a) - 1) * REFINE + 1)
    lv = Akima1DInterpolator(a, lf)(lat)
    s = P.summarize_1d(lat, lv)
    return s, {"file": f"{fine_name(run_dir)}.h5", "factor": factor, "refine": REFINE, "interpolation": "akima, ln L",
               "n_nonfinite_cells": int((~ok).sum()), "mass_at_edges": s["mass_at_edges"]}


# ---------------------------------------------------------------- nested runs
def kde1(x, lo, hi, n=2001, bw=None, w=None, bw_sd=KDE_BW_SD):
    """Gaussian kernel density of chain samples on [lo, hi], reflected at both prior edges, normalised
    on [lo, hi]; bw defaults to 0.3 of the sample standard deviation (make_figures.kde1, the same code).
    w (2 Dec): weights of the samples; the default bandwidth is then 0.3 of the weighted standard deviation. Without w
    the samples have equal weight and the result is what it was before 2 Dec, bit for bit.
    bw_sd (8 Dec): the factor of the default bandwidth, KDE_BW_SD = 0.3 (the stability test of chain_marginal_product varies it)."""
    x = np.asarray(x, float)
    g = np.linspace(lo, hi, n)
    p = np.zeros(n)
    if w is None:
        h = bw if bw is not None else bw_sd * float(np.std(x))
        for c in np.array_split(x, max(1, len(x) // 400)):
            for r in (c, 2 * lo - c, 2 * hi - c):
                p += np.exp(-0.5 * ((g[:, None] - r[None, :]) / h) ** 2).sum(axis=1)
    else:
        w = np.asarray(w, float)
        keep = w > 0
        x, w = x[keep], w[keep] / w[keep].sum()
        m = float(np.sum(w * x))
        h = bw if bw is not None else bw_sd * float(np.sqrt(np.sum(w * (x - m) ** 2)))
        for c in np.array_split(np.arange(len(x)), max(1, len(x) // 400)):
            for r in (x[c], 2 * lo - x[c], 2 * hi - x[c]):
                p += (w[c][None, :] * np.exp(-0.5 * ((g[:, None] - r[None, :]) / h) ** 2)).sum(axis=1)
    p /= np.trapz(p, g)
    return g, p, h


def nested_weights(run_dir, params):
    """Weighted samples of `params` from a nested run: (S, W), each finished part's weights normalised, the parts averaged (as
    prod_summary's merged posterior); for a no-catalog run each part's weights times exp(c(H0 of the sample)) (redshift_law_c) before
    its normalisation."""
    S, W = [], []
    cz = redshift_law_c(run_dir)
    for part in sorted(Path(run_dir).glob("nested_[0-9]")):
        rj = part / "result.json"
        if not (rj.exists() and read_json(rj).get("finished")):
            continue
        z = np.load(part / "samples.npz", allow_pickle=False)
        names = [str(x) for x in z["names"]]
        X = np.asarray(z["samples"], float)
        S.append(X[:, [names.index(p) for p in params]])
        w = np.asarray(z["weights"], float)
        if cz is not None:
            c = cz(X[:, names.index("H0")], X[:, names.index("mu_G")] if "mu_G" in names else None)
            w = w * np.exp(c - np.max(c[w > 0]))
        W.append(w / w.sum())
    if not S:
        raise FileNotFoundError(f"{run_dir}: no finished nested part")
    return np.concatenate(S), np.concatenate(W) / len(W)


def chain_samples(run_dir, params, n_equal=20000, seed=0):
    """Equal-weight samples of `params` from a nested run: each finished part's weights normalised, the
    parts averaged (as prod_summary's merged posterior), resampled systematically (deterministic); the weights of
    nested_weights (with the redshift law of a no-catalog run)."""
    S, W = nested_weights(run_dir, params)
    u = (np.arange(n_equal) + np.random.default_rng(seed).random()) / n_equal
    idx = np.minimum(np.searchsorted(np.cumsum(W), u), len(W) - 1)
    return S[idx]


def chain_marginal_product(run_dirs, param, bw_sd=KDE_BW_SD):
    """Combined posterior of `param` over realizations from nested runs: the product of each run's kernel
    density (reflected at the prior edges), uniform prior.
    2 Dec: each run's density is that of its WEIGHTED samples (nested_weights: every dead point with its posterior weight), no
    longer of 20,000 equal-weight resamples (chain_samples). A resample keeps nothing below a mass of 1/20,000, so beyond its last
    point the density fell as the kernel does (0.3 sd wide); the product of several realizations is read there when one of them
    lies far from the others. Case: key HDHost over ten realizations, whose realization 109 has its H0 median 4.7 of its own
    standard deviations below the input, where the others meet it: 1274 of its 5025 dead points lie above H0 = 67 (weight 2e-3) and
    its density at 67.8 is e^-7 of its maximum (a Gaussian of its width: e^-11). Resampled, the product gave 67.80 [67.27, 68.44];
    weighted, 67.74 [67.25, 68.38], stable for kernels from 0.1 to 0.6 sd (medians 67.71 to 67.82; recomputed 8 Dec on the widths
    KDE_BW_TEST: 67.80, 67.72, 67.75, 67.78, 67.80, 67.82, and on a 0.01 step the smallest is 67.716 at 0.17 sd); the audit's own product
    (weighted, Scott's rule) gives 67.73. A marginal away from such a tail is unchanged to the printed digits.
    bw_sd (8 Dec): the kernel width in standard deviations of each run's weighted samples (KDE_BW_SD for every result of the paper; the
    stability test, KDE_BW_TEST, varies it: build_values.build_review4, macros CombKernelHzeroMed<Lo|Hi>)."""
    lo, hi = P.PRIORS[param]
    logp = None
    for d in run_dirs:
        S, W = nested_weights(d, [param])
        x, p, _ = kde1(S[:, 0], lo, hi, n=4001, w=W, bw_sd=bw_sd)
        lp = np.log(np.maximum(p, 1e-300))
        logp = lp if logp is None else logp + lp
    p = np.exp(logp - logp.max())
    return x, p / np.trapz(p, x)


# ---------------------------------------------------------------- a run's summary as the paper reads it (29 Nov)
def _grid_posterior(run_dir):
    """The posterior block of a 1-D grid run by the run summaries' method (prod_summary.refined_grid_summary): the corrected ln L of the
    final fine pass (with the redshift law where it applies: _grid_parts), non-finite cells 300 nats below the lowest finite one, Akima
    onto a lattice REFINE times denser than the nodes (linear below five nodes), prod_common.summarize_1d."""
    from scipy.interpolate import Akima1DInterpolator, interp1d
    names, axes, lnc = _grid_parts(run_dir)[0]
    if len(names) != 1:
        raise NotImplementedError(f"{run_dir}: a {len(names)}-D grid; the no-catalog grids are 1-D")
    a = axes[0]
    ok = np.isfinite(lnc)
    lf = np.where(ok, lnc, np.min(lnc[ok]) - 300.0)
    lat = np.linspace(a[0], a[-1], (len(a) - 1) * REFINE + 1)
    lv = Akima1DInterpolator(a, lf)(lat) if len(a) >= 5 else interp1d(a, lf, kind="linear", assume_sorted=True)(lat)
    s = P.summarize_1d(lat, lv)
    return {names[0]: {"median": s["median"], "ci90": s["ci90"]}}


def _nested_posterior(run_dir, names):
    """The posterior block of a nested run from the weighted samples of nested_weights (each part normalised, the parts averaged; with
    the redshift law where it applies), prod_common.summarize_samples (the run summaries' weighted quantiles)."""
    S, W = nested_weights(run_dir, names)
    s = P.summarize_samples(S, names, weights=W)
    return {p: {"median": s[p]["median"], "ci90": s[p]["ci90"]} for p in names}


@lru_cache(None)
def _summary_corrected(run_dir, mode, mtime_sum, mtime_tab):
    run_dir = Path(run_dir)
    s = read_json(run_dir / "summary.json")
    names = list(s["free"])
    grid = is_grid(run_dir)
    post = _grid_posterior(run_dir) if grid else _nested_posterior(run_dir, names)
    with uniform_law():
        post_u = _grid_posterior(run_dir) if grid else _nested_posterior(run_dir, names)
    dev = max(abs(post_u[p][k] - s["posterior"][p][k]) if k == "median" else max(abs(a - b) for a, b in zip(post_u[p][k], s["posterior"][p][k]))
              for p in names for k in ("median", "ci90"))
    if grid and dev > 1e-9:
        raise RuntimeError(f"{run_dir}: the summaries' method recomputed without the redshift law differs from summary.json by {dev:.3g}")
    t = nocat_doc()["runs"][run_name_of(run_dir)]
    out = copy.deepcopy(s)
    out["posterior_production"] = s["posterior"]
    out["posterior"] = post
    out["redshift_law"] = {
        "law": "catalogs: W(z) = z/z1 below z1, 1 above", "z1": nocat_doc()["z1"], "table": bv.rel(NOCAT_TABLE),
        "method": ("grid: corrected ln L of the final fine pass + c(H0) (cubic spline of the table), Akima onto the 16-fold lattice, "
                   "prod_common.summarize_1d" if grid else
                   "nested: each part's weights times exp(c(H0, mu_G)) (the two-dimensional table), normalised, parts averaged; "
                   "prod_common.summarize_samples"),
        "uniform_recomputed": post_u, "uniform_recomputed_minus_stored_max_abs": float(dev),
        "table": t.get("table", "H0"), "table_git_commit": t.get("git_commit")}
    return out


def summary(run_dir):
    """The run's summary.json as the paper reads it: unchanged for a run with a catalog (and inside uniform_law()); for a no-catalog run
    its "posterior" block recomputed with the catalogs' redshift law (_grid_posterior / _nested_posterior), the stored block kept as
    "posterior_production" and a "redshift_law" record. Every reader of a run's posterior summary goes through this function."""
    run_dir = Path(run_dir)
    if run_dir.name == "summary.json":
        run_dir = run_dir.parent
    p = run_dir / "summary.json"
    if not is_no_catalog(run_dir) or _LAW["mode"] == "uniform":
        return json.loads(p.read_text())
    redshift_law_c(run_dir)                       # raises for a no-catalog run without a table
    return copy.deepcopy(_summary_corrected(str(run_dir), _LAW["mode"], p.stat().st_mtime_ns, NOCAT_TABLE.stat().st_mtime_ns))


# ---------------------------------------------------------------- one run or several
def is_grid(run_dir):
    return read_json(Path(run_dir) / "config.json")["mode"] == "grid"


def marginal(run_dirs, param, factor=None):
    if is_grid(run_dirs[0]):
        return grid_marginal(run_dirs, param, factor)
    return chain_marginal_product(run_dirs, param)


def combined(run_dirs, param, x0="truth"):
    """The posterior of `param` combined over the runs (grids: ln L summed; nested: kernel densities multiplied),
    summarised by placeholder_results.summarize_xp with the credible level of the input (the summaries' truth when
    x0 == "truth"). -> (summary, x, p, input)."""
    import placeholder_results as phr
    run_dirs = [Path(d) for d in run_dirs]
    x, p = marginal(run_dirs, param)
    if x0 == "truth":
        x0 = input_of(read_json(run_dirs[0] / "summary.json"), param)
    return phr.summarize_xp(x, p, x0), np.asarray(x), np.asarray(p), x0
