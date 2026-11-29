# Test 3: generation against analysis, ingredient by ingredient

Question: does an ingredient of the model differ between how the mergers, their posteriors and the injections
were generated and how the no-catalog likelihood models them, in a way that changes along the H0-mu_G
degeneracy? Analysis: single population, no catalog, equal populations, realizations 100-110 (ten).

D = logl(ridge point near H0 = 57) - logl(ridge point near H0 = 67.74). The ridge points are the stored nested
points with the largest logl within +-1 of each H0 target (results/redshift_law_R*.json, "points"). D > 0
favours the low H0.

## Result

**The generated hosts do not follow the redshift law the no-catalog likelihood assumes, and that one mismatch
accounts for the pull.** Every other ingredient agrees exactly or to well under 0.1 nat.

The hosts are drawn from the GLASS catalogs, uniformly within a tracer. GLASS's linear shell windows
(`glass.linear_windows`, 200 Mpc shells) are a partition of unity only from the second node on. The catalogs'
dN/dz therefore equals n dV_c/dz for z >= 0.0457 and ramps linearly from 0 at z = 0 to n dV_c/dz at
z = 0.0457 (the generator records this: META.json `plateau_note`). Inside the first 200 Mpc there are 25% fewer
hosts than uniform in comoving volume. The no-catalog likelihood uses p(z) ~ dV_c/dz down to z = 0. The
catalog analyses use the catalogs themselves, so they contain the ramp.

- Realised catalogs (true z, `t3_catalog_dndz.py`, mean of the ten): GAL/ramp per 0.005 bin below 0.0457 is
  0.154/0.140, 0.260/0.248, 0.472/0.466, 0.577/0.576, 0.676/0.685, 0.783/0.794, 0.897/0.904. Over
  [0, 0.0457) the GAL+AGN mixture is 0.731-0.767 of n dV_c/dz (ramp: 0.75). Above 0.0457 GAL is 1.000 +- 0.003.
- Detected mergers with true z < 0.0457: 23.3 per realization (17-35). Fresh sets drawn with the volume law
  have 29.8 +- 1.3 (13 sets); with the ramp, 21.8 +- 1.2.
- A deficit of nearby mergers is what a lower H0 fits. The free mu_G absorbs the mass-scale change, so nothing
  stops H0 from moving.

### The ramp's contribution to D, real events (`t3_redshift_law.py`)

The same events, injections and redraw are used throughout. "ramp" multiplies p(z) by min(1, z/0.0457), in
the merger terms and the selection integral alike. "realized" uses each realization's own catalog dN/dz.

| R | D production | D ramp | D realized | ramp - prod | n(z<0.0457) |
|---|---|---|---|---|---|
| 100 | -0.640 | -1.861 | -1.552 | -1.221 | 23 |
| 101 | -0.114 | -2.423 | -2.306 | -2.310 | 35 |
| 102 | +0.895 | +0.812 | +0.837 | -0.083 | 18 |
| 103 | +0.162 | -1.667 | -1.606 | -1.829 | 28 |
| 105 | +0.816 | -0.507 | -0.835 | -1.323 | 23 |
| 106 | +1.881 | +1.189 | +1.519 | -0.693 | 22 |
| 107 | -0.478 | -2.178 | -1.820 | -1.700 | 28 |
| 108 | +0.510 | -0.543 | -0.582 | -1.053 | 20 |
| 109 | +0.510 | +0.385 | +0.290 | -0.125 | 17 |
| 110 | +1.364 | +0.580 | +0.707 | -0.784 | 19 |
| mean | +0.491 | -0.621 | -0.535 | **-1.112 +- 0.228 (se)** | 23.3 |
| sum | +4.91 | -6.21 | -5.35 | -11.12 | |

- How the ramp changes the terms (mean): the merger terms sum ln Z falls by 5.29 nats more at ~57 than at
  ~67.74, because more posterior mass sits below z = 0.0457 at low H0. The selection term -N ln mu rises by
  4.17 nats more there. Net: -1.11.
- Across realizations, the ramp's contribution correlates with the number of detected mergers below 0.0457:
  r = -0.94.
- "realized" adds the clipping excess of the biased tracers in the nearest shells to the ramp (AGN, b = 2:
  +6.5% at z < 0.046, +4.1% on [0.046, 0.092), +1.4%, +1.0%, +0.4% in the next shells). It also adds the
  shell-to-shell clustering. Together these move D back by +0.09 per realization (realized - prod: -1.03 +- 0.23).
- Profile summed over the ten (each relative to its own maximum; ladder of ridge points):

  | model | 52 | 57 | 62 | 67.4 | 72 | 77 | 85 | 95 | peak (quadratic, 57-77) |
  |---|---|---|---|---|---|---|---|---|---|
  | production | -1.5 | 0 | -0.9 | -4.9 | -8.4 | -15.7 | -30.7 | -57.3 | 56.6, sd 3.6 |
  | ramp | -17.2 | -6.3 | 0 | -0.1 | -2.0 | -8.6 | -23.7 | -51.4 | 65.9, sd 2.5 |
  | realized | -15.7 | -5.6 | 0 | -0.2 | -2.0 | -8.4 | -23.8 | -52.5 | 65.7, sd 2.6 |

### Global checks: fresh mergers from the stated generative model (`t3_mock_check.py`, `t3_noiseless.py`)

Fixed points: P57 = (57, 35.6, 5.2, 0, 0.1) and P67 = the inputs. Each fresh set has 1000 detected mergers:
the generator's draw_source_population, observe_v3, detect_v3 and posterior_samples_v3 at 8000 samples, with
the production post-processing and realization 100's model and injections. D is the mean over sets
(sd, number of sets).

| data | production model | ramp model | paired prod - ramp |
|---|---|---|---|
| real events (ten realizations) | +0.504 (0.78, 10) | -0.631 (1.47, 10) | +1.14 +- 0.27 |
| fresh, volume law (what the model assumes) | -1.166 (0.94, 13) | -3.575 (1.38, 13) | +2.41 +- 0.21 |
| fresh, ramp law (what the catalogs realise) | -0.014 (1.15, 13) | -0.981 (1.37, 13) | +0.97 +- 0.23 |

- With the production model, the real events sit 4.6 sd above what a correctly specified analysis gives
  (+0.50 +- 0.25 against -1.17 +- 0.26). Ramp-law mergers reproduce them (-0.01 +- 0.32).
- With the ramp model, the real events (-0.63 +- 0.47) agree with the correctly specified cases
  (-1.17 +- 0.26 and -0.98 +- 0.38).
- Replacing core's injection estimate by the exact quadrature changes these means by at most 0.06.
- Noiseless check: 40 sets of 1000, with delta-function posteriors at the true (m1det, q, d_L, chi) and the
  same likelihood and injections.
  - Volume law: D = -1.93 (median -1.92).
  - Ramp law: median -0.96. On the same mergers, production minus ramp is +1.11 +- 0.15.
  - Two ramp-law sets hold mergers whose source mass reaches the m_max = 80 taper at P57 (D = -26.7, -10.2).
    In one, a merger has m1src = 77.1 at the input and 80.0 at P57, which costs 25.4 nats; the other set has two
    such mergers (-4.4, -3.5). The medians are quoted for that reason.
  - So the pull is present without any measurement noise and absent when the hosts follow dV_c/dz. It is not
    a single-event (posterior-sample) effect.

### Known population (`t3_known_population.py`)

The ramp costs a similar ~1 nat between 56 and 68, but this likelihood is much steeper in H0. The five-run
combined H0 moves from 68.31 [65.62, 71.03] to 68.79 [66.19, 71.42], i.e. +0.48. Per realization:
72.06 -> 72.24, 65.90 -> 68.01, 63.96 -> 63.36, 69.35 -> 70.32, 70.49 -> 70.35. The core variant reproduces
the stored grids to 3.6e-12. So the ramp is consistent with the known-population runs recovering the input.

## Ingredient by ingredient

| ingredient | generation | analysis | agree? | contribution to D (per realization) |
|---|---|---|---|---|
| host redshift law | GLASS catalog dN/dz (ramp below z = 0.0457; clipping excess and clustering at the 1-4% level for AGN) x (1+z)^-1 acceptance | dV_c/dz x (1+z)^(gamma-1), gamma = 0 | **no** | **-1.11 +- 0.23 (ramp); -1.03 +- 0.23 (realised catalogs)**, i.e. the production D is high by that much |
| Jacobian (m1src, q, z) -> (m1det, q, d_L) | injections' pdraw: (1+z) dd_L/dz (np.gradient on 20000 nodes); events transformed exactly | (1+z) dd_L/dz, analytic (core weights.py) | yes | independent fine flat-LCDM table for z(d_L), dV_c/dz, dd_L/dz: -0.0003 (largest abs 0.0025) |
| PE prior divided out | flat in (ln Mc_det, ln q, rho, chi), so p_pe = rho/(d_L m1det q) in (m1det, q, d_L, chi) (V3c: numerical Jacobian to 6e-10) | p_pe column, renormalised per merger; chi_eff_in_p_pe = True, so no extra spin prior | yes | 0 (exact by construction) |
| redshift grid end z = 1.1 | hosts end at z = 1.0016 (ramp from 0.923) | support d_L <= d_L(1.1; H0) | effectively | R100: weight share of injections at z > 0.923 is <= 1.4e-7 even at H0 = 95 (1-3 detected injections beyond the grid at H0 >= 84). ramp_both (upper ramp too) = ramp_low to 1e-4. No PE sample beyond (max 0.652, V8) |
| grid lower end, resolution | - | zgrid from 0 (z^2 law below 7.4e-4); 500-node distance table, 1000-node ln dV_c/dz | yes | the fine-table row above (<= 0.003) |
| mass law, limits, tapers, q law, m2 cut | legacy samplers (exact rejection), peak-lane q moved onto core's pairing (5, 3) by coupled rejection; m1 <= 5 and abs(chi) > 1 dropped | core powerlaw+peak: PL [5, 80] Planck tapers 3/10, Gaussian on [1, 200], q^beta S(q m1; 5, 3) for both components | yes | core = closed form to 1.1e-7 (data/corepop/results/density_identity.json); no event has true m2 < 5 (min 5.72); no one-sided m2 cut left. Since the population is the model family, only the input point matters |
| spin | TN(0, 0.1) on [-1, 1]; PE flat in chi on [-1, 1] | TN on [-1, 1] | yes | detection independent of spin on both sides; spin parameters equal at both ridge points; about 0 |
| detection | observe_v3 / detect_v3: rho_obs = rho_opt + N(0,1) >= 8, rho_opt = 6.27836 (Mc_det/30)^(5/6) (1000/d_L), same code for events and injections | injections | yes | exact quadrature of mu (Phi(rho_opt - 8), core's density with exact normalisations, GL rules converged to 3e-14) against the injection estimate: **+0.049 +- 0.024** (-0.07 to +0.20; injection Monte Carlo). ln mu_inj - ln mu_quad = 2.5294 (spread 1.3e-4 over R100's eight points) = ln 4pi - 0.0016 |
| injection proposal density | 0.65 population + 0.10 uniform + 0.25 AGN-targeted; mass factor = legacy _mass_spin_pdf with trapezoid norms (PL 4.8e-6, peak pairing at (1, 0.01) up to 1e-4) | pdraw as stored | to 1e-4 | stored pdraw reproduced from first principles to 1.5e-11; stored/exact: ln mean -4.3e-6, sd 7.5e-5; contribution 3e-6 (R100), 3e-5 (R106) |

## Reading of the three candidates

- **(2) is supported, with a specific ingredient: the hosts' redshift law at z < 0.0457 (the GLASS ramp).** It
  is not a Jacobian, PE-prior, grid, mass-limit, spin or detection inconsistency.
- **(1) is not needed.** Two measurements rule it out as the cause:
  - The exact selection integral agrees with the injection estimate along the ridge to 0.05 nat.
  - The noiseless check shows the pull without any posterior samples.

  Higher-order PE terms are test 2's subject and are not measured here.
- **(3) is ruled out as the explanation.** A correctly specified analysis on fresh mergers gives
  D(P57, P67) = -1.17 +- 0.26, against +0.50 +- 0.25 for the real events. With the catalogs' law the real
  events fall in line, and the summed profile peaks at ~66 instead of ~57.

What follows, not done here: every no-catalog analysis of mergers drawn from these catalogs carries the same
term. That includes the host-dependent and observed-like sets, whose low no-catalog H0 the brief lists; they
are not evaluated here. The catalog analyses do not carry it. A fix belongs in the mock (hosts uniform in
comoving volume down to z = 0, e.g. a first window starting below z = 0, or host acceptance divided by the
ramp) or in the no-catalog redshift prior.

## Files

- `t3lib.py`: re-assembled likelihood with swappable redshift law and cosmology tables; per-injection
  weights. It reproduces the production logl exactly (difference 0.0 at all 80 points; production vs stored
  <= 3.6e-12).
- `t3_redshift_law.py`: production, ramp, fine-table variants at eight ridge points per realization
  (results/redshift_law_R*.json).
- `t3_catalog_dndz.py`: realised catalog dN/dz (results/catalog_dndz.{npz,json}).
- `t3_realized_law.py`: the realised catalog law (results/realized_law_R*.json).
- `t3_selection_quadrature.py`: exact mu (results/selection_quadrature.json).
- `t3_pdraw.py`: injection proposal density (results/pdraw_R100.json, pdraw_R106.json).
- `t3_mock_check.py`: fresh noisy sets and the real events at fixed points (results/mock_*.json,
  real_fixed_points.json).
- `t3_noiseless.py`: delta-function posteriors (results/noiseless.json).
- `t3_known_population.py`: results/known_population.json.
- `t3_summarize.py`: results/summary.json; summed profiles in results/summed_profiles.json.

Run with `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10
/hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python <script>`. All on CPU, 6 cores per
process, about 1.2 h of wall time in all.
