# The redshift law of the no-catalog analyses: correction tables (29 Nov 2026)

Owner-approved 29 Nov: every analysis WITHOUT a catalog gets the redshift law of the simulated hosts by reweighting its
stored results, on the CPU. Background (`../t3_ingredients/README.md`, `../verify/`): the mock catalogs' dN/dz is
n dV_c/dz W(z), W = z/z1 for z < z1 = 0.04567907205566146 (the second GLASS shell edge, META.json
`stages.catalogs.shell_edges[1]`, the same in every seed) and W = 1 above; the mergers sit in catalog objects and inherit it;
the no-catalog likelihood assumed W = 1.

## What is computed

For each no-catalog run the paper reads (40 runs, `runs_all.txt`), with that run's own production likelihood (its events,
nsamp, redraw key, `--redraw-mixture` option, injection file(s), population; `prod_driver.setup_model` on its own
`config.json`):

    c(H0) = logl(with W) - logl(production),     H0 = 50, 52, ..., 100,

logl = ln L + sum_i sigma_i^2/2 - N/(2 N_eff) (the runs' half-variance correction; each variant with its own sigma_i^2 and
N_eff), unguarded. The variant is the production program with core's `log_comoving_volume_prior` replaced, inside
`darksirens.likelihood.hierarchical`, by `log_comoving_volume_prior + ln W` while that program is traced; both programs are
compiled ahead of time, so neither can be re-traced with the other's law. W enters both terms through the one closure core uses
for posterior samples and injections alike, at z = z(d_L; H0) of each sample and each injection at the trial H0.

- Grid runs (population fixed): the point is H0 alone.
- Nested runs: the nuisance parameters at each node are the posterior-weighted mean of the stored nested points (both parts,
  each normalised) with |H0 - node| < 1 (widened by 1.5 until 20 finite points).
- Also at the odd nodes 51, ..., 99: the residual against the cubic spline of the even nodes (interpolation check).

## Files

- `nc_lib.py`: `RunEval(run)` (both programs of one run), `nuisance_at`, `stored_nested`. Imports `../tool/nocat_eval.py`
  for its CPU environment only (the tool itself is unchanged; nothing under `A16/scripts` or `A16/runs` is edited).
- `nc_tables.py RUN ...`: the table of each run and check (a) -> `results/table_<run>.json`.
- `nc_checks.py b R ...`: check (b) against the independent numpy verification (`../verify/results/v3_ramp_R*.json`) ->
  `results/check_b_R<R>.json`; `nc_checks.py c RUN ...`: check (c) -> `results/check_c_<run>.json`.
- `nc_nuisance_term.py`: from check (c), the slopes of c in the nuisance parameters at fixed H0 and what leaving them out of the
  table does to H0 and mu_G of the tested runs -> `results/nuisance_term.json`.
- `nc_assemble.py`: the ONE tracked output, `working/paper_prd/values/nocat_redshift_law.json` (z1, W, per run the nodes, c,
  the nuisance values, the three terms, check (a), the odd-node residual, check (c) where tested, the code commit and script
  hashes; the mock counts of the innermost shell).
- `logs/`: lane logs. `results/` is git-ignored.

Run: `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10
/hildafs/projects/phy230014p/magana/envs/darksirens-core-e7c3007/bin/python nc_tables.py $(cat logs/lane1.txt)` (three lanes
of 6 cores; about 8 min per run).

## How the paper uses it

`working/paper_prd/scripts/run_posteriors.py`: `redshift_law_c(run_dir)` (one function) adds the cubic spline of c to a grid's
corrected ln L (`_grid_parts`) and multiplies a nested run's sample weights by exp(c(H0 of the sample)) (`nested_weights`,
`chain_samples`); `summary(run_dir)` recomputes a no-catalog run's posterior block from them by the summaries' own method. A run
with `no_catalog` in its name and no table raises. The audit (`audit_values.py`, J14 and its own readers) does the same by its own
code.

## Results (29 Nov 2026)

40 runs: KnownNone 5 (grid), SingleNone 10, HDNone 5, ObsNone 10 (nested), HWNone 5, HWObsNone 5 (grid, the latter on the mixture
redraw). No node of any table is guarded. Mean over realizations of c(57) - c(67.74) (table, cubic spline), with its standard error:
SingleNone -1.09 +- 0.25, HDNone -1.18 +- 0.33, ObsNone -2.44 +- 0.45, KnownNone -0.99 +- 0.44, HWNone -0.01 +- 0.25 (its five f = 0 sets
hold 14-23 mergers inside z1, few), HWObsNone -1.27 +- 0.54.

- Check (a), W = 1 against the stored likelihood: largest |logl| difference 4.5e-12 over all kinds (lnL, sel_corr <= 4.5e-12, pe_var
  <= 7e-15, n_eff relative 2e-15).
- Check (b), against the independent numpy verification (`../verify/results/v3_ramp_R*.json`), single population, equal populations:
  c(ridge 57) - c(ridge 67.74) at the verification's own points, mine minus the verification's: mean -0.007, sd 0.037, largest 0.053,
  correlation 0.9987 (mine -1.112 per realization on average, the verification -1.105; at those points mine equals test 3's production
  likelihood numbers, e.g. -1.221, -2.310, -0.083 for 100, 101, 102). The table's c(57) - c(67.74): -1.091 +- 0.253.
- Check (c), 40 stored samples drawn by posterior weight, c at the sample minus the table at its H0: largest |difference| 0.45
  (SingleNone 101; sd 0.18), 0.16 (HDNone 100; sd 0.06), 2.00 (ObsNone 100; sd 0.68). The difference is almost entirely linear in mu_G
  at fixed H0 (-0.67, -0.26, -1.30 nat per Msun; residual sd after a linear fit in the four nuisances 0.05, 0.02, 0.19). That term is
  NOT in the table (the owner's specification: nuisances at their mean along H0). Reweighting with the fitted term as well moves the
  run's H0 median by -0.005, +0.003, -0.12 and its mu_G median by -0.05, -0.01, -0.25 (`nc_nuisance_term.py`,
  results/nuisance_term.json): negligible for H0 on SingleNone and HDNone, not negligible for mu_G, and for ObsNone.
- Odd nodes against the spline of the even nodes: grids <= 0.003; nested <= 0.07 (SingleNone, HDNone) and <= 0.21 (ObsNone, at
  H0 >= 87 where those posteriors have no mass); the nested jitter is the nuisance means' (the mu_G dependence above).
- Mock: galaxy catalog of seed 100, 24,986 objects with true z < z1 against 33,486.0 for a constant density calibrated on
  z1 <= z < 0.20: 0.746 (with z < 0.0457 rounded: 25,021); detected mergers inside z1, ten equal-population sets: 233 of 10,000.

## Two-dimensional tables for the nested runs (29 Nov, second request)

Check (c) showed that c depends on mu_G at fixed H0. Every NESTED run (SingleNone 10, HDNone 5, ObsNone 10) now has a table in
(H0, mu_G) (`nc_tables2d.py` -> `results/table2d_<run>.json`): at each H0 node, c at mu_G = m + d (-1, -1/2, 0, 1/2, 1), m the windowed
posterior mean (the H0 table's centre, its c reused after re-evaluating one node exactly), d = max(distance of the weighted 0.1% and
99.9% quantiles of mu_G in the window from m, 4 sigma_c), inside the prior; the other nuisances at their windowed means. Per node a
polynomial of degree 2 in x = mu_G - m (`nc_assemble.fit_degree`: the lowest degree with residual < 0.02 nat at every node of every run;
degree 1 leaves 0.036, degree 2 0.0008); the coefficients and m are cubic splines in H0, x is held to [-d, d] (linear in H0). The grid
runs keep their tables in H0 (population fixed). `values/nocat_redshift_law.json` says so (`runs.<run>.table`, `interpolation`).

Check (c) redone (`nc_check2d.py`; c at the samples is the deterministic number of the first check, the extra ObsNone run 107 computed
here): largest |difference| (rms) SingleNone 101 0.080 (0.028), HDNone 100 0.036 (0.013), ObsNone 100 0.260 (0.102), ObsNone 107 0.148
(0.070); with the H0 tables they were 0.45, 0.16, 2.00, 1.23. What remains is mostly linear in sigma_G for the observed-like runs (slope
times the 90% range of the offsets: -0.30 and -0.19 nat; everything else <= 0.07); adding that fitted term would move the run's H0
median by +0.033 and +0.014 and its mu_G median by +0.024 and +0.008.
