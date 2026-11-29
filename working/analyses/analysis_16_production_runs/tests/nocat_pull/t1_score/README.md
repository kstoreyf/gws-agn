# T1: the gradient of ln L at the true parameters, along the H0 / mu_G degeneracy

Analysis: single population, no catalog, equal populations (H0, mu_G, sigma_G, mu_chi, sigma_chi free).
Inputs: H0 67.74, mu_G 35, sigma_G 5, mu_chi 0, sigma_chi 0.1. All evaluations on CPU with the production
likelihood (`../tool/nocat_eval.py`, or `prod_driver.setup_model` with realization 100's configuration for seeds
111 to 120). Nothing under `scripts/` or `runs/` was touched.

## Answer in brief

1. At the inputs the likelihood itself tilts towards low H0. Take the gradient along the ridge (the nuisances
   following H0 at their conditional maximum, i.e. the efficient score). Over the ten realizations it is
   -0.071 +- 0.026 nat per km/s/Mpc per realization (sum -0.71 +- 0.26, -2.7 sigma; along the common ridge
   -0.76 +- 0.26, -2.9 sigma). With the measured curvature this predicts that the combined maximum lies
   10.3 km/s/Mpc below the input. The observed shift is 10.7 (57 against 67.74). The ten run medians track
   the ten gradients with correlation 0.98. The "0.035 nat per km/s/Mpc" of the brief is the mean slope over
   57.5 to 67.5; for a parabola peaked at 57 the slope at the input is twice that.
2. The pull is not a Monte Carlo artefact. Doubling the posterior samples changes the gradient by
   -0.0007 +- 0.0013 per realization. An independent posterior-sample redraw changes it by at most 0.009 (rms
   0.006). The posterior-sample Monte Carlo part of its variance is 0.3%.
3. The selection term is right. A deterministic quadrature of mu with core's own population density and the
   closed-form P_det = Phi(rho_opt - 8) gives N v.grad log mu = 38.392 (converged to 0.002). The runs'
   injection sets give 38.39 to 38.41, on average 0.0077 +- 0.0017 higher. That is a pull towards low H0 of
   0.008 per realization, about a tenth of the observed one. Whatever is off sits in the merger term.
4. Ten new realizations of the same analysis (seeds 111 to 120, with data already on disk but no runs) give
   -0.020 +- 0.025 (-0.8 sigma). Together with the first ten: -0.048 +- 0.018 per realization (-2.6 sigma).
   The two sets differ by 1.5 sigma. So the original ten's pull is at least partly a fluctuation. A merger-term
   bias of a few hundredths of a nat per km/s/Mpc per realization is neither established nor excluded.
5. No sub-sample carries the pull consistently. I split the mergers by observed SNR (7 bins) and by observed
   detector-frame chirp mass (8 bins), each bin tested against its own selection term, so every bin has zero
   mean under a correct model. No bin is significant in both sets. The highest-SNR bin (rho > 30) is negative
   in both, at -2.4 sigma combined, which is weak given 15 bins.
6. The shape of ln L along the ridge is close to a parabola. The profile was measured directly on
   realizations 100, 102 and 106. Its third derivative is positive in all three (1.1e-4, 9.2e-5 and 8.1e-5
   nat per (km/s/Mpc)^3; the curvature over the third derivative is 58 to 69 km/s/Mpc). So it falls slightly
   more slowly towards HIGH H0. After the tilt is removed, the asymmetry at +-10 km/s/Mpc is 0.02 to 0.07
   nat. The Occam term of the nested runs is flat to 0.1 nat below 75 and rises above 80. Multiplying the
   three measured profiles gives a median of 57.5. Removing only each one's tilt at the input gives 67.4.
   In a toy with zero-mean tilts, the measured shapes and the prior [50, 100], 41% of single posteriors have
   their density at H0 = 50 above half their maximum (66% above a fifth). So "7 of 10 run to the lower edge"
   is ordinary. But the product of ten has median 67.3 +- 4.3, and a median of 57 or below occurs in 0.3 to
   0.5% of trials. Shape, prior edge and per-realization nuisances do not make the pile-up; the tilt at the
   input does.

Verdict on the three candidate causes. (1) Monte Carlo error is ruled out, both for the posterior-sample sums
(16000 against 8000 samples, independent redraw) and for the injection sum (quadrature; the residual 0.008 per
realization is a tenth of the pull). (3) A property of a correct likelihood through shape, edge or nuisance
volume is ruled out as the mechanism of the 57: the pile-up follows from the tilt at the input. A statistical
fluctuation, which is "no error" of another kind, is supported in part, because the new ten realizations tilt
three times less. (2) An inconsistency is confined to the merger term, if there is one. Over twenty
realizations it is at most about -0.05 +- 0.02 nat per km/s/Mpc per realization, with no localisation in SNR
or chirp mass.

## Numbers

Ridge direction (summed curvature of the ten): v = (1, -0.0463, -0.0163, ~1e-7, ~1e-7) per km/s/Mpc in
(H0, mu_G, sigma_G, mu_chi, sigma_chi). Per realization dmu_G/dH0 ranges from -0.0445 to -0.0469. The least-curvature
eigenvector of the curvature in correlation scaling is (1, -0.048 to -0.052, -0.014 to -0.017), close to v.

| R | s_eff | sd (V) | sd (J) | merger part | selection part | run median |
|---|---|---|---|---|---|---|
| 100 | +0.024 | 0.086 | 0.110 | +38.405 | -38.381 | 70.2 |
| 101 | -0.019 | 0.084 | 0.082 | +38.364 | -38.383 | 65.6 |
| 102 | -0.098 | 0.072 | 0.060 | +38.269 | -38.367 | 58.8 |
| 103 | -0.060 | 0.080 | 0.090 | +38.347 | -38.407 | 62.3 |
| 105 | -0.110 | 0.078 | 0.092 | +38.293 | -38.403 | 58.4 |
| 106 | -0.158 | 0.078 | 0.077 | +38.231 | -38.389 | 55.8 |
| 107 | -0.000 | 0.100 | 0.091 | +38.428 | -38.429 | 68.7 |
| 108 | -0.085 | 0.088 | 0.082 | +38.277 | -38.362 | 60.5 |
| 109 | -0.068 | 0.078 | 0.091 | +38.433 | -38.501 | 60.2 |
| 110 | -0.137 | 0.075 | 0.073 | +38.216 | -38.353 | 56.8 |

Column definitions:
- s_eff is the efficient score dlnL_profile/dH0 at the inputs = S_0 - J_0r J_rr^-1 S_r, in nat per km/s/Mpc.
- V = N Cov_i(g_i) + N^2 Cov_MC(grad log mu_hat). g_i is the per-merger gradient of ln Z_i + var_i/2.
- J = -Hess(logl).
- The merger and selection parts are the two terms of s_eff. They cancel to a few hundredths of 38.4.

Ten-realization sums of the gradient per parameter (sd from V):
- H0: +0.37 +- 0.87
- mu_G: +18.7 +- 14.0
- sigma_G: +16.0 +- 17.0
- mu_chi: -198 +- 575
- sigma_chi: -648 +- 496

The z values are +0.43, +1.34, +0.94, -0.34 and -1.31. chi^2(5 dof) = 12.4 (p = 0.03), driven by the ridge
direction. At fixed nuisances the H0 gradient is consistent with zero (+0.04 per realization).

The variance along the ridge, as means over the ten:
- per-merger V_eff = 0.00674 and curvature J_eff = 0.00731, ratio 0.93;
- posterior-sample Monte Carlo part 1.8e-5;
- injection Monte Carlo sd 0.0054;
- empirical sd across realizations 0.059, against a predicted 0.082.

The gradient is accurate to better than 5e-4 along v. The step check is |S(h) - S(h/2)| <= 5e-4 in H0,
1.5e-4 in mu_G and 1.4e-3 in sigma_G, with steps h = (1, 0.05, 0.03, 5e-4, 6e-4). Richardson extrapolation is
used. The identity logl = M + Sel holds to 2e-12.

New realizations (the common v, per-merger V). Seeds 111 to 120 give s_eff = -0.003, -0.192, -0.115, -0.018,
-0.067, +0.004, +0.053, -0.019, +0.096 and +0.059. Their mean is -0.020 +- 0.025, and the predicted shift of
their combined maximum is -2.8 km/s/Mpc. The selection part is -38.39 to -38.41 in every seed.

Monte Carlo checks:
- Independent redraw (index 1) of all ten: the change in s_eff ranges from -0.009 to +0.009, and the sum
  goes from -0.711 to -0.733.
- 16000 against 8000 samples: the change in s_eff ranges from -0.007 to +0.005, mean -0.0007 +- 0.0013.
  pe_var at the inputs falls from 1.2 to 2.3 down to 0.6 to 1.4.
- Injection Monte Carlo covariance of N grad log mu_hat by the delta method (sd 0.0125, 0.25 and 0.33 in
  H0, mu_G and sigma_G). The six seed-100 sets give sd 0.006, 0.16 and 0.38.

Selection by quadrature (`quad_selection.py`, realization 100's model):
- Gradient (H0, mu_G, sigma_G): 41.426, 61.577, 11.189 at full resolution (53M nodes), and 41.428, 61.576,
  11.188 at half resolution.
- Injections (R100): 41.428 +- 0.013, 61.61 +- 0.25 and 10.87 +- 0.33.
- log mu: -2.6416 against -2.6430 from the injections. A 4 pi sky factor carried by pdraw was added
  (difference 1.4e-3, 1 MC sd).
- Along v: quadrature 38.392; the ten injection sets 38.393 to 38.410.

Splits with zero null mean (`snr_split.py`, T = sum over the bin of v.g_i - N_bin v.grad log mu_bin;
original ten, then new ten):

| rho_obs | original | new |
|---|---|---|
| [8,9) | -0.29 +- 0.13 | +0.11 +- 0.15 |
| [9,10) | -0.05 +- 0.08 | +0.02 +- 0.07 |
| [10,12) | +0.11 +- 0.07 | -0.02 +- 0.06 |
| [12,15) | -0.10 +- 0.08 | +0.04 +- 0.08 |
| [15,20) | -0.24 +- 0.09 | +0.03 +- 0.09 |
| [20,30) | +0.04 +- 0.11 | -0.08 +- 0.09 |
| >= 30 | -0.13 +- 0.09 | -0.18 +- 0.09 |
| all (quadrature selection) | -0.74 +- 0.26 | -0.20 +- 0.25 |

| Mc_obs (detector frame) | original | new |
|---|---|---|
| < 20 | -0.05 +- 0.06 | -0.04 +- 0.06 |
| 20-25 | -0.27 +- 0.10 | -0.02 +- 0.10 |
| 25-28 | +0.01 +- 0.10 | -0.20 +- 0.09 |
| 28-31 | -0.06 +- 0.08 | -0.09 +- 0.08 |
| 31-34 | -0.07 +- 0.06 | +0.00 +- 0.06 |
| 34-38 | +0.00 +- 0.05 | +0.09 +- 0.05 |
| 38-45 | -0.08 +- 0.11 | +0.07 +- 0.10 |
| >= 45 | -0.07 +- 0.11 | -0.05 +- 0.11 |

Splits on TRUE parameters (z, m1src, q, chi_eff, P(peak|m1)) and on ESS are in `results/score_summary.json`
(`split_u_i`). They do not have zero mean under a correct model: conditioning on the true redshift alone
gives bin sums of +-1 to 4 nats. So they are not tests and are not used.

Shape along the ridge (`ridge_profile.py`). The four nuisances were Newton-maximized at each H0, with a quadratic
remainder of at most 0.012 nat. The profile of realization 100, relative to the input, at H0 = 50, 55, 60, 65,
67.74, 70, 75, 80, 90 and 100:

    -1.62  -0.88  -0.37  -0.08  0  +0.02  -0.05  -0.29  -1.23  -2.70

Its slope at the input is +0.018 (FD +0.024), its curvature 0.0089 and its third derivative +1.1e-4.
Realization 106 at the same H0 values:

    +1.92  +1.59  +1.08  +0.42  0  -0.38  -1.31  -2.37  -4.83  -7.68

Its slope is -0.162 (FD -0.158), its curvature 0.0052 and its third derivative +8e-5. The likelihood rises all
the way to the lower edge, because a -2 sigma tilt on a curvature of 0.005 puts the maximum near 37.
Realization 102 at the same H0 values:

    +0.86  +0.81  +0.61  +0.26  0  -0.24  -0.87  -1.61  -3.41  -5.60

Its slope is -0.101 (FD -0.098), its curvature 0.0054 and its third derivative +9.2e-5.

The profile slopes agree with the finite-difference gradients to 0.006. The curvatures along the measured
profile (0.0089, 0.0054 and 0.0052) scatter by about 40% about the J-based ones (0.0122, 0.0036 and 0.0059),
with the same mean. Along the ridge mu_G runs from 35.78 (H0 50) through 34.94 (67.74) to 33.53 (100) for
realization 100.

Product of the three measured profiles (flat prior): median 57.5, input at P(below) = 0.95. With each tilt
removed: median 67.4.

Toy (`ridge_analyze.py`): l = (one of the three measured shapes with its own tilt removed) + s (H0 - 67.74), with
s ~ N(0, J_eff) or N(0, V_eff), and a flat prior on [50, 100]. Over 4000 sets of ten:
- single-realization median: mean 70.3;
- share of single realizations whose density at 50 is above 0.5 of the maximum: 0.41; above 0.2: 0.66;
- median of the product: 67.3 +- 4.3 (J) and 67.2 +- 4.1 (V);
- P(product median <= 57): 0.5% and 0.3%;
- P(input beyond the 99.7% level): 0.6% and 0.4%.

## Files

Scripts:
- `score_eval.py`: the 61-point stencil per realization, with the --redraw and --nsamp variants.
- `sel_capture.py`: per-injection weights and the delta-method covariance of the selection gradient, plus the
  six-set check.
- `score_analyze.py`: gradient, curvature, tests, new seeds and the Monte Carlo comparisons. Writes
  `results/score_summary.json` and `results/score_permerger.npz`.
- `new_realizations.py`: seeds 111 to 120.
- `quad_selection.py`: mu by quadrature.
- `quad_bins.py`: mu per bin of observed SNR or chirp mass.
- `snr_split.py`: writes `results/snr_split.json` and `results/mc_split.json`.
- `ridge_profile.py` and `ridge_analyze.py`: write `results/ridge_R*.npz` and `results/ridge_summary.json`.

Logs are in `logs/`.

Not done:
- Ridge profiles for only three realizations (100, 102, 106); the toy uses those shapes.
- No regenerated mergers, so the merger-term check is statistical only.
- The 0.008 offset between the injection and quadrature selection gradients was not traced. The candidates are
  the pdraw of one proposal branch or the quadrature's grid edges.
