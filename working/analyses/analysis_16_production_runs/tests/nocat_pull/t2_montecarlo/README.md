# t2_montecarlo: is the low-H0 pull of "single population, no catalog" an artefact of the Monte Carlo sums?

Answer: no. Over all ten realizations, Monte Carlo error accounts for **+0.09 ± 0.11 nat** of the observed **+5.00 nat** preference for the low point. The ± 0.11 is the 1σ uncertainty of the best estimate. In practice the pull is unchanged by Monte Carlo error. The low-H0 likelihood preference is still there with 16 times more posterior samples (128000 per merger), with independent sample streams, with eight other injection sets, and with random halves of the injections.

All numbers here were measured on the stored production model, evaluated on CPU through `../tool/nocat_eval.py` (core e7c3007, each run's own `config.json`). They are in `results/summary.json`, and the per-step outputs are in `results/`.

## The quantity

For each realization there are two points on its own degeneracy ridge (`points.json`, from `pick_points.py`). Each is the highest-logl stored nested sample, pooling both parts, inside a window: |H0 − 57| < 0.5 for the low point and |H0 − 67.74| < 0.5 for the input point. Every window held 117 to 266 samples. The low points sit at H0 = 56.5 to 57.5, with mu_G 0.4 to 0.6 higher than at the input point.

**D = ln L(low) − ln L(input point)**, where ln L is the stored logl: lnL + pe_var/2 − N/(2 n_eff). **D > 0 means the low point is preferred.** In this convention the pull the brief describes (−0.35 per realization for bin 65-70 minus bin 55-60) is a positive D.

D splits into two parts. D_pe = Σ_i [g_i(low) − g_i(input)], with g_i = ln Z_i + var_i/2. D_sel is the selection part, which takes the same value for every set of posterior samples.

The recomputed production D matches the stored values to within 5e-12 in all ten realizations. Stored D, in realization order 100, 101, 102, 103, 105, 106, 107, 108, 109, 110:

−0.655, −0.129, +1.040, +0.366, +0.656, +1.917, −0.478, +0.448, +0.490, +1.339

That is a sum of +4.996, a mean of +0.50 and an sd across realizations of 0.80. D_pe and D_sel are each about ±450 nats and cancel to about 1 nat.

## 1. Posterior samples (`run_samples.py`, `run_redraw_keys.py`)

The setup: each realization's production redraw at 128000 samples per merger (64 blocks of 2000, the production key; blocks 0 to 3 are the run's own 8000 samples). Both points were evaluated with every per-sample weight captured. Disjoint blocks give independent streams: 16 × 8000, 4 × 32000 and 1 × 128000. Six further independent keys (the driver's `--redraw-index` 1 to 6) were run at 8000 samples for R100, R106 and R110.

| R | stored D | 8000: mean ± sd (16 streams) | stream 0 − others | 32000: mean ± sd (4) | 128000 | 6 keys at 8000: mean ± sd |
|---|---|---|---|---|---|---|
| 100 | −0.655 | −0.489 ± 0.090 | −0.177 | −0.486 ± 0.059 | −0.473 | −0.492 ± 0.092 |
| 101 | −0.129 | −0.146 ± 0.048 | +0.018 | −0.144 ± 0.024 | −0.143 | |
| 102 | +1.040 | +1.165 ± 0.079 | −0.132 | +1.166 ± 0.038 | +1.166 | |
| 103 | +0.366 | +0.428 ± 0.059 | −0.066 | +0.395 ± 0.049 | +0.402 | |
| 105 | +0.656 | +0.597 ± 0.057 | +0.062 | +0.605 ± 0.018 | +0.607 | |
| 106 | +1.917 | +1.884 ± 0.038 | +0.035 | +1.884 ± 0.019 | +1.885 | +1.902 ± 0.073 |
| 107 | −0.478 | −0.508 ± 0.071 | +0.032 | −0.504 ± 0.033 | −0.504 | |
| 108 | +0.448 | +0.371 ± 0.078 | +0.083 | +0.372 ± 0.034 | +0.372 | |
| 109 | +0.490 | +0.453 ± 0.085 | +0.039 | +0.468 ± 0.053 | +0.498 | |
| 110 | +1.339 | +1.403 ± 0.045 | −0.069 | +1.407 ± 0.007 | +1.408 | +1.422 ± 0.034 |
| **sum** | **+4.996** | **+5.160** | **−0.175** | | **+5.218** | |

- **D does not move systematically with the number of samples.** The bias of D at 8000 samples is the 16-stream mean minus the 128000 value. Summed over the ten realizations it is −0.058 ± 0.025 (bootstrap over blocks); at 2000 samples it is −0.137. That sign *lowers* D, so the bias works against the pull. Per realization the bias is at most 0.045 in size (R109).
- **The sample noise of D per realization at 8000 samples** has an rms sd of 0.067, and 0.21 for the sum over ten. The independent keys give the same scatter as the disjoint blocks.
- **The production samples (stream 0)** are slightly *less* favourable to the low point than an average stream: −0.175 summed. The largest single case is R100, where stream 0 is the lowest of 16 streams, 2.2 sd below the other 15.

The figure `fig_D_vs_nsamp.pdf`/`.png` plots D(n) − D(128000) per realization and summed. The right panel's bars ignore that the stream means share samples with the 128000 value, so they overstate the uncertainty; use the bootstrap above.

## 2. Poorly sampled mergers and the support of the population (`run_samples.py`, `run_worst_mergers.py`)

**Effective sample number at 8000 samples** (the minimum of the two points):

| Realization | 100 | 101 | 102 | 103 | 105 | 106 | 107 | 108 | 109 | 110 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mergers with ESS < 5 | 2 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mergers with ESS < 20 | 4 | 3 | 4 | 6 | 2 | 2 | 3 | 2 | 6 | 1 |
| Mergers with ESS < 100 | 25 | 16 | 29 | 28 | 28 | 19 | 22 | 28 | 34 | 19 |

The worst cases are R103 #173 (ESS 2.6) and R100 #950 (ESS 4.0). R100 #950 has ESS 13 at 128000 samples and 157 at 1.02M: its weights are heavy-tailed. Even so, its D_i only moves from −0.506 (mean over 8000-sample streams) to −0.490 (all 128000 samples).

**The five lowest-ESS mergers at 1,024,000 samples each**, for R100, R106 and R110:
- Blocks 0 to 3 reproduce the production per-merger terms to 1.8e-15.
- The bias of their summed D_i is −0.016 (R100), −0.003 (R106) and −0.002 (R110) at 8000 samples, and +0.0001 to +0.0002 at 128000. So 128000 samples have converged even for these mergers.
- The sum of their D_i has a stream sd of 0.02 to 0.05 at 8000 samples.

**Share of D.** The selection term is split equally among the mergers, so each merger's net contribution is D_i + D_sel/1000. Summed over the ten realizations:

| Mergers | Count | Net D | Stream sd of their sum |
|---|---|---|---|
| ESS < 20 | 33 | −0.79 | 0.10 |
| ESS < 100 | 248 | −5.67 | 0.16 |
| Samples crossing a support edge between the points | 1163 | −10.94 | 0.17 |
| No support crossing and ESS ≥ 100 | 8751 | **+17.46** | 0.11 |

**The pull is carried by well-sampled mergers far from the edges of the support.** Poorly sampled and edge mergers pull the other way, toward the input.

**The support itself.** No posterior sample of any merger has z > 1.0 at either point, so the end of the redshift grid at z = 1.10 plays no part in these per-merger terms. Samples with zero population weight (-inf) come from two places:
- m1src ≥ 80, where the whole mixture vanishes, the Gaussian peak included. These are more numerous at the low point: 46191 against 44582 samples in R100.
- m2src < 5. These are fewer at the low point.

Per realization, 102 to 128 mergers have samples that switch between finite and -inf between the two points (5458 to 15197 samples); 40 to 59 of these mergers switch within the production 8000. The posterior weight in the power law's taper (70 < m1src < 80), summed over mergers, is 0.5 to 4.1 mergers' worth, about 20% more at the low point. The weight below m2src = 8 is 2.2 to 5.9, about 5% less at the low point.

These are real features of the model's hard edges. They do not become Monte Carlo artefacts, because the mergers involved are converged, as shown above.

## 3. Injections (`run_injections.py`, `run_injections_alt.py`)

Every detected injection's log weight was captured, and log_mu and n_eff recomputed from the captured weights match core's to 2e-15. D_sel was then evaluated with the stored definition: S = −N log mu + N(N+2)/(2 n_eff).

**The run's own set.** The two points' selection estimates are 0.997 to 0.999 correlated, so the **Monte Carlo sd of D_sel is only 0.053 to 0.113 per realization** (rms 0.082). That figure comes from the scatter of 200 random halves of the draws about the full value, and it agrees with the first-order prediction (rms 0.08). The third-order term N³ E[X³]/6 contributes −0.0003 to D, summed over ten.

**Random subsets of the draws** (200 each at f = 1/2, 1/4, 1/8, 1/16). D_sel drifts by −0.104 ± 0.018 at f = 1/2, and by −1.38 ± 0.07 at f = 1/16, summed over ten. Core's term N(N+3)/(2 n_eff) alone predicts −0.096 and −1.44, leaving residuals of −0.009 ± 0.018 and +0.055 ± 0.065. **No hidden higher-order bias of the selection estimate is detected.**

**Other injection sets**, each used alone in place of the run's own:
- Every realization: popuni (population + uniform proposal, 4e8 draws), and the peak-targeted and obslike-targeted sets (different proposal mixtures).
- Seeds 100 to 105: five more sets with the same proposal (`mc_accuracy/inj_set1..5`), each alone and pooled with the run's own (9e8 draws).

Per realization, D_sel changes by between −0.47 and +0.25 against the own set (55 comparisons in all). Each other set's Monte Carlo sd was measured from random halves (0.041 to 0.097). The χ² of the four proposals about their mean is 39.6 for 30 dof over all ten realizations, so different proposals agree within 1.15 times the Monte Carlo sd.

**The best selection estimate** is the inverse-variance mean of the pooled set (where one exists) and the other-proposal sets. Own minus best, in realization order 100, 101, 102, 103, 105, 106, 107, 108, 109, 110:

−0.000, +0.074, +0.203, +0.044, +0.099, +0.020, −0.002, −0.102, +0.045, −0.065

That is **+0.315 summed**, with an uncertainty of the best values of 0.017 to 0.042 each.

**One hint worth recording.** For the seeds whose own sets were generated on 1 Aug (100 to 105), the own set lies above the mean of the five independent same-proposal sets. Its z-scores are −0.36, +1.85, +2.25, +0.22 and +1.65 (combined z = 2.5). It also lies above all three other-proposal sets in 101, 102 and 105. The own sets of 106 to 110 (generated 17 Sep) show no such offset (own minus best summed −0.10). If this offset is real, it adds about +0.08 nat per realization on the August seeds, roughly 0.4 nat of the 5 nat sum. If it is chance, it belongs to the Monte Carlo part below.

## 4. The first-order corrections and the next order

Contributions of the corrections to D, summed over ten realizations:

| Term | Contribution to D |
|---|---|
| +σ_i²/2 per merger, production samples | +0.120 (−0.064 to +0.059 per realization) |
| Selection terms: core's N(N+3)/(2 n_eff) plus the driver's −N/(2 n_eff) | −0.096 |

Next order:

| Estimate | Value (summed over ten) | Notes |
|---|---|---|
| PE, measured directly (16 streams against 128000) | −0.058 ± 0.025 | |
| Cumulant formula (−2K3/3 + 3V²/4 − V/2)/n² | −0.015 | Mergers with ESS ≥ 50 at 128000. With all mergers it gives −0.305, almost all from R100 #950, where the expansion fails (ESS 4). The measured value for that merger is −0.016. |
| Jackknife, 4 blocks of the production 8000 | +0.105 | Noisy with heavy tails, and not consistent with the direct measurement. |
| Selection, beyond core's term | −0.009 ± 0.018 | From the random halves. |
| Selection, third cumulant | −0.0003 | |

**The next order is at most a few hundredths of a nat for the sum over ten realizations.**

## Conclusion

The Monte Carlo part of the production D is the production value minus the best estimate. The best estimate uses PE terms from 128000 samples and the best selection estimate (D_best summed over ten = +4.90). Per realization in order 100, 101, 102, 103, 105, 106, 107, 108, 109, 110:

−0.18, +0.09, +0.08, +0.01, +0.15, +0.05, +0.02, −0.03, +0.04, −0.13

**Summed: +0.09 ± 0.11 of the observed +5.00, i.e. 2% ± 2% (below 6% at 90%).** This splits into −0.22 from the production posterior samples and +0.32 from the injection sets.

- **Systematic Monte Carlo bias** (PE bias at 8000 plus selection beyond core's term): −0.07 ± 0.03 summed. It has the opposite sign to the pull.
- **Expected Monte Carlo noise** of one production D: rms 0.106 per realization and 0.33 for the sum. The realization-to-realization sd of D is 0.80, so Monte Carlo noise is about 2% of the variance across realizations.

**Cause (1), Monte Carlo error of the likelihood estimate, is ruled out as the origin of the pull.** The pull is a property of the converged likelihood: cause (2) or (3), which these tests cannot separate. One caveat follows from the same logic. An inconsistency in how p_pe or the injection proposal density is used would converge to a wrong value rather than average away, so tests that vary sample numbers cannot see it. The four injection proposals do agree to within their Monte Carlo errors.

## Files

| File | Role |
|---|---|
| `pick_points.py` → `points.json` | The two ridge points per realization |
| `run_samples.py`, `run_batch.sh` → `results/samples_r<R>_n128000.{json,npz}` | 128000-sample ladder, per-merger terms, support diagnostics. The npz holds per-block sufficient statistics, so any union of blocks can be recomputed. |
| `run_redraw_keys.py` → `results/redraw_keys.json` | Independent redraw keys |
| `run_worst_mergers.py` → `results/worst_r<R>.json` | Lowest-ESS mergers at 1.02M samples |
| `run_injections.py` → `results/injections_r<R>.json` | Captured injection weights, random subsets, other sets |
| `run_injections_alt.py` → `results/injections_alt_r<R>.json` | Monte Carlo sd of the other-proposal sets; inverse-variance combination |
| `aggregate.py` → `results/summary.json`, `logs/aggregate.log` | Every number above |
| `make_figure.py` → `fig_D_vs_nsamp.{pdf,png}` | The figure |

The scripts run on CPU with the darksirens-core venv. Nothing in `scripts/` or `runs/` was touched.
