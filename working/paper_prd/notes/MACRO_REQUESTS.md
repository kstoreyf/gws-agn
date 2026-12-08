# Macro requests of the complete draft (`main.tex` of 17 Nov 2026)

This file replaces the request list of the first draft (kept in git history, commit 36d1997; every
macro it asked for is now in `values/results_macros.tex`). It lists what the new `main.tex` uses
beyond the key scheme of `notes/PAPER_SKELETON.md` Sec. 6.

How the paper builds: `main.tex` inputs `values/results_macros.tex` and then `values/fallback_macros.tex`.
Both are written by `scripts/build_values.py` on every run; the fallback file gives a red default of two dots only to
a macro that `main.tex` uses and the chain does not define (none at the last run: every macro requested below exists).

## A. Requested: 22 macros that are not in `values/results_macros.tex`

### A1. Numbers of realizations (7). Print words for values below 13 ("ten", "five", "three").

| macro | what it is | used in |
|---|---|---|
| `\NrealKnown` | realizations combined for population known, complete catalogs (keys `KnownBoth`, `KnownGal`, `KnownNone`) | Sec. IV A, Sec. V, Table III |
| `\NrealFlux` | realizations combined for the flux-limited catalogs with densities known (`Flux...`) | Table III |
| `\NrealFree` | realizations combined with the number densities inferred (`Free...`) | Table III |
| `\NrealSingle` | realizations combined for the single-population analysis of equal-population events (`SingleBoth`, `SingleNone`) | Table III |
| `\NrealHD` | realizations combined for host-dependent events, peak-dominated spectrum. The text uses ONE number for `HDSingle`, `HDHost` and `HDNone`, because the abstract and Sec. IV D compare the two analyses on the same mergers; if the three combinations use different counts, say so and I split the macro | abstract, Sec. IV D, Table III |
| `\NrealObs` | the same for the observed-like spectrum (`ObsSingle`, `ObsHost`, `ObsNone`) | Sec. IV E, Table III |
| `\NrealCtrl` | realizations combined for the sets with no AGN-hosted mergers and with one in ten (`CtrlZero`, `CtrlTenth`) | Sec. V |

### A2. Design values of the simulation (9)

| macro | what it is | used in |
|---|---|---|
| `\ObsPeakFrac` | fraction of mergers in the Gaussian peak of the observed-like spectrum (the value fitted to the third catalog; check it in the source before it turns black) | abstract, Sec. III C, Sec. IV E, Table II |
| `\ObsMuG`, `\ObsSigmaG` | location and width of the Gaussian peak of the observed-like spectrum [Msun] | Table II |
| `\ObsAlpha` | power-law index of the observed-like spectrum, printed without sign (the table writes the minus) | Table II |
| `\ObsMmin`, `\ObsMmax` | mass range of the observed-like spectrum [Msun] | Table II |
| `\MockfAGNTenth` | input f_AGN of the set with one merger in ten hosted by an AGN (0.10; the figure prints "input 0.10") | Fig. 9 caption |
| `\MockNAGNCompleteEighteen` | number of AGN of the m < 18 catalog of realization A below `\MockzCompleteEighteen` (about 4500) | Sec. III D |
| `\MocknAGNPrecEighteen` | precision in percent to which that count gives n_AGN (Poisson, 100/sqrt(N)) | Sec. III D |

### A3. Settings and tests (6)

| macro | what it is | used in |
|---|---|---|
| `\ProdNsamp` | posterior samples per merger in the analyses of the paper (8000 in the approved plan). `\MockNsamp` (2000) is no longer used in the text | Sec. V, Appendix A |
| `\MCNsampLo`, `\MCNsampMid`, `\MCNsampHi` | the three sample counts of Analysis 14 (2000, 8000, 32000), which belong to `\MC...TwoK`, `...EightK`, `...ThirtyTwoK` | Appendix A |
| `\SkyResShiftHzero` | change of the H0 median of `KnownBoth`, realization A, when the sky pixels are half as wide [km/s/Mpc] | Sec. V |
| `\SkyResShiftfAGN` | the same for f_AGN | Sec. V |

## B. Macros of the key scheme whose use needs a word

- `\WidthRatioAGNGal` stands in one sentence beside `\AGNhostedHzeroWid` and `\GalhostedHzeroWid`
  (Sec. IV A). A reader will divide the two, so the ratio should be that of the two printed widths
  (now 6.5 / 1.6 against 4.7).
- `\HDLB`, `\ObsLB` are read as realization A; `\HDHostLBComb`, `\ObsHostLBComb` as the sum over the
  combined realizations. Table III prints the combined values, like Fig. 8.
- Table III prints the `...Comb` values of `KnownNone`, `KnownGal`, `KnownBoth`, `FluxEighteen`,
  `FreeEighteen`, `SingleNone`, `SingleBoth`, `HDNone`, `HDSingle`, `HDHost`, `ObsNone`, `ObsSingle`,
  `ObsHost`. Table IV prints realization A (`Flux<limit>`, `Free<limit>` with `LognAGNUL` and
  `LognAGNPriorUL`).
- Table I prints one prior range per parameter from `\Prior...Lo/Hi`. These are still the ranges of
  the exploratory runs (mass peak [31, 39], offset [-4, 10], spin offset up to 0.30); the production
  ranges of `runs.txt` (mass peak [20, 50], offset [-10, 10]) should replace them in the same
  macros. `\PriorHDHzeroLo/Hi`, `\PriorDmuChiHiSix`, `\PriorSpinDmuChiLo/Hi` are no longer used.
- The correlation of H0 and f_AGN in Sec. IV A is the existing `\JointRhoComb`; an alias
  `\KnownBothCorrHzerofAGN` would fit the scheme.

## C. Existing macros outside the key scheme that the text uses

Analysis 15 (black): `\NormZmax`, `\NormZmaxProd`, `\NormFAGNComplete`, `\NormFAGNEighteenProd`,
`\NormDeltafTwoCompleteProd`, `\NormDeltafTwoCompleteFive`, `\NormDeltafTwoCompleteFivePred`,
`\NormDeltafTwoEighteenProd`, `\NormDeltafTwoEighteenProdPred`, `\NormDeltaHzeroTwoEighteenProd`, and
the exploratory `\NormDeltaHzeroTwoTwentyOneFive`.
Analysis 14 (red until its summary exists): `\MCMixedHzeroSd<N>`, `\MCMixedfSd<N>`,
`\MCMixedLnLVar<N>` for `TwoK`, `EightK`, `ThirtyTwoK`; `\MCMixedfMedTwoK`,
`\MCMixedfMedThirtyTwoK`; `\MCMixedInjHzeroSd`, `\MCMixedInjfSd`; `\MCAGNHzeroSdEightK`,
`\MCAGNLnLVarEightK`.
Others: `\JointRhoComb`, `\PureGalHostsPerVol`, `\PureAGNHostsPerVol`, `\MassScaleShareKnown`,
`\MassScaleShareSingle`, `\CorrHzeroMuGNone`, `\CorrHzeroMuGBoth`, `\HDBiasHzero`, `\ObsBiasHzero`,
the `\Mock...` and `\Prior...` design values.

## D. Numbers typed by hand in the text, on purpose

None is a result or a design value of this work.

- Published values with their citation: the H0 of the fifth catalog with its 90% interval and
  236 sources; 0.21 and 0.41 to 0.61 (95% limits on f_AGN) with the luminosity 10^44.5 erg/s;
  13 of 28 counterparts and H0 = 70.5 +3.4 -2.9 (68%) of Kumar and Torres-Orjuela; 35 Msun,
  5-10% and 11-27% of Bom and Palmese; the density 10^-4.75 Mpc^-3 of the association studies;
  the redshift error 0.01 of Pouw et al.; "their Eq. (16)" of Mastrogiovanni et al.
- The credible level of the paper's convention, 90%, and 68% and 95% where a cited paper uses them.
- "|delta| < 3 degrees" in the caption of Fig. 1 (the label drawn in the figure); zero for the
  offsets held fixed in Table I and for the input of the set without AGN-hosted mergers.
- Words for numbers: "a hundred times" (ratio of the two input number densities), "seven mergers in
  ten", "one in ten", "a factor of two", "half of the detected mergers" (the percentage is
  `\MockEventCompEighteen`).

## E. Consistency pass of 17 Nov 2026 (first production results)

### E1. Requested: 1 macro that is not in `values/results_macros.tex`

| macro | what it is | used in |
|---|---|---|
| `\NrealKnownAGNEdge` | number of the `\NrealKnownAlone` realizations of key `KnownAGN` (equal populations, population known, AGN catalog alone) whose H0 posterior has no interior maximum and rises to the upper prior edge, printed as a word. Now four: realizations 100, 101, 103 and 105 have medians of 99.7 to 99.9 with all of the grid-edge mass at H0 = 100; realization 102 has an interior maximum, 76.8 [75.5, 78.1], which excludes the input. Fallback `\ph{four}` in `values/fallback_macros.tex` | Sec. IV A |

If the text is to say what the fifth realization does, it also needs that realization's median and interval
(a macro such as `\KnownAGNHzeroInterior`); the text does not quote it now.

### E2. Existing macros that the text now uses

- Realization counts split by key: `\NrealKnownAlone` (Table III, Sec. IV A), `\NrealHDSingle` and `\NrealHDNone`
  (abstract, Sec. IV D, Table III, caption of Fig. 6). `\NrealHD` is now the host-dependent analysis alone.
- Half-widths of realization A beside each bias of a combined posterior: `\HDSingleHzeroHalfWid`,
  `\ObsSingleHzeroHalfWid` (abstract, Sec. IV D, Sec. IV E), `\HDNoneHzeroHalfWid`, `\HDSinglefAGNHalfWid` (Sec. IV D).
- `\KnownBothCorrHzerofAGNComb` replaces the exploratory `\JointRhoComb` in Sec. IV A (item B, last point).
- Full widths `\KnownNoneHzeroWid`, `\KnownGalHzeroWid`, `\KnownBothHzeroWid` and the median `\KnownAGNHzeroMed`
  against `\PriorHzeroHi` in Sec. IV A.
- Share of the detected mergers in the peak: `\ObsDetPeakShare`, `\ObsHDDetPeakShare`, `\MockDetPeakShare`,
  `\MockHDDetPeakShare` (abstract, Sec. III C, Sec. IV E, caption of Fig. 7, Sec. VI). The sections on mergers with
  host-dependent populations quote the `HD` values (0.45 against 0.97); Sec. III C gives both.
- `\MCAGNHzeroSdThirtyTwoK`, `\MCAGNLnLVarThirtyTwoK` and `\MCNsampHi` in Sec. V and Appendix A: the sets with every merger hosted by an AGN
  are analyzed with 32000 posterior samples per merger (run names `_s32000_inj6`).

## F. The letter's experiment taken into the long paper (17 Nov 2026, evening)

### F1. Requested: 11 macros that are not in `values/results_macros.tex`

All eleven now exist in `values/results_macros.tex` (written by `scripts/build_values.py`; the ten limits in h^3 Mpc^-3 are
red placeholders until the free-density runs finish, `\ShareSumThirty` is black). `main.tex` has no `\providecommand`
block of its own: after `values/results_macros.tex` it inputs `values/fallback_macros.tex`, which `scripts/build_values.py`
writes on every run from `main.tex` and which gives a red default only to a macro the text uses and the chain does not
define (none at the last run).

| macro | what it is | used in |
|---|---|---|
| `\Free<limit>LognAGNULh`, limit = `TwentyOne`, `Twenty`, `Nineteen`, `Eighteen` (4) | 90% upper limit on log10 of the AGN number density in h^3 Mpc^-3, the unit the analysis samples, number densities inferred, realization A. The existing `\Free<limit>LognAGNUL` are in Mpc^-3 (converted per sample with its own H0) and are no longer used in the text | Table IV, Sec. IV C |
| `\Free<limit>LognAGNPriorULh`, the same four limits (4) | the limit the priors allow once the rate per host is measured, in h^3 Mpc^-3, beside the macro above. The existing `...PriorUL` are in Mpc^-3 and are no longer used | Table IV, Sec. IV C |
| `\FreeEighteenLognGalULh`, `\FreeEighteenLognGalPriorULh` (2) | the same two quantities for the galaxy number density at m < 18, in h^3 Mpc^-3 | Sec. IV C |
| `\ShareSumThirty` | sum, in percent, of the shares of the information on H0 of the two host classes with the host class known at input f_AGN = 0.3: `\ShareAGNThirty` plus the galaxy share computed the same way (`values.json`, `ShareAGNThirty.extra.galaxy_share_percent`); 107 today. It is the size of the caveat on `\ShareAGNThirty` | Sec. IV B |

The text now quotes the inputs of the number densities in the same unit, `\MockLognGalh` and `\MockLognAGNh`
(Table I, Sec. III A, Sec. IV C, caption of Table IV). `\MockLognGal` and `\MockLognAGN` are no longer used in the
text; the design densities `\MocknGal` and `\MocknAGN` stay in Mpc^-3 (Sec. III A, Table II).
Panel (a) of `fig4_densities` has its axis, its prior box (Table I) and its input marker in h^3 Mpc^-3, like the text.

### F2. Superseded

- `\NrealKnownAGNEdge` (Sec. E1) is replaced in the text by the generated `\KnownAGNNoPeak`; the text also quotes the
  realization with an interior maximum, `\KnownAGNPeakOneHzero` and `\KnownAGNPeakOneHzeroCL`. The sentence reads
  "as in four of the five realizations. In the fifth ...": it is worded for exactly one realization with an interior
  maximum and must be re-read if `\KnownAGNNoPeak` changes.
- `\WidthRatioAGNGal`, `\GalhostedHzeroWid` (Sec. B) are no longer used: Sec. IV B quotes the means over five
  realizations of the half-widths (`\HWKnownHundred`, `\HWKnownZero`, `\HWNone`) and no ratio. `\AGNhostedHzeroWid`
  stays in Sec. V.

### F3. Existing macros that the text now uses

- The experiment (claim `classes`): `\HWUnknown<F>` and `\HWKnown<F>` for the five fractions, with `Min` and `Max` at
  `Zero` and `Ten` (unknown) and at `Ten` (known); `\HWNone`; `\HWKnownAGNTen`, `\HWKnownAGNThirty`; `\ShareAGNTen`,
  `\ShareAGNThirty`; `\CostUnknownTen`, `Thirty`, `Fifty`; `\HWPopsThirty`, `\HWKnownPopsThirty` (each with `Min`,
  `Max`), `\CostPopsThirty`, `\CostPopsTwiceThirty`; `\HWHost`; `\HWObsNone`, `\HWObsUnknown<F>` and `\HWObsKnownThirty`,
  `\HWObsPopsThirty`, `\HWObsKnownPopsThirty` (each with `Min`, `Max`; `\HWObsPopsThirty` turned real during this pass and
  moved from an expected sentence to the opening of Sec. IV F), `\HWObsHost`; `\ProbAGNEqual`, `\ProbGalEqual`, `\ProbAGNPos`,
  `\ProbGalPos`, `\ProbAGNPops`, `\ProbGalPops`, `\ProbAGNPopsTwice`, `\ProbGalPopsTwice`; `\NrealClasses`.
- Others: `\PureGalHostsPerVolAGNEvents`, `\PureAGNHostsPerVolGalEvents` (the crossed counts of candidate hosts,
  Sec. IV B); `\MockfAGNRealised` beside `\MockHDfDet` (Sec. IV E); `\ObsDetzMedian` beside `\MockzMedian` (Sec. IV F).
- Fractions of mergers hosted by AGN other than `\MockfAGN` and `\MockfAGNTenth` are written in words (none, one in
  ten, three in ten, half, all), like "seven mergers in ten" in Sec. D; `\fagn=0` and `\fagn=1` appear as the limits of
  the likelihood.

## G. Sec. IV E on three steps (23 Nov 2026)

Why. On the mergers with host-dependent populations the single-population analysis with its mass and spin
parameters inferred is NOT biased in H0 (five realizations: 67.6, 66.7, 68.9, 70.5, 67.6; host-dependent on the same
mergers 67.5, 66.8, 68.5, 70.6). The bias the section was written for belongs to the analysis that takes the
population as known and holds the galaxy class's mass and spin distribution for both host classes (the analysis of
Sec. IV A applied to these mergers): stored grids give H0 70.9, 86.9, 71.1, 73.2, 69.9, and the upper prior edge in
all five realizations at twice the offsets. Secs. IV E, IV F, IV G, the abstract and the Conclusions are rewritten on
three steps: (1) population assumed, (2) single population inferred, (3) host-dependent populations inferred.
Reader-facing name of step 1: "population assumed" (legend, table row); never "fixed", never "held" in a legend.

### G1. New keys (same conventions as the existing keys: `<Key><Quantity>`, `Comb`, `CL`, `HalfWid`, `Med/Lo/Hi`)

| Key | Runs (pattern, `{R}` = realization) | Realizations | State |
|---|---|---|---|
| `HDAssumed` | `two_tracers_one_population/both_catalogs/complete/peak_f0p30_s1/realization_{R}` (grid) | 100, 101, 102, 103, 105 | exist |
| `HDAssumedTwice` | `.../two_tracers_one_population/both_catalogs/complete/peak_f0p30_s2/realization_{R}` (grid) | same five | exist |
| `HDPops` | `two_tracers_two_populations/both_catalogs/complete/peak_f0p30_s1/realization_{R}` (grid; the two populations at their inputs) | same five | exist |
| `HDSingleTwice` | `single_population/both_catalogs/complete/peak_f0p30_s2/realization_{R}` (nested, six parameters; stage E3) | same five | running (first on 23 Nov) |
| `ObsAssumed` | `two_tracers_one_population/both_catalogs/complete/obslike_f0p30_s1/realization_{R}` (grid) | same five | exist |
| `ObsPops` | `two_tracers_two_populations/both_catalogs/complete/obslike_f0p30_s1/realization_{R}` (grid) | same five | exist |

These are experiment runs (stages E1 to E3), the same runs that `classes.py` already reads for `Pos`, `Pops`,
`PosTwice`; the keys above add the posteriors of H0 and f_AGN of those runs.

Macros wanted:

- `HDAssumed`: `\HDAssumedHzero` (realization A, median and 90% interval), `\HDAssumedHzeroHalfWid`,
  `\HDAssumedHzeroComb`, `\HDAssumedHzeroCL`, `\HDAssumedBiasHzero` (combined median minus the input, as
  `\HDBiasHzero` is defined now), `\HDAssumedfAGNComb`, `\HDAssumedfAGNCL`, `\NrealHDAssumed`,
  `\HDAssumedNoPeak` (number of realizations, in words, whose posterior of H0 has no interior maximum by the rule
  already used for `\KnownAGNNoPeak`; say in the report which realizations and what realization 101, 86.9
  [71.5, 97.4] with f_AGN 0.07, is by that rule). If the level of the input is 100% to the printed precision, say
  what the macro prints.
- `HDAssumedTwice`: `\HDAssumedTwiceNoPeak` (count in words, as above; expected five), `\HDAssumedTwiceHzeroMed`
  (realization A's median, to be quoted against `\PriorHzeroHi`), `\HDAssumedTwicefAGNUL` (realization A, 90% upper
  limit). No interval and no combined posterior for this key (posteriors at the prior edge).
- `HDPops`: `\HDPopsHzeroComb`, `\HDPopsHzeroCL`, `\HDPopsfAGNComb`, `\HDPopsfAGNCL`.
- `HDSingleTwice`: `\HDSingleTwiceHzero` (realization A), `\HDSingleTwiceHzeroComb`, `\HDSingleTwiceHzeroCL`,
  `\HDSingleTwiceBiasHzero`, `\HDSingleTwiceMuG`, `\HDSingleTwiceMuChi` (realization A), `\HDSingleTwicefAGNComb`,
  `\NrealHDSingleTwice`. Red until the runs exist; placeholder values: H0 combined 68.6 (+0.9, -0.9), level 80%,
  bias +0.9, realization A 68.4 (+1.9, -1.9), mu_G 38.3 (+0.6, -0.6), mu_chi 0.08 (+0.01, -0.01), f_AGN 0.41
  (+0.04, -0.04).
- `ObsAssumed`: `\ObsAssumedHzero`, `\ObsAssumedHzeroComb`, `\ObsAssumedHzeroCL`, `\ObsAssumedBiasHzero`,
  `\ObsAssumedfAGNComb`, `\ObsAssumedNoPeak`, `\NrealObsAssumed`. `ObsPops`: `\ObsPopsHzeroComb`, `\ObsPopsHzeroCL`.
- Shift of the assumed-population analysis against the analysis of the SAME mergers with the two populations at
  their inputs (posterior median of H0, `HDAssumed` minus `HDPops`, per realization): `\HDAssumedShiftHzero` (median
  over the realizations, signed), `\HDAssumedShiftHzeroMin`, `\HDAssumedShiftHzeroMax`; the same for the
  observed-like family, `\ObsAssumedShiftHzero`, `Min`, `Max`. By hand: 3.72, 20.2, 2.65, 3.20, 2.19 (median 3.2)
  and 1.31, 0.67, 1.07, 1.42, 1.11 (median 1.1).

### G2. Additions to existing keys

- Bayes factor of host-dependent against single population per realization: `\HDLBMin`, `\HDLBMax` (log10, over
  the realizations common to `HDHost` and `HDSingle`; by hand 3.9 and 8.4 on four), and the same for the
  observed-like family, `\ObsLBMin`, `\ObsLBMax` (red).
- Half-width of H0 of the single-population analysis on the realizations of `\HWHost`: `\HWHDSingle`, `Min`, `Max`
  (by hand 1.93, 1.95, 1.88, 1.98, 1.75), and the factor in the number of mergers between the two,
  `\CostSingleHost`, `Min`, `Max`, defined as `\CostPopsThirty` is (per realization, then the summary used there).
  Same for the observed-like family: `\HWObsSingle`, `\CostObsSingleHost` (red).
- `\MockHDfDetMean`: mean over the realizations of `HDSingle` of the AGN share of the detected mergers (`planted.
  truth_f_agn` of the summaries; `\MockHDfDet` is realization A's), and `\ObsHDfDetMean`.
- `\HDHostMaxAbsCorrHzero`: realization A, the largest absolute correlation coefficient of H0 with the other seven
  parameters of the host-dependent analysis (by hand 0.10).
- `\HDSinglefAGNCL` exists: check that it is the level of the INPUT fraction `\MockfAGN` in the combined posterior.

### G3. Figures

- `fig6_host_dependent` and `fig7_observed_like` (one function, `fig_host`): panels (a) and (c) gain a third curve,
  the assumed-population analysis combined over its realizations (`HDAssumed`, `ObsAssumed`), dotted; legend entries
  exactly "population assumed", "single population", "host-dependent populations". Posterior densities stay
  normalized with units on the y axis; if the dotted curve of panel (a) falls outside the present x range, widen the
  range, do not crop the curve.
- `fig8_summary`: one new row "Population assumed, both catalogs" at the top of the block "Populations that depend
  on the host" (`HDAssumed`) and of the block "A mass spectrum like the observed one" (`ObsAssumed`), H0 and f_AGN.
- `figures/CAPTION_FACTS.md`: the facts of the new curves and rows (line styles, counts of realizations).

### G4. Not wanted any more (leave defined; the text stops using them)

`\HDBiasHzero`, `\ObsBiasHzero` as "the bias of the single population" (the text will quote `\HDSingleHzeroComb`
with its level).

## H. The observed-like family on the mixture redraw (23 Nov 2026, 23:30 UTC)

Replaces the request of the same afternoon (realization 106 at 32,000 samples per merger; its nine macros
`\ObsAssumedMCHzero<Comb|CL>`, `\ObsPopsMCHzero<Comb|CL>`, `\ObsAssumedMCShiftHzero[Min|Max]`, `\ObsMCOneHzero[Prod]`, the map
block `obslike_mc` and audit J7 are removed; `main.tex` used none). Every analysis of the observed-like spectrum is recomputed with the
defensive mixture redraw of the posterior samples (analysis_16 `--redraw-mixture support`, stage E2M: E2's grids again, run names
`<E2 name>_mix`; stage 5 under its own names). Keys `ObsAssumed`, `ObsPops` (with their subsets, shifts, bias and `NoPeak`) and the
observed-like `\HWObs...` macros read the E2M runs; `ObsSingle`, `ObsHost`, `ObsNone` keep their names. Until the E2M runs exist each is
red and prints the value it had from the E2 grids (`values/obslike_e2_frozen.json`); audit J8 checks the option in every run they read.
No new macro.

## I. Coverage counts (25 Nov 2026)

How many realizations of a key have their OWN 90% interval around the input: for key K and parameter q, the number of
K's realizations (`values/production_map.json`) whose run's `summary.json` `posterior.<q>.ci90` (the interval the key's
per-realization macros print) contains the input (the summaries' `truth.<q>`), printed as a word like `\NrealHDSingle`.
Built by `scripts/build_values.py` (`build_coverage`), checked by audit J9 (own reading of the map and the summaries).
One state per macro, its key's: black when the key is a production result; red otherwise, printing 9N/10 rounded down.

| macro | key, parameter, input | realizations |
|---|---|---|
| `\KnownBothHzeroInside`, `\KnownBothfAGNInside` | `KnownBoth`, H0 (67.74) and f_AGN (0.30) | twenty |
| `\HDPopsHzeroInside` | `HDPops`, H0 | five |
| `\HDSingleHzeroInside` | `HDSingle`, H0 | ten |
| `\HDSingleTwiceHzeroInside` | `HDSingleTwice`, H0 | five |
| `\HDHostHzeroInside`, `\HDHostfAGNInside` | `HDHost`, H0 and f_AGN | five |
| `\ObsPopsHzeroInside` | `ObsPops`, H0 | fifteen |
| `\SingleBothHzeroInside` | `SingleBoth`, H0 (waits for its runs: red, "nine") | ten |

`\HDSingleHzeroOutsideLo`, `\HDSingleHzeroOutsideHi`: the lowest and the highest H0 median among the realizations of
`HDSingle` whose interval does not contain the input, with that realization's own 90% interval, printed as `\HDSingleHzero`
prints realization A. Not defined when no realization lies outside (none of `main.tex`'s text may then use them).

## J. Stage 5 on ten realizations; HDHost, HDPops, HDAssumed on ten later (25 Nov 2026)

Analysis 16's run lists (25 Nov, approved by the owner) carry stage 5's single-population classes on 106-110, stage V8's
eight-parameter run on 106-110 and the experiment's grids of `peak_f0p30_s1` on 106-110 (`make_runlist.STAGE5_LATER`,
`V8_LATER`, `EXPERIMENT_EXTRA`). Done now: `ObsSingle` and `ObsNone` combine ten realizations (100, 101, 102, 103, 105,
106-110), `ObsHost` five. New: **`\NrealObsSingle`**, **`\NrealObsNone`** (ten); `\NrealObs` stays five and counts `ObsHost`
alone. On the realizations common to `ObsSingle` and `ObsHost` (100, 101, 102, 103, 105): `\ObsLB`, `\ObsHostLB`,
`\ObsHostLBComb`, `\ObsLBMin`, `\ObsLBMax` (ObsHost's realizations, the reference run of each), `\HWObsSingle[Min|Max]`
(classes `realizations_of` HWObsHost), `\CostObsSingleHost[Min|Max]`, `\ObsHDfDetMean`, and the subsets
`\NrealObsFirst`/`Later`, `\ObsPops<First|Later>...`, `\ObsAssumed<First|Later>...`, `\ObsAssumedFirstShiftHzero` (First =
the realizations carrying all three keys of stage 5). The red placeholders of `ObsSingle` and `ObsNone` keep the combination
invented for five (`placeholder_results.PLACEHOLDER_N`, audit H3). `HDHost`, `HDPops`, `HDAssumed` keep their five realizations
until their further runs exist.

The edit that extends them to ten, once every summary of groups A (`host_dependent_populations/both_catalogs/complete/
host_dependent/realization_1{06..10}_unif_then_rslice`) and C (`two_tracers_{one_population,two_populations}/both_catalogs/
complete/peak_f0p30_s1/realization_1{06..10}`) exists (each key stays real only if all ten summaries exist; do the two keys of C
together, and HDHost on its own once A is done):

- `HDHost` (group A). `scripts/build_values.py`, `STAGE_V_KEY_RUNS["HDHost"]`: `"realizations": (100, 101, 102, 103, 105)` ->
  `"realizations": (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)`. `scripts/audit_values.py`: `def _own_hd_stage_v(idx=None,
  reals=(100, 101, 102, 103, 105))` -> `reals=(100, 101, 102, 103, 105, 106, 107, 108, 109, 110)` and `_HD_V8_LATER = (106, 107,
  108, 109, 110)` -> `_HD_V8_LATER = ()`. Then `production.py --write-map` and the refresh. Follow: `\NrealHD` (ten), `HWHost`,
  `\HWHDSingle`, `\CostSingleHost`, `\HDLB...`, `\HDHostLBComb`, `\HDHostHzeroInside`, `\HDHostfAGNInside`, Fig. 6, the open square
  of fig_classes (a); main.tex line 702's comment ("five each").
- `HDPops`, `HDAssumed` (group C). `scripts/build_values.py`: `KEY_REALIZATIONS_HELD = {"HDPops": (100, 101, 102, 103, 105),
  "HDAssumed": (100, 101, 102, 103, 105)}` -> `KEY_REALIZATIONS_HELD = {}`; `scripts/audit_values.py`: `_OWN_KEY_REALIZATIONS_HELD
  = {...}` -> `_OWN_KEY_REALIZATIONS_HELD = {}`. `\NrealHDAssumed` then counts unequal keys (HDAssumedTwice keeps five) and
  `build_requests` stops at its assertion, so split it: in `build_values.build_requests`, `nreal("NrealHDAssumed", ["HDAssumed",
  "HDAssumedTwice", "HDPops"], ...)` -> `nreal("NrealHDAssumed", ["HDAssumed", "HDPops"], ...)` plus `nreal("NrealHDAssumedTwice",
  ["HDAssumedTwice"], "realizations combined, population assumed, host-dependent mergers with twice the offsets, peak-dominated
  spectrum (key HDAssumedTwice; RUNLIST_experiment.yaml stage E1)")`; in `audit_values.audit_requests`, `want["NrealHDAssumed"] =
  {n_exp("two_tracers_one_population", "peak_f0p30_s1"), n_exp("two_tracers_two_populations", "peak_f0p30_s1")}`,
  `want["NrealHDAssumedTwice"] = n_exp("two_tracers_one_population", "peak_f0p30_s2")`, and in its N_comb list
  `("NrealHDAssumed", ["HDAssumed", "HDAssumedTwice", "HDPops"])` -> `("NrealHDAssumed", ["HDAssumed", "HDPops"]),
  ("NrealHDAssumedTwice", ["HDAssumedTwice"])`. Then `production.py --write-map` and the refresh. Follow: `\HDAssumed...Comb`,
  `CL`, `\HDAssumedBiasHzero`, `\HDAssumedShiftHzero[Min|Max]` (ten paired shifts), `\HDAssumedNoPeak`, `\HDPops...Comb`, `CL`,
  `\HDPopsHzeroInside`. Unchanged: the experiment's means of classes.py on this set (`\HWPopsThirty`, `\ProbAGNPos`, ...) stay on the
  experiment's five (the run list's header realizations). main.tex: lines 1068-1069 ("in any of the `\NrealHDAssumed`
  realizations" for `\HDAssumedTwiceNoPeak`) then need `\NrealHDAssumedTwice`.

Done 25 Nov, later (group C's ten summaries exist): the edit above for `HDPops` and `HDAssumed`, `production.py --write-map`, the refresh.
`HDHost` keeps its five (group A has not run). New: **`\NrealHDAssumedTwice`** (five). `\NrealHDAssumed` counts `HDAssumed` and `HDPops`
(ten).

26 Nov (approved by the owner): Analysis 16's `RUNLIST.yaml` also carries stage 5's eight-parameter runs on 106-110 (group D:
`host_dependent_populations/both_catalogs/complete/host_dependent_obslike/realization_1{06..10}_unif_then_rslice`,
`make_runlist.STAGE5_EIGHT_LATER`, lane rank 10.5), which match `ObsHost`'s pattern. Held now, no macro changed: `scripts/build_values.py`
`KEY_REALIZATIONS_HELD = {"ObsHost": (100, 101, 102, 103, 105)}`, read by `production.build_map` and (since 26 Nov) by
`placeholder_results._runlist_realizations` and `classes.map_block`; `scripts/audit_values.py` `_OWN_KEY_REALIZATIONS_HELD` the same,
applied by own code in I0 (`\NrealObs`), J4 (the map's `ObsHost` and `HWObsHost`), J6 (stage 5's realizations) and K0 (`HWObsHost`'s record).

The edit that extends it to ten, once every summary of group D exists (with the five read now; the key stays real only if all ten exist):

- `ObsHost` (group D). `scripts/build_values.py`: `KEY_REALIZATIONS_HELD = {"ObsHost": (100, 101, 102, 103, 105)}` ->
  `KEY_REALIZATIONS_HELD = {}`. `scripts/audit_values.py`: `_OWN_KEY_REALIZATIONS_HELD = {"ObsHost": (100, 101, 102, 103, 105)}` ->
  `_OWN_KEY_REALIZATIONS_HELD = {}` (I0, J4, J6 then count every stage-5 run of the pattern, and K0 takes its generic branch). Nothing
  else in the code: `placeholder_results` and `classes` pass every key through `build_values.held_realizations`, which returns all
  realizations of a key not listed. Then `production.py --write-map` and the refresh. Follow: `\NrealObs` (ten); every
  `\ObsHost<Q>Comb`, `Comb<Med|Lo|Hi|Wid>`, `CL` (eight quantities); `\ObsHostLBComb`, `\ObsLBMin`, `\ObsLBMax` (realization A's `\ObsLB`
  = `\ObsHostLB` unchanged); `\HWObsHost[Min|Max]`; `\HWObsSingle[Min|Max]` (classes `realizations_of` HWObsHost);
  `\CostObsSingleHost[Min|Max]`; `\ObsHDfDetMean` (the realizations common to `ObsSingle` and `ObsHost`); the subsets, First = the
  realizations of `ObsPops`/`ObsAssumed` carrying all three keys of stage 5: `\NrealObsFirst` (ten), `\NrealObsLater` (five),
  `\ObsPops<First|Later>Hzero<Comb|CL>`, `\ObsAssumed<First|Later>Hzero<Comb|CL>`, `\ObsAssumedFirstShiftHzero`; Fig. 7 (`ObsHost`'s
  curves and panel (b)), Fig. 8's row "host-dependent populations, both catalogs" of the observed-like block, the open square of
  fig_classes (b). main.tex: line 702's comment ("five each"). If the edit is made before all ten summaries exist, the red placeholder
  keeps the combination invented for five: add `"ObsHost": 5` to `placeholder_results.PLACEHOLDER_N` (audit H3), as for `ObsSingle` and
  `ObsNone` on 25 Nov.

## K. The redraw scatter of a host-dependent realization (25 Nov 2026)

Why. On CPU, realization 109 of `peak_f0p30_s1` with both populations at their inputs moves its H0 median by +1.06 and +0.75 (about one
posterior standard deviation) when the posterior samples of all mergers are drawn anew (analysis_16 `tests/results/hd_scatter_t2redraw_r109.json`),
against `\MCMixedHzeroSdEightK` = 0.28 for an equal-population realization (Appendix A). Runs: analysis_16 stage X (`make_runlist.X_HD_REDRAW`),
key `HDPops`'s grid `two_tracers_two_populations/both_catalogs/complete/peak_f0p30_s1/realization_{R}` with `--redraw-index 1-4` at 8000
samples (`..._rd<i>`) and `--nsamp 32000 --redraw-index 0, 1` (`..._s32000_rd<i>`), for R = 100 (realization A) and 109. Definitions as
Analysis 14's `\MCMixed...` (`aggregate_mc_accuracy.stats_block`): the spread is the standard deviation (ddof 1) over the draws of the
posterior median (`summary.json`); `...SdRel` that spread over the mean 68% half-width of H0 of the same draws.

| macro | quantity | red value |
|---|---|---|
| `\MCHDHzeroSdEightK`, `\MCHDLowHzeroSdEightK` | sd of the H0 median over the five draws at 8000 samples (redraw 0, the production grid, and 1-4) | 0.50 |
| `\MCHDHzeroSdThirtyTwoK`, `\MCHDLowHzeroSdThirtyTwoK` | the same over the two draws at 32,000 samples (redraws 0, 1) | 0.30 |
| `\MCHDfSdEightK`, `\MCHDLowfSdEightK` | sd of the f_AGN median over the five draws at 8000 samples | 0.010 |
| `\MCHDHzeroSdRelEightK`, `\MCHDLowHzeroSdRelEightK` | the first over the mean 68% half-width of H0 of the five | 0.50 |
| `\MCHDNdraws` | draws at 8000 samples, the production grid counted (a word) | five |
| `\MCHDLowHzeroMean` | mean of the five H0 medians of realization 109 (decimals of `\HDPopsHzeroComb`) | 64.6 |

One state per realization (prefix `MCHD` = 100, `MCHDLow` = 109): black when its seven runs are in the run lists with the right arguments
and every summary exists; red otherwise. Built by `scripts/build_values.py` (`build_hd_redraw`), checked by audit J10 (own parser of both run
lists, configs and summaries read directly, own PCHIP 68% half-width).

## L. Requests of the REVIEW_3 text pass (26 Nov 2026)

`main.tex` after the text pass on `REVIEW_3.md` (decisions: `REVISION_DECISIONS.md` item 14). The macros of item 14k are used by the
names given there and are not repeated here, except where a choice had to be made (L3). Conventions as before: `<Key><Quantity>`,
90% equal-tailed intervals, a mean over realizations printed as the mean with `...Min` and `...Max` beside it, two significant figures
for half-widths, words for counts below 13 unless the name ends in `Num`.

### L1. Requested: 11 macros that are not in `values/results_macros.tex` and not in item 14k

| macro | exact definition | sentence that uses it |
|---|---|---|
| `\HWHDPops`, `\HWHDPopsMin`, `\HWHDPopsMax` | mean, smallest and largest over the realizations of `\HWHost` (key HDHost: five now, ten later) of the 90% half-width of H0 of one realization, populations known (key HDPops's grid, `two_tracers_two_populations/.../peak_f0p30_s1/realization_{R}`), peak-dominated spectrum. The counterpart of `\HWHDSingle`, which is already "on the realizations of HWHost". Item 14b gives 1.64 [1.44, 1.86] on the five. `\HWPopsThirty` is not used here because it stays on the experiment's five when HDHost goes to ten. | Sec. IV E, precision paragraph: "The 90% half-width of $H_0$ is \HWHost{} [\HWHostMin, \HWHostMax] ... against \HWHDPops{} [\HWHDPopsMin, \HWHDPopsMax] with the populations known and \HWHDSingle{} [...] for the single population, all on the same mergers." |
| `\HWObsPops` | the same for the observed-like spectrum: mean over the realizations of `\HWObsHost` (key ObsHost) of the 90% half-width of H0 of one realization, populations known (key ObsPops's grid). Counterpart of `\HWObsSingle`. Red until ObsHost is real, like `\HWObsHost`. | Sec. IV F: "In one realization the 90% half-width of the host-dependent analysis is $\HWObsHost$ ... against \HWObsPops{} with the populations known [Fig. 3(b)] and \HWObsSingle{} for the single population, on the same realizations." |
| `\KnownBothHzeroCombHalfWid` | half of the 90% width of `\KnownBothHzeroComb` (half of `\KnownBothHzeroCombWid`, unrounded), two significant figures; same form as the `...CombHalfWid` of item 14k. Item 14e gives 0.4. | Sec. V, pixel paragraph: "The first is \SkyResAllShiftPctHalfWid% of the 90% half-width of one realization; the half-width of the \NrealKnown{} combined is \KnownBothHzeroCombHalfWid." |
| `\SkyResQuarterShiftHzeroMin`, `\SkyResQuarterShiftHzeroMax` | smallest and largest over the five reduced-variance realizations (those of `\SkyResMCMeanShiftHzero`) of the change of the H0 median at a quarter of the production pixel size (nside 128 minus nside 32), signed; the range of `\SkyResQuarterShiftHzeroMean` (item 14k). Item 14a quotes a standard error (0.26); the paper's convention is the range. | Sec. V: "at a quarter of the pixel size ... the same realizations give \SkyResQuarterShiftHzeroMean{} [\SkyResQuarterShiftHzeroMin, \SkyResQuarterShiftHzeroMax]." |
| `\MCMixedfMedCorrTwoK`, `\MCMixedfMedCorrThirtyTwoK` | mean over redraws of the posterior median of f_AGN at 2000 and at 32000 posterior samples per merger with the term sigma_i^2/2 of Eq. (A2) included; same set, redraws and settings as `\MCMixedfMedTwoK` and `\MCMixedfMedThirtyTwoK`, which the text quotes as the medians WITHOUT the term (please confirm that reading of the two existing macros: their comments do not say which estimator they used). Review item S15. | Appendix A: "Without the term $\sigma_i^2/2$ the median of $f_{\rm AGN}$ is \MCMixedfMedTwoK{} at \MCNsampLo{} samples and \MCMixedfMedThirtyTwoK{} at \MCNsampHi, ...; with the term it is \MCMixedfMedCorrTwoK{} and \MCMixedfMedCorrThirtyTwoK." |
| `\MockfAGNHalf` | input f_AGN of the sets with half of the mergers hosted by AGN, printed 0.50 (design value; counterpart of `\MockfAGNTenth`). | Table II, new bottom block (input f_AGN of the sets of each population and spectrum): "Equal populations & 0, \MockfAGNTenth, \MockfAGN, \MockfAGNHalf, 1 & 0, \MockfAGN, 1" and the two rows below it. |
| `\MockzInjMax` | largest redshift, at the input H0 = 67.74, of a detected injection of the reference realization's production injection set (two decimals). `analyses/analysis_15_host_normalisation/README.md` gives 0.9975 for the set it used (0.9526 at H0 = 64, 1.0716 at H0 = 74). | Appendix A, catalog term (review S19): "The normalization of Eq. (4) runs to $z_{\rm max}=\NormZmaxProd$: the catalogs end at $z=\MockzCat$, and the most distant detected injection lies at $z=\MockzInjMax$ for the input $H_0$." |

### L2. Existing macros whose definition or format should change (names kept; the text uses them now)

- `\HDSingleHzeroOutsideLo`, `\HDSingleHzeroOutsideHi`: the text now says "the lowest gives ... and the highest ..." of the realizations of
  key HDSingle (Sec. IV E; the coverage counts are gone). Their comments define them as the lowest and highest median among the realizations
  whose own 90% interval excludes the input. The values are the same today (realizations 109 and 107 are the lowest and the highest of all
  ten; I read the ten summaries). Please define them as the realization with the lowest and with the highest H0 median, without the condition.
- `\KnownNoneHzeroHalfWid` prints 6 (one significant figure) beside `\MassScaleShareKnown` = 3.1, which is computed from unrounded values;
  the printed 6 and 1.9 give 3.2 (REVIEW_3 mismatch 13). Printing the half-width to two significant figures (as `...HalfWidMean`) removes it.
- Not used any more by `main.tex` (leave defined; list made by comparing the control words of the text before and after the pass):
  the coverage counts `\KnownBothHzeroInside`, `\KnownBothfAGNInside`, `\HDPopsHzeroInside`, `\HDSingleHzeroInside`,
  `\HDHostHzeroInside`, `\HDHostfAGNInside`; `\MCHDHzeroSdRelEightK` (a ratio to a 68% half-width); `\SkyResAllSdShiftHzero`,
  `\SkyResAllSdShiftfAGN`, `\SkyResMCNsets`; the macros of the former Table IV that the text does not quote (`\FluxTwentyOneHzero`,
  `\FluxTwentyOnefAGN`, `\FluxTwentyOneRateRatio`, `\FluxTwentyHzero`, `\FluxTwentyRateRatio`, `\FluxNineteenHzero`, `\FluxNineteenfAGN`,
  `\FluxNineteenRateRatio`, `\FreeTwentyOneHzero`, `\FreeTwentyOneRateRatio`, `\FreeTwentyHzero`, `\FreeTwentyRateRatio`,
  `\FreeTwentyLognGalULh`, `\FreeTwentyLognGalPriorULh`, `\FreeNineteenHzero`, `\FreeNineteenRateRatio`, `\FreeNineteenLognGalULh`,
  `\FreeNineteenLognGalPriorULh`, `\FreeEighteenfAGN`); the halved density at m < 20 and m < 18 and realization A's own doubling shift
  at m < 18 (`\FluxTwentyHalffAGN`, `\FluxTwentyHalfDeltafAGN`, `\FluxTwentyHalfDeltafAGNPred`, `\FluxTwentyHalfDeltafAGNMean/Min/Max`,
  `\FluxEighteenHalfDeltafAGN`, `\FluxEighteenHalfDeltafAGNPred`, `\FluxEighteenHalfDeltaHzeroMean/Min/Max`,
  `\FluxEighteenDoubleDeltafAGN`; Fig. 4(b) still draws the halved densities); `\HWKnownAGNTen`; the single-realization no-catalog
  values `\HDNoneHzero` and `\ObsNoneHzero` (the text quotes `\HDNoneHzeroLo`, `\HDNoneHzeroHi` and the combined results); the word
  `\NrealFlux` (Table III takes `\NrealFluxNum`).

### L3. Item 14k macros: how the text uses them

- `\NrealHDCommon` (word): caption of Fig. 7. `\NrealHDCommonNum` is not used.
- Of the `Common` keys the text uses only `\HDHostCommonHzeroCombHalfWid`, `\HDSingleCommonHzeroCombHalfWid` and
  `\HDPopsCommonHzeroCombHalfWid` (Sec. IV E, precision paragraph). `\HD<Host|Single|Pops|Assumed>CommonHzeroComb` and their `CL` are the
  curves of Fig. 7 and are not quoted.
- Table III: `\<Key>HzeroHalfWidMean` for the keys KnownBoth, KnownGal, KnownNone, FluxEighteen, FreeEighteen, SingleBoth, SingleNone,
  HDAssumed, HDSingle, HDHost, ObsAssumed, ObsSingle, ObsHost, ObsNone (HDNone has a dash), and the numerals `\NrealKnownNum`,
  `\NrealKnownAloneNum`, `\NrealFluxNum`, `\NrealFreeNum`, `\NrealSingleNum`, `\NrealHDAssumedNum`, `\NrealHDSingleNum`, `\NrealHDNum`,
  `\NrealHDNoneNum`, `\NrealObsAssumedNum`, `\NrealObsSingleNum`, `\NrealObsNum`, `\NrealObsNoneNum`.
- `\ObsAssumedfDetMean`, `\ObsAssumedfDetMin`, `\ObsAssumedfDetMax`: Sec. IV F (twice the mean).
- Pixel sizes: the mean rise at half the pixel size on the five reduced-variance realizations is printed by the existing
  `\SkyResMCMeanShiftHzero` (0.39), so the text uses that and, for its range, `\SkyResHalfShiftHzeroMin` and `\SkyResHalfShiftHzeroMax`
  of item 14k (0.18, 0.67); `\SkyResHalfShiftHzeroMean` is not used. Note the near-collision of names with the existing
  `\SkyResHalfMeanShiftHzero`, where "Half" means half of the mergers hosted by AGN; the text uses both.
  `\SkyResQuarterShiftHzeroMean` as named.

## M. The redshift law of the no-catalog analyses (29 Nov 2026)

Owner-approved 29 Nov: every analysis WITHOUT a catalog gets the redshift law of the simulated hosts by reweighting its stored results.
The mock catalogs' dN/dz is n dV_c/dz W(z), W = z/z1 below z1 = 0.0457 and 1 above (`data/generate_dataset.py` near line 1240; META.json
`stages.catalogs.shell_edges[1]`); the mergers inherit it; the stored likelihood of the no-catalog runs assumed W = 1. Per no-catalog run
the paper reads, `values/nocat_redshift_law.json` holds c = ln L(with W) - ln L(production) on H0 = 50, 52, ..., 100 (each run's own
production likelihood; analysis_16 `tests/nocat_pull/correction`, README there): a table in H0 for the grid runs (population fixed), a
two-dimensional table in (H0, mu_G) for the nested runs (29 Nov, second request: c depends on mu_G at fixed H0). The chain (`scripts/run_posteriors.redshift_law_c`, one
function) adds its cubic spline to a grid's corrected ln L and multiplies a nested run's sample weights by exp(c(H0, mu_G of the sample)) before
every marginal, combination, summary, joint region and correlation; a run with `no_catalog` in its name and no table is an error. The
audit (J15 and its readers `_grid_spl`, `_corrected`, `_nested_w`, `_jr`) does the same by its own code.

Every existing macro of the no-catalog keys (`KnownNone`, `SingleNone`, `HDNone`, `ObsNone`, Table III's `...HzeroHalfWid...` of them,
`MassScaleShareKnown`, `MassScaleShareSingle`, `CorrHzeroMuGNone`, `HDNoneHzeroCombUL`) and of the experiment (`\HWNone`, `\HWObsNone`
and their `Min`, `Max`) keeps its name and prints the corrected value.

| macro | exact definition |
|---|---|
| `\MockzInner` | z1, the redshift below which the catalogs' density falls linearly to zero (the second GLASS shell edge), two significant figures (0.046) |
| `\MockInnerDeficit` | objects of the galaxy catalog of the reference realization (true redshift) inside z1 over the number a constant comoving density calibrated on z1 <= z < 0.20 predicts there, two decimals (25,021 against 33,548: 0.75) |
| `\MockInnerMergerPct` | detected mergers with true redshift below z1, percent of all, over the ten equal-population event sets of key SingleNone, two significant figures (233 of 10,000: 2.3) |
| `\SingleNoneUniformHzeroComb`, `\SingleNoneUniformHzeroCL` | the combined H0 of key SingleNone and the level of the input WITHOUT the correction (hosts uniform in comoving volume, the stored likelihood), printed as every `Comb` and `CL` (57 +6 -6, 99.7) |
| `\KnownNoneUniformHzeroComb` | the same for key KnownNone (68.3 +2.7 -2.7) |
| `\KnownNoneUniformShiftHzero` | the combined H0 median of KnownNone with the correction minus without it, at the decimals of `\KnownNoneHzeroComb` |

Second request (29 Nov): `\HDNoneHzeroComb` is an ordinary interval with the correction; Table III gets `\HDNoneHzeroHalfWidMean`,
`\HDNoneHzeroHalfWidMin`, `\HDNoneHzeroHalfWidMax` like the other rows; `\HDNoneHzeroCombUL` stays defined (no longer used); the summary
figure draws the HDNone row as a median with its 90% interval.

## N. The pixel sequence at twice the pixel size (30 Nov 2026)

| macro | exact definition |
|---|---|
| `\SkyResDoubleShiftHzeroMean`, `\SkyResDoubleShiftHzeroMin`, `\SkyResDoubleShiftHzeroMax` | as `\SkyResQuarterShiftHzero<Mean|Min|Max>` with pixels twice as wide as the production ones (nside 16: stage X's `known_population/both_catalogs/complete/equal_populations/realization_NNN_nside16_s32000_inj6`, NNN = 100, 101, 102, 103, 105, finished 29 Nov) minus the nside-32 partner; signed, two decimals (-0.57, -1.92, 0.27) |

Done 30 Nov: `scripts/skyres.py` (`SEQ`, `SEQ_WORD`), the audit's S14 loop, `tests/results/skyres_sequence.json` regenerated (block KnownBoth,
nside 16, `paired_to_nside32`). Used in the Validation's pixel paragraph (one sentence after the quarter-size result).

## O. The host-dependent analysis on ten realizations (2 Dec 2026)

Done 2 Dec, by the session itself (no agent): the edit of Sec. J, bullet `HDHost` (group A finished 02:08 UTC 2 Dec):
`build_values.STAGE_V_KEY_RUNS["HDHost"]["realizations"]` and `audit_values._own_hd_stage_v` read ten realizations,
`_HD_V8_LATER = ()`, `production.py --write-map`. `\NrealHD`, `\NrealHDCommon` are ten.

| macro | exact definition |
|---|---|
| `\HDHostHzeroOutsideLo`, `\HDHostHzeroOutsideHi` | as `\HDSingleHzeroOutside<Lo|Hi>` for key HDHost: the realization with the lowest (highest) H0 median among all ten, its median and 90% interval (realizations 109 and 103). `build_values.COVERAGE_OUTSIDE`, the audit's `_COVER_OUT` (J9) |

A CHANGE OF THE COMBINATION OF NESTED RUNS (`run_posteriors.chain_marginal_product`, and `kde1` with weights): the kernel density of each
realization is built from the run's weighted samples (every dead point with its posterior weight), no longer from 20,000 equal-weight
resamples. Why: the first refresh on ten realizations failed the audit's J1 and J11 on `\HDHostHzeroComb` (chain 67.80 [67.27, 68.44],
level 14%; the audit's own weighted product 67.73 [.., 68.38], level 3%; tolerance 0.047). Realization 109 has its H0 median 4.7 of its own
standard deviations below the input; the product of the ten is read in its far upper tail, which a resample of 20,000 does not hold
(three points above 67.8) and the nested run does (1274 of 5025 dead points above 67, weight 2e-3; density at 67.8 e^-7 of the maximum,
where a Gaussian of the same width has e^-11). Weighted: 67.74 [67.25, 68.38], and 67.71 to 67.82 for kernels of 0.1 to 0.6 sd. What else
moved, all in the last printed digit: `\SingleBothfAGNComb` (+0.028 for +0.027), `\HDSingleHzeroCL` (82 for 81), `\HDNoneHzeroCL` (1.6
for 2.5), `\HDSingleTwiceHzeroCL` (8.7 for 9.3), and 28 macros that the text does not use. Audit 103 of 103 after the change.

## P. The observed-like host-dependent analysis reads ten realizations (3 Dec 2026)

Done 3 Dec, before its ten runs exist (six do: 100, 101, 102, 103, 105, 107): the edit of Sec. J, bullet `ObsHost`
(`build_values.KEY_REALIZATIONS_HELD = {}`, `audit_values._OWN_KEY_REALIZATIONS_HELD = {}`, `production.py --write-map`). The key is
partial and its macros are red until the ten summaries exist; `\NrealObs`, `\NrealObsFirst` are ten, `\NrealObsLater` five;
`\ObsPopsFirstHzeroComb` is over ten (67.4 +- 0.5, input at 76%). Why now: the first five finished on 3 Dec, the others follow
within about two days, and a text written on five would be rewritten at once (REVISION_DECISIONS item 16).
CORRECTION of Sec. J: do NOT add `"ObsHost": 5` to `placeholder_results.PLACEHOLDER_N`. ObsHost's red combination is rebuilt for
the key's present number of realizations (realization A's width over sqrt(10)); with the entry, audit H3 fails by sqrt(2).
ALSO FIXED: audit H3 stopped with "max() arg is an empty sequence" when no red key is left (the state on the day every run exists);
it now takes `max(rat, default=0.0)`.
AT TEN: nothing to edit in the chain; the refresh turns the key real. Then read Sec. IV F's last paragraph (six `% EXPECTED`
sentences, the one on the populations known among them), Fig. 8's caption, Table III's observed-like block, the abstract, the
Conclusions' second input, Sec. IV G. If the text names the lowest and highest realization: add `"ObsHost"` to
`build_values.COVERAGE` (with "Hzero") and `COVERAGE_OUTSIDE`, and to the audit's `_COVER` and `_COVER_OUT`.

## Q. The observed-like host-dependent analysis on ten realizations; the audit's tolerance of a level (5 Dec 2026)

Key `ObsHost` turned real by itself with its ten summaries (Sec. P). No new macro. The text now also uses `\ObsHostfAGNCL`,
`\ObsSinglefAGNCL`, `\ObsHostDmuGCL`, `\ObsHostDmuChiCL`, `\ObsLBMin`, `\ObsLBMax`, `\HDLBMin`, `\HDLBMax`,
`\HWObsHost<Min|Max>`, `\HWObsSingle<Min|Max>`, `\CostObsSingleHost<|Min|Max>`.
AUDIT, J1 and J11: the tolerance of a credible level of the input was a fixed 0.04 for nested runs (0.01 for grids). The first
refresh on ten failed on `\ObsHostDmuGCL` alone (0.074 against the audit's own 0.029) while the median and both ends of the same
posterior agreed within their tolerance (5.05 against 5.03; tolerance 0.066): the input sits at the median, where the level,
|2 F(x0) - 1|, changes by 2 p(x0) per unit shift. New rule (`audit_values._level_tol`, the rule J6 and the check at line 3231
already used): the floor, or the quantiles' tolerance mapped through 2 p(x0) when that is larger. For an input in a tail the
floor still decides.
FIGURE: `make_figures.fig_host` places the legend of the markers of panel (b) at the top right.

## R. Requests of the REVIEW_4 second pass (8 Dec 2026)

`main.tex` after the prose and structure pass on `REVIEW_4.md` Secs. 3 and 4 (`REVISION_DECISIONS.md` item 18b). Every macro of this
section has a red temporary default in `main.tex`, in the block headed `% PART B TEMPORARY DEFAULTS` directly after
`\input{values/fallback_macros}` (`\providecommand`, so a definition by the chain wins); remove a line of that block when the chain
defines its macro. Conventions as before: `<Key><Quantity>`, 90% equal-tailed intervals, a mean over realizations with `...Min` and
`...Max`, words for counts below 13.

### R1. Requested: 36 macros that are not in `values/results_macros.tex`

| macro | exact definition | sentence that uses it |
|---|---|---|
| `\HDAssumedHzeroHalfWidMedian` (2.3) | median over the 10 realizations of key HDAssumed of the 90% half-width of H0 of one realization (half the width of `summary.json` `posterior.H0.ci90`, runs `two_tracers_one_population/both_catalogs/complete/peak_f0p30_s1/realization_{R}`; the ten are 2.18, 12.95, 1.43, 2.69, 1.65, 2.29, 2.39, 2.48, 2.99, 1.48, median 2.34), two significant figures. Replaces `\HDAssumedHzeroHalfWidMean` (3.3), which the text no longer uses (REVIEW_4 S12); `...Min` and `...Max` stay in the caption. | Table III, half-width of "Population assumed", peak-dominated block; its caption: "For the population assumed with the peak-dominated spectrum the half-width is the median of the ten realizations, one of which has a posterior that reaches the upper edge of the prior". |
| `\LBSampledErr` (0.2) | numerical uncertainty of log10 B of one realization of a sampled analysis: sqrt(e1^2 + e2^2)/ln 10, with e the `ln_evidence.error` of the two `summary.json` files of a pair (`host_dependent_populations/both_catalogs/complete/host_dependent[_obslike]/realization_{R}_unif_then_rslice` and `single_population/both_catalogs/complete/host_dependent[_obslike]/realization_{R}`); the mean over the twenty pairs of keys HDHost and ObsHost (peak-dominated: 0.186 to 0.194, mean 0.189; observed-like: 0.181 to 0.186, mean 0.183; 0.6 on each sum of ten), one significant figure. | Sec. II C: "for a sampled analysis the two evidences leave a numerical uncertainty of about \LBSampledErr{} in the log10 B of one realization". |
| `\LBSymPriorShift` (0.23) | log10[2 `PriorDmuChiHi` / (`PriorDmuChiHi` - `PriorDmuChiLo`)] = log10(0.60/0.35) = 0.234, two decimals: the fall of log10 B of one realization for a prior on the spin offset symmetric about zero with the same upper end. Exact while the posterior of the spin offset lies inside the present prior; arithmetic of the two prior macros (an audit check of that arithmetic is enough). | Sec. IV E, after the Bayes factor: "The second prior is not symmetric about zero; one symmetric about zero with the same upper end would lower each log10 B by \LBSymPriorShift." (REVIEW_4 C6) |
| `\MockPixelDeg` (1.8) | square root of the area of one sky pixel at `MockNside` (32), in degrees: sqrt(41252.96 / (12 x 32^2)) = 1.83, two significant figures. | Sec. III B ("the sky pixels of the catalogs are 1.8 deg wide"), Sec. V pixel paragraph, Appendix A. The range of the one-sigma sky errors beside it is the existing `\MockSkyMin`, `\MockSkyMax` (1.0, 2.4): no new macro. |
| `\MockHDNinjDrawn` (2.5 x 10^8) | number of injections drawn for each realization of the sets of mergers with host-dependent populations (the injection set `injections_targeted_peak.h5`, "2.5e8 draws" in the comments of the HD keys), in the format of `\MockNinjDrawn`. Please confirm that the observed-like sets draw the same number; if not, the sentence needs a second macro. | Appendix A, Monte Carlo sums: "the sets of mergers with host-dependent populations have injections of their own, \MockHDNinjDrawn drawn for each realization" (REVIEW_4 C7). |
| `\NormNominalMlimGal` (24), `\NormNominalMlimAGN` (25) | the nominal magnitude limits by which the grids normalized to z = 5 represent the complete catalogs (Analysis 3; the comments of `NormFGalComplete` and `NormFAGNComplete`). Design values. | Caption of Fig. 4 (REVIEW_4 S10). The caption's reason for the lower filled circle at the input density is the identity with the two cataloged shares: odds 0.27/0.73 times `NormFGalComplete`/`NormFAGNComplete` (0.078/0.093) gives 0.24, the filled circle; please confirm on the grids. |
| `\ObsHostMuChiCLFine` (89.9) | the credible level `ObsHostMuChiCL` (values.json value 0.8990) in percent with one decimal; the two-figure macro prints 90, which would read as outside. | Sec. V, first test: the levels of the four population parameters for the observed-like spectrum (REVIEW_4 C4). |
| `\HDHostLowHzeroThirtyTwoK` (64.8 +1.8 -1.7) | median and 90% interval of H0 of `host_dependent_populations/both_catalogs/complete/host_dependent/realization_109_unif_then_rslice_s32000` (analysis-16 `summary.json`, `posterior.H0`: 64.757 [63.007, 66.529]); format of `\HDHostHzeroOutsideLo`, its 8000-sample counterpart. | Sec. V, third test: "With four times the posterior samples per merger, 32000, one population per host class gives ... for it, where 8000 samples gave ...; the input lies above the 90% interval in both." |
| `\HDHostLowSampleSharePct` (26) | 100 x (median at 32000 samples - median at 8000 samples) / (`MockHzero` - median at 8000 samples) for that realization: 100 x (64.757 - 63.693) / (67.74 - 63.693) = 26.3, integer. An audit check that both 90% intervals end below `MockHzero` would guard "above the 90% interval in both". | the next sentence: "About \HDHostLowSampleSharePct% of the distance of this realization from the input is thus owed to the posterior samples drawn, and the rest to the mergers." |
| `\SkyResAllShiftPctCombHalfWid` (69) | the absolute mean shift `SkyResAllMeanShiftHzero` (unrounded 0.3086) as a percentage of `KnownBothHzeroCombHalfWid` (unrounded 0.4472): 69.0, integer; the counterpart of `\SkyResAllShiftPctHalfWid` for the combined posterior. | Sec. V pixel paragraph: "The rise is 15% of the 90% half-width of one realization and 69% of that of the twenty combined, 0.45." |
| `\SkyResHDAssumedShiftHzero`, `\SkyResHDAssumedShiftHzeroMin`, `\SkyResHDAssumedShiftHzeroMax` (3.6, 2.2, 20.2: the values at our pixels, as the session owner asked) | the definition of `\HDAssumedShiftHzero`, `...Min`, `...Max` (median, smallest and largest over the ten realizations of the change of the H0 median, population assumed minus both populations known, same mergers) with sky pixels half as wide (nside 64) in both analyses. Runs queued; results expected on 10 Dec. | Sec. V, last sentence, followed by the source comment `% EXPECTED: the shift changes by less than 0.3`: "the median of the ten shifts of the H0 median is 3.6, from 2.2 to 20.2, with our pixels and ..., from ... to ..., with pixels half as wide". The numbers at our pixels are the existing `\HDAssumedShiftHzero[Min|Max]`. |
| `\SkyResHDAssumedShiftChangeMax` (0.3) | the largest over the ten realizations of the absolute change of that shift between the two pixel sizes, per realization; one significant figure. If the realization whose posterior reaches the prior edge (shift 20.2) changes by much more than the others, the sentence has to set it apart: re-read. | the same sentence: "and no single shift changes by more than \SkyResHDAssumedShiftChangeMax". |
| `\CombKernelSd` (0.3), `\CombKernelSdLo` (0.1), `\CombKernelSdHi` (0.6) | the kernel of the kernel density estimates in `run_posteriors.chain_marginal_product`, in standard deviations of the weighted samples of one realization, and the ends of the range of its stability test (the docstring; Sec. O above). Design values. | Appendix A, "Combined posteriors" (REVIEW_4 C8). |
| `\CombKernelWidenPct` (4) | 100 x (sqrt(1 + `CombKernelSd`^2) - 1) = 4.4, integer: the widening of one marginal by the kernel. | the same paragraph: "which widens it by about 4%". |
| `\CombKernelHzeroMedLo`, `\CombKernelHzeroMedHi` (67.71, 67.82) | smallest and largest median of the combined H0 posterior of key HDHost for kernels of 0.1 to 0.6 standard deviations (the stability test of Sec. O above), two decimals. | the same paragraph: "the combined median of H0 with one population per host class stays between 67.71 and 67.82". |
| `\HWUnknownTenFine` (3.49), `\HWUnknownThirtyFine` (2.01), `\HWUnknownFiftyFine` (1.36), `\HWKnownTenFine` (1.89), `\HWKnownThirtyFine` (1.34), `\HWKnownFiftyFine` (1.10), `\HWKnownAGNThirtyFine` (1.41), `\HWPopsThirtyFine` (1.64), `\HWKnownPopsThirtyFine` (1.30), `\HWHostFine` (1.65), `\HWHDSingleFine` (1.85), `\HWHDPopsFine` (1.63), `\HWObsHostFine` (1.67), `\HWObsSingleFine` (1.84), `\HWObsPopsFine` (1.62) | one rule: `\<Name>Fine` is the value of the existing `\<Name>` printed with three significant figures (same source, same realizations). REVIEW_4 S26: a sentence that prints a factor between two half-widths prints them with one more digit, so that the printed numbers reproduce each other; the sentence "Each factor is the squared ratio of the two mean half-widths before rounding" is gone. Check to add to the audit: (3.49/1.89)^2 = 3.41 for `CostUnknownTen` 3.4; (2.01/1.34)^2 = 2.25 for `CostUnknownThirty` 2.3 (unrounded 2.266: the printed pair lands on the rounding boundary, so allow half a unit of the last digit); (1.36/1.10)^2 = 1.53 for 1.5; (1.34/1.41)^2 = 90.3% for `ShareAGNThirty` 90; (1.64/1.30)^2 = 1.59 for `CostPopsThirty` 1.6; (1.85/1.65)^2 = 1.26 for `CostSingleHost` 1.3; (1.84/1.67)^2 = 1.21 for `CostObsSingleHost` 1.2. | Sec. IV B (the cost of the unknown host class; the share of the AGN-hosted mergers), Sec. IV E (the cost of the two offsets; the cost of the unknown host class with both populations known), Sec. IV F (the cost for the observed-like spectrum). Elsewhere the two-figure macros stay. |

### R2. Existing macros that the text now uses

`\KnownBothRateRatioComb` (Sec. IV C, REVIEW_4 C1; its level `\KnownBothRateRatioCL` is in a source comment); `\HDHostShiftHzero`,
`\HDHostShiftHzeroMin`, `\HDHostShiftHzeroMax` (Sec. IV E, the paired shift of one population per host class); `\ObsHDfDetMean`
(Sec. IV F, beside the single population's fraction, REVIEW_4 M6); `\ObsHostMuGCL`, `\ObsHostSigmaGCL`, `\ObsHostSigmaChiCL` (Sec. V);
`\NormFGalComplete` (caption of Fig. 4); and in Table III the levels `\KnownNoneHzeroCL`, `\FluxEighteenHzeroCL`, `\FluxEighteenfAGNCL`,
`\FreeEighteenHzeroCL`, `\FreeEighteenfAGNCL`, `\SingleBothfAGNCL` beside the level macros the text already used.

### R3. Statements without a printed level (REVIEW_4 S1): keep the audit on them

Table III now prints the credible level of the input after each value, in parentheses and smaller type (`\lev`), and the prose says
"inside its 90% interval" where it printed a level. These sentences no longer print the macro that proves them; each carries the level
in a source comment. The audit should keep checking that each stays below 90: `\CtrlZeroHzeroCL` (8.0), `\CtrlTenthfAGNCL` (15),
`\HDSingleTwiceHzeroCL` (8.7), `\SingleNoneMuGCL` (43) and `\SingleNoneHzeroCL` (60), `\KnownGalHzeroCL` (54), `\HDHostHzeroCL` (1.4),
`\HDHostDmuGCL` (33), `\HDHostDmuChiCL` (69), `\ObsHostDmuGCL` (7.4), `\ObsHostDmuChiCL` (26), `\KnownBothHzeroCL` (47),
`\KnownBothfAGNCL` (40), `\KnownBothRateRatioCL` (37), every level of keys ObsSingle, ObsHost and ObsNone printed in Table III, and
the eight levels of keys HDHost and ObsHost (Sec. V: "every input lies inside the 90% interval"). `\KnownAGNPeakOneHzeroCL` must stay
above 90 ("with the input far outside its 90% interval"). "Does not move the median of f_AGN" (Sec. IV C) rests on
`\NormDeltafTwoCompleteProd` = 0.000. Sec. IV F combines the single population with no catalog "over \NrealObsSingle realizations":
`\NrealObsNone` must equal `\NrealObsSingle`.

### R4. No longer used by the text

`\HDAssumedHzeroHalfWidMean`, `\HDHostCommonHzeroCombHalfWid`, `\HDPopsCommonHzeroCombHalfWid`, `\HDSingleCommonHzeroCombHalfWid`
(the sentence on the order of the combined half-widths is cut), `\ObsSingleHzeroHalfWid`, `\NrealObsNone`, `\NormDeltafTwoCompleteProd`,
the two-figure half-widths that the `...Fine` macros replace in their sentences (`\HWHost`, `\HWHDSingle`, `\HWHDPops`, `\HWObsHost`,
`\HWObsSingle`, `\HWObsPops`, `\HWKnownTen`, `\HWKnownThirty`, `\HWKnownFifty`, `\HWKnownAGNThirty`, `\HWKnownPopsThirty`; the figures
still draw them), and the level macros of R3 that moved to source comments. Leave them defined.

### R5. Implemented 8 Dec

Every macro of R1 is defined by the chain (`scripts/build_values.py` `build_review4`, REV4_DEFINITIONS in `values/MACROS.md`; the pixel
test in `scripts/skyres.py` `build_hd_pixel`) and checked by the audit (J12 for the median half-width, J16 to J20, S15; R3 in J21). The
lines of the `% PART B TEMPORARY DEFAULTS` block can go. Values that differ from the red default at the printed precision:

| macro | default | chain |
|---|---|---|
| `\CombKernelHzeroMedLo` | 67.71 | 67.72 (medians for kernels of 0.1, 0.2, ..., 0.6 sd: 67.80, 67.72, 67.75, 67.78, 67.80, 67.82; on a 0.01 step the smallest is 67.716 at 0.17 sd, so "between 67.72 and 67.82" holds for every width from 0.1 to 0.6) |

Definitions changed or added:
- `\MockHDNinjDrawn` is the peak-dominated sets' number only (2.5e8 per realization, `injections_targeted_peak.h5`). The observed-like
  sets draw 1.08e9 per realization (`injections_targeted_obslike.h5`, every realization 100-110): new macro **`\ObsHDNinjDrawn`**, printed
  1.1\times10^{9} in the format of `\MockNinjDrawn`. The sentence of Appendix A needs it.
- `\CombKernelHzeroMed<Lo|Hi>`: the test's widths were not recorded; the chain uses 0.1 to 0.6 in steps of 0.1 (`run_posteriors.KDE_BW_TEST`).
  The widths at which the extremes fall are 0.2 and 0.6, not the ends of the range (0.1 gives 67.80).
- `\SkyResHDAssumedShift...`: red, printing the writer's defaults (the values at nside 32 and the expected bound 0.3), until all forty summaries
  exist; values.json then records whether realization 101 (shift 20.2) changes by much more than the others.
- J21 also checks `\SingleBothHzeroCL` and `\SingleBothfAGNCL` (Sec. V's first test names the single population on equal populations).
