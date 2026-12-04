# Caption facts (figures of 17 Nov 2026, notes/PAPER_SKELETON.md Sec. 4)

Facts a caption writer needs and cannot read off the picture. No interpretation. The first-draft figures
and their facts are in `figures_v1_unused/` (`CAPTION_FACTS_v1.md`; moved out of `figures/` on 26 Nov). Rebuild: `python scripts/make_figures.py`
(all nine) or `python scripts/make_figures.py fig6` (one), jax env python; the figure-against-values check
at the end compares every drawn median and 90% interval end with `values/values.json` (0 mismatches).

## Conventions shared by all figures

- Width 7.0 in (`figure*`). Heights: fig1 5.70 in, fig2 2.90, fig3 3.60, fig4 3.00, fig5 2.90, fig6 2.60,
  fig7 2.60, fig8 6.36, fig9 2.60.
- **Placeholders.** Every element drawn from `values/placeholder_results.json` is a placeholder: drawn in
  red tones (strong red, salmon, maroon, rose), told apart by the line style of their analysis (block
  `style` below) and by direct labels; no word in a panel marks a placeholder (the red colour alone carries it). Its
  source per key is `exploratory` (an earlier run of the same analysis, file named in the JSON and in
  placeholders.txt) or `invented` (PAPER_SKELETON Sec. 7). When `values/production_map.json` names an
  existing production summary for a key, the same code draws it in the final palette: one colour and one
  line style per analysis, the same in every figure (26 Nov; block `style` below, `figstyle.ANALYSIS`), and
  the four purples with one marker and line style per flux limit (`figstyle.FLUX`). Black elements are final: input lines and
  markers, the curves of the normalization identity and of constant merger rate per host, Fig. 1.
- Every interval, band and contour is 90%: 1-D intervals equal-tailed, 2-D regions highest-density.
  Every 1-D curve is a normalized probability density with units on its axis. Black dashed lines or a
  black "+" are inputs: H0 = 67.74 km/s/Mpc (`\MockHzero`), f_AGN = 0.30 (`\MockfAGN`), log10 n_AGN = -4.49
  in h^3 Mpc^-3 (`\MockLognAGNh`, Fig. 4; -5 in Mpc^-3), mass peak 35 Msun (`\MockMuG`), offsets +5 Msun and +0.10
  (`\MockDmuG`, `\MockDmuChi`).
- Names in the panels are the text's (26 Nov, REVISION_DECISIONS 14h): both catalogs, galaxy catalog alone, AGN
  catalog alone, no catalog; population known, populations known, population assumed, single population,
  host-dependent populations; reference realization (realization A of these notes); combined over
  realizations; flux limits as Table II names them (m < 21, 20, 19, 18). Each number below names its macro; red macros are placeholders.
- "Combined over realizations": log-likelihoods summed, parameters shared. N per key is that of the run list
  (`analyses/analysis_16_production_runs/runs/RUNLIST.yaml`; macros `\Nreal...`): 20 for population known with
  both catalogs (`\NrealKnown`; since 21 Nov stage 1's ten and realizations 111-120, run in stage X as
  `.../realization_NNN_nside32`, the same analysis at the same settings); 10 for single population (both
  catalogs and no catalog) and the single-population analysis of
  host-dependent mergers; 5 for each catalog alone and no catalog with the population known, the all-AGN and
  all-galaxy sets, the flux limits, host-dependent populations, no catalog on host-dependent mergers, the
  observed-like spectrum (Stage 5 of the run list) and the two control sets (the experiment's run list); 3 with
  the number densities inferred. Invented combinations (placeholders) are realization A combined with N - 1
  realizations of A's width centred at the expected value: narrower by sqrt(N), median input + bias +
  (median_A - input - bias)/N (since 17 Nov; before, the shift was divided by sqrt(N) and the input stayed
  as far out as in realization A). Exploratory combinations sum the exploratory realizations that are also
  production realizations (each catalog alone, all-AGN and all-galaxy sets: realizations 100, 101, 102, 103,
  105) and all nine exploratory realizations for population known with both catalogs.

<!-- style: written by scripts/make_figures.py; do not edit -->
## Colours and line styles (one per analysis; written by the figure script from scripts/figstyle.py)

- One colour and one line style per analysis in every figure that draws it (26 Nov, REVIEW_3 S7; `figstyle.ANALYSIS`). Every analysis
  has its own line style as well as its own colour, so the curves of one panel stay apart in grayscale and a line style means one
  analysis throughout. Placeholders keep the analysis's line style in red tones. Paper figure numbers (file names differ):
  Fig. 1 `fig1_mocks`, 2 `fig2_anchor`, 3 `fig_classes`, 4 `fig3_flux_limits`, 5 `fig4_densities`, 6 `fig5_population`,
  7 `fig6_host_dependent`, 8 `fig7_observed_like`, 9 `fig8_summary` (no analysis colours: black and red), 10 `fig9_validation`.
  - "population known, both catalogs": bluish green (#009E73), solid; keys `KnownBoth`, `CtrlZero`, `CtrlTenth`; in Figs. 2, 3 (host class unknown), 6, 10.
  - "population known, galaxy catalog alone": blue (#0072B2), dashed; keys `KnownGal`; in Figs. 2, 3 (horizontal line).
  - "population known, AGN catalog alone": vermilion (#D55E00), dash-dotted; keys `KnownAGN`; in Fig. 2.
  - "population known, no catalog": dark gray (#4D4D4D), dotted; keys `KnownNone`; in Figs. 2, 3 (horizontal line), 6.
  - "single population, both catalogs": reddish purple (#CC79A7), long-dashed; keys `SingleBoth`, `HDSingle`, `ObsSingle`; in Figs. 6, 7, 8, 10.
  - "single population, no catalog": mid gray (#7F7F7F), dash-dot-dotted; keys `SingleNone`, `HDNone`, `ObsNone`; in Fig. 6.
  - "population assumed, both catalogs": sky blue (#56B4E9), short-dashed; keys `HDAssumed`, `ObsAssumed`; in Figs. 7, 8.
  - "host-dependent populations, both catalogs": orange (#E69F00), long-dash-dotted; keys `HDHost`, `ObsHost`; in Figs. 3 (open square), 7, 8, 10.
  - "populations known, both catalogs": brown (#8C510A), dash-dash-dotted; keys `HDPops`, `ObsPops`; in Fig. 3 (squares; diamonds at twice the offsets).
  - "host class known": black (#000000), long-and-short-dashed; keys (the experiment's runs, classes.py); in Fig. 3 (triangles).
- Flux limits (Figs. 1(b), 4, 5; `figstyle.FLUX`), the names of Table II, the completeness purples light to dark:
  - m < 21: #B79BD0, marker o, dashed.
  - m < 20: #8C62AA, marker s, dash-dotted.
  - m < 19: #62327F, marker ^, dotted.
  - m < 18: #33114A, marker D, solid.
- Until 26 Nov green meant both "population known, both catalogs" (Figs. 2, 6, 10) and "host-dependent populations" (Fig. 7),
  and a dotted line both "no catalog" (Figs. 2, 6) and "population assumed" (Figs. 7, 8). Captions that name a line style must
  use the words above (e.g. "long-dashed" for the single population, no longer "dashed").
<!-- end style -->

## Fig. 1 `fig1_mocks` (final; every panel drawn from the production event sets of realization A since 17 Nov)

- (a) Slice of the catalog pair of realization A: |delta| < 3 deg, right ascension 0 to 180 deg, true
  redshift z < 0.33, in comoving distance (flat LCDM, H0 = 67.74, Omega_m = 0.3075). Small blue dots:
  268,767 galaxies; vermilion dots: 2,709 AGN; large blue circles: 25 galaxy-hosted detected mergers;
  large vermilion diamonds: 9 AGN-hosted (true host positions) of the equal-population event set that the
  production runs analyse (`data/seed100/events/events_corepop.h5`). Dashed arcs z = 0.1, 0.2, 0.3; outer
  arc z = 0.33; scale bar 500 Mpc comoving.
- (b) Top: completeness C(z) of the galaxy catalog for m < 21, 20, 19, 18 (purples, light to dark, line styles
  dashed, dash-dotted, dotted, solid: block `style`), ratio of flux-limited to complete counts in bins of 0.005.
  26 Nov (REVIEW_3 S6): each curve is labelled by its flux limit, "m<21", "m<20", "m<19", "m<18" (the names of
  Table II, `\MockMlimTwentyOne` ... `\MockMlimEighteen`), the label joined to its curve by a short leader line;
  until 26 Nov the labels were the completeness inside z <= 0.3105 (`\MockCompTwentyOne` ...: 100.0, 81.4,
  31.5, 9.5%), which the figure no longer prints. Bottom: true host redshifts of
  the 1000 detected mergers of the same set (`events_corepop.h5`), counts per 0.01: 702 galaxy hosts, 298 AGN
  hosts (fraction `\MockfAGNRealised` = 0.298).
- (c) Source-frame primary mass and (d) effective spin of the 1000 detected mergers of the host-dependent
  event set of realization A that the production runs analyse (`data/seed100/events/
  events_marked_dmu0p10_dmuG5_corepop.h5`; 640 galaxy-hosted, 360 AGN-hosted = `\MockHDNagn`, fraction
  `\MockHDfDet` = 0.360), each class normalized to unit area; dashed lines at the input peak locations 35 and
  40 Msun and spin means 0 and 0.10.
- Until 17 Nov panels (c, d) drew the older `events_marked_dmu0p10_dmuG5.h5` (643 and 357) and panels (a, b)
  the older equal-population `events.h5` (26 and 7 mergers in the slice; 705 and 295 hosts).
- Not yet in the figure (REVIEW G1, deferred by the redesign): completeness labels at the margin, the
  redshift of completeness (`\MockzComplete...`) and the completeness weighted by the detected mergers.

## Fig. 2 `fig2_anchor` (final: every curve a production result, keys `KnownBoth`, `KnownGal`, `KnownAGN`, `KnownNone`)

- Key `KnownBoth` etc.: equal populations, population known, complete catalogs. Every curve is drawn in the final
  palette from the production runs (realization A = 100; combinations over the realizations of the run list).
- (a) Joint posterior of H0 and f_AGN: the reference realization (realization A), 90% region as a solid outline,
  unfilled (`\KnownBothHzero`, `\KnownBothfAGN`; until 26 Nov a dashed outline, the line style of the galaxy catalog
  alone elsewhere); combined over the `\NrealKnown` realizations, filled with solid outline (`\KnownBothHzeroComb`,
  `\KnownBothfAGNComb`; input at the `\KnownBothHzeroCL`% and `\KnownBothfAGNCL`% levels; correlation r =
  `\KnownBothCorrHzerofAGN` for realization A, `\KnownBothCorrHzerofAGNComb` combined). Black "+": input. Axes H0
  [65.5, 73], f_AGN [0.13, 0.43]. (Until 17 Nov the panel drew the exploratory complete-catalog grids, 9 realizations;
  from 17 to 21 Nov the filled region combined the ten realizations of stage 1, since 21 Nov the twenty of `\NrealKnown`.)
  In-panel labels: "reference realization" (until 26 Nov "realization A"), "combined over realizations".
- (b) H0 posterior of realization A with both catalogs (bluish green, solid, `\KnownBothHzero`), galaxy catalog
  alone (blue, dashed, `\KnownGalHzero`), AGN catalog alone (vermilion, dash-dotted, `\KnownAGNHzero`), no catalog
  (dark gray, dotted, `\KnownNoneHzero`); labels "both catalogs", "galaxy catalog alone", "no catalog", "AGN
  catalog alone: rises to the prior edge, peak off scale". The AGN-catalog-alone posterior rises to the upper end of the prior at 100; its peak lies
  off the scale of the panel, marked by an arrow and the text "AGN catalog alone: rises to the prior edge, peak
  off scale" (the panel prints no number). Axis H0 [56, 100] (prior [50, 100]).

<!-- fig_classes: written by scripts/make_figures.py; do not edit -->
## Fig. `fig_classes` (Sec. IV B, after `fig2_anchor`; written by the figure script from values.json)

- Width 7.0 in, height 3.45 in. (a), (b): the mean over the 5 realizations of the experiment (`\NrealClasses`; realizations [100, 101, 102, 103, 105]) of the 90% half-width of H0 of each realization (its run summary), against the input f_AGN; bars from the smallest to the largest half-width over those realizations; population known, complete catalogs, 1000 detected mergers. Points of one f are spread by up to +-0.05 in f so that they do not overlap. Horizontal lines: the mean half-width (no bar). Final colours and line styles (26 Nov: those of every figure, block `style`): host class unknown (= population known, both catalogs) bluish green, circles, solid; host class known black, triangles, long-and-short-dashed; populations known (the two populations at their inputs) brown, squares, dash-dash-dotted, and at twice the offsets brown diamonds, dash-dash-dotted (the same analysis on other mergers; the legend names both); host-dependent populations: open orange square; no catalog dark gray dotted and galaxy catalog alone blue dashed, horizontal lines labelled below the line. (Until 26 Nov: populations known orange and brown dashed, host class known dotted, the lines long and short dashes.) An element whose macro is red is drawn in red tones (same marker and line style); a connecting line is red when any of its points is. No word in a panel marks a placeholder. Legend: "host class unknown"; "host class known"; "populations known, $\Delta\mu_{\rm G}=5\,M_\odot$, $\Delta\mu_\chi=0.10$"; "populations known, twice those offsets"; "host-dependent populations".
- (a) peak-dominated spectrum, equal populations except the host-dependent series (AGN-hosted mergers heavier by \MockDmuG Msun, spin mean higher by \MockDmuChi). (b) observed-like spectrum, the same analyses at the fractions that were run. The open square is the host-dependent populations analysis with the populations and H0 inferred (keys HDHost, ObsHost: \NrealHD and \NrealObs realizations).
- (c) realization A, host-dependent populations, input f_AGN = 0.3: histograms (40 bins on [0, 1], each class normalized to unit area) of the probability of an AGN host of each of the 1000 mergers at the posterior median of its grid, f L_AGN / (f L_AGN + (1 - f) L_gal); galaxy-hosted filled blue, AGN-hosted dark vermilion line; top: positions alone (one population held at its input), bottom: positions with masses and spins (the two populations at their inputs); triangles at the means with their values printed; black dashed line at the input f_AGN = 0.3 (`\MockfAGN`). The key of (c) sits above it in the top margin; the key of (a, b) above them.

Series, points and their macros (each point: mean `\HW...`, bar `...Min` to `...Max`):
- (a) host class unknown: 5 points (5 real, 0 red): f=0 `\HWUnknownZero` = 3.5 (real) [2.8, 4.8]; f=0.1 `\HWUnknownTen` = 3.5 (real) [2.4, 5.3]; f=0.3 `\HWUnknownThirty` = 2.0 (real) [1.8, 2.4]; f=0.5 `\HWUnknownFifty` = 1.4 (real) [1.0, 1.6]; f=1 `\HWUnknownHundred` = 0.82 (real) [0.80, 0.85]
- (a) populations known, $\Delta\mu_{\rm G}=5\,M_\odot$, $\Delta\mu_\chi=0.10$: 3 points (3 real, 0 red): f=0.1 `\HWPopsTen` = 2.6 (real) [2.1, 3.0]; f=0.3 `\HWPopsThirty` = 1.6 (real) [1.4, 1.9]; f=0.5 `\HWPopsFifty` = 1.1 (real) [0.97, 1.2]
- (a) populations known, twice those offsets: 3 points (3 real, 0 red): f=0.1 `\HWPopsTwiceTen` = 2.1 (real) [1.8, 2.3]; f=0.3 `\HWPopsTwiceThirty` = 1.4 (real) [1.2, 1.5]; f=0.5 `\HWPopsTwiceFifty` = 1.0 (real) [0.81, 1.6]
- (a) host class known: 5 points (5 real, 0 red): f=0 `\HWKnownZero` = 3.5 (real) [3.0, 4.6]; f=0.1 `\HWKnownTen` = 1.9 (real) [1.4, 2.1]; f=0.3 `\HWKnownThirty` = 1.3 (real) [1.3, 1.4]; f=0.5 `\HWKnownFifty` = 1.1 (real) [0.98, 1.2]; f=1 `\HWKnownHundred` = 0.81 (real) [0.80, 0.83]
- (a) host-dependent populations: 1 point (1 real, 0 red): f=0.3 `\HWHost` = 1.7 (real) [1.4, 2.1]
- (a) no catalog (horizontal line): 1 point (1 real, 0 red): `\HWNone` = 5.5 (real) (range over the realizations 3.9 to 6.0, not drawn)
- (a) galaxy catalog alone, $f_{\rm AGN}=0$ (horizontal line): 1 point (1 real, 0 red): `\HWKnownZero` = 3.5 (real) (range over the realizations 3.0 to 4.6, not drawn)
- (b) host class unknown: 3 points (3 real, 0 red): f=0 `\HWObsUnknownZero` = 3.6 (real) [2.6, 4.6]; f=0.3 `\HWObsUnknownThirty` = 2.0 (real) [1.9, 2.2]; f=1 `\HWObsUnknownHundred` = 0.80 (real) [0.70, 0.87]
- (b) populations known, $\Delta\mu_{\rm G}=5\,M_\odot$, $\Delta\mu_\chi=0.10$: 1 point (1 real, 0 red): f=0.3 `\HWObsPopsThirty` = 1.6 (real) [1.4, 1.8]
- (b) host class known: 3 points (3 real, 0 red): f=0 `\HWObsKnownZero` = 3.6 (real) [2.6, 4.3]; f=0.3 `\HWObsKnownThirty` = 1.4 (real) [1.3, 1.5]; f=1 `\HWObsKnownHundred` = 0.79 (real) [0.68, 0.87]
- (b) host-dependent populations: 1 point (0 real, 1 red): f=0.3 `\HWObsHost` = 2.3 (red) [2.1, 2.5]
- (b) no catalog (horizontal line): 1 point (1 real, 0 red): `\HWObsNone` = 7.5 (real) (range over the realizations 6.8 to 8.1, not drawn)
- (b) galaxy catalog alone, $f_{\rm AGN}=0$ (horizontal line): 1 point (1 real, 0 red): `\HWObsKnownZero` = 3.6 (real) (range over the realizations 2.6 to 4.3, not drawn)
- (c) positions alone: real; 360 AGN-hosted and 640 galaxy-hosted mergers; printed means: 0.30 = `\ProbGalPos` = 0.30 (real), 0.37 = `\ProbAGNPos` = 0.37 (real); evaluated at f_AGN = `\ProbEvalfAGNPos` = 0.32 (real) (the run's posterior median, where a merger with equal class likelihoods lies; not drawn: the dashed line is the input); mean over all the mergers `\ProbAllPos` = 0.32 (real)
- (c) positions with masses and spins: real; 360 AGN-hosted and 640 galaxy-hosted mergers; printed means: 0.28 = `\ProbGalPops` = 0.28 (real), 0.51 = `\ProbAGNPops` = 0.51 (real); evaluated at f_AGN = `\ProbEvalfAGNPops` = 0.30 (real) (the run's posterior median, where a merger with equal class likelihoods lies; not drawn: the dashed line is the input); mean over all the mergers `\ProbAllPops` = 0.36 (real)
- Numbers printed in the panels: the four means of (c) above; the legend's offsets 5 (`\MockDmuG`) and 0.10 (`\MockDmuChi`). The figure check compares every drawn point, bar end and line with its macro (value and printed text) and the printed text with the macro's text.
<!-- end fig_classes -->

<!-- fig3_flux_limits: written by scripts/make_figures.py; do not edit -->
## Fig. 3 `fig3_flux_limits` (final: every element a finished result; written by the figure script from values.json and placeholder_results.json)

- (a) Medians and 90% intervals of H0 (top) and f_AGN (bottom) of realization A against the flux limit of both catalogs, number densities known (flux-limited catalogs: from the catalog counts, hosts normalized to z = 1.10): complete open circle (bluish green): `\KnownBothHzero`, `\KnownBothfAGN`, real (production: realization A (100) of `known_population/both_catalogs/complete/equal_populations/realization_{R}`); m < 21 filled circle (lightest purple): `\FluxTwentyOneHzero`, `\FluxTwentyOnefAGN`, real (production: realization A (100) of `known_population/both_catalogs/flux_limit_21_densities_from_counts/equal_populations/realization_{R}`); m < 20 filled square (light purple): `\FluxTwentyHzero`, `\FluxTwentyfAGN`, real (production: realization A (100) of `known_population/both_catalogs/flux_limit_20_densities_from_counts/equal_populations/realization_{R}`); m < 19 filled triangle (dark purple): `\FluxNineteenHzero`, `\FluxNineteenfAGN`, real (production: realization A (100) of `known_population/both_catalogs/flux_limit_19_densities_from_counts/equal_populations/realization_{R}`); m < 18 filled diamond (darkest purple): `\FluxEighteenHzero`, `\FluxEighteenfAGN`, real (production: realization A (100) of `known_population/both_catalogs/flux_limit_18_densities_from_counts/equal_populations/realization_{R}`). Upper axis: the completeness weighted by the detected mergers, 100% for complete catalogs (by construction) and `\MockEventCompTwentyOne` = 100% (real), `\MockEventCompTwenty` = 99% (real), `\MockEventCompNineteen` = 90% (real), `\MockEventCompEighteen` = 49% (real). Black dashed: the inputs `\MockHzero` = 67.74 (real), `\MockfAGN` = 0.30 (real).
- (b) Median and 90% interval of f_AGN against the assumed AGN number density over its input (log axis; factors 0.5, 1, 2), realization A, finished results only; points of one factor offset in x by the factors given (multiplicative) for legibility.
  - complete catalogs with the hosts normalized to z = 5 (Analysis 15, scans p1_complete and c_complete_x2; the input AGN density and twice it): black filled circles (factor 1 `\NormfCompleteFive` = 0.24^{+0.08}_{-0.07} (real), factor 2 `\NormfCompleteFiveTwo` = 0.37^{+0.09}_{-0.10} (real); x offset 0.962); one realization (catalog A, the exploratory event set events.h5), darksirens-core e7c3007; final. Identity curve: black dotted, F_AGN = `\NormFAGNComplete` = 0.093 (real) at H0 = 67.74 (H0-dependent: densities in Mpc^-3), Analysis 15's map of its zero-density grid row by row in H0, through the factor-1 point; its shift at factor 2 is `\NormDeltafTwoCompleteFivePred` = 0.132 (real) (measured `\NormDeltafTwoCompleteFive` = 0.132 (real)).
  - complete catalogs with the hosts normalized to z = 1.10 (Analysis 15, scans b_complete_x1 and b_complete_x2): black open circles (factor 1 `\NormfCompleteProd` = 0.27^{+0.08}_{-0.08} (real), factor 2 `\NormfCompleteProdTwo` = 0.27^{+0.08}_{-0.08} (real); x offset 0.987); one realization (catalog A, the exploratory event set events.h5), darksirens-core e7c3007; final. Identity curve: black dotted, flat at the factor-1 median: F_AGN = `\NormFAGNCompleteProd` = 1 (real), no shift (`\NormDeltafTwoCompleteProdPred` = 0.000 (real); measured `\NormDeltafTwoCompleteProd` = 0.000 (real)).
  - m < 20 (Analysis 16, stage 2, realization A; the runs of `values/production_map.json` 'density_response' and of key `FluxTwenty` at factor 1): filled squares in the colour of m < 20 in (a) (x offset 1.013): factor 0.5 `\FluxTwentyHalffAGN` = 0.16^{+0.06}_{-0.05} (real), 1 `\FluxTwentyfAGN` = 0.27^{+0.08}_{-0.08} (real), 2 `\FluxTwentyDoublefAGN` = 0.41^{+0.09}_{-0.10} (real); final. Identity curve: black dash-dotted, the unit-factor grid of realization A mapped through the identity with F_AGN = `\NormFAGNTwentyCounts` = 0.042 (real) (H0-independent: densities in h^3 Mpc^-3), through the factor-1 point; predicted shifts `\FluxTwentyHalfDeltafAGNPred` = -0.106 (real) (factor 0.5) and `\FluxTwentyDoubleDeltafAGNPred` = 0.145 (real) (factor 2), measured `\FluxTwentyHalfDeltafAGN` = -0.106 (real) and `\FluxTwentyDoubleDeltafAGN` = 0.145 (real); the map carries the normaliser only (the hosts added where the catalog is incomplete and mergers lie also scale with the density).
  - m < 18 (Analysis 16, stage 2, realization A; the runs of `values/production_map.json` 'density_response' and of key `FluxEighteen` at factor 1): filled diamonds in the colour of m < 18 in (a) (x offset 1.04): factor 0.5 `\FluxEighteenHalffAGN` = 0.14^{+0.05}_{-0.05} (real), 1 `\FluxEighteenfAGN` = 0.29^{+0.08}_{-0.08} (real), 2 `\FluxEighteenDoublefAGN` = 0.39^{+0.09}_{-0.10} (real); final. Identity curve: black solid, the unit-factor grid of realization A mapped through the identity with F_AGN = `\NormFAGNEighteenCounts` = 0.0042 (real) (H0-independent: densities in h^3 Mpc^-3), through the factor-1 point; predicted shifts `\FluxEighteenHalfDeltafAGNPred` = -0.117 (real) (factor 0.5) and `\FluxEighteenDoubleDeltafAGNPred` = 0.154 (real) (factor 2), measured `\FluxEighteenHalfDeltafAGN` = -0.143 (real) and `\FluxEighteenDoubleDeltafAGN` = 0.100 (real); the map carries the normaliser only (the hosts added where the catalog is incomplete and mergers lie also scale with the density).
  - Key (upper left, lower-case labels): each series' marker beside the black line of its identity curve: "complete, normalized to z=5"; "complete, normalized to z=1.10"; "m<20"; "m<18". No other text in the panel. Black dashed horizontal: the input `\MockfAGN` = 0.30 (real); gray dotted vertical: factor 1. Not drawn any more: the exploratory grids normalized to z = 5 at m < 21 and m < 18 (Analyses 3 and 4) and Analysis 15's m < 18 normalized to z = 1.10 (its production counterpart is the m < 18 series).
<!-- end fig3_flux_limits -->

<!-- fig4_densities: written by scripts/make_figures.py; do not edit -->
## Fig. 4 `fig4_densities` (number densities inferred, realization A; written by the figure script from values.json and placeholder_results.json)

- Keys: `FreeTwentyOne` real (production: realization A (100) of `free_densities/both_catalogs/flux_limit_21/equal_populations/realization_{R}`); `FreeTwenty` real (production: realization A (100) of `free_densities/both_catalogs/flux_limit_20/equal_populations/realization_{R}`); `FreeNineteen` real (production: realization A (100) of `free_densities/both_catalogs/flux_limit_19/equal_populations/realization_{R}`); `FreeEighteen` real (production: realization A (100) of `free_densities/both_catalogs/flux_limit_18/equal_populations/realization_{R}`).
- Unit of the number densities: log10 of n in h^3 Mpc^-3 (h = H0/100), the unit the production analyses sample (Table I, `\PriorLognAGNLo`, `\PriorLognAGNHi`) and the text quotes (Table IV, Sec. IV C); y-axis label log10[n_AGN/(h^3 Mpc^-3)]. The drawn densities are in h^3 Mpc^-3: the run's own samples and prior draws of its parameter, no conversion.
- (a) Joint posterior of f_AGN and log10 n_AGN with both number densities inferred (log10 n_gal marginalized): 90% regions at m < 21 (dashed outline) and m < 18 (solid outline), each filled lightly in its colour because both run off the panel (26 Nov) (`\FreeTwentyOnefAGN`, `\FreeEighteenfAGN`; 90% upper limits on log10 n_AGN `\FreeTwentyOneLognAGNULh` = -4.16 (real) and `\FreeEighteenLognAGNULh` = -4.05 (real)). Gaussian kernel density of the run's samples (0.3 sd per axis, reflected at the prior edges) on a lattice, smoothed by 1.5 cells. Black curve: constant merger rate per host at the input value `\MockRateRatio` = 42.8 (real), with n_gal at its input `\MockLognGalh` = -2.49 (real): logit f_AGN = ln R + ln Z_AGN(n_AGN) - ln Z_gal, Z_k = N_k + n_k V_miss,k with n_k in h^3 Mpc^-3 and the missing volume at H0 = 100 (so the curve does not depend on H0), m < 18 catalog counts of realization A, hosts normalized to z = 1.1 (the production convention). Gray: the 90% region allowed by the priors once the merger rate per host is measured (2e6 draws from the priors weighted by the known-density likelihood of m < 18 mapped through the identity; `\FreeEighteenLognAGNPriorULh` = -4.15 (real)). Black "+": input (`\MockfAGN` = 0.30 (real), `\MockLognAGNh` = -4.49 (real)); the curve passes through it. Axes: f_AGN [0, 1]; log10 n_AGN [-6.00, -4.00] (the production prior box, `\PriorLognAGNLo`, `\PriorLognAGNHi`; every drawn region and limit lies inside it). The same limits in Mpc^-3 (each sample converted with its own H0) are the macros without the final h, not drawn.
- (b) Posterior of the merger rate per AGN over that per galaxy at m < 21, 20, 19, 18 (dashed, dash-dotted, dotted, solid: the flux limits' line styles of block `style`, as in (a); until 26 Nov solid, dashed, dash-dot, dotted; `\FreeTwentyOneRateRatio` = 36^{+17}_{-12} (real), `\FreeTwentyRateRatio` = 36^{+17}_{-13} (real), `\FreeNineteenRateRatio` = 37^{+17}_{-12} (real), `\FreeEighteenRateRatio` = 41^{+18}_{-14} (real)), computed per posterior sample as [f_AGN/(1 - f_AGN)] Z_gal/Z_AGN with that sample's densities. The ratio has no unit and does not depend on the unit of the densities: in production Z_k = N_k + n_k V_miss,k(H0 = 100) with the sampled n_k in h^3 Mpc^-3, in the exploratory placeholder the same Z_k from n_k in Mpc^-3 with the volume at the sample's H0. Black dashed: input `\MockRateRatio` = 42.8 (real). With the densities at their inputs the same ratio is `\FluxEighteenRateRatio` = 40^{+19}_{-14} (real).
<!-- end fig4_densities -->

## Fig. 5 `fig5_population` (population known: final, production keys `KnownBoth` and `KnownNone`; single population: invented placeholders)

- The paper's Fig. 6. Colours and line styles of block `style` (26 Nov; until then dashed and dash-dot for the
  two single-population analyses).
- (a) H0 posteriors of realization A: population known, both catalogs (bluish green, solid, `\KnownBothHzero`,
  final); population known, no catalog (dark gray, dotted, `\KnownNoneHzero`, final); single population, both
  catalogs (reddish purple, long-dashed, `\SingleBothHzero`); single population, no catalog (mid gray,
  dash-dot-dotted, `\SingleNoneHzero`); red tones while the single-population keys are placeholders. Labels
  "population known, both catalogs", "population known, no catalog", "single population, both catalogs",
  "single population, no catalog".
  Axis [50, 90]. Width ratios no catalog over both catalogs: `\MassScaleShareKnown` (final),
  `\MassScaleShareSingle` (red).
- (b) Joint posterior of H0 and the mass-peak location, single population: no catalog (dash-dot-dotted
  outline, correlation `\CorrHzeroMuGNone`) and both catalogs (long-dashed outline, filled, `\CorrHzeroMuGBoth`);
  labels "no catalog", "both catalogs".
  Invented: 2-D Gaussians with the stated correlations, on a 261 x 261 lattice reaching 5 sd (cut at the H0
  prior edge 50); both 90% regions close inside their lattices (checked when the figure is drawn; no-catalog
  region H0 57.3 to 80.7, mass peak 32.5 to 36.7 Msun). Axes fitted to the two regions. "both catalogs" is
  attached to its region by a thin line. Black "+": input (67.74, 35).

<!-- fig6_fig7_host_dependent: written by scripts/make_figures.py; do not edit -->
## Fig. 6 `fig6_host_dependent` and Fig. 7 `fig7_observed_like` (written by the figure script from values.json and placeholder_results.json)

- The paper's Figs. 7 and 8 (Sec. IV E and IV F). Mergers with host-dependent populations (AGN-hosted mergers: mass peak +5 Msun, spin
  mean +0.10), both catalogs; Fig. 6 the peak-dominated spectrum (keys `HD...`), Fig. 7 the observed-like spectrum (keys `Obs...`).
  26 Nov: in Fig. 6 every curve of (a) and (c) is combined over the SAME realizations, the common realizations of Sec. IV E
  (`\NrealHDCommon` = ten: 100, 101, 102, 103, 105, 106, 107, 108, 109, 110; the realizations present in all of keys HDHost, HDSingle,
  HDPops and HDAssumed), drawn from the `\<Key>CommonHzeroComb` and `\<Key>CommonfAGNComb` posteriors, so that the widths compare;
  in Fig. 7 every curve is combined over the realizations of its own key (each its own number, below). Posterior densities
  normalized, units on the y axis.
- Legend (panel (a); panel (c) the same analyses and styles; the colours and line styles of every figure, block `style` at the top of this file):
  "population assumed" (short-dashed, sky blue; the galaxy class's mass and spin distribution assumed for both classes, f_AGN
  inferred: keys `HDAssumed`, `ObsAssumed`, the experiment's sets peak_f0p30_s1 and obslike_f0p30_s1), "single population"
  (long-dashed, reddish purple; `HDSingle`, `ObsSingle`), "host-dependent populations" (long-dash-dotted, orange; `HDHost`, `ObsHost`). Red tones
  (same line styles) while a key is a placeholder. Until 26 Nov: dotted, dashed, solid in sky blue, reddish purple, bluish green.
- Fig. 6: population assumed (short-dashed; over the 10 common realizations: `\HDAssumedCommonHzeroComb` = 71.3^{+0.7}_{-0.6} (real), half-width `\HDAssumedCommonHzeroCombHalfWid` = 0.66 (real), input at `\HDAssumedCommonHzeroCL` = \ensuremath{>}99.99% (real); `\HDAssumedCommonfAGNComb` = 0.355^{+0.029}_{-0.029} (real), input at `\HDAssumedCommonfAGNCL` = 99.8% (real); the key's own 10 realizations give `\HDAssumedHzeroComb` = 71.3^{+0.7}_{-0.6} (real), not drawn); single population (long-dashed; over the 10 common realizations: `\HDSingleCommonHzeroComb` = 68.2^{+0.6}_{-0.6} (real), half-width `\HDSingleCommonHzeroCombHalfWid` = 0.61 (real), input at `\HDSingleCommonHzeroCL` = 82% (real); `\HDSingleCommonfAGNComb` = 0.358^{+0.028}_{-0.029} (real), input at `\HDSingleCommonfAGNCL` = 99.91% (real); the key's own 10 realizations give `\HDSingleHzeroComb` = 68.2^{+0.6}_{-0.6} (real), not drawn); host-dependent populations (long-dash-dotted; over the 10 common realizations: `\HDHostCommonHzeroComb` = 67.7^{+0.6}_{-0.5} (real), half-width `\HDHostCommonHzeroCombHalfWid` = 0.57 (real), input at `\HDHostCommonHzeroCL` = 1.4% (real); `\HDHostCommonfAGNComb` = 0.318^{+0.025}_{-0.025} (real), input at `\HDHostCommonfAGNCL` = 76% (real); the key's own 10 realizations give `\HDHostHzeroComb` = 67.7^{+0.6}_{-0.5} (real), not drawn). Axes: (a) H0 [66.2, 73.3], (c) f_AGN [0.254, 0.428], each holding every curve to its 0.05% and 99.95% quantiles (no curve cropped). (b) combines the 10 realizations of key HDHost (100, 101, 102, 103, 105, 106, 107, 108, 109, 110), which are the common realizations.
- Fig. 7: population assumed (short-dashed; `\ObsAssumedHzeroComb` = 68.4^{+0.5}_{-0.5} (real), `\ObsAssumedfAGNComb` = 0.306^{+0.017}_{-0.017} (real); 15 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115]; real); single population (long-dashed; `\ObsSingleHzeroComb` = 67.6^{+0.6}_{-0.6} (real), `\ObsSinglefAGNComb` = 0.311^{+0.022}_{-0.021} (real); 10 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110]; real); host-dependent populations (long-dash-dotted; `\ObsHostHzeroComb` = 67.8^{+0.7}_{-0.7} (red), `\ObsHostfAGNComb` = 0.300^{+0.025}_{-0.025} (red); 10 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110]; red placeholder). Axes: (a) H0 [66.1, 69.6], (c) f_AGN [0.241, 0.365], each holding every curve to its 0.05% and 99.95% quantiles (no curve cropped). (b) combines the 10 realizations of key ObsHost (100, 101, 102, 103, 105, 106, 107, 108, 109, 110).
- (b) Joint posterior of the AGN offsets of the mass peak and of the spin mean, host-dependent populations, combined over
  realizations, 90% highest-density region (`\HDHostDmuGComb`, `\HDHostDmuChiComb` / `\ObsHost...`), filled, outline in the
  analysis's line style. Black "+": input (5, 0.10); black "x": no offset (0, 0); gray dotted lines at zero.
- Input lines (black dashed) stop below the legend. The observed-like spectrum has `\ObsPeakFrac` of the mergers in its Gaussian
  peak but `\ObsHDDetPeakShare` of the detected ones (`\MockHDDetPeakShare` for the peak-dominated spectrum).
<!-- end fig6_fig7_host_dependent -->

<!-- fig8_summary: written by scripts/make_figures.py; do not edit -->
## Fig. 8 `fig8_summary` (written by the figure script from values.json and placeholder_results.json)

- One row per analysis in the order of Sec. IV, grouped under the subsection titles of Sec. IV read from `main.tex` (bold). Each row: the
  median (marker) and 90% interval (bar) of the posterior combined over the realizations of its key (`\<Key>HzeroComb`,
  `\<Key>fAGNComb`); black when the key is a production result, red while a placeholder. Realization A is not drawn. Black dashed:
  inputs. "not inferred": f_AGN is not a parameter of that analysis. The last two groups use mergers with host-dependent populations,
  the others mergers with equal populations; no row label repeats its heading.
- "Known population and complete catalogs": "both catalogs" (`KnownBoth`, 20 realizations, real); "galaxy catalog alone" (`KnownGal`, 5 realizations, real); "AGN catalog alone" (`KnownAGN`, 5 realizations, real); "no catalog" (`KnownNone`, 5 realizations, real).
- "Flux-limited catalogs": "$m<21$, number densities known" (`FluxTwentyOne`, 5 realizations, real); "$m<20$, number densities known" (`FluxTwenty`, 5 realizations, real); "$m<19$, number densities known" (`FluxNineteen`, 5 realizations, real); "$m<18$, number densities known" (`FluxEighteen`, 5 realizations, real); "$m<18$, number densities inferred" (`FreeEighteen`, 3 realizations, real).
- "An unknown population": "single population, both catalogs" (`SingleBoth`, 10 realizations, real); "single population, no catalog" (`SingleNone`, 10 realizations, real).
- "Populations that depend on the host": "population assumed, both catalogs" (`HDAssumed`, 10 realizations, real); "single population, both catalogs" (`HDSingle`, 10 realizations, real); "host-dependent populations, both catalogs" (`HDHost`, 10 realizations, real); "single population, no catalog" (`HDNone`, 5 realizations, real).
- "A mass spectrum like the observed one": "population assumed, both catalogs" (`ObsAssumed`, 15 realizations, real); "single population, both catalogs" (`ObsSingle`, 10 realizations, real); "host-dependent populations, both catalogs" (`ObsHost`, 10 realizations, red placeholder); "single population, no catalog" (`ObsNone`, 10 realizations, real).
- "population assumed, both catalogs" (23 Nov, heading both host-dependent groups): the galaxy class's mass and spin distribution
  assumed for both host classes, f_AGN inferred (the experiment's sets peak_f0p30_s1 and obslike_f0p30_s1).
- The AGN catalog alone lies at the upper prior edge (`\KnownAGNHzeroComb`) and is marked by an arrow and the text "at the prior edge,
  100" (the number is `\PriorHzeroHi`, read by the figure script; the figure check confirms that the interval's upper end rounds to it).
- Axes H0 [60, 84], f_AGN [0, 1]. Text 10 pt at print size. Size 7.00 x 6.87 in.
<!-- end fig8_summary -->

<!-- fig9_validation: written by scripts/make_figures.py; do not edit -->
## Fig. 9 `fig9_validation` (all real; written by the figure script from values.json and placeholder_results.json)

- The paper's Fig. 10. Every curve is combined over the realizations of its key (log-likelihoods summed for grids, product of kernel densities for nested runs): (a) population known 20 (`\NrealKnown`), single population 10 (`\NrealSingle`), host-dependent populations 10 (`\NrealHD`); (b) input 0 5, input 0.10 5 (`\NrealCtrl`), input 0.30 20 (`\NrealKnown`). Real curves in the colours and line styles of block `style`, placeholders in red tones (same line styles). 26 Nov: every in-figure label points at its curve with a thin leader line; the three analyses of (a) differ in colour and line style (until 26 Nov two of them were green).
- (a) H0 posteriors with both catalogs: population known (solid, bluish green, `\KnownBothHzeroComb` = 67.9^{+0.4}_{-0.4} (real), input at the `\KnownBothHzeroCL` = 47% (real) level; real (production: 20 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120] of `known_population/both_catalogs/complete/equal_populations/realization_{R}`; realizations 111, 112, 113, 114, 115, 116, 117, 118, 119, 120: `known_population/both_catalogs/complete/equal_populations/realization_{R}_nside32` (stage X, the same analysis and settings))), single population (long-dashed, reddish purple, `\SingleBothHzeroComb` = 68.1^{+0.6}_{-0.6} (real); real (production: 10 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110] of `single_population/both_catalogs/complete/equal_populations/realization_{R}`)), host-dependent populations on host-dependent mergers (long-dash-dotted, orange, `\HDHostHzeroComb` = 67.7^{+0.6}_{-0.5} (real); real (production: 10 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110] of `host_dependent_populations/both_catalogs/complete/host_dependent/realization_{R}_unif_then_rslice`)). Labels: "population known", "single population", "host-dependent populations". Axis [65.3, 70.7]. Black dashed: input `\MockHzero` = 67.74 (real).
- (b) f_AGN posteriors of one analysis, population known with both catalogs (solid, bluish green, all three curves), on the sets with input 0 (`\CtrlZerofAGNComb` = 0.007^{+0.017}_{-0.006} (real), 90% upper limit `\CtrlZerofAGNCombUL` = 0.019 (real); real (production: 5 realizations [100, 101, 102, 103, 105] of `two_tracers_one_population/both_catalogs/complete/peak_f0p00_s0/realization_{R}`)), 0.10 (`\CtrlTenthfAGNComb` = 0.104^{+0.033}_{-0.031} (real), input at the `\CtrlTenthfAGNCL` = 15% (real) level, input `\MockfAGNTenth`; real (production: 5 realizations [100, 101, 102, 103, 105] of `two_tracers_one_population/both_catalogs/complete/peak_f0p10_s0/realization_{R}`)) and 0.30 (`\KnownBothfAGNComb` = 0.294^{+0.019}_{-0.019} (real); real (production: 20 realizations [100, 101, 102, 103, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120] of `known_population/both_catalogs/complete/equal_populations/realization_{R}`; realizations 111, 112, 113, 114, 115, 116, 117, 118, 119, 120: `known_population/both_catalogs/complete/equal_populations/realization_{R}_nside32` (stage X, the same analysis and settings))); the curves stand apart by position, each labelled "input 0", "input 0.10", "input 0.30" with a leader line; black dashed lines at the three inputs. Axis f_AGN [-0.005, 0.40]. (Until 26 Nov: solid, dashed, dash-dot.)
- The two control sets. Input 0: the experiment's f = 0 set (peak_f0p00_s0: every merger hosted by a galaxy, the events of Galhosted) analysed with both catalogs and f_AGN free (two_tracers_one_population = population known, both catalogs), on the experiment's injection lane of the peak family (injections_targeted_peak.h5, 2.5e8 draws) instead of the realization's record lane; the experiment's five realizations. Input 0.10: the experiment's f = 0.10 set (peak_f0p10_s0, events_fagn0p10_corepop.h5) analysed with both catalogs and f_AGN free (two_tracers_one_population), on the peak family's injection lane (injections_targeted_peak.h5, 2.5e8 draws); the experiment's five realizations.
<!-- end fig9_validation -->
