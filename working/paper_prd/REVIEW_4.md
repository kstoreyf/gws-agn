# REVIEW 4 of `main.tex` (independent read, 6 Dec 2026)

Reviewed: `main.tex` (1711 lines, built 6 Dec 05:29) and `main.pdf` (20 pages), the ten figures, `values/results_macros.tex`,
`values/values.json`, `refs.bib`, `notes/PRIOR_WORK_VERIFIED.md`, `notes/CITATION_CHECKS.md`, `figures/CAPTION_FACTS.md`,
`notes/OWNER_STYLE_DETAILS.md`. Not opened: the earlier reviews, `REVISION_DECISIONS.md`, `DESIGN.md`, `PAPER_SKELETON.md`,
`GAPS.md`, `CHECKPOINT.md`. Standards: the skills `astro-paper-style` and `physics-first-results`, and the owner's style note.

What I did beyond reading. A scratch build with `~/bin/tectonic` (text identical to the shipped PDF apart from the date).
A script that lists the 471 result macros the text uses with their values and comments. `pdftotext` on the paper and on each
figure PDF. I read two docstrings of `scripts/run_posteriors.py` and `scripts/build_values.py` to learn how realizations are
combined, and I read the `summary.json` of thirty production runs (read only) to compute three paired differences that the paper
does not quote. Those numbers are marked "my arithmetic" below; they are not macros and must go through the chain before use.
I did not run the numbers chain, the audit script or any job, and I changed no file but this one.

Line numbers are those of `main.tex`. Figure numbers are the paper's (Fig. 3 is `fig_classes`, Fig. 4 is `fig3_flux_limits`,
Fig. 5 `fig4_densities`, Fig. 6 `fig5_population`, Fig. 7 `fig6_host_dependent`, Fig. 8 `fig7_observed_like`, Fig. 9
`fig8_summary`, Fig. 10 `fig9_validation`).

---

## 1. Verdict

1. The physics is sound inside the idealized simulation the paper describes: the mixture likelihood, the rate-per-host identity
   and its slope, and the chain of analyses as limits of one likelihood are correct, and I found no number in the text or in a
   figure that disagrees with `values/results_macros.tex`.
2. It is not ready for a referee. Two captions describe line styles that the figures do not have, the text misstates how
   realizations are combined in every sampled analysis and what the "combined" Bayes factor is, and several sentences of the
   abstract and the Conclusions claim more than the body supports.
3. The weakest point is the weight put on credible levels of H0 in combined posteriors whose 90% half-widths are 0.4 to
   0.6 km/s/Mpc. The paper's own test shows that halving the sky pixels raises H0 by 0.31 to 0.39 and puts the input at the 93%
   level in the proof-of-principle analysis; the pixels are 1.8 degrees wide where a merger is localized to 1.0 to 2.4 degrees.
   The central claim (a single inferred population removes the bias) rests on an 82% level under that uncertainty, while the
   clean number, the shift between two analyses of the same mergers, is quoted for the assumed population (3.6) and not for the
   single one (0.4 by my arithmetic).
4. The second weakness is scope stated too late: the two host classes differ only by a shift of the mass peak and of the spin
   mean, every other population parameter is shared and held at its input in every analysis, the mergers lie at z below 0.31
   with distance errors of 11%, and the "assumed" population is the true one of the galaxy class, which no analyst has. The
   general sentences of the abstract and Conclusions drop these conditions.
5. At 20 pages, about 9000 words of main text and 1750 words of captions, with 24 clauses of the form "with the input at the
   X% credible level", the paper reads as a list of numbers in its second half; a referee will lose the argument in
   Secs. IV E and IV F.

---

## 2. Must fix

Each item: where, the sentence, the numbers, the proposed wording.

### M1. "A single population removes the bias": the claim rests on the wrong number, and one supporting sentence is false

- Lines 67 to 69 (abstract): "Inferring a single population removes that bias, $H_0=68.2^{+0.6}_{-0.6}$".
- Lines 1094 to 1098: "A single population ... shows no such bias in $H_0$. Combined over ten realizations it gives
  $H_0=68.2^{+0.6}_{-0.6}$, with the input at the 82% credible level and inside the 90% interval."
- Lines 1104 to 1107: "an analysis that infers one population with it ... is not biased by a second host class of this kind."
- Lines 1504 to 1505 (Conclusions): "For $H_0$ it is enough that the population is inferred and not assumed."
- Lines 1110 to 1112: "With the populations known the same realizations lie low and high, so the scatter is not owed to the
  inferred population."

Numbers. `\HDSingleHzeroCL` = 82. The Validation (lines 1492 to 1497) says the levels of H0 in combined posteriors carry a
pixel term of 0.31 to 0.39 km/s/Mpc, which is 0.5 to 0.65 of this row's half-width (`\HDSingleCommonHzeroCombHalfWid` = 0.61),
and its sign for these mergers is not measured (it is +0.31, -0.25 and +0.08 on three other sets, lines 1482 to 1487). An
upward shift of that size puts the input outside the 90% interval. So "inside the 90% interval at 82%" cannot carry the claim.

The number that can carry it is the one the paper itself calls clean (line 1496): the change of the H0 median between two
analyses of the same mergers. The paper quotes it for the assumed population (3.6, from 2.2 to 20.2, line 1070) and not for the
single population. My arithmetic, from the medians of the ten `summary.json` files of each analysis:

| same ten realizations, peak-dominated spectrum | median | mean | smallest | largest |
|---|---|---|---|---|
| single population minus populations known | +0.42 | +0.31 | -0.83 | +1.39 |
| host-dependent analysis minus populations known | +0.09 | +0.10 | -0.34 | +0.55 |
| observed-like: single population minus populations known | +0.11 | +0.18 | -0.46 | +0.92 |
| observed-like: host-dependent analysis minus populations known | +0.05 | +0.13 | -0.24 | +0.75 |

So the supported statement is "the single population moves the median of H0 by 0.4 where the assumed one moves it by 3.6",
with a range that includes zero. That is a stronger and safer sentence than the 82% level.

Line 1110 is false for one of the two realizations it speaks of. The lowest (64.2 with the single population) is 64.0 with the
populations known: true. The highest (70.6 with the single population, its 90% interval 68.5 to 72.6, input outside) is 69.2
with the populations known (interval 67.2 to 71.4, input inside). Its shift, +1.39, is the largest of the ten. The source
comment at line 1185 already records that the highest differs between the analyses.

Proposed wording.
- Abstract: "Inferring a single population reduces that shift to 0.4 km/s/Mpc ($H_0=68.2^{+0.6}_{-0.6}$, the input inside the
  90% interval), and returns ..."
- Lines 1094 to 1098: "A single population with its mass and spin parameters inferred moves the median of H0 by [0.4]
  km/s/Mpc from that of the same mergers with the populations known (the median of ten shifts, which run from [-0.8] to [1.4]),
  where the assumed population moved it by 3.6. Combined over ten realizations it gives ..., with the input at the 82% level."
- Lines 1108 to 1112: "Single realizations scatter: the lowest gives $64.2^{+2.1}_{-1.7}$ and the highest
  $70.6^{+2.0}_{-2.0}$, each with the input outside its 90% interval. The lowest is as low with the populations known (64.0);
  the highest gives 69.2 there, so half of its excess comes with the single population."
- Line 1504: "For $H_0$ an inferred population is enough here: ..." followed by the condition of M9.

### M2. The abstract's validation clause holds at one pixel size and fails at the next, and the last sentence of the Validation has no number behind it

- Lines 81 to 83: "With the population known, twenty combined realizations hold both inputs inside their 90% intervals; sky
  pixels half as wide move $H_0$ by 0.31 km/s/Mpc."
- Lines 1487 to 1491: "the finer pixels give $H_0=68.3^{+0.5}_{-0.5}$, with the input at the 93% credible level and outside
  the 90% interval, whereas the pixels used throughout give $67.9^{+0.4}_{-0.4}$ ... at the 47% level."
- Lines 1495 to 1497: "The credible levels of $H_0$ quoted for combined posteriors carry this term; the differences between
  two analyses of the same mergers do not."

Numbers. 0.31 is 0.7 of the combined half-width 0.45 (`\KnownBothHzeroCombHalfWid`); the abstract anchors it to nothing. The
series of lines 1466 to 1480 is -0.57 at twice the pixel width, +0.31 to +0.39 at half, +0.23 (from -0.44 to +0.90) at a
quarter: the answer moves by more between the paper's pixels and the next finer ones than the combined half-width, and the range
at a quarter width is too wide to say that it "levels off" (line 1479). The reader is left to conclude that the pixels used
throughout are not the converged ones and that the converged proof-of-principle analysis has its input at the 93% level. The
second clause of line 1496 is asserted: the pixel test is run only with the population known, and no difference of two
analyses is measured at two pixel sizes.

Proposed wording.
- Abstract: "With the population known, twenty combined realizations give $H_0=67.9^{+0.4}_{-0.4}$ and
  $f_{\rm AGN}=0.294^{+0.019}_{-0.019}$, both inputs inside; with sky pixels half as wide $H_0$ rises by 0.31, two thirds of
  that half-width, and the input lies at the 93% level."
- Lines 1495 to 1497: "A credible level of $H_0$ in a combined posterior is therefore uncertain by a shift of 0.3 to 0.4
  km/s/Mpc, of either sign; a level between about 60% and 97% does not say on which side of the 90% interval the input lies.
  The shifts between two analyses of the same mergers use the same pixels in both; their dependence on the pixel size is not
  measured here." Better: measure it on five realizations (assumed minus known at the two pixel sizes) and replace the last
  sentence by the number.
- State the pixel width in degrees beside the localization (Sec. III B or Appendix A): $N_{\rm side}=32$ is 1.8 degrees, the
  one-sigma sky errors are 1.0 to 2.4 degrees.

### M3. How realizations are combined is misstated for every sampled analysis

- Lines 363 to 366: "The realizations of a set share one input, so their log-likelihoods add, and we quote the combined
  posterior with the credible level at which the input lies".

What is done (`scripts/run_posteriors.py`, docstring of `combined`; `figures/CAPTION_FACTS.md`, Fig. 10 entry): log-likelihoods
are summed only where the posterior is on a grid (population or populations known, two parameters). Where it is sampled (single
population, host-dependent analysis, number densities inferred: six, eight and four parameters) the combined posterior of a
parameter is the product of kernel density estimates of its one-dimensional marginals. That is not the marginal of the summed
log-likelihood when parameters are correlated: with no catalog the paper gives $r=-0.8$ between H0 and the mass peak (line
1013), so "single population, no catalog, $66^{+4}_{-4}$" is the product of ten broad marginals, not the joint constraint. It
is a legitimate posterior (each realization keeps its own nuisance parameters), and it is wider than the joint one, but the
sentence says something else. It affects ten rows of Table III, Figs. 7, 8, 9 and 10(a), and the abstract's lines 67 to 77.

Proposed wording: "The realizations of a set share one input. Where the posterior is evaluated on a grid (population or
populations known) their log-likelihoods are added. Where it is sampled, we multiply the marginal posteriors of each parameter
over the realizations; this leaves the other parameters free in each realization and is wider than the joint combination where
parameters are correlated, as the mass peak and $H_0$ are with no catalog. We quote the combined posterior with the credible
level at which the input lies, ..."

### M4. Fig. 3 caption names line styles that the figure does not have

- Lines 745 to 751: "host class unknown (circles, solid line); host class known (triangles, dotted line); host-dependent
  populations ... (squares, dashed line) and with twice those offsets (diamonds, dashed line) ... The horizontal lines are no
  catalog (long dashes) and the galaxy catalog alone at $f_{\rm AGN}=0$ (short dashes)."

Render (`fig_classes.png`, and `CAPTION_FACTS.md`, which records the change of 26 Nov): host class known is black with long and
short dashes; no catalog is gray and dotted; the galaxy catalog alone is blue and dashed; squares and diamonds are joined by
brown dash-dotted lines. "Dotted" and "long dashes" are attached to the wrong objects.

Proposed wording: "host class unknown (circles, solid line); host class known (triangles, long and short dashes); ...
(squares) and with twice those offsets (diamonds), both joined by dash-dotted lines ...; and host-dependent populations
inferred with $H_0$ (open square). The horizontal lines are no catalog (dotted) and the galaxy catalog alone at
$f_{\rm AGN}=0$ (dashed)."

### M5. Fig. 4(b) caption swaps the two prediction curves

- Lines 870 to 872: "dotted for the complete catalogs, solid for $m<20$ and dash-dotted for $m<18$."

Render and legend: dash-dotted is $m<20$, solid is $m<18$ (`CAPTION_FACTS.md` agrees). With the caption as written, the next
sentence ("The $m<18$ points depart from their curve") sends the reader to the dash-dotted curve, from which the diamonds
depart less (0.39 against 0.415 at twice the density) than from their own solid curve (0.44).

Proposed wording: "dotted for the complete catalogs, dash-dotted for $m<20$ and solid for $m<18$."

### M6. The fraction: the abstract implies a reading that the body withdraws, and "returns the input fraction" hides a companion number

- Lines 67 to 69: "and returns $f_{\rm AGN}=0.358^{+0.028}_{-0.029}$, where AGN host 0.364 of the detected mergers."
- Lines 1127 to 1131: "We read the returned fraction as that of the detected mergers ... The reading does not carry over to
  the observed-like spectrum".
- Lines 1178 to 1180: "The analysis returns the input fraction, $f_{\rm AGN}=0.318^{+0.025}_{-0.025}$ with 0.30 at the 76%
  credible level".
- Lines 1131 to 1133: "with the populations known the same mergers give $f_{\rm AGN}=0.317^{+0.016}_{-0.016}$, with the input
  at the 92% credible level and outside the 90% interval."
- Lines 84 to 86 and 1505 to 1507: the general rule ("it needs one population per kind when most mergers lie in the feature
  that differs").

Numbers. (a) The abstract sets the returned 0.358 beside the detected 0.364 as if one explained the other. With the
observed-like spectrum AGN host 0.336 (from 0.323 to 0.360) of the detected mergers and the two one-population analyses return
$0.306\pm0.017$ and $0.311^{+0.022}_{-0.021}$: neither returns the detected fraction. The body says so; the abstract does not.
(b) The host-dependent analysis (0.318) and the analysis given the true populations (0.317) have the same median, 0.017 above
the input. One is called a return of the input (76%) and the other is outside its 90% interval (92%); the difference is the
width of the interval, not where the posterior sits. (c) The rule of the last sentence of the abstract rests on two mass
spectra (0.97 and 0.45 of the detected mergers in the peak) and on no mechanism, since the one offered is withdrawn.

Proposed wording.
- Abstract: "... and returns $f_{\rm AGN}=0.358^{+0.028}_{-0.029}$, above the input." Last sentence: "With 0.90 of the mergers
  in the feature that differs, the fraction hosted by each kind needs one population per kind; with 0.092 a single population
  returns it."
- Lines 1178 to 1180: "The analysis returns $f_{\rm AGN}=0.318^{+0.025}_{-0.025}$, with 0.30 at the 76% credible level; the
  populations known give the same median with a narrower interval (Sec. ...), so these ten realizations lie 0.017 above the
  input in both."
- Lines 1346 to 1350: add "(with the populations known, which is not a row of the figure, the input lies at the 92% level)".
- Lines 1286 to 1289: give the detected fraction beside the single population's 0.311 as line 1269 does for the assumed one.

### M7. "H0 leaves the input in two cases" is contradicted twice by the paper

- Lines 1339 to 1343: "$H_0$ leaves the input in two cases, and in each the analysis lacks something that the mergers have".
- Lines 1369 to 1371 (Fig. 9 caption): "The input of $H_0$ lies outside the 90% interval only in the two rows with the
  population assumed."

Numbers. Sec. IV D (lines 1027 to 1031): the mass spectrum alone with a uniform redshift distribution gives $57^{+6}_{-6}$,
input at the 99.7% level. Validation (line 1488): the finer pixels give 68.3, input at the 93% level. In the caption the two
"only" rows leave out the AGN catalog alone, which is in the same figure at the prior edge (`\KnownAGNHzeroCL` above 99.99).
The body counts the AGN catalog alone and one assumed population as its two cases; the caption counts the two assumed rows; the
two counts do not name the same things.

Proposed wording. Line 1339: "Among the rows of Fig. 9, $H_0$ leaves the input where the analysis lacks something that the
mergers have: the AGN catalog alone ..., and an assumed population ... (both spectra). A third case is not a row: the mass
spectrum alone with a redshift distribution that is not that of the hosts (Sec. IV D)." Caption: "Apart from the AGN catalog
alone, the input of $H_0$ lies outside the 90% interval only in the two rows with the population assumed."

### M8. The "combined" Bayes factor is a sum of ten, and the method sentence cannot describe how the large ones are obtained

- Lines 360 to 363: "for nested analyses the Bayes factor is the Savage--Dickey ratio of the prior to the posterior density at
  the nested value."
- Lines 1325 to 1329: "$\log_{10}\mathcal{B}=38$ for the ten realizations combined, against 48".
- Table III, last column, and its caption (lines 651 to 655).

What is done (`build_values.py`, the docstring that defines `<pre>LB<Min|Max>`): each realization's value is the difference of
the nested-sampling log-evidences of the two analyses, and the "combined" value is the sum of the ten. I summed the ten
differences from the run summaries: 48.40 and 37.61, the two macros. A posterior density that is $10^{-8.4}$ of the prior at
zero offsets cannot be read from samples, so the Savage--Dickey sentence does not describe these. And a sum of ten Bayes
factors is the Bayes factor of the ten data sets only if each has its own offsets; with shared offsets the prior volume is paid
once, not ten times. No numerical uncertainty is given: the summaries record about 0.19 in $\log_{10}$ on each difference
(0.6 on the sum), which matters for the smallest value, 0.65.

Proposed wording. Lines 360 to 363: "Posteriors and evidences come from grids or from nested sampling [ref]. Between an
analysis and one contained in it, the Bayes factor is the ratio of their evidences; on a grid we take it as the Savage--Dickey
ratio ..." (this also removes "nested" in two senses from one sentence). Line 1325: "The $\log_{10}$ Bayes factors of the ten
realizations lie between 0.65 and 7.7 and sum to 38, against 2.5 to 8.4 and 48 ..." Table III: head the column "sum of
$\log_{10}\mathcal{B}$" and say so in the caption; give the uncertainty of one nested-sampling value.

### M9. The general sentences drop the condition under which they were tested

- Lines 84 to 85: "A dark siren measurement with two kinds of host must infer the population with $H_0$."
- Lines 1504 to 1505: "For $H_0$ it is enough that the population is inferred and not assumed."
- Against lines 1100 to 1103: "What is inferred is the location and the width of the mass peak and of the spin distribution;
  the power law with its mass limits, the fraction of mergers in the peak and the mass ratio distribution are common to the two
  classes here and stay at their inputs".

The simulated classes differ by two shifts; the single population has four free parameters; the rest of the spectrum, the rate
per host and $\Omega_m$ are held at their inputs in every analysis (lines 197, 356 to 359). "Enough" and "must" are tested for
that case alone. The style rule is that the assumption travels with the number in the same sentence.

Proposed wording. Line 1504: "For $H_0$ it is enough here that the location and width of the peak and of the spin distribution
are inferred and not assumed; the two classes share the rest of the spectrum, which stays at its input." Abstract: "When the
hosts differ in the location of a feature, a dark siren measurement must infer that feature with $H_0$."

### M10. "The offsets are not paid for in H0" is not what the next sentence shows

- Lines 1187 to 1194: "In one realization of 1000 mergers the offsets are not paid for in $H_0$. The 90% half-width of $H_0$ is
  1.7 [1.4, 2.1] ... against 1.6 [1.4, 2.1] with the populations known and 1.9 [1.5, 2.0] for the single population ... The
  single population therefore needs 1.3 [0.9, 1.8] times as many mergers".

Against the populations known, inferring the six population parameters does widen H0 (1.7 against 1.6). What the numbers show
is that it is narrower than the single population (1.9), with a range of the ratio that contains one.

Proposed wording: "Inferring the two offsets does not widen $H_0$ against the single population: the 90% half-width is 1.7
[1.4, 2.1] km/s/Mpc ..., against 1.9 [1.5, 2.0] for the single population and 1.6 [1.4, 2.1] with the populations known. In
the mean the single population needs 1.3 [0.9, 1.8] times as many mergers for the same half-width."

### M11. "A number of a single realization is of the same one throughout" is not true of the Monte Carlo tests

- Lines 403 to 404: "A figure or a number of a single realization is of the same one throughout, the reference realization."
- Lines 1449 to 1453 and 1661 to 1666: the scatter of the H0 median for mergers all hosted by AGN (0.25 and 0.13; variances
  10.9 and 4.9) is of another realization (`values.json`: "seed 103"), and it is set against the half-width 0.8 of the
  reference realization.
- Fig. 4(b) caption (line 862, "the reference realization") and lines 887 to 894: the complete-catalog points and the numbers
  0.000, 0.093 and 0.132, and the redraw tests of lines 1442 to 1448, were run on an earlier draw of the mergers of the same
  catalogs (`events.h5`, 705 galaxy-hosted and 295 AGN-hosted, against 702 and 298 in the set every other analysis uses;
  `CAPTION_FACTS.md`, Fig. 1 entry). Most mergers are the same; I did not count how many differ.

Proposed wording. Line 1449: "For mergers all hosted by AGN (of another realization), ..."; the same at line 1661. For the
earlier draw, either rerun the two complete-catalog points on the present set or weaken line 403 to "unless stated otherwise"
and say in the caption of Fig. 4 that the circles are of an earlier draw of the mergers.

### M12. Two sentences of the Conclusions rest on nothing in the paper

- Lines 1534 to 1535: "each further feature of the spectrum is a ruler that a second host class can displace." No analysis has
  a second feature. Use the interpretive register: "we argue that each further feature ...".
- Lines 1522 and 1536 to 1538: "Four inputs set these numbers ... The third is the redshift precision of the catalogs". The
  redshift error is never varied in the paper; the sentence reports a result of Ref. [Pouw]. Write "Three inputs set these
  numbers" and move the redshift error to the list of what the simulation did not test (line 1546), or say "we did not vary
  it".

---

## 3. Should fix

Structure and length.

S1. Secs. IV E (1209 words) and IV F (680 words) are lists of numbers. Lines 1251 to 1299 are one paragraph of 49 source lines
    with about 35 numbers, most of them rows of Table III. Put the credible level of the input in Table III (one small column
    per parameter, or the level in parentheses under each value) and delete the 24 clauses "with the input at the X% credible
    level" from the prose except where the level is the point (lines 1067, 1097, 1124, 1133, 1265).
S2. Validation, lines 1462 to 1497: 320 words and 25 numbers on the pixel size, among them the variance of the Monte Carlo sum
    (2.2 to 4.1), which is a diagnostic with no physical meaning for the reader. Keep four sentences in the main text (the
    shift, what it is in units of the half-widths, the level it gives, that its sign differs between sets) and move the series
    at twice, half and a quarter of the width to Appendix A.
S3. Sec. IV E order. Its first paragraph promises three results (bias, its removal, the differences and the fraction). The
    fraction (lines 1123 to 1134) is then discussed before the host-dependent analysis is introduced (line 1165), and the
    probabilities of an AGN host (lines 1204 to 1228) come after the half-widths. Order: assumed, single, host-dependent (H0);
    then the fraction for all three; then offsets and Bayes factor; then what it costs.
S4. Abstract: ten sentences, about 295 words (313 `pdftotext` tokens), 21 numbers, five sentences opening with "With". The
    skill's form is six to eight sentences. Drop sentence 2's second half, merge sentences 9 and 10, and give units after the
    first value ("instead of 3.6", "a half-width of 1.6" have none).
S5. Floats trail their first citation by one to three pages throughout (Table I cited p. 2, lands p. 5; Fig. 3 cited p. 6,
    lands p. 9). Fig. 9 (cited in Sec. IV G, p. 14) lands on p. 16 inside the Conclusions, and Fig. 10 (Validation, p. 14) on
    p. 17 after the Conclusions, beside Appendix A. The build log has four "A float is stuck" warnings (input lines 457 and
    623). Eleven of thirteen floats are full width; Fig. 9 alone is 6.4 in high.
S6. Method against appendix: the Method has six display equations, the two appendices three. Eq. (4) (the normalization) and
    Eq. (6) (used once, line 342) can be inline or move to Appendix A; keep Eqs. (1), (2), (3), (5).
S7. Validation is 833 words against 4373 for Results; much of the recovery material sits in Results as levels. With S1 done,
    the Validation can state the recovery once, with the table.

Figures and captions.

S8. Fig. 3 carries results of three subsections (IV B, IV E, IV F) and is cited in IV B before host-dependent populations are
    introduced; its caption is 275 words. In panels (a) and (b) the points of one fraction are spread by up to 0.05 while
    0 and 0.1 are only 0.1 apart, so the triangle of $f=0$ (drawn at 0.03) and the circle of $f=0.1$ (drawn at 0.07) cannot
    be told to which fraction they belong. Move panel (c) to Sec. IV E as its own figure, and space the fractions evenly.
S9. Fig. 9: the markers are about 0.8 km/s/Mpc and 0.05 in the fraction wide, because the axes (60 to 84, 0 to 1) are set by
    the four wide rows. They hide the 90% intervals of the eight H0 rows with half-widths of 0.4 to 0.65 (every row the
    argument turns on) and of twelve of the thirteen rows of the fraction. The figure cannot show its own closing claim (which
    rows have the input outside). Use small markers with capped bars, and an axis of about 64 to 73 with the wide rows cut by
    arrows and labeled.
S10. Fig. 4(b): at the input density the filled circle (complete, normalized to $z=5$) sits at 0.24 and the open one
    (normalized to $z=1.10$) at 0.27, with no word about it. A reader takes it as a failure of the normalization where nothing
    was changed. (`values.json`: the $z=5$ runs represent the complete catalogs by nominal magnitude limits of 24 and 25.) Say
    it in one clause or drop the $z=5$ series and keep its number in the text.
S11. Fig. 1 caption does not say that (a) and (b) show the mergers with equal populations and (c), (d) another set; "dashed
    arcs" are dotted in the render; the label "(b)" sits in the lower sub-panel.
S12. Table III, half-width of "population assumed" (3.3): a mean that includes a realization at the prior edge (13). By the
    rule for posteriors at a boundary, print the median of the ten or the mean of the nine and keep the caption's sentence.
S13. Legend against caption, Fig. 3: the legend says "host-dependent populations" for the open square and "populations known,
    ..." for the squares; the caption says "host-dependent populations inferred with $H_0$" and "host-dependent populations
    with ... both with the populations known". Use the legend's words in the caption.

Names (one name per object).

S14. "Host-dependent populations" names both a set of mergers and an analysis (Table III has it as a block heading and as a
    row under it; Fig. 10 caption: "host-dependent populations ... on mergers with host-dependent populations"). Keep it for
    the mergers; call the analysis "one population per host class" (the abstract's words) or "two inferred populations".
S15. "Population known", "populations known", "population assumed", "known population" differ by a letter or by word order and
    mean three analyses (25, 20, 25 and 9 occurrences). At least make the plural unmistakable ("both populations known").
S16. The host class has four names: "host class" (57), "kinds of host" (abstract, lines 84 to 86), "classes of object" (line
    1503), "channels" (line 168, where "channel" otherwise means formation channel, line 1084).
S17. "Hold" is used in five senses (41 lines): a parameter held at a value; a catalog holds hosts; the peak holds 0.90 of the
    mergers; an analysis "holds the input" (lines 81, 1288, 1344, 1346, 1398, 1435); "held against that input" (line 1381).
    Keep "held at" for fixed parameters and write "the input lies inside the 90% interval". "Returns" likewise (lines 713, 985
    against 1062, 1178).
S18. "Peak-dominated" and "observed-like" appear in the captions of Table I (line 371) and Fig. 1 (line 418) before Sec. III C
    defines them; "a mass spectrum like the observed one" (6) and "observed-like spectrum" (13) alternate. "Injections" (13)
    and "simulated signals" (1) are one object.
S19. "Assigns each merger to a galaxy catalog or an AGN catalog" (lines 59, 174): the likelihood is a mixture and assigns
    nothing. "Weighs each merger between ..." or "lets each merger be hosted by a galaxy or an AGN".

Prose (the skill's structural tells first).

S20. One sentence frame carries the paper: "With X, Y gives Z, against W." 52 of about 413 sentences open with "With" (five of
    the abstract's ten), "against" occurs 44 times, "gives" 42, and "we find" 11. Vary the frame; use "we find" for the
    measurements.
S21. The pseudo-cleft "What X is Y" opens six sentences (lines 312, 695, 779, 883, 1024, 1100) and closes four more (947,
    1352, 1519, 1553).
S22. Words of the style skill's own outline surface in the Conclusions: "Four inputs set these numbers" (1522), "The step
    change is the fifth observing run" (1554, with no date), "Two effects stay open" (1558); and "the proof of principle"
    (178). Write the content without the scaffold.
S23. Phrases whose sense the reader has to build: "the mass scale returns part of the information it gave" (984), "gives back
    part of its $H_0$ information" (182), "$H_0$ is spared" (961), "$H_0$ leaves the input" (1339), "the offsets are not paid
    for" (1187), "the worth of the class alone" (1553), "its place belongs to the mergers drawn" (1459), "the likelihood meets
    what the simulation did not test" (1547), "a larger $H_0$ taking up part of the doubled density" (933), "the two offsets
    fare differently" (1317), "told apart ... by where they are and by what they are" (1503). Each has a plain form.
S24. Mechanisms stated as fact, without "we read" or "we argue": lines 615 to 618 (why H0 and the fraction are uncorrelated),
    1030 to 1031 ("a lower $H_0$ accounts for the nearby mergers that are missing"), 1220 to 1224, 1331 to 1334 ("for the same
    reason"), 1534 to 1535. The second needs more than a register: a quarter fewer hosts inside $z=0.046$, where 2.3% of the
    detected mergers lie, moves the combined H0 from 66 to 57; that is the largest shift in the paper after the AGN catalog
    alone and it gets half a sentence.
S25. Line 1108: "the ten realizations scatter about the input by more than their intervals" generalizes from the two extremes
    (wording in M1).
S26. Lines 795 to 797 ("Each factor is the squared ratio of the two mean half-widths before rounding") is bookkeeping, and it
    is needed because the printed half-widths do not reproduce the printed factors: $(1.4/1.1)^2=1.6$ against 1.5 printed,
    $(1.6/1.3)^2=1.5$ against 1.6, $(1.8/1.7)^2=1.1$ against 1.2, $(1.3/1.4)^2=86\%$ against "about 90%". Print the
    half-widths of these sentences with one more digit, or the factors with one significant figure, and drop the sentence.

Missing or unverified.

S27. No data availability statement (the journal asks for one). The acknowledgments have no funding line although the source
    comment at line 1566 speaks of "the award below". The author list is marked incomplete (line 50).
S28. `\cite{KAGRA:2021duu}` (lines 514, 1533): `refs.bib` records that the abstract was not read, and neither notes file
    verifies that the observed-like values of Table II are those of that paper's fit. I recall an index of 3.4 there, not the
    3.5 of Table II; I could not check it from the permitted sources. Verify the five values or say "close to".
S29. "Savage--Dickey" (line 362) and GW170817 (line 112) are named without a citation. BibTeX warns of a missing issue number
    in `Gray:2023wgj`, `Finke:2021aom`, `Dalang:2023ehp` (JCAP needs it).
S30. The source that goes to arXiv: `main.tex` has 37 comment lines with internal notes (lines 1 to 3 still say red numbers are
    unfinished runs; "owner's instruction", line 1565; "audit check J5", line 1089; realization numbers, line 1185), and
    `values/results_macros.tex` (770 kB) carries run paths and the banned vocabulary in 955 comment lines. Ship stripped copies.
S31. The list of what the simulation did not test (lines 1546 to 1549) omits the three largest: localization volumes far larger
    than the simulated ones (1400 galaxies and 17 AGN per volume here), a distance error without the inclination (11%), and
    host classes that differ in more than two shifts.

---

## 4. Consider

C1. Quote the combined rate per host: `\KnownBothRateRatioComb` is $42^{+4}_{-4}$ for an input of 42.8 (level 37%). Sec. IV C
    says the rate is what the mergers measure and gives only the reference realization ($37^{+17}_{-13}$).
C2. Line 889, "moves the median of $f_{\rm AGN}$ by 0.000": the density drops out identically; "does not move it" is truer than
    three decimals of a measurement. The same for "0.145 is the 0.145 that Eq. (5) predicts" (line 902): the prediction is the
    same likelihood grid mapped through the identity, so the agreement is by construction where the mergers lie in the complete
    part. Say that this is a check of the identity on 99% of the mergers.
C3. "No catalog, population known" has three half-widths in the paper: 6.0 (line 697, reference realization), 5.8 (Table III,
    five realizations with three in ten hosted by AGN), 5.5 (line 727, five realizations with none). One clause would stop the
    reader from taking them for a mismatch. The same for the populations known: 1.6 [1.4, 2.1] over ten (line 1190) and
    1.6 [1.4, 1.9] over five (line 1213), 23 lines apart.
C4. The Validation gives the eight levels of the host-dependent analysis for the peak-dominated spectrum only. For the
    observed-like one they are 65, 21, 1.4, 62, 89.9, 58, 7.4, 26 (`values.json`); the spin mean is just inside.
C5. Line 235: "$f_{\rm AGN}$ is the fraction of mergers ... whose host is an AGN" holds per unit observer time only because the
    two classes share one redshift distribution here; with the factor $1/(1+z)$ outside the normalized $p_k$ it is otherwise
    the fraction per unit source-frame time.
C6. The prior on $\Delta\mu_\chi$ is U[-0.05, 0.30], not symmetric about zero as that on $\Delta\mu_{\rm G}$ is; the Bayes
    factors depend on it. One clause on the choice.
C7. Appendix A gives the injection numbers of the equal-population reference set only; the macro comments say the
    host-dependent sets use a separate set of $2.5\times10^8$ draws per realization.
C8. Combined posteriors of sampled analyses use a kernel of 0.3 standard deviations, which widens each marginal by about 4%;
    the docstring records a stability test (medians 67.71 to 67.82 for kernels of 0.1 to 0.6). One sentence in Appendix A.
C9. Fig. 10(a): the solid curve is visibly polygonal at its peak (three grid points across the top).
C10. Confirm the cluster named in the acknowledgments against where the runs were made.
C11. Stale comments that contradict the text: line 73 (1.5 where the macro prints 1.4), line 408 (the figure now labels the
    curves by flux limit), line 626 (says captions do not name line styles; they do).
C12. Line 1479, "it levels off once they are half as wide as ours": the quarter-width range is -0.44 to +0.90; "we do not see
    it grow further" is as much as the numbers say.

---

## 5. Number checks

Every result number in the text is a macro (471 used, all defined in `values/results_macros.tex`; none is `\ph` or `\anc`;
`fallback_macros.tex` is empty), so a text-against-macro mismatch can arise only in hand-typed numerals, in figures, or in
relations between printed numbers. What I checked: (i) all hand-typed numerals (lines 107 to 160, 445 to 446, 1537 to 1544):
they are literature values and agree with the two notes files; (ii) each credible level against the claim it supports (Sec. 2);
(iii) the numbers printed inside figures (Fig. 3(c): 0.30, 0.37, 0.28, 0.51; Fig. 4: 100%, 100%, 99%, 90%, 49%, $z=5$,
$z=1.10$; Fig. 9: 100) against the macros; (iv) positions of markers, intervals and curve peaks in every figure against the
macros, by eye on the PNG; (v) element counts of Fig. 3 (5, 5, 3, 3, 1 in (a); 3, 3, 1, 1 in (b)) and of Fig. 9 (19 rows)
against Table II and Table III; (vi) arithmetic relations (rate ratio 42.8, densities in the two units, Poisson precision 1.6%,
combined widths against single widths over the square root of N, Savage--Dickey value -2.0 against the peak of Fig. 10(b)).

Numeric mismatches between text or figures and the macros file: **none found.** What I did find:

| where | printed | issue |
|---|---|---|
| Fig. 3 caption, lines 745 to 751 | line styles | not those of the render (M4) |
| Fig. 4 caption, lines 870 to 872 | solid, dash-dotted | swapped (M5) |
| lines 790 to 793, 1218, 1296, 803 | factors 1.5, 1.6, 1.2; "about 90%" | not reproducible from the printed half-widths: 1.6, 1.5, 1.1, 86% (S26) |
| lines 1449 to 1453, 1661 to 1666 | 0.25, 0.13, 10.9, 4.9 | another realization than the 0.8 beside them (M11) |
| Fig. 4(b), lines 887 to 894 | 0.000, 0.093, 0.132, the circles | an earlier draw of the mergers (M11) |
| lines 1325 to 1329, Table III | 38, 48 | sums of ten, called "combined" (M8) |
| Table III and ten rows of Fig. 9 | combined intervals | products of marginals, described as summed log-likelihoods (M3) |
| lines 697, 727, Table III | 6.0, 5.5, 5.8 | three sets, one name (C3) |
| line 73 (comment only) | 1.5 | macro prints 1.4 |

Not checked: I did not run `scripts/audit_values.py` or the figure-against-values check; I did not recompute any macro from the
run files except the paired shifts of M1.

---

## 6. Figures and tables, one line each

- Table I (priors): parameters, uniform priors, values when held. Caption self-sufficient and true; uses "peak-dominated" and
  "observed-like" before they are defined.
- Fig. 1 (the simulation): slab of both catalogs with hosts of detected mergers; completeness curves; host redshifts; masses
  and spins by class. True of the render; does not say which set (a), (b) show; arcs are dotted.
- Table II (the simulation): catalogs, flux limits, spectra, offsets, input fractions. Caption true; no interval levels needed.
- Fig. 2 (known population, complete catalogs): joint region of H0 and the fraction; four H0 posteriors. Caption true of the
  render, levels stated, the off-scale curve declared.
- Table III (results by analysis): combined medians and 90% intervals, mean single half-width, summed Bayes factor. Caption
  long (209 words) and honest about unequal N; the Bayes-factor column and the word "combined" need M8 and M3; the 3.3 needs S12.
- Fig. 3 (constraint from each host class): half-width against the fraction for two spectra; probabilities of an AGN host.
  Caption not true of the render in four line styles (M4); too long; horizontal offsets confuse (S8).
- Fig. 4 (flux-limited catalogs): H0 and the fraction against the flux limit; the fraction against the assumed AGN density with
  the identity's curves. Caption swaps two curves (M5); says "the reference realization" of points from an earlier draw (M11);
  silent on the 0.03 offset between the two complete-catalog series (S10).
- Fig. 5 (number densities inferred): joint region of the fraction and the AGN density; posterior of the rate ratio at four
  limits. Caption true of the render; levels stated.
- Fig. 6 (an unknown population): four H0 posteriors; joint region of H0 and the peak location. Caption true; the cut at the
  prior edge is declared.
- Fig. 7 (host-dependent populations, peak-dominated): H0, the two offsets, the fraction for three analyses, combined over ten.
  Caption true of the render; "combined" is a product of marginals (M3).
- Fig. 8 (the same, observed-like): caption true; warns that the widths are not comparable.
- Fig. 9 (summary): median and 90% interval of H0 and the fraction in 19 rows. Caption true except its last sentence (M7); the
  intervals of the narrow rows are hidden behind the markers (S9).
- Fig. 10 (validation): combined H0 posteriors of three analyses; the fraction for inputs 0, 0.10, 0.30. Caption true of the
  render; lands after the Conclusions (S5).

Interval levels are labeled in every caption. All figures are `figure*` at `\textwidth`, drawn at 7.0 in. Posterior axes carry
units. No banned word is rendered in any figure (`pdftotext` on each PDF).

---

## 7. The referee's read

### Abstract and Conclusions against the body

| sentence | body | verdict |
|---|---|---|
| Abstract 3: assumed population gives $71.3^{+0.7}_{-0.6}$ | line 1066, level above 99.99 | supported |
| Abstract 4: single population "removes that bias", 68.2 | 82%; pixel term 0.3 to 0.4; no paired shift | stronger than the test (M1) |
| Abstract 4: "returns 0.358, where AGN host 0.364 of the detected" | reading withdrawn at line 1130 | misleading (M6) |
| Abstract 5: one population per class, "each input inside its 90% interval" | levels 1.4, 76, 33, 69 | supported; the fraction's companion number is 92% (M6) |
| Abstract 6: observed-like, 0.9 instead of 3.6; single returns the input fraction | lines 1256 to 1262, 1286 | supported |
| Abstract 7: flux limits, rate per host | Sec. IV C | supported |
| Abstract 8: twenty realizations hold both inputs; pixels move H0 by 0.31 | 47%, 40%; 93% at finer pixels | true and incomplete (M2) |
| Abstract 9: "must infer the population with $H_0$" | lines 1100 to 1103 | condition dropped (M9) |
| Abstract 10: one population per kind "when most mergers lie in the feature" | two spectra, no mechanism | generalization from two cases (M6) |
| Conclusions 1503 to 1507 | as abstract 9 and 10 | M9, M6 |
| Conclusions 1512 to 1515: 67.7, 5.2, 0.108, each input inside | Sec. IV E | supported |
| Conclusions 1516 to 1518: the inference others leave to future work | notes F1, F9 | supported by the notes |
| Conclusions 1518 to 1520: most of the constraint from AGN-hosted mergers | line 801, about 90% at 0.30, equal populations, this AGN density and bias | supported; say "here" |
| "Four inputs set these numbers" | the third is not varied | M12 |
| "each further feature ... is a ruler" | nothing | M12 |
| 1546 to 1549: what was not tested | | incomplete (S31) |

### Questions a referee in gravitational-wave cosmology would put, most damaging first

1. **Your pixels are as wide as your localizations, and your own test says the answer has not converged. Which H0 is the
   paper's?** Answered in part: Validation, lines 1462 to 1497, gives the shifts and says the levels "carry this term". Not
   answered: why the analysis is not run at the finer pixels, the sign of the term for the host-dependent sets, and whether
   paired shifts are free of it.
2. **One realization in ten lies 3.7 km/s/Mpc below the input with a 90% interval of 62.8 to 66.0 when the analysis is given
   the true populations. Are the single-realization posteriors too narrow?** My arithmetic: the ten medians scatter with a
   standard deviation of 1.7 km/s/Mpc with the populations known and 1.9 with the single population, where the mean 90%
   half-widths are 1.6 and 1.9, that is about 1.0 and 1.1 as standard deviations. A product of posteriors tests where the
   posteriors sit, not how wide they are. Answered in part: lines 1454 to 1460 (redrawing the samples moves that median by
   0.39) and the sentence to be added from the run at four times the samples. Not answered: why a draw that far out appears
   among ten, beyond "the mergers drawn". The same realization has the largest detected AGN fraction of the ten (0.394 against
   a mean of 0.364, `values.json`); that is a lead, not an answer.
3. **The variance of your log-likelihood estimate is 3.6 at the maximum (10.9 for sparse hosts) where the field requires one.
   You test its effect on the two-parameter grid; what bounds it for the six- and eight-parameter sampled posteriors?**
   Answered for grids (Appendix A, lines 1643 to 1674). Nothing answers it for the sampled analyses, which carry the headline.
4. **Who assumes the population of the galaxy-hosted mergers? An analyst who fixes the population takes it from a fit to all
   detected mergers, whose peak is the mixture's (36.8 here), not 35.** The 3.6 km/s/Mpc is the bias of knowing one class
   exactly and applying it to both. Nothing in the paper says what a population fixed at the mixture's fit would give; the
   single-population analysis is the nearest thing and is not the same.
5. **The mergers are at z below 0.31, localized to 1 to 2.4 degrees, with distances to 11% and no inclination; a localization
   volume holds 17 AGN. Does anything survive at 100 square degrees and 30% distance errors?** Answered only by "the precision
   reached here is not a forecast" (line 490) and by the analyses with no catalog. No analysis with the population assumed and
   weak localization exists in the paper.
6. **The classes differ by a shift of one Gaussian peak and of the spin mean, with every other parameter shared and fixed at
   its true value. Does a single population still protect H0 when the AGN class has a different peak fraction or a heavier
   tail?** Stated at lines 1100 to 1103; not tested. (The fits with every population parameter sampled are known to be
   running; the general sentences should not be written ahead of them.)
7. **With 0.90 of the mergers in the peak you have built the case in which the effect is largest. With the observed-like
   spectrum the shift is 0.9 for 1000 mergers of this quality. For what catalog does that matter?** The abstract gives the
   comparison with the half-width (1.6). The paper does not say at what number of mergers or precision the shift exceeds the
   interval for realistic localizations.
8. **Why does an analysis with one population return the detected fraction with one spectrum and the input with the other, and
   why does the analysis given the true populations miss the input fraction at the 92% level?** The paper offers a reading and
   withdraws it (line 1130). Nothing else answers.
9. **How are ten sampled posteriors "combined", and how is a Bayes factor of $10^{8}$ obtained from a Savage--Dickey ratio?**
   The text answers both wrongly (M3, M8).
10. **A quarter fewer hosts inside z = 0.046, with 2.3% of the mergers, moves the spectral-siren H0 from 66 to 57. Show the
    mechanism, and say why the simulation was not regenerated.** Half a sentence at line 1030; the artefact is disclosed at
    lines 431 to 434 with no cause.
11. **In the sky every AGN is in a galaxy. With AGN drawn as a subset, the galaxy catalog holds every host and your mixture
    becomes a host weighting. Why the separate population?** Lines 447 to 449 state the consequence, not the reason; the
    Conclusions list it as untested.
12. **The rate per host and $\Omega_m$ are fixed. The analyses with no catalog rest on the assumed redshift distribution, as
    your own 57 shows.** Answered: lines 1024 to 1037 and 1398 to 1401 say so.
13. **Flux limits and an inferred population are never combined.** Stated at line 987; a real analysis needs both.
14. **Both catalogs have the same completeness and the same redshift error of 0.003(1+z).** Listed as untested in the
    Conclusions; the redshift error is presented as one of "four inputs" without being varied (M12).
15. **What is new against a likelihood that already allows a population that depends on the galaxy?** Answered: Introduction,
    lines 154 to 171, and line 331; consistent with `PRIOR_WORK_VERIFIED.md`.

---

## 8. The style skill's self-check list

Measurements first.

Section words (comments, equations, floats and citations stripped; a macro counts as one word) and display equations:

| section | words | display equations |
|---|---|---|
| Introduction (6 paragraphs) | 981 | 0 |
| Method | 1076 | 6 |
| Simulated catalogs and mergers | 1078 | 0 |
| Results | 4373 | 1 |
| IV A known population | 371 | 0 |
| IV B each host class | 691 | 1 |
| IV C flux limits | 823 | 0 |
| IV D unknown population | 426 | 0 |
| IV E host-dependent | 1209 | 0 |
| IV F observed-like | 680 | 0 |
| IV G summary | 131 | 0 |
| Validation | 833 | 0 |
| Conclusions | 651 | 0 |
| Appendix A | 682 | 2 |
| Appendix B | 208 | 1 |

Main text 8992 words; captions 1752 words (Fig. 3: 275, Table III: 209, Fig. 4: 179). Abstract from the rendered PDF (no line
numbers in this class): 313 whitespace tokens, 269 with a letter, about 295 as a reader counts; ten sentences.

Word-frequency dump (rendered PDF, five or more occurrences; the ones adjudicated): mergers 204, host 153, population 139,
catalog 123, input 86, realizations 69 and realization 58, half 55, single 54, assumed 45, against 44, gives 42, reference 39,
holds 24 (five senses, S17), scale 21, costs 11, share 10. Counted phrases: "host class" 57, "kinds" 5; "host-dependent
populations" 32; "population known" 25, "populations known" 20, "population assumed" 25; "single population" 48;
"peak-dominated" 19, "observed-like" 13; "credible level" 22; "half-width" 45; "With" at the head of 52 sentences.

Banned-word grep on the rendered PDF: 0 hits for gate, workstream, pipeline, rerun, verdict, audit, pre-registered,
convergence, sampler, runtime, seed, campaign, planted, lane, record, scaled to peak, backbone, in-house, battery, veto,
oracle, production, stage, exploratory, robust, coverage, sigma, p-value, tension. No em dash. On the ten figure PDFs: 0 hits.

Sweep of `figures/`: ten PDFs, each included once by `\figslot`; ten PNG renders of the same; `CAPTION_FACTS.md`. No orphan.

| # | item | result | evidence |
|---|---|---|---|
| 1 | Abstract sentence 1 has no method words; headline number by sentence 3 to 5 with its assumption | pass | sentence 3 carries 71.3 with "assuming the population of the galaxy-hosted mergers for all"; but ten sentences and 21 numbers (S4) |
| 2 | Banned-list grep | pass | 0 hits in the PDF |
| 3 | Coinages and collisions from the frequency dump | fail | "hold" in five senses; "host-dependent populations" for mergers and analysis; four names for the host class; two labels used before definition (S14 to S18). Glossed correctly: "cataloged share", "reference realization", "completeness weighted by the detected mergers" |
| 4 | Every agreement claim checked against its stored level | fail | the 38 level macros of the text checked against their sentences, and the rows of Fig. 9 against the levels the text does not print; the levels are quoted correctly, but lines 1110, 1339, 1369, 81 and 1178 claim more than the levels and companion numbers give (M1, M7, M2, M6) |
| 5 | Mechanism sentences in the we-argue register | partial | "we read" 8, "we argue" 2, "we attribute" 2; five mechanisms stated as fact (S24) |
| 6 | Captions against renders; levels labeled; legend numerals and element counts | fail | Fig. 3 and Fig. 4 captions (M4, M5); legend numerals and element counts agree |
| 7 | Macros audit clean; no placeholder, no note to the author in shipped text | pass, audit not run by me | 471 macros used, all defined, none red; 0 hits for owner, TODO, placeholder in the PDF |
| 8 | Build gates | pass with warnings | 0 errors, 0 undefined, 0 overfull boxes, 0 pending figure boxes; 4 "float is stuck" warnings; 3 BibTeX "missing number" warnings; abstract counted from the rendered PDF |
| 9 | Banned-word grep on the PDF and every figure file | pass | above |
| 9b | Machine-sounding prose, structural tells first | fail | one sentence frame ("With ... gives ..., against ...") in 52 sentence openings; pseudo-cleft in ten sentences; outline words in the Conclusions; an aphoristic short closer on most paragraphs. The lexical list is clean. The Conclusions do not restate the body beyond the three headline values |
| 9c | Multi-panel figures are `figure*` at `\textwidth`; drawn and included widths agree | pass | ten of ten; drawn at 7.0 in |
| 10 | `figures/` swept both ways | pass | no orphan; every figure traces to macros per `CAPTION_FACTS.md`, except the two series of Fig. 4(b) from an earlier draw (M11) |
| 11 | Every reference named in the prose is cited; no duplicate keys | pass, two gaps | Savage--Dickey and GW170817 uncited; 100 bib entries, 62 cited, no duplicate key, eprint or DOI; `KAGRA:2021duu` unverified (S28) |
| 12 | Title image landed three times; no second image | not applicable | the title has no image; "ruler" (2) and the commerce set (costs 11, paid for, worth) run through the text without a title to carry them |
| 13 | Section word counts and equation counts taken | done | table above; Method 6 equations against 3 in the appendices (S6); Validation a fifth of Results (S7) |
| 14 | Caveats carried from body to abstract and Conclusions | fail | dropped: the condition of lines 1100 to 1103 (M9); the 93% level (M2); the withdrawn reading (M6) |

---

Counts: 12 must-fix items, 31 should-fix items, 12 smaller points.
