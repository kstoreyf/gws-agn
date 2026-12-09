# REVIEW_5: independent check of the parts rewritten on 8 Dec

Read on 9 Dec 2026 from `main.tex`, `main.pdf` (pp. 1 and 7 as text), the PNG renders, and greps of `values/results_macros.tex` and `values/values.json`. No earlier review, decision file, note or checkpoint was opened. Line numbers are those of `main.tex`.

## Verdict

1. Every printed number in scope agrees with its macro, and every containment statement about a combined posterior names the right side of the 90% interval; the three captions checked against their renders are true of them.
2. Four sentences must change: one number in the abstract is attached to the wrong mergers, one sentence of Sec. IV F is false of Table III as written, one sentence of the Validation gives the pixel width to the wrong pixels, and Appendix A and Sec. V disagree on whether finer pixels narrow or widen the interval.
3. The weakest point for a referee is the Validation: it never counts how many single realizations contain the input, although `values.json` holds the counts (seven of ten for H0 with both populations known), and its Monte Carlo paragraph tests medians only while its own check run widens the interval by a quarter.

## Must fix

**M1. Abstract, l. 63-65.** "(90\% credible interval; \NrealHDAssumed{} combined realizations of \MockNev{} mergers, \MockPeakFrac{} of them in the mass peak)".
`\MockPeakFrac` = 0.90 is the fraction of the mass distribution in the peak. "Them" are the 1000 detected mergers, and of those `\MockHDDetPeakShare` = 0.97 are in the peak; l. 1377-1379 and l. 1661-1662 print both numbers side by side. The abstract contradicts them.
Proposed: "(90\% credible interval; ten combined realizations of 1000 detected mergers, from a spectrum with 0.90 of its mergers in the mass peak)".

**M2. Sec. IV F, l. 1428-1429.** "The inferred populations have every input of Table~\ref{tab:results} inside its 90\% interval."
False of Table III as written: the single population on the peak-dominated spectrum has the input of f_AGN at the 99.91% level (`\HDSinglefAGNCL`), and the same paragraph says so at l. 1440-1441. The sentence is true only of the observed-like rows (levels 34 and 61, 21, and 65, 21, 7.4, 26).
Proposed: "For this spectrum the analyses that infer a population have every input of Table~\ref{tab:results} inside its 90\% interval."

**M3. Sec. V, l. 1594-1596.** "Finally, sky pixels half as wide as ours, which are $\MockPixelDeg^\circ$ wide where a merger is localized to between $\MockSkyMin^\circ$ and $\MockSkyMax^\circ$, raise the median ...".
The relative clause attaches to the pixels half as wide, so the sentence says the finer pixels are 1.8° wide. `\MockPixelDeg` = 1.8 is the pixel of the analyses, and 1.0 and 2.4 are one-sigma widths, which the sentence does not say.
Proposed: "Finally, our sky pixels are 1.8° wide, where the one-sigma localization width of a merger lies between 1.0° and 2.4°. Pixels half as wide raise the median of $H_0$ of one realization by 0.31 km/s on average over the twenty realizations with the population known and both catalogs (Appendix A)."

**M4. Appendix A, l. 1829, against Sec. V, l. 1602-1605.** "the 90\% interval narrows by \SkyResAllNarrowPct\%" against "$H_0=\SkyResAllHzeroComb$ ... $\KnownBothHzeroComb$", printed as 68.3 +0.5 -0.5 and 67.9 +0.4 -0.4.
The two places read as a contradiction. `\SkyResAllNarrowPct` (9.7) is the mean over twenty realizations of the ratio of single-realization half-widths. The combined 90% intervals are [67.787, 68.729] with the finer pixels and [67.462, 68.357] with ours: half-widths 0.471 and 0.447, so the combined interval is 5% wider with the finer pixels, not narrower. Neither place says which interval it means, and the pair (each realization narrower, the product wider) is itself a result that needs one clause, since a posterior that narrows while its Monte Carlo sums get noisier (2.2 to 4.1 in the variance of ln L, l. 1825) is what sampling noise produces.
Proposed, l. 1829: "the 90\% interval of one realization narrows by 10\% on average, while that of the twenty combined widens from 0.45 to 0.47 km/s (a new macro), and the median of $\fagn$ moves by 0.007." Then either a reading of the narrowing or its removal from the list.

## Should fix

**S1. Coverage of single realizations is never counted; l. 1203-1205, 1226-1229, Sec. V first paragraph.** "Single realizations scatter: the lowest has ... and the highest ..., each with the input outside its 90\% interval."
The sentence names two realizations; three of the ten have the input outside (`values.json`, `HDSingleHzeroInside` = seven; 103 and 107 above, 109 below). The other stored counts, none of them used in `main.tex`: `KnownBothHzeroInside` twenty of twenty, `KnownBothfAGNInside` seventeen of twenty, `SingleBothHzeroInside` ten of ten, `HDPopsHzeroInside` seven of ten (103 and 106 above, 109 below), `HDHostHzeroInside` eight of ten, `HDHostfAGNInside` ten of ten, `ObsPopsHzeroInside` thirteen of fifteen. A referee asks for exactly these, and seven of ten for the analysis that is told both populations is the number to face in the text and not in a report.
Proposed, l. 1203: "Single realizations scatter: in three of the ten the input lies outside the 90\% interval; the lowest has ... and the highest ...". l. 1226: "... as they do for the single population: the input lies outside the 90\% interval in two of the ten, the lowest with ... and the highest ...". Validation, after l. 1532: "Of the single realizations, the 90\% interval of $H_0$ contains the input in twenty of twenty with the population known, in seven of ten with both populations known and the peak-dominated spectrum, and in thirteen of fifteen with the observed-like one."

**S2. Sec. V, l. 1567-1568 and 1587-1590.** "the Monte Carlo sums of the likelihood are accurate at the level of the intervals of one realization".
Every number in the paragraph is the scatter of a median. The one check with four times the samples moves the interval as well: 63.7 +1.6 -1.2 becomes 64.8 +1.8 -1.7, a 90% width of 3.5 against 2.8 km/s, 25% wider. With S1 (seven of ten) the reader concludes that intervals from 8000 samples are too narrow, and the text is silent.
Proposed: limit the claim to what is tested ("... are accurate in the median to a fraction of the half-width of one realization") and add after l. 1590: "The 90\% interval of this realization is 25\% wider with 32,000 samples (3.5 against 2.8 km/s)", with either the spread of the half-width over the redraws that already exist or the statement that one check cannot say whether this is typical.

**S3. Sec. V, l. 1527-1532.** "First, with both catalogs every input lies inside the 90\% interval of the combined posterior ...: for the population known and for a single population inferred, ... and for one population per host class".
True of the three analyses listed (levels 47 and 40; 67 and 13, with 41, 32, 32, 79 for the four population parameters; 1.4, 76, 33, 69; 65, 21, 7.4, 26). The list leaves out the one control that fails: both populations known on the peak-dominated spectrum has the input of f_AGN at the 92% level, outside (`\HDPopsfAGNCL`, stated at l. 1272). A Validation that lists the passes and keeps the failure in Sec. IV E reads as selective.
Proposed addition: "With both populations known the input of $\fagn$ lies at the 92\% level for the peak-dominated spectrum, outside the 90\% interval, and at the 8\% level for the observed-like one (Sec.~\ref{sec:hd})."

**S4. Names, l. 1259 and l. 1511.** "An analysis with one population for both host classes" and "the analyses with one population for both host classes".
This third descriptor differs by one word from "one population per host class" and means the opposite.
Proposed: "The two analyses that give both host classes the same population, the population assumed and the single population, do not have the input fraction inside their 90\% intervals." At l. 1511: "except for the population assumed and the single population on mergers with ...".

**S5. Sec. IV E, l. 1232-1239.** "leaves the 90\% interval of $H_0$ on the reference realization between \HDNoneHzeroLo{} and $\HDNoneHzeroHi\,\kms$".
The interval is [70, 97] about a median of 85 (`HDNoneHzero` = 85 +13 -15): it does not contain the input 67.74 and its upper end is 3 from the prior edge. The text uses it only as a width, then quotes the five combined (68 +7 -6, level 1.6), and Sec. IV G says the no-catalog single population "has the input inside its 90\% interval". A reader subtracts and finds the reference realization outside.
Proposed: "... leaves the 90\% interval of $H_0$ on the reference realization between 70 and 97 km/s, above the input and within 3 of the upper edge of the prior, where the half-width with both catalogs is 1.9 km/s; the five realizations combined give $H_0=68^{+7}_{-6}$, with the input inside."

**S6. Sec. IV E, l. 1265-1273.** "We read each as the fraction of the detected mergers that AGN host ... The reading does not carry over to the observed-like spectrum" and "so these realizations lie above the input in both."
(a) The reading fits the peak-dominated numbers (0.358 and 0.355 against 0.364 detected). The argument given for it (one detection probability for both classes) does not depend on the spectrum, yet for the observed-like one the detected fraction 0.338 lies outside both intervals (0.311 +0.022 -0.021 and 0.306 ± 0.017). The caveat has no size and no cause, and it removes the support for the reading. (b) "these realizations lie above the input" is an attribution written as a finding; the evidence is one posterior at the 92% level.
Proposed: "The reading does not hold for the observed-like spectrum, where AGN host 0.338 of the detected mergers and both analyses give 0.31 (Sec.~\ref{sec:obs}); we have no account of the difference." And: "... outside the 90\% interval); we read the excess of 0.017 common to the two as the draw of these ten realizations", supported if possible by the realised AGN fraction of the ten against its expectation.

**S7. Abstract, l. 79-82.** "For the population known, \NrealKnown{} combined realizations have both inputs inside their 90\% intervals; sky pixels half as wide raise $H_0$ by \SkyResAllMeanShiftHzero{} and put its input at the \SkyResAllHzeroCL\% level."
The Validation says "at the 93\% credible level and outside the 90\% interval"; the abstract drops the second half and leaves the reader to infer it. The shift has no unit, and the mergers (equal populations) are not named.
Proposed: "With the population known, on mergers with equal populations, twenty combined realizations have both inputs inside their 90\% intervals; sky pixels half as wide raise $H_0$ by 0.31 km/s and put its input outside, at the 93\% credible level."

**S8. Abstract, l. 70 and l. 75.** "$H_0=\HDHostHzeroComb$, a mass offset" prints 67.7 +0.6 -0.5 with no unit (p. 1 of the PDF), and "shifts $H_0$ by \ObsAssumedShiftHzero, against" prints 0.9 with the unit ten words later. Add `\,\kms` to the first; "by 0.9 km/s, against a 90\% half-width of 1.6 from one realization" for the second.

**S9. Conclusions, l. 1641-1644, and Table III caption.** "each input inside the 90\% interval of the posterior combined over \NrealHD{} realizations."
Sec. V says "The credible levels of $H_0$ quoted for combined posteriors carry this term" (0.31 km/s, 69% of the combined half-width with the population known). Neither the Conclusions nor the caption of the table that prints the levels carries it.
Proposed for the Conclusions: "..., each input inside the 90\% interval of the posterior combined over ten realizations, for $H_0$ at our pixel size (Sec.~\ref{sec:validation})." For the caption: "The levels of $H_0$ are for our pixel size; pixels half as wide move the median of one realization by 0.3 km/s on average with the population known (Sec.~\ref{sec:validation})."

**S10. Conclusions, l. 1649-1651.** "an analysis that does not know the host class needs \CostUnknownFifty{} to \CostUnknownTen{} times as many mergers".
1.5 and 3.4 are the costs at f_AGN of one half and one in ten, with equal populations and the population known; the sentence gives neither condition. Sec. IV E's own result, 1.6 [1.3, 2.3] against 2.3 [1.8, 3.4] at 0.30 once masses and spins depend on the host, is the paper's subject and is absent.
Proposed: "... needs 1.5 times as many mergers for the same half-width when AGN host half of them and 3.4 times when they host one in ten, with equal populations; at three in ten the factor falls from 2.3 to 1.6 when masses and spins depend on the host."

**S11. Conclusions, l. 1691-1693.** "The largest gain will come with the fifth observing run, planned with a larger reach".
A forecast in the indicative, and no result of the paper supports it: Sec. III says the precision here "is not a forecast", and a larger reach means larger volumes and less complete catalogs, the conditions the same paragraph lists as open.
Proposed: "We expect the larger number of mergers of the fifth observing run \cite{KAGRA:2013rdx} to help only with AGN samples that are complete to fainter limits."

**S12. Table III has no row for both populations known.** The abstract (l. 66-68) and Secs. IV E and IV F measure every shift against it, and S3 needs it. The numbers exist: peak-dominated, N = 10, 67.8 ± 0.5 (24), f_AGN 0.317 ± 0.016 (92); observed-like, N = 15, 67.5 ± 0.4 (73), 0.301 ± 0.013 (8.0); mean half-widths 1.63 and 1.62 over ten realizations each (the second needs its mean over the fifteen). Two rows, and the same two in the summary figure, whose caption sentence on which inputs lie outside then gains the first of them.

**S13. `fig_hostprob.png` against its caption, l. 1247.** The caption names the dashed line as the input f_AGN. The render labels it "f_AGN" only, and panel (a) is evaluated at 0.32 (l. 1249), where its histogram peaks, so the label reads as the value used. Change the label in the plotting script to "input f_AGN"; the caption stays.

**S14. `fig_classes.png`, caption l. 739-740, against Table III.** "The horizontal lines are no catalog (dotted)". The dotted line is 5.5 (`\HWNone`, the mergers all hosted by galaxies of Sec. IV B); the row "no catalog" of Table III is 5.8 (`\KnownNoneHzeroHalfWidMean`, the mergers of Sec. IV A). Both are "population known, no catalog, peak-dominated, mean over five realizations". Proposed: "The horizontal lines are, for the mergers all hosted by galaxies, no catalog (dotted) and the galaxy catalog alone (dashed)."

**S15. Sec. IV E, l. 1199-1202.** "For $H_0$, then, an analysis that infers one population with it, the form in which dark and spectral sirens are combined \cite{...}, loses most of the bias that a second host class of this kind gives an assumed population."
Three nested clauses and a pronoun ("it") four words from its noun. Proposed: "Inferring one population together with $H_0$, as analyses that combine dark and spectral sirens do \cite{...}, therefore removes most of the bias that this second host class gives an assumed population."

**S16. Sec. IV E, l. 1185-1190: is the remaining 0.4 a bias?** The text gives the median and the range of the ten shifts. From the ten values in `values.json` the mean is 0.31 with a standard error of 0.19 (seven positive), my arithmetic. One clause answers the question before a referee asks it: "(mean 0.31 ± 0.19 over the ten, not distinguishable from zero)", as a macro.

## Smaller

1. l. 1271. "both populations known have the same median" beside 0.318 and 0.317. Write "nearly the same median".
2. Abstract l. 76 prints `\HWPopsThirty` (peak-dominated) in a sentence on the observed-like spectrum. Both round to 1.6 today (1.64 and 1.62); use `\HWObsPopsThirty`.
3. Abstract l. 71-72. "each input and that of $\fagn$ inside its 90\% interval": f_AGN has no number here. "with these three inputs and that of $\fagn$ inside their 90\% intervals". Sentences 5, 6 and 7 all end on the containment clause; sentence 6 can end on the half-width if the fraction clause moves to sentence 4.
4. "the assumed population" or "an assumed population" (l. 75, 1189, 1202, 1345, 1475, 1503, 1658, and l. 1375 just outside the scope) beside "population assumed" (13 uses in scope). Keep "population assumed" where the analysis is named (l. 75, 1189, 1345); "an assumed population" is acceptable as the generic noun (l. 1202, 1475, 1503, 1658).
5. l. 1294-1296. "In one realization of \MockNev{} mergers the 90\% half-width of $H_0$ is ... in the mean over the \NrealHD{} realizations": "The 90\% half-width of $H_0$ from one realization of 1000 mergers is, in the mean over the ten, ...".
6. l. 1298-1299 and l. 1319. Two means for both populations known, 1.63 [1.4, 2.1] over ten and 1.64 [1.4, 1.9] over five; the five are the first five of the ten (identical values in `values.json`). Say "the first five of these realizations" at l. 1317.
7. l. 1575. "(of another realization)" interrupts; "For a set of mergers all hosted by AGN, whose sparse catalog is the hardest case, ...".
8. l. 1586-1592. "this realization lies low mostly because of the mergers drawn" and, four lines on, "We read about 26\% ... as owed to the posterior samples drawn, and the rest to the mergers": the same statement twice, once as a finding and once as a reading. Keep the second.
9. l. 1500-1504. "where the analysis lacks something that the mergers have: ... lacks ... lacks": a reading in the find register, on a frame used three times. "We read the three cases alike: ...".
10. l. 1509 cites Secs. IV D and IV E for the single population with no catalog; the observed-like row (68.2 +3.2 -3.0) is Sec. IV F.
11. l. 1613. "carry this term": "are uncertain by a shift of this size, whose sign depends on the set of mergers".
12. `fig9_validation` caption, l. 1487-1489: the dash-dotted curve is the peak-dominated spectrum (67.7); the caption says only "mergers with host-dependent populations", and Sec. V cites the panel for "either spectrum".
13. `fig8_summary` arrow labels against Table III: 61 where the table gives 66 -4, 61 where it gives 68 -6, 0.05 where it gives 0.39 -0.35. All three are correct roundings of the ends (61.50, 61.46, 0.046; `HDNoneHzeroCombLo` = 61); a reader who subtracts finds 62, 62 and 0.04. One clause in the caption ("labels give the unrounded end") or accept.
14. Conclusions l. 1627-1636. "BBH mergers hosted by two host classes can be told apart as populations ..." and "and so does the fraction of mergers that each hosts for the spectrum with ...". Proposed: "The mergers of two host classes can be told apart as populations by their positions and by their masses and spins. ... To measure how the classes differ, each needs its own population. The fraction that each hosts needs it too when 0.90 of the mergers lie in the mass peak; when 0.092 do, a single population has the input fraction inside its 90\% interval."
15. Conclusions l. 1639-1644 announces "the fraction of mergers hosted by AGN" and gives three numbers, none of them the fraction (0.318 ± 0.025, level 76).
16. Conclusions l. 1661-1663. "with the peak fitted to the third catalog" hangs on both cases; it belongs to the 0.45 one. "(0.9 km/s for 0.45 of the detected mergers, the spectrum fitted to the third catalog \cite{...}, and 3.6 for 0.97)".
17. Conclusions l. 1669-1671 orders the fractions one in ten, none, three in ten; none, one, three reads as the trend it is.
18. Appendix A, l. 1831-1832. "with the variance of $\ln\hat\Lcal$ reduced" does not say how (four times the samples and six injection sets, by the macro comment).

## The referee's three questions

1. **Sec. IV E: how much of the single population's recovery of H0 is owed to what is held at its input?** The analysis infers four numbers (location and width of the peak and of the spin distribution) and holds the power law, its limits, the peak fraction and the mass ratio at values shared by both classes. The text states the condition (l. 1195-1198, 1628-1632) with no size, and does not say whether the remaining 0.4 km/s is a bias (S16). Not answered.
2. **Sec. IV E: what does f_AGN measure when both classes get one population?** The detected-fraction reading fits one spectrum and fails the other by the text's own admission, and the control with both populations known has the input outside its 90% interval (92%). Not answered (S3, S6).
3. **Sec. V: are the single-realization intervals and the pixel size converged?** Pixels half as wide put the population-known control at 68.3 ± 0.5 (93%), Appendix A says the rise does not continue below half the width and is not Monte Carlo noise, and no cause is given; the paper keeps the coarser pixels without saying why. The check with 32,000 samples widens the interval by 25%, and seven of ten intervals contain the input with both populations known. Disclosed with sizes for the median (l. 1596-1613); not answered for the cause, the choice of pixel, the widths or the coverage (M4, S1, S2).

## Number checks

| Sentence (line) | Macros read | Verdict |
|---|---|---|
| Abstract, assumed population 71.3 +0.7 -0.6, input 67.74 (63) | HDAssumedHzeroComb, CL >99.99 | agrees |
| Abstract, "0.90 of them in the mass peak" (65) | MockPeakFrac 0.90, MockHDDetPeakShare 0.97 | wrong referent, M1 |
| Abstract, shift 3.6 to 0.4, f_AGN 0.358 above input (66-69) | HDAssumedShiftHzero 3.62, HDSingleShiftHzero 0.42, HDSinglefAGNCL 99.91 | agrees |
| Abstract and Conclusions, 67.7, 5.2, 0.108, four inputs inside (70-72, 1641-1644) | HDHost levels 1.4, 76, 33, 69 | agrees, identical digits |
| Abstract, observed-like 0.9 against 1.6; fraction inside (74-77) | ObsAssumedShiftHzero 0.94, HWObsPopsThirty 1.62, ObsSinglefAGNCL 61 | agrees; wrong macro for 1.6 |
| Abstract, twenty realizations, 0.31, 93% (79-82) | KnownBoth CL 47 and 40, 0.309, 92.9 | agrees; S7 |
| Table III, all 15 rows against text and summary figure | the Comb, CL, HalfWid macros of each key | agree; rounding of three arrow labels |
| Table III caption, half-widths 1.4 to 13, median 2.3 (596-599) | HDAssumedHzeroHalfWidMin, Max, Median | agrees |
| Sum of log10 B 48 and 38 within ranges (628, 634, 1467-1472) | HDLBMin 2.5, Max 8.4; ObsLBMin 0.65, Max 7.7 | agrees |
| Lowest and highest of single population outside (1203-1205) | 64.2 +2.1, 70.6 -2.0; Inside = seven | true; a third is outside, S1 |
| Peak of the single population 36.8, spin 0.036 (1209-1212) | 35 + 0.36 x 5 = 36.8; 0.36 x 0.10 = 0.036 | agrees with the reading |
| Lowest and highest, one population per host class (1226-1229) | 63.7 +1.6, 70.6 -1.8; Inside = eight | both outside; not said |
| No catalog, reference [70, 97] (1233-1239) | HDNoneHzero 85 +13 -15 | input outside, unsaid, S5 |
| f_AGN 0.358 and 0.355 against 0.364 detected (1260-1265) | HDSinglefAGNComb, HDAssumedfAGNComb, MockHDfDetMean | agrees |
| Reference offsets 3.8 ± 1.4 and 0.163, second below (1283-1284) | 3.8 + 1.4 = 5.2 > 5; 0.163 - 0.037 = 0.126 > 0.10 | agrees |
| Symmetric prior lowers log10 B by 0.23 (1289-1291) | log10(0.60/0.35) = 0.234 | agrees |
| Cost 1.3 and 1.2 for the single population (1300, 1451) | (1.85/1.65)^2 = 1.26; (1.84/1.67)^2 = 1.21 | agrees |
| Cost of unknown host class 1.6, was 2.3 (1324-1327) | (1.64/1.30)^2 = 1.59 | agrees |
| Mean probabilities 0.37, 0.30, 0.51, 0.28, all 0.36 (1310-1316) | 0.36 x 0.51 + 0.64 x 0.28 = 0.363; figure prints the same four | agrees |
| Observed-like inferred populations inside (1428-1441) | ObsSingle 34, 61; ObsNone 21; ObsHost 65, 21, 7.4, 26 | agrees for this spectrum only, M2 |
| Sec. IV G, H0 outside only for AGN catalog alone and both assumed rows (1500-1504) | all H0 levels of Table III; flux 81, 77, 59, 49; KnownAGN >99.99 | agrees |
| Sec. IV G, f_AGN outside only in two rows (1510-1514) | 40; 36, 38, 44, 74; 26; 13; 99.8, 99.91, 76; 46, 61, 21 | agrees |
| Validation, eight levels, spin mean "just inside" (1532-1539) | 25, 14, 73, 82; 1.4, 62, 89.9, 58 | agrees |
| No AGN: f_AGN < 0.019, log10 B = -2.0 (1548-1553) | fig. 9(b) density at zero about 96, log10(1/96) = -1.98 | agrees |
| Half-widths 3.5/3.5 and 0.82/0.81 (1558-1565) | HWUnknownZero, HWKnownZero, HWUnknownHundred, HWKnownHundred | agrees |
| 26% of the distance owed to the samples (1590-1592) | (64.757 - 63.693)/(67.74 - 63.693) = 26.3% | agrees |
| Rise 15% of one half-width, 69% of the combined (1599-1601) | 0.3086/2.04; 0.3086/0.4472 = 69.0% | agrees |
| "the 90% interval narrows by 10%" (1829) | mean ratio 0.903; combined 0.471 against 0.447 | conflicts with Sec. V as printed, M4 |
| Kernel widens by 4% (1845-1846) | sqrt(1 + 0.09) - 1 = 4.4% | agrees |
| Conclusions, 1.5 to 3.4; 3.5, 3.5, 2.0; 0.9 and 3.6 for 0.45 and 0.97 | CostUnknownFifty, Ten; HWUnknownTen, Zero, Thirty; shifts and shares | agree; conditions missing, S10 |

## Captions against renders

`fig_classes.png`: every marker, line style, panel label and legend phrase named in the caption is in the render, with the same words; the long-and-short-dash line was confirmed on an enlarged crop. Unnamed: the set of mergers of the dotted line (S14). `fig_hostprob.png`: panel labels, filled histogram, line, triangles and the four numbers match; the dashed line's label lacks "input" (S13). `fig8_summary.png`: markers, capped bars, arrows with labels, "not inferred", "at the prior edge, 100", the group headings and the list of rows with the input outside all match. `fig7_observed_like.png` and `fig9_validation.png` match their captions (Smaller 12).

## Not checked

The literature numbers typed by hand (10^-4.75 Mpc^-3, the limits 0.21 and 0.61 at 95%, the redshift error 0.01) and the statement that Refs. Bom, Cross-Parkin and Pouw leave this inference to future work: no reference was opened; 0.21, 0.61 and 10^-4.75 agree with their earlier uses in the paper (l. 126-128, 511-515). The per-realization values behind the quoted ranges were read only for the shifts and half-widths named above. The render of Fig. `fig:hd` (`fig6_host_dependent.png`) was not opened. The four red numbers of l. 1616-1620. `main.log` is absent, so overfull boxes were not counted. Only pp. 1 and 7 of the PDF were read as rendered text.
