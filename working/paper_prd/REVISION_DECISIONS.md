REVISION 2 OF THE PRD DRAFT (decisions of 17 Nov 2026, binding for the reviser and the figure and numbers work).
The independent review is REVIEW.md. Apply every must-fix and should-fix item, and optional items where
cheap, EXCEPT where this file decides otherwise. Where this file and notes/DESIGN.md differ, this file wins.
Keep the previous version as main_v1.tex and main_v1.pdf before overwriting.

0. WHAT CHANGES IN SUBSTANCE. The review is right on its three main points (B1 and B2, B3 and B8, B4).
   The exploratory runs cannot carry the paper's headline numbers. The paper's structure stays; its lead
   comparison, its statement of what limits f_AGN, and every number that depends on the Monte Carlo accuracy
   become placeholders tied to the production runs (runs.txt, revised with this file). Nothing is claimed in
   prose that a red placeholder could overturn (C11).

1. LEAD COMPARISON (B1, B5, B13, B14, D5, G4). The paper's two models are:
   "single population": one mass and spin distribution for both host classes, with its mass-peak location and
   width and its spin mean and width inferred (H0, f_AGN and four population parameters);
   "host-dependent populations": the same plus an offset of the mass peak and of the spin mean for the AGN class
   (eight parameters). Same prior for both, H0 uniform on [50, 100], same code, several realizations, combined.
   The abstract, Sec. IV B, Fig. 4 and Table III lead with that pair and with their Bayes factor.
   The exploratory numbers (population held at the galaxy-class inputs; offsets with the reference fixed) are
   kept in one sentence and one table row each, named for what they are. Remove the two comparisons with a
   model fixed at the input (log10 B of a free against a fixed reference; the "offsets fixed" rows and the
   solid curve of Fig. 4(b)). Replace "the host catalogs do not protect it" by "reduce the bias and do not
   remove it". The eight-parameter model on one realization is reported with the credible level of each input
   and the anticorrelation of spin offset and spin width; "recovers" waits for the combined posterior.

2. THE MASS SCALE (B2, B6, B7). Say in Sec. III B that the fraction of mergers in the Gaussian peak (0.90) is a
   design choice that makes the peak a sharp ruler, with the value found for the observed mergers beside it
   (verify the number in the source before quoting). Add the analysis with no catalog (hosts uniform in comoving
   volume) as the baseline in Sec. IV A: a row of Table II and a curve of Fig. 3(b); it is a red placeholder
   (run R11). State the factor between AGN-hosted and galaxy-hosted H0 widths against that baseline, and write
   the reading of the galaxy-catalog-only result as one of two (shared density field, or the mass scale) until
   R11 separates them. The scaling of the bias with the peak fraction is given as the estimate of B2 (mean-mass
   shift times (1+z)/z), stated as an estimate. A second mock family with a smaller peak fraction is an option
   for the owner in the production plan, not a commitment of the text.

3. WHAT LIMITS f_AGN (B3, B8, B10, G6, G7). Production convention: hosts are normalized over the volume the
   analysis uses (redshift grid ending just above the reach of the detected injections, z = 1.10), and each
   class's number density is taken from its catalog counts where the catalog is complete. The result of
   Sec. IV C is Eq. (7): the mergers measure the merger rate per host of the AGN class relative to the galaxy
   class. Its consequence, Eq. (8), is written with F_AGN as a function of depth, with the measured response
   against the prediction in Fig. 6 (Analysis 15 supplies the first numbers; the rest are red). Delete "What
   limits the measurement is not the depth of the catalogs" and the abstract's 0.13 unless it survives under
   the production convention; say for which volume any such number holds. Name each flux limit by its
   magnitude and by the redshift to which the catalog is complete; give the completeness weighted by the
   detected mergers. Free densities: rewrite as B8 says (prior-induced densities drawn in Fig. 7; 90% upper
   limits with the induced limit beside them; the two deepest limits out of Table IV's last columns; f_AGN
   follows the ratio n_AGN / n_gal). The paper reports the rate per host ratio as a number wherever it reports
   f_AGN under an assumed density.

4. MONTE CARLO ACCURACY (B4, C2, C6, D6). The statement of accuracy lives in Appendix A and is written from
   Analysis 14's summary when it exists. Until the production runs: the factor between AGN-hosted and
   galaxy-hosted widths, the credible level of the input in the 93-set combination, and any sentence that
   f_AGN is recovered carry the measured Monte Carlo effect beside them or are placeholders. No digit beyond
   what the grid and the estimator support (67.741 goes; Bayes factors to two significant figures at most).

5. STATISTICS (part D): apply all. Every Bayes factor is quoted with the prior range it depends on, once, in
   the table that holds it. No counts over realizations; combined posteriors and credible levels instead.

6. NAMES (E4 to E6, C12). The unit of the simulation is a "realization" (nine realizations, realization A);
   "catalog" means only the galaxy catalog and the AGN catalog. "Single population" and "host-dependent
   populations" for the two models; "galaxy-class population" for the reference. "The fraction of mergers hosted
   by AGN". No "horizon": say "the redshift of the most distant detected merger" once, then the number.
   r for the correlation coefficient; rho stays the signal-to-noise ratio.

7. ABSTRACT (E1): rewrite on the reviewer's shape (seven sentences, about a dozen numbers, no context opener,
   each number with its condition and credible level). Its lead sentence is the pair of item 1, as placeholders
   until the production runs.

8. LENGTH (E2, E11): 14 to 15 pages. Drop the corner figure and Appendix C; Fig. 8 panels (c) and (d);
   Fig. 6 panels (a) and (c) (their content becomes one sentence with numbers and the table); Fig. 5 panel (a);
   Fig. 4 panel (b); the column of Table II and Eq. (6) the review names; about fifteen references; the list of
   limitations in the Conclusions becomes two sentences. Reference titles stay off (journal style).
   Remove "Drawn from the exploratory runs." from the captions; the colour of the numbers and one sentence in
   the header comment of main.tex carry that information.

9. PRIOR WORK (part F): apply all. Open the PDF of every paper quoted before a quotation is kept or added (the
   reviewer's quotations came through a summarizing fetch). Cite arXiv:2607.03672 and arXiv:2508.18704 where
   the review says. For the fifth-catalog H0 give the value and interval that can be opened and verified, with
   its credible level, or no interval.

10. FIGURES (part G), for the figure script: G1 to G9 with the cuts of item 8. Fig. 3(b) gains the no-catalog
    baseline when R11 exists (leave the slot). Fig. 4 becomes single population against host-dependent
    populations on [50, 100] (exploratory curves kept, labelled by what they hold fixed, until production).
    Fig. 6: the response of f_AGN and of H0 to the assumed AGN number density with the prediction of Eq. (8) as
    black curves, under both normalization volumes when Analysis 15 is in. Fig. 7: prior-induced densities, and
    the curve of constant rate-per-host ratio drawn through the (f_AGN, n_AGN) regions.

11. NUMBERS. New macros for everything in notes/MACRO_REQUESTS.md that can be computed from disk, the plain
    design values of Table I and Appendix B, the Analysis 14 and 15 summaries, the rate-per-host ratio and its
    interval for each analysis that has f_AGN, F_gal and F_AGN per configuration, the completeness weighted by
    the detected mergers, and hosts per localization volume for each class. Table III's f_AGN entry for the
    galaxy-hosts-only mock is relabelled as the fraction of the heavier population (C1).

12. NOT APPLIED. None of the review's items is rejected. Items that need runs are placeholders, listed in
    placeholders.txt with their run.

13. OWNER'S DECISIONS OF 17 NOV, SECOND ROUND (these win over items 1, 7 and 8 where they differ).
    The owner read the first draft and the review and said: the reviewer is right; the fixed-population result
    is not a headline but a proof of principle that opens the paper; "think of this paper as slowly relaxing
    assumptions"; the table that lists the models one under the other with Bayes factors against the first
    (Table tab:hd of the first draft) "seems very lab report like. Not publication ready".
    a. ORDER OF THE RESULTS. One assumption is removed per section, and each section opens by naming the
       assumption it removes and what that costs or reveals:
         (i)   proof of principle: the population is known and common to both host classes, the catalogs are
               complete; H0 and the fraction of mergers hosted by AGN are measured together; what each catalog
               adds, against no catalog at all;
         (ii)  the catalogs are flux-limited: number densities known, then inferred; what the mergers measure
               is the merger rate per host;
         (iii) the population is not known: one population for both classes, its mass peak and spins inferred
               with H0; how much of H0 the mass scale carries;
         (iv)  the population depends on the host class: the result of the paper. A single population biases
               H0; the host-dependent model does not; the offsets are measured.
       Whether a last step combines (ii) and (iv) at one flux limit is decided with the production plan.
    b. The proof of principle keeps its own short section with one figure. Its numbers do not lead the abstract
       or the conclusions. Item 1's "one sentence and one table row" applied to the exploratory host-dependent
       runs with the population held at its inputs; those stay cut down. The two-parameter study itself stays.
    c. NO LADDER TABLE. No table lists models by letter or by rung with Bayes factors accumulated against the
       first row. Each comparison is stated in the section that relaxes the assumption, as one sentence with its
       prior ranges, next to the figure that shows it. If a table of posteriors is kept, its rows are named by
       the assumption, in the reader's words, and it carries no column of stacked Bayes factors. The final form
       follows the guidance requested from the darksirens session (notes/OWNER_STYLE_DETAILS.md when it exists).
    d. The detailed style guidance from the darksirens session is binding once written down; where it differs
       from notes/DESIGN.md or from this file's items 5 to 8, it wins.
    e. OWNER'S ANSWERS, 17 NOV ~08:20 UTC. (1) Production scope: all four stages; the eight-parameter
       host-dependent model on 5 realizations first, 5 more only if the combined posterior needs them.
       (2) Mock masses: keep the present mocks (0.90 of the mergers in the Gaussian peak) for stages (i) to
       (iv) and add a last step, (v) a mass spectrum like the observed one (small peak fraction): single
       population against host-dependent populations on 5 realizations. The paper then ends its ladder with
       the realistic spectrum; the scaling estimate of item 2 becomes a measured comparison.
    f. STYLE NOTE. notes/OWNER_STYLE_DETAILS.md (from the darksirens session, 17 Nov) is binding. Its main
       consequences here: one likelihood, with every simpler analysis written as a named limit of it; analyses
       named by what they hold or free, the same words in text, tables and legends; the proof of principle is
       the credibility anchor (one short subsection, not in the title, not in the first half of the abstract);
       each later subsection is titled by the physics it frees and opens on what is free and what is found;
       no Limitations paragraph (each caveat closes the claim it limits, with a size); Validation is its own
       top-level section; the Conclusions do not restate the body. "Realization" stays the unit of the
       simulation, because "catalog" here means the galaxy catalog and the AGN catalog.

14. REVIEW_3 (independent review of 26 Nov 2026, `REVIEW_3.md`): DECISIONS (session owner, 26 Nov).
    The review is accepted almost whole. Its item numbers (M1..M7, S1..S20, "Consider", mismatches 1..20,
    referee questions 1..18) are used below. Where this item gives a number, it was recomputed by me from the
    stored runs on 26 Nov; where it differs from the review, this item wins.
    a. FACTS THE REVIEWER DID NOT HAVE.
       - A third pixel size exists (M1). On the five realizations analysed with the Monte Carlo variance
         reduced (32000 posterior samples, six injection sets), population known, both catalogs: the H0 median
         rises by 0.39 on average at half the pixel size (0.18 to 0.67 over the five) and by 0.23 at a quarter
         of it (standard error 0.26; Monte Carlo variance three to four times larger there). It does not go on
         rising. The one-catalog analyses do not move with the pixel (AGN catalog alone on AGN-hosted mergers:
         -0.21 at twice the pixel size, +0.08 at half). Twenty realizations at the production settings:
         67.9 +- 0.4 (47%) and, at half the pixel size, 68.3 +- 0.5 (93%).
       - The host-dependent analysis goes from five realizations to ten in early December (peak-dominated
         spectrum) and on about 9 Dec (observed-like spectrum). No sentence may hard-code "five" for it: the
         count macros carry it. The comparisons of Sec. IV E are made on the realizations that carry all the
         analyses compared ("the common realizations": five now, ten later).
    b. M2, CHECKED. The combined posterior is the product of the single-realization marginals. On the five
       common realizations (100, 101, 102, 103, 105):
         single-realization 90% half-width of H0, mean [smallest, largest]:
           host-dependent populations inferred 1.64 [1.45, 1.83]; single population inferred 1.90 [1.75, 1.99];
           populations known 1.64 [1.44, 1.86];
         combined over the same five: host-dependent 67.9 +0.9 -0.8 (half-width 0.86); single population
           68.2 +- 0.9 (0.89 to 0.91); populations known 67.7 +- 0.8 (0.78). Gaussian products of the single
           widths would give 0.73, 0.86 and 0.72.
       So the gain of 1.3 [1.0, 1.8] in mergers is a statement about ONE realization of 1000 mergers and holds
       there in four of five; the combined posterior of five does not show it (0.86 against 0.89), because the
       five medians scatter by more than their widths (66.8 to 70.6) and the product is then set by the tails
       of the marginals, which are heavier for the host-dependent analysis. The kernel width of the combination
       is not the cause (0.86 for kernel widths from 0.05 to 0.3 of the posterior sd).
       DECISION: precision is quoted per realization (mean and range) and nowhere read off a combined
       posterior; "narrows H0" goes from the lead of Sec. IV E and from the abstract unless it carries the
       range; one sentence in Sec. IV E gives the combined half-widths on the common realizations and why
       they differ less; "no measured cost" becomes a statement about single realizations (1.6 against 1.6)
       with the combined pair beside it (0.86 against 0.78). Fig. 7 draws every curve on the common
       realizations. Table III gets the column of S5 (mean single-realization 90% half-width of H0).
    c. M3, ACCEPTED. HDNone combined over five: 59 +8 -8, 90% upper limit 66, input at the 91% level. By the
       paper's rule that is outside the 90% interval. State the combined result after the realization-A
       sentence; "three cases" in Sec. IV G; the Fig. 9 caption names the row instead of stepping around it.
       Word the strength as measured (91% over five), not as "does not recover".
    d. M4, CHECKED AND ACCEPTED. Observed-like spectrum, fifteen realizations: AGN fraction of the detected
       mergers 0.336 on average (0.323 to 0.360); f_AGN with the population assumed 0.306 +- 0.017; with the
       populations known 0.301 +- 0.013; assumed minus detected, per realization, -0.029 in the mean (standard
       error 0.012). Peak-dominated spectrum, ten realizations: detected 0.364; assumed 0.355 +- 0.029; single
       population inferred 0.358 +0.028 -0.029; populations known 0.317 +- 0.016 WITH THE INPUT AT THE 92%
       LEVEL (outside the 90% interval: every sentence about that number says so). The rule "one population
       returns the AGN fraction of the detected mergers" is stated for the peak-dominated spectrum only, as a
       reading; for the observed-like spectrum the text says what is found (the assumed population returns
       0.306, below the detected fraction 0.336) and offers no mechanism it has not tested. The red sentence
       on the single population with the observed-like spectrum is reworded so that it does not presuppose
       the rule.
    e. M1, ACCEPTED with a.: the Validation says that at half the pixel size the input is at the 93% level and
       outside the 90% interval; gives the shift in km/s/Mpc against the half-width of one realization AND of
       twenty combined; says that it does not grow at a quarter of the pixel size; and states the consequence
       the reviewer words: credible levels of H0 in combined posteriors carry this term, differences between
       two analyses of the same mergers do not. The abstract's validation clause carries the term. "Accurate
       at the level of the intervals of one realization" (line 1393).
    f. M5, ACCEPTED. No coverage counts anywhere (the owner's rule, `notes/OWNER_STYLE_DETAILS.md`): the
       sentences with "seven of ten", "twenty of twenty", "seventeen of twenty", "four of five", "five of
       five" go; Sec. IV E keeps the lowest and the highest realization and the fact that the same
       realizations lie low and high with the populations known; the redraw numbers move to the Validation
       and are compared with 90% half-widths. No 68% anywhere.
    g. M6, M7, S1, ACCEPTED. The abstract is rewritten on the reviewer's lines (first sentence says what is
       studied and that it is simulated within the first two sentences; under 300 words rendered; each bias
       beside the half-width of 1000 mergers; the offsets given; the closing claim says which inference each
       parameter needs). The Conclusions' first sentences follow M7. The title stays.
    h. S2 to S20, ACCEPTED as written, with these rulings:
       - S3: Table IV is cut; Sec. IV C is shortened as proposed.
       - S4: one name per object. "with the populations known" everywhere; "the AGN fraction of the detected
         mergers" (never "share") for that quantity; "the reference realization" for realization A; "merger"
         for "event"; the selection term and "injections" glossed once.
       - S5: Table III takes numerals in its realization column and the half-width column; the caption says
         that rows combine different numbers of realizations.
       - S8: the split of Fig. 3 is DEFERRED to the layout pass when all runs are in; its caption loses the
         routing sentence now. Cutting Table IV and the words is the layout step of this pass.
       - S9: density against bias is said once, in Sec. IV B. No new run.
       - S12, S13, S14, S16 to S19: as proposed. S19's two facts are checked against Sec. III's own numbers
         before rewording.
       - S20: Sec. IV D keeps its `% EXPECTED` wording but must not contradict b.
    i. "CONSIDER" LIST: the writer's judgement under the skill; levels above 99.9% print as ">99.9%" if the
       macro allows it, otherwise leave. Mismatch 19: say how the observed-like peak fraction is defined
       (`working/data/obslike/README.md`), or drop the comparison with the catalog's value.
    j. REFEREE QUESTIONS answered in the text by one sentence each, no new section: 7 (what the inferred
       population still holds fixed, where the claim is made), 12 (who assumes the population; only from
       `notes/PRIOR_WORK_VERIFIED.md`), 13 (prior range beside each Bayes factor), 14 (flux limits and
       host-dependent populations were not combined), 18 (the unit of the density, in the Method). Questions
       5, 6, 8, 11, 16 stay as stated limits in the Conclusions where they already are; no new runs for them.
       Question 1: the coarser pixel size (twice the production pixel) is queued on five realizations.
    k. NEW MACROS AND FIGURE CHANGES (for the numbers chain; the writer uses these names):
       `\NrealHDCommon` (count of the common realizations, word) and `\NrealHDCommonNum` (numeral);
       `\HDHostCommonHzeroComb`, `\HDSingleCommonHzeroComb`, `\HDPopsCommonHzeroComb`,
       `\HDAssumedCommonHzeroComb` (combined over the common realizations) with `...CombHalfWid` (two
       significant figures) and `...CL`; `\HWHostMin`, `\HWHostMax`-style ranges already exist;
       `\<Key>HzeroHalfWidMean` for every row of Table III with an interior maximum (mean over the row's
       realizations of the single-realization 90% half-width, two significant figures) and `\Nreal<...>Num`
       numerals for the table; `\ObsAssumedfDetMean`, `\ObsAssumedfDetMin`, `\ObsAssumedfDetMax` (AGN
       fraction of the detected mergers over the fifteen realizations of key ObsAssumed);
       `\SkyResQuarterShiftHzeroMean` (0.23) and `\SkyResHalfShiftHzeroMean/Min/Max` (0.39, 0.18, 0.67) for
       the five reduced-variance realizations if no existing macro prints them; `\HDPopsfAGNCL` exists.
       Figures: Fig. 7 on the common realizations; one colour and one line style per analysis across Figs. 2,
       6, 7, 8, 10; Fig. 1(b) curves labelled by flux limit; Fig. 10 labels; Fig. 5(a) light fills;
       `figures/v1/` moved out of `figures/`.

15. THE HOST-DEPENDENT ANALYSIS ON TEN REALIZATIONS (session owner, 2 Dec 2026; runs of 106 to 110 finished 30 Nov to 2 Dec).
    a. WHAT CHANGED IN THE RESULT. Combined over ten: H0 67.7 +0.6 -0.5 (input at the 1.4% level; over five 67.9 +0.9 -0.8), f_AGN
       0.318 +- 0.025 (76%), mass offset 5.2 +0.5 -0.6 (33%), spin offset 0.108 +0.012 -0.013 (69%; over five 0.126, 98%), spin mean of
       the galaxy class -0.004 +- 0.006 (73%; over five 95%). All eight inputs lie inside their 90% intervals. The two spin inputs that
       lay outside over five were a fluctuation of the first five. DECISION: every sentence that carried them is rewritten (abstract,
       Sec. IV E, Fig. 7 caption, Validation, Conclusions); the reference realization keeps its own numbers, its spin offset still with
       the input below the 90% interval.
    b. REALIZATION 109. Its eight-parameter posterior is H0 = 63.7 +1.6 -1.2: the input lies 4.7 of its standard deviations above the
       median. The same mergers give 64.0 with the populations known and 64.2 with the single population (the same posterior samples);
       redraws with the populations known give 64.7 on average (sd 0.39) at 8000 samples and 65.1 at 32,000. So about 2.6 sd is the
       draw of the mergers and about one the Monte Carlo sums of this draw. The run itself is sound (one H0 mode, nothing at a prior
       edge, insertion test p = 0.99). DECISION: Sec. IV E names the lowest and the highest realization of the host-dependent
       analysis as it does for the single population (new macros, `notes/MACRO_REQUESTS.md` O) and says that the same two lie lowest
       and highest with the populations known; the Validation's redraw sentence already covers the realization.
    c. WHAT THE COMBINATIONS GIVE WITHOUT REALIZATION 109 (my computation with the chain's functions, 2 Dec; NOT in the paper):
       host-dependent 68.2 +0.7 -0.6 (input at the 80% level), populations known 68.1 +- 0.6 (66%), single population 68.6 +- 0.65
       (97%, outside the 90% interval). The nine others lie 0.3 to 0.9 above the input together. DECISION: not printed. Leaving out
       the lowest of ten raises the mean of the rest by construction (about half a combined standard deviation for Gaussian draws),
       the three numbers would have to be given together, and the paper already shows the lowest realization with its interval
       beside each combined result. Keep these numbers for a referee who asks.
    d. PRECISION. Single realizations: 90% half-width 1.7 [1.4, 2.1] (host-dependent), 1.6 [1.4, 2.1] (populations known), 1.9
       [1.5, 2.0] (single population); cost of the single population 1.3 [0.9, 1.8] in mergers. Combined over the ten: 0.57, 0.52,
       0.61, the same order. DECISION: the sentence that read the smaller contrast of the combined widths as owed to the scatter of
       the medians (item 14b, written for five) is replaced by one that gives the three combined widths.
    e. THE COMBINATION OF NESTED RUNS uses the weighted samples from now on (`notes/MACRO_REQUESTS.md` O): the audit caught that the
       resampled product depended on the kernel where realization 109 meets the others.

16. THE OBSERVED-LIKE HOST-DEPENDENT ANALYSIS: FIVE REALIZATIONS ARE NOT WRITTEN UP (session owner, 3 Dec 2026).
    The first five eight-parameter runs on the observed-like spectrum (100, 101, 102, 103, 105) finished on 3 Dec, three days
    early (a run takes 6 to 25 GPU-h, not 35: the uniform sampler often lasts to the end). Combined over the five (my computation
    and the chain's agree): H0 67.1 +- 0.7 (input at the 84% level), f_AGN 0.335 +0.029 -0.027 (96%, OUTSIDE the 90% interval), mass
    offset 3.9 +- 1.2 (89%), spin offset 0.100 +0.017 -0.018 (1.5%), sigma_G 3.97 (89%), log10 B against the single population 1.2
    to 4.5 per realization. Leave-one-out: H0 66.7 to 67.5; f_AGN 0.317 to 0.353; mass offset 3.2 to 4.3. With the populations
    KNOWN the same five give H0 67.0 (91%) and f_AGN 0.324 (93%), while 106 to 110 give 67.8 (9%) and 0.286 (71%) and the ten
    together 67.4 (76%) and 0.305 (39%): the first five are a low draw in H0 and a high one in f_AGN in every analysis.
    DECISION: no sentence of the paper is written on the five. Key ObsHost reads ten realizations from 3 Dec and stays a red
    placeholder until its ten runs exist (about two days); the sentence that said "the five realizations of the host-dependent
    analysis lie low" is replaced by the populations-known result on the same ten. Reason: on 2 Dec two inputs that lay outside
    over five realizations of the peak-dominated analysis lay inside over ten, and five sentences had to be rewritten; here the
    cause of the offsets of the five is already known to be the draw. The owner is told the five-realization numbers directly.

17. THE OBSERVED-LIKE HOST-DEPENDENT ANALYSIS ON TEN REALIZATIONS (session owner, 5 Dec 2026; the ten runs finished 2 to 5 Dec).
    a. RESULT, combined over ten (the chain's numbers; mine agree, also for kernels of 0.15 and 0.6 sd and for Gaussian products):
       H0 67.4 +0.6 -0.5 (input at the 65% level), f_AGN 0.304 +0.023 -0.024 (21%), mass offset 5.0 +0.8 -0.9 (7%), spin offset 0.097
       +0.012 -0.013 (26%); mu_G 1.4%, sigma_G 62%, sigma_chi 58%, mu_chi 90% (0.005 +- 0.006, the one level at the edge; not quoted
       in the text). log10 B against the single population 38 summed (0.65 to 7.7 per realization; peak-dominated 48, 2.5 to 8.4).
       Leave-one-out: H0 67.2 to 67.6, f_AGN 0.292 to 0.313, mass offset 4.6 to 5.4, spin offset 0.093 to 0.103: no realization
       carries the result. Same ten: populations known 67.4 +- 0.5 (76%) and 0.305 (39%); single population 67.6 +- 0.6 (34%) and
       0.311 +0.022 -0.021 (61%); population assumed 68.4 (94%) and 0.313 (67%). AGN fraction of the detected mergers 0.338.
    b. THE CLOSING CLAIM CARRIES ITS CONDITION. With the observed-like spectrum a single population returns the input fraction
       (61%), where with the peak-dominated spectrum it returned 0.358 (input at 99.9%). So "one population per kind to say how
       many mergers each hosts" holds when most mergers lie in the feature that differs. DECISION: the abstract's last sentence,
       the Conclusions' third sentence and its "second" input say so; the abstract's observed-like sentence adds "a single
       population then returns the input f_AGN"; Sec. IV F states it with both levels.
    c. A READING DROPPED. The draft read the Bayes factor that remains with this spectrum "as owed mostly to the spins". The mass
       offset is itself measured to 5.0 +0.8 -0.9 over the ten, the two realizations with the largest Bayes factors (108, 109) have
       the best-measured mass offsets, and the smallest (110: 0.65) is the realization whose spin offset is not detected (0.036
       [-0.009, 0.082]). No test separates the two contributions. DECISION: the sentence gives the combined and the single-
       realization Bayes factors of both spectra and no reading; the closing sentence says what is measured (the spin offset as
       well as before, the mass offset less well).
    d. NOT PRINTED: in realization 108 the posterior of the peak's width reaches the lower edge of its prior (sigma_G 1.9 [1.2,
       3.0], density at 1 Msun 0.55 of the maximum). It correlates with the mass offset (-0.4) and not with H0 (-0.10) or f_AGN
       (-0.13); without 108 the mass offset combines to 4.6 (input at 55%). The paper quotes no width of the peak for this analysis.
    e. FIG. 8 keeps its three curves over fifteen, ten and ten realizations with the caption's sentence that their widths are not
       to be compared (curves over common realizations would need a new set of macros; the single-population and host-dependent
       curves are now over the same ten). Its marker legend moved to the top right (it ran into the cross at the origin).
    f. THE AUDIT'S TOLERANCE OF A CREDIBLE LEVEL follows the tolerance of the quantiles (`notes/MACRO_REQUESTS.md` Sec. Q).

18. REVIEW_4 (independent Fable review of 6 Dec 2026, `REVIEW_4.md`: 12 must fix, 31 should fix, 12 smaller): DECISIONS (session
    owner, 6 Dec). Verdict accepted: sound physics, not ready for a referee. Its numbers that I checked hold (the paired shifts of
    M1 against my table of 2 Dec; the line styles of M4 and M5 against `figures/CAPTION_FACTS.md`; M3 and M8 against the code).
    a. PART A, APPLIED 6 Dec (all twelve must-fix items, text by me):
       M1 the single population is stated by its paired shift against the populations known (new macros `\HDSingleShiftHzero
          [Min|Max]`: +0.4, -0.8 to +1.4, against 3.6 for the assumed population; also `\HDHostShiftHzero...`, `\ObsSingle...`,
          `\ObsHost...`, not yet used); "shows no such bias" and "is not biased" are gone; the sentence on the lowest and highest
          realization says what is true of each (the highest, 107, is the one with the largest shift); abstract likewise.
       M2 the abstract's validation clause carries the 93% level at half the pixel size; the Validation's last sentence says that
          the pixel dependence of shifts between analyses is not measured; "levels off" replaced.
       M3, M8 the Method says how realizations are combined (grids: log-likelihoods added; sampled: marginals multiplied, wider
          than the joint combination) and what a Bayes factor is (ratio of evidences; Savage-Dickey on a grid; for sampled
          analyses the combined one is the product over realizations); Sec. IV F gives the range and the sum.
       M4, M5 the captions of Fig. 3 and Fig. 4(b) name the line styles of the render.
       M6 the abstract no longer sets 0.358 beside the detected 0.364 ("above the input"); the host-dependent fraction is given
          with the populations-known companion (same median, 92% level); the abstract's last sentence states the two cases (0.90
          and 0.092 of the mergers in the feature) and no rule beyond them.
       M7 Sec. IV G and the caption of the summary figure name the same cases; the mass spectrum alone with the wrong redshift
          distribution is named as a third case that is not a row.
       M9 the Conclusions' sentence on H0 carries its condition (peak and spin parameters inferred, the rest of the spectrum
          shared and at its input); the abstract speaks of "a feature of the mass spectrum".
       M10 "the offsets are not paid for" replaced by the comparison the numbers show (against the single population).
       M11 "unless stated otherwise" in Sec. III; "(of another realization)" for the all-AGN Monte Carlo test.
       M12 "we argue" for the ruler sentence; three inputs, the redshift error moved to what was not varied.
    b. PART B, TO DO (a second pass; a Fable writer for the prose, an Opus agent for figures and macros):
       FROM THE MUST-FIX ITEMS: Table III's last column headed as a sum and its caption; the numerical uncertainty of one
       nested-sampling Bayes factor (a macro); Appendix A's all-AGN sentence (line about 1661) "of another realization"; Fig. 4
       caption: the circles are of an earlier draw of the mergers (or rerun the two points); the pixel width in degrees beside
       the localization; M2's suggestion to measure assumed-minus-known at two pixel sizes on five realizations (GPU, small).
       SHOULD FIX, ACCEPTED: S1 levels into Table III and out of the prose; S2 the pixel series to Appendix A; S3 the order of
       Sec. IV E; S4 the abstract in six to eight sentences with fewer "With"; S5 floats; S6 Eqs. (4) and (6) inline or to the
       appendix; S8 Fig. 3 split and its fractions spaced; S9 the summary figure with small markers and a cut axis; S10 to S13
       captions and Table III's half-width at a prior edge; S14 to S19 names (the analysis "one population per host class";
       "both populations known"; "host class" only; "hold" in one sense; "assigns"); S20 to S25 prose (the "With X, Y gives Z,
       against W" frame, pseudo-clefts, scaffold words of the Conclusions, eleven phrases to make plain, mechanisms in the
       we-read register, the innermost-shell shift given its due); S26 factors against printed half-widths; S28 the observed-like
       values against the cited fit; S29 two citations and three issue numbers; S30 stripped sources for arXiv; S31 the list of
       what was not tested (localization volume, inclination, more than two shifts). S27 (availability, funding, authors) is the
       owner's and is asked once, when the paper is ready to send.
       CONSIDER: C1 the combined rate per host; C2, C3, C5, C6, C7, C8 one clause each; C4 the observed-like levels in the
       Validation; C9 the polygonal peak of Fig. 10(a); C10 the cluster name; C11 stale comments.
       THE REFEREE'S QUESTIONS (REVIEW_4 Sec. 7): read them when the seventeen-parameter fits are in; that result answers the
       first group (what the inferred population leaves fixed).

    c. PART B, APPLIED 8 Dec (a Fable writer for `main.tex`, two Opus agents for the figures and the macros, one Opus agent for
       the queue of the pixel test; each checked by me before it was kept). What was decided where the review left a choice:
       NAMES: the analysis that infers a population for each host class is "one population per host class" (text, tables,
          legends); "host-dependent populations" names the mergers only; "both populations known"; "population known";
          "population assumed"; "single population"; "host class" only. Subsection titles unchanged (Fig. 10 prints them).
       S1, S12: Table III prints the credible level of the input in parentheses after each value; its last column is headed as
          the sum of log10 B; the half-width of the population assumed is the median of the ten. Twenty levels stay in the prose,
          where the level is the point. No rows were added for both populations known: its numbers stay in the text beside the
          analyses they are compared with.
       S2: the pixel series (twice, half, a quarter of the width; the variance of the sum) is in Appendix A; four sentences stay.
       S3: Sec. IV E in the order assumed, single, one per class (H0); the fraction; offsets and Bayes factor; the cost.
       S4: the abstract has eight sentences and about 275 words as a reader counts (303 as pdftotext splits them). Kept at that:
          the journal is PRD, the form is the skill's, and each cut on offer removed a condition or an anchor.
       S5: floats within a page of their first citation, but the validation figure, which lands on the last page of its section.
       S6: the normalization and the slope identity are inline; the Method has four display equations, the appendices four.
       S8, S9, S11, S13, C9: the figure of the constraint from each host class has two panels with evenly spaced fractions; the
          probability of an AGN host is a figure of its own (`fig:hostprob`, Sec. IV E); the summary figure has small markers with
          capped bars on axes of 64 to 73 and 0.2 to 0.5, cut intervals marked by arrows with their ends; the label of Fig. 1(b);
          the combined posterior of the validation figure on a grid ten times finer. The VALUES stay on the stored grid (on the
          finer one `\KnownBothHzeroCombHalfWid` would print 0.44 for 0.45, a difference of 0.008 km/s/Mpc).
       S26: the sentences that give a factor between half-widths print the half-widths with three figures (`...Fine` macros).
       S28: checked at the source: Table II's observed-like values are those of the published fit; the text stands.
       S29: `Dickey:1971` and `LIGOScientific:2017vwq` cited; the JCAP entries carry their issue numbers.
       S30: `scripts/make_arxiv_source.py` writes the source without comments and with only the macros the text uses.
       S31, C1 to C8, C11, C12, the must-fix remainder: applied as the review asks. C7: the injections of the host-dependent sets
          are 2.5e8 per realization for the peak-dominated spectrum and 1.1e9 for the observed-like one (two macros).
       C10: the cluster of the acknowledgments is the one the runs used (Slurm cluster name vera).
       M2'S MEASUREMENT: queued 8 Dec (twenty grids at half the pixel width, analysis 16 block (k)); the Validation's last sentence
          states the shift between the population assumed and both populations known at both pixel sizes, its four numbers red
          until the runs exist (expected about 9 Dec, 21:00 UTC), marked `% EXPECTED`.
       THE CHECK RUN OF THE LOWEST REALIZATION at 32,000 samples per merger is in the Validation's third test (64.8 +1.8 -1.7
          against 63.7 +1.6 -1.2; about 26% of its distance from the input read as owed to the posterior samples drawn).
       CLAIMS THAT CHANGED IN SUBSTANCE (the writer's list, read by me): the Introduction and Sec. IV E say "most of the bias" for
          the single population (a remnant that contradicted M1); the paired shift of one population per host class is stated
          (+0.1, from -0.3 to 0.6); the asymmetric prior on the spin offset is worth 0.23 in log10 B; the Conclusions carry the
          two cases of the fraction and the cost of the unknown host class as a number (1.5 to 3.4 times as many mergers).
       NOT DONE: S27 (availability, funding, authors) is the owner's, asked once when the paper is ready to send.
       GATES: build_values exit 0 (2611 macros, 37 new, none changed or removed against the commit before); audit 110 of 110
          (seven new checks: J16 to J21, S15); figures 532 numbers with 0 mismatches; 21 pp; 0 errors, 0 undefined, 0 overfull.

19. REVIEW_5 (a short independent check of the parts rewritten in Part B, 9 Dec 2026, `REVIEW_5.md`: 4 must fix, 16 should fix, 18
    smaller; approved by the owner on 8 Dec as "Short check", run a day early because the owner meets the second author on 9 Dec).
    Its verdict: every printed number in scope agrees with its macro and the captions are true of their renders. DECISIONS (9 Dec):
    a. APPLIED 9 Dec, in the text, with macros that exist (33 edits):
       M1 the abstract's parenthesis ("1000 detected mergers, from a spectrum with 0.90 of its mergers in the mass peak": 0.97 of
          the DETECTED mergers lie in the peak). M2 Sec. IV F's opening sentence limited to the observed-like spectrum. M3 the
          pixel sentence of the Validation (our pixels are 1.8 degrees wide; the localization widths are one-sigma). M4 Appendix A
          says that the narrowing by 10% is of one realization on average and that the combined interval does not narrow.
       S2 the third test claims what it measures (the median moves by a fraction of the half-width) and says that the interval of
          the lowest realization is wider with more samples, which one realization cannot call typical. S3 the Validation names the
          control that fails: with both populations known the input fraction lies at the 92% level for the peak-dominated spectrum.
       S4 "one population for both host classes" is gone (it read as the opposite of "one population per host class"). S5 the
          no-catalog interval of the reference realization lies above the input, and the combined one contains it. S6 the reading
          of the fraction as the detected fraction is said not to hold for the observed-like spectrum, with its numbers, and "we
          have no account of the difference"; the excess common to one population per host class and both populations known is a
          reading. S7, S8 the abstract: units, "outside, at the 93% credible level", "on mergers with equal populations". S9 the
          Conclusions and the caption of Table III carry the pixel term. S10 the cost of the unknown host class with its
          conditions (1.5 at one half, 3.4 at one in ten, equal populations; 2.3 to 1.6 at three in ten with host-dependent
          populations). S11 the fifth observing run in the we-expect register. S14, S15 and the smaller items 1 to 3, 5, 6, 8 to
          12, 14 to 18.
    b. NOT APPLIED, with the reason:
       S1 (count the single realizations whose interval contains the input: seven of ten with both populations known, seven of
          ten for the single population, eight of ten for one population per host class, thirteen of fifteen observed-like): the
          owner's rule for this paper is Bayesian statements only, no coverage counts (`notes/OWNER_STYLE_DETAILS.md`); the macros
          `...Inside` exist and stay unused. FLAGGED TO THE OWNER on 9 Dec as the point a referee will raise; theirs to change.
       Smaller 7 ("(of another realization)" stays: REVIEW_4 M11 asked for it) and 13 (the arrow labels of the summary figure
          print the ends of the intervals; accepted).
    c. TO DO IN THE NUMBERS CHAIN (after 9 Dec; one Opus agent, or with the pixel-test update): S12 two rows for both
       populations known in Table III and in the summary figure (needs the mean half-width over the fifteen observed-like
       realizations, and the caption's list of inputs outside then gains the fraction of the peak-dominated row); S13 the dashed
       line of `fig_hostprob` labeled "input f_AGN"; S16 the mean and standard error of the ten paired shifts of the single
       population (0.31 +- 0.19 by the reviewer's arithmetic) as a macro and one clause; M4's combined half-width at half the pixel
       size (0.47 against 0.45) as a macro in Appendix A.
    d. THE REFEREE'S THREE QUESTIONS (REVIEW_5, last section): (1) how much of the single population's recovery of H0 is owed to
       what is held at its input: the seventeen-parameter fits answer it (about 12 to 16 Dec); (2) what f_AGN measures when both
       classes get one population: open, stated as open in Sec. IV E; (3) whether single-realization intervals and the pixel size
       are converged: disclosed with sizes for the median, not for the widths or the cause.
