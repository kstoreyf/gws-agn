# REVIEW_3: independent review of `main.tex` (build of 26 Nov 2026, 19 pages)

Line numbers are those of `working/paper_prd/main.tex` (1631 lines). Numbers are quoted as the PDF prints them.

## Verdict

1. The physics holds together and the ladder of assumptions is in place. The rendered PDF has no hit on the banned vocabulary, no em dash, no note to the author, and the 90% convention is kept with one exception (line 1087).
2. It is not ready for a referee. In four places the paper's own numbers contradict a claim or are passed over (the pixel size against the combined posteriors; "narrows $H_0$" against Fig. 7(a) and Table III; the single population with no catalog at $H_0<66$; the $f_{\rm AGN}$ rule of Sec. IV G against the observed-like row), and the closing claim is stronger than the single-population result allows.
3. The rest is cutting. Sec. IV C, the middle of Sec. IV E, Sec. IV G, Table IV and the abstract still read in part as a record of runs; about 1000 words and one table can go without loss.

## What I read, and what I did not

- **Read in full:** `main.tex` lines 1 to 1631, once, in order; the rendered text of all 19 pages (`pdftotext -layout`); all ten figure PNGs; the style skill with `vocabulary_gwcosmo.md`, `llm_tells.md` and `style_guide.md`; `notes/OWNER_STYLE_DETAILS.md`; item 13 of `REVISION_DECISIONS.md`.
- **Sentence-level audit, complete:** abstract, Introduction, Sec. IV E, Sec. IV F, Validation, Conclusions, all ten figure captions and four table captions.
- **Sentence-level audit, one pass only (findings are samples, not a full list):** Method (Sec. II), Simulated catalogs (Sec. III), Secs. IV A to IV D, Sec. IV G, both appendices.
- **Mechanical checks run:** banned-word and author-note greps on the rendered text (0 hits); word-frequency dump for coinages; words, display equations and sentence lengths per section; page of each float against the page of its first citation; red or black status of the 432 macros the text uses (30 red, 402 black).
- **Values file:** I looked up `values/results_macros.tex` for the status of each macro and, in the cases marked **[values file]** below (M3, M4, S16, mismatches 8 and 19), for a number that the PDF does not print. Those findings are not verifiable from the PDF alone.
- **Not opened:** `REVIEW.md`, `REVIEW_2.md`, `working/CHECKPOINT.md`, `notes/PAPER_SKELETON.md`, `notes/DESIGN.md`, `working/archive/`.
- **Not checked:** the build log (there is no `main.log` in the directory and I did not build); `refs.bib` for duplicate keys; statements about other people's work (one grep of the two verification notes for the GWTC-3 peak fraction returned nothing relevant); the figure PDFs through `pdftotext` (I read the PNGs by eye).
- Red numbers and sentences tagged `% EXPECTED` are reviewed for form and logic only.

---

## Must fix

### M1. The pixel-size test undoes the validation of the combined posteriors, and the text does not say so
**Lines 1407-1433 (Validation), 89-92 (abstract), 1393-1394.**

> "Combined over the twenty realizations, the finer pixels give $H_0=68.3^{+0.5}_{-0.5}$ with the input at the 93% credible level, where the pixels used throughout give $67.9^{+0.4}_{-0.4}$ with the input at the 47% level. The pixel size thus moves $H_0$ by 15% of the 90% half-width that 1000 mergers give."

Reason.
- The shift is $+0.31$ in the mean over twenty realizations, $+0.39$ with the Monte Carlo variance reduced, $+0.4$ in the combined posterior. The 90% half-widths of the combined posteriors, on which every credible level of the paper is quoted, are 0.4 to 0.9. Measured against the quantity the paper actually uses, the pixel size moves $H_0$ by the full half-width of twenty combined realizations, not by 15%.
- At the finer pixels the input of $H_0$ is outside the 90% interval. The paper says "inside the 90% interval" at 81% (line 1078) and "outside the 90% interval" at 98% (line 1230), and is silent at 93%. The agreement rule of the skill asks for the same wording everywhere.
- The abstract's validation clause (lines 89-92) is therefore true at one pixel size only.
- The pixels used throughout are $1.8^\circ$ wide; the mergers are localized to $1.0^\circ$ to $2.4^\circ$. A reader takes the finer pixels as the more accurate analysis, and the text does not say which is right. There is no third resolution to show that the answer has stopped moving, and the sign differs between sets ($+0.31$, $-0.25$, $+0.08$).
- Line 1393: "accurate at the level of the intervals quoted" is shown for one realization (0.28 against 1.9), not for the combined intervals.

What survives is every *difference* between two analyses of the same mergers (the 3.6 and the 0.9, the cost factors). What does not survive unqualified is an absolute credible level of $H_0$ in a combined posterior.

Proposed rewrite of the close of the paragraph (lines 1427-1433):

> "Combined over the twenty realizations, the finer pixels give $H_0=68.3^{+0.5}_{-0.5}$, with the input at the 93% credible level and outside the 90% interval, where the pixels used throughout give $67.9^{+0.4}_{-0.4}$ with the input at the 47% level. The pixel size thus moves $H_0$ by 0.3 to 0.4 km s$^{-1}$ Mpc$^{-1}$: 15% of the 90% half-width of one realization, and as much as the half-width of twenty combined. The credible levels of $H_0$ quoted for combined posteriors carry this term; the differences between two analyses of the same mergers do not."

Line 1393: "Third, the Monte Carlo sums of the likelihood are accurate at the level of the intervals of one realization (Appendix A)."

Abstract, lines 89-92: add the term to the clause, for example "... combined over twenty realizations, with a dependence of $H_0$ on the pixel size of 0.3 km s$^{-1}$ Mpc$^{-1}$".

A referee will ask for a third resolution on at least the five realizations of the second test. I would run it before submission.

### M2. "Narrows $H_0$" and "1.3 times as many mergers" are contradicted by Fig. 7(a) and by Table III as printed
**Lines 68-71 (abstract), 1042-1044, 1149-1155, 1191-1195; Table III rows at 649-650; Fig. 7(a).**

> "inferring one for each host class measures how the classes differ and narrows $H_0$ (Fig. 7, Table III)"
> "the single population needs 1.3 times as many mergers for the same 90% half-width of $H_0$"
> "the two populations are inferred from the same mergers at no measured cost in $H_0$"

Reason.
- Fig. 7(a), cited for "narrows", shows the opposite: the host-dependent curve is lower and wider than the single-population curve, because it combines five realizations and the other ten. The abstract has the same problem in one sentence: $68.2^{+0.6}_{-0.6}$ beside $67.9^{+0.9}_{-0.8}$.
- Scaled to one realization, the combined posteriors give the same precision for both: $0.6\sqrt{10}=1.9$ and $0.85\sqrt{5}=1.9$. With the populations known, $0.5\sqrt{10}=1.6$. So the combined posteriors say that the host-dependent analysis is as wide as the single population and wider than the populations known, a cost of about $(1.9/1.6)^2=1.4$ in mergers, where the text says no cost.
- The 1.3 rests on the means of single-realization half-widths, 1.6 [1.4, 1.8] against 1.9 [1.8, 2.0]. Five posteriors of half-width 1.4 to 1.8 multiply to about 0.71, and the combined posterior prints 0.85. The same excess shows in the offsets: realization A gives $\pm1.4\,M_\odot$ and $^{+0.031}_{-0.037}$, the five combined $\pm0.8$ and $^{+0.020}_{-0.019}$, which scale back to $\pm1.8$ and $\pm0.044$ per realization. For every other analysis the two routes agree (known: $2.0/\sqrt{20}=0.45$; single: $1.9/\sqrt{10}=0.60$; populations known: $1.6/\sqrt{10}=0.51$). Either the single-realization posteriors of the eight-parameter analysis are too narrow or its combined posterior is too wide. I cannot tell which from the manuscript (arithmetic on printed, rounded numbers).
- The range of the 1.3 is [1.0, 1.8]: in one realization there is no gain. The abstract drops the range.

What to do.
1. Draw the three curves of Fig. 7 and the three rows of Table III from the same five realizations, so that a width can be read off.
2. Reconcile the mean half-width 1.6 with the combined 0.85 before any sentence says "narrows" or "no cost".
3. Until then, lines 1042-1044: "Inferring a single population removes the bias, and inferring one for each host class measures how the classes differ and returns the input fraction (Fig. 7, Table III)." Abstract lines 68-71: drop the sentence, or keep the half-width with its range: "... the single population needs 1.3 [1.0, 1.8] times as many mergers ...".

### M3. The single population with no catalog excludes the input, and the text counts "two cases"
**Lines 1109-1113, 1287-1291, 651 (Table III), 1322-1328 (Fig. 9 caption).**

> "the posterior of $H_0$ on realization A extends from 61 to 94 km s$^{-1}$ Mpc$^{-1}$ at 90% credibility"
> Table III: "Single population, no catalog | five | $<66$"
> "$H_0$ leaves the input in two cases"
> "Among the rows with an interval, only the two with the population assumed have the input outside that of $H_0$."

Reason. The input is 67.74 and the 90% upper limit over five realizations is 66. By the paper's own convention that is a third case. **[values file]** lines 941 and 947 give the combined posterior as $59^{+8}_{-8}$ with the input at the 91% level. The text reports only realization A (median 78 at line 1241), so a reader meets "61 to 94" in the text and "$<66$" in the table with nothing between them. The caption's "among the rows with an interval" is built to step around the row. This is also the row of most interest outside this paper: a spectral siren analysis with one population, applied to mergers that have two.

Proposed text, after line 1113:

> "Combined over five realizations the posterior leans on the lower edge of the prior, with $H_0<66$ at 90% credibility for an input of 67.74: without the catalogs a single population does not recover $H_0$ from these mergers."

and a reading of the direction, which the paper owes the reader (see referee question 10).

Line 1287: "$H_0$ leaves the input in three cases, and in each the analysis lacks something that the mergers have: ..." with the third named.

Fig. 9 caption, last sentence: "The input of $H_0$ lies outside the 90% interval in the two rows with the population assumed, and above the 90% upper limit of the single population with no catalog."

### M4. The rule of Sec. IV G for $f_{\rm AGN}$ is contradicted by a final row of Table III
**Lines 1302-1308; Table III row at 654; Fig. 8(c); lines 1105-1108 and 1246-1248.**

> "On mergers with host-dependent populations an analysis with one population for both classes, assumed or inferred, has one detection probability for both and returns the AGN share of the detected mergers"

Reason. With the observed-like spectrum the assumed population returns $f_{\rm AGN}=0.306^{+0.017}_{-0.017}$ over fifteen realizations (black, final): the input 0.30, not the detected share. **[values file]** line 1500 gives that share as 0.341 (`\ObsHDfDetMean`), outside the interval, and line 1061 puts the input at the 46% level. Fig. 8(c) already shows the dotted curve on the input line. The rule holds for the peak-dominated rows (0.355 and 0.358 against 0.364) and fails for the one observed-like row that is final. The red placeholder at lines 1247-1248 (0.34 for the single population) is worded for the rule.

Proposed rewrite of lines 1302-1308:

> "The fraction $f_{\rm AGN}$ keeps its interval from the first row to the last, with two exceptions. With the peak-dominated spectrum an analysis with one population for both classes, assumed or inferred, returns the AGN fraction of the detected mergers, $0.355^{+0.029}_{-0.029}$ with the population assumed and 0.30 at the 99.8% credible level; with the observed-like spectrum the assumed population returns the input, $0.306^{+0.017}_{-0.017}$. And $f_{\rm AGN}$ follows its prior when the number densities are inferred."

Lines 1105-1108 state the mechanism as fact. Mark it as a reading ("We read this as one detection probability for both classes ...") and say why the two spectra differ, or say that it is not understood.

### M5. A 68% half-width and coverage counts, against the author's two conventions
**Lines 1080-1091 (Sec. IV E), 1355-1359 (Validation).**

> "Taken singly, seven of the ten realizations hold the input inside their 90% interval ... With the two populations at their inputs seven of ten do ... the median of realization A varies between redraws of the posterior samples by 0.22 km s$^{-1}$ Mpc$^{-1}$, 0.23 of its 68% half-width ... stays at 64.7 km s$^{-1}$ Mpc$^{-1}$ in the mean over five redraws."
> "in twenty of twenty cases with the population known and in four of five with host-dependent populations, and that of $f_{\rm AGN}$ in seventeen of twenty and in five of five"

Reason.
- "68% half-width" breaks "90% everywhere". The same comparison in the Validation (line 1398) and in Appendix A uses the 90% half-width, so one kind of statement has two conventions. In 90% terms it is 0.22 against 1.6, about 14%.
- The counts are coverage counts. `OWNER_STYLE_DETAILS.md` line 11: the later rule is Bayesian only, "no counts", and it wins over the skill.
- The passage is validation material and process ("redraws", "in the mean over five redraws") inside the section that carries the result of the paper.
- "We read most of it as the draw of the realization that lies lowest" explains nothing: a realization at $64.2^{+2.1}_{-1.7}$ for an input of 67.74 is what needs explaining (referee question 3).

Proposed for Sec. IV E, replacing lines 1080-1091:

> "One at a time the ten realizations scatter about the input by more than their intervals: the lowest gives $64.2^{+2.1}_{-1.7}$ and the highest $70.6^{+2.0}_{-2.0}$ km s$^{-1}$ Mpc$^{-1}$. With the populations known the same realizations lie low and high, so the scatter is not owed to the inferred population (Sec. V)."

Proposed for the Validation, in the third test:

> "For mergers with host-dependent populations, drawing the posterior samples anew moves the median of $H_0$ of realization A by 0.22 km s$^{-1}$ Mpc$^{-1}$, against a 90% half-width of 1.6, and leaves the lowest realization at 64.7: its place belongs to the mergers drawn and not to the Monte Carlo sums."

Replace the counts of lines 1355-1359 by the credible level of the input in the least favorable single realization of each set (two macros to request), or cut the sentence.

### M6. The first sentence of the abstract reads as a measurement on data
**Lines 55-58.**

> "We infer the Hubble constant $H_0$ from binary black hole mergers together with the fraction $f_{\rm AGN}$ of mergers hosted by active galactic nuclei (AGN), assigning each merger to a galaxy catalog or to an AGN catalog ..."

Reason. On the first screen this is a measurement of $H_0$ from observed mergers. "Simulations" arrives in the second sentence, 45 words later. The skill also asks for a first sentence without method words; this one carries the method.

Proposed:

> "We study how the Hubble constant $H_0$ is measured from binary black hole mergers whose hosts are of two kinds, galaxies and active galactic nuclei (AGN), when the masses and spins of the mergers depend on the host."

The full proposed abstract is under S1.

### M7. The closing claim is stronger than the single-population result
**Lines 93-94 (abstract, EXPECTED), 1439-1441 (Conclusions), title.**

> "A dark siren measurement from more than one kind of host has to infer where the mergers are and what they are together."
> "a dark siren measurement of $H_0$ from them holds when both are inferred together"

Reason. The body shows that for $H_0$ a single inferred population is enough: $68.2^{+0.6}_{-0.6}$ with the input at the 81% level, and $67.8^{+0.9}_{-0.8}$ at 9.3% with offsets twice as large. What fails is an *assumed* population. What needs a population for each host class is $f_{\rm AGN}$ (0.358 against 0.32 for an input of 0.30) and the offsets. The title, the last line of the abstract and the first line of the Conclusions let a reader conclude that host-dependent populations are needed for $H_0$, and a referee will point to the paper's own Table III. Say which inference each parameter needs.

Proposed, abstract:

> "A dark siren measurement from more than one kind of host has to infer the population with $H_0$, and a population for each kind of host to say how many mergers each one hosts."

Proposed, Conclusions, first sentences:

> "BBH mergers hosted by two classes of object can be told apart as populations by where they are and by what they are. For $H_0$ it is enough that the population is inferred and not assumed. For the fraction of mergers that each class hosts, and for the differences between the classes, each class needs its own."

This also gives the 3.6 km s$^{-1}$ Mpc$^{-1}$ an addressee: the Introduction should say which published analyses hold the population fixed (referee question 12).

---

## Should fix

### S1. The abstract: 400 words, no short sentence, numbers without the width beside them
**Lines 55-94.** Eight sentences, which is the skill's count, but about 400 rendered words (mean 50 words a sentence, the longest 81) and 21 numbers.

- Lines 72-75: "moves the median of $H_0$ by 0.9 ..., where the peak-dominated spectrum gave 3.6". Neither number has a width beside it. The 90% half-width of one realization is 1.6 for both spectra (lines 1171, 1209): the first bias is twice the half-width of 1000 mergers, the second about half of it. That is the physical meaning, and it is in neither the abstract nor Sec. IV F.
- Line 74: "the peak-dominated spectrum" is a handle of this paper used in the abstract without its gloss.
- Lines 68-69: $\log_{10}\mathcal{B}$ "between 2.5 and 8.4" without the prior ranges that line 209 promises, and in place of the measured offsets, which the abstract never gives although the title names them.
- Lines 82-88: the 0.82 of the abstract is printed in the body only in the Validation (line 1378); Sec. IV B opens with 0.81 (line 686), a different analysis. See number mismatch 1.
- Lines 91-92: "mergers with no AGN hosts give $f_{\rm AGN}<0.019$" reads as twenty realizations; it is five.

Proposed abstract (about 270 words; the numbers are the PDF's; the proof-of-principle half-widths and the cost of the unknown host class are left to the body, as item 13b of the revision decisions allows):

> "We study how the Hubble constant $H_0$ is measured from binary black hole mergers whose hosts are of two kinds, galaxies and active galactic nuclei (AGN), when the masses and spins of the mergers depend on the host. One likelihood assigns each merger to a galaxy catalog or to an AGN catalog that trace one density field, and infers $H_0$, the fraction $f_{\rm AGN}$ of mergers hosted by AGN and a mass and spin distribution for each host class. On simulated catalogs of 1000 detected mergers, three in ten hosted by AGN with a mass peak $5\,M_\odot$ higher and a mean effective spin 0.10 higher, an analysis that assumes the population of the galaxy-hosted mergers for all of them finds $H_0=71.3^{+0.7}_{-0.6}$ km s$^{-1}$ Mpc$^{-1}$ for an input of 67.74 (90% credible interval of the posterior combined over ten realizations; 0.90 of the mergers in the mass peak). Inferring a single population removes that bias, $H_0=68.2^{+0.6}_{-0.6}$, and returns the AGN fraction of the detected mergers, $0.358^{+0.028}_{-0.029}$, in place of the input 0.30. Inferring a population for each host class finds $H_0=67.9^{+0.9}_{-0.8}$ and $f_{\rm AGN}=0.32^{+0.04}_{-0.04}$ over five realizations, with a mass offset of $4.6^{+0.8}_{-0.8}\,M_\odot$ and a spin offset of $0.126^{+0.020}_{-0.019}$, its input at the 98% credible level. With a mass spectrum like the observed one, in which 0.092 of the mergers are in the peak, the assumed population moves $H_0$ by 0.9 km s$^{-1}$ Mpc$^{-1}$ where it moved it by 3.6, against a 90% half-width of 1.6 from 1000 mergers. With flux-limited catalogs the mergers measure the merger rate per AGN relative to that per galaxy, and $f_{\rm AGN}$ follows only once the number of AGN is given: a factor of two in that number moves $f_{\rm AGN}$ by 0.145, against a 90% half-width of 0.08. A dark siren measurement from more than one kind of host has to infer the population with $H_0$, and a population for each kind of host to say how many mergers each one hosts."

The validation clause returns once M1 is settled.

### S2. Sec. IV G restates the body and opens by announcing its contents
**Lines 1283-1310.** "Figure 9 and Table III collect $H_0$ and $f_{\rm AGN}$ under each set of assumptions." is an announcement. The 0.9, the 3.6 and the 98% then appear for the third time (abstract, Sec. IV F, here). The one new result, the galaxy catalog alone at $68.6^{+1.7}_{-2.0}$ with its reading, belongs to Sec. IV A, where the galaxy catalog alone is discussed on realization A.

Proposed: move lines 1296-1301 to the end of Sec. IV A; keep three sentences here as the lead-in to Fig. 9 (the cases in which $H_0$ leaves the input, after M3; the $f_{\rm AGN}$ exceptions, after M4); drop the rest. The heading "One assumption at a time" is a slogan about the exposition; with three sentences left the subsection can close Sec. IV F, or take a noun heading ("$H_0$ and $f_{\rm AGN}$ under each assumption").

### S3. Sec. IV C is the heaviest subsection after IV E and reads in part as a log of tests
**Lines 803-969: 1009 words, two figures and a table, against 1249 words for the result of the paper.**

- Lines 884-915: one paragraph, 32 lines, some twenty numbers: doubling, halving, three realizations, two units. Proposed, in its place:

> "At $m<18$ half of the detected mergers lie where the catalog is incomplete, and for them the assumed density also sets how much of each merger is given to the uniform hosts. Doubling the AGN number density then moves $f_{\rm AGN}$ by 0.073 [0.044, 0.100] over three realizations, where Eq. (5) predicts 0.154, and moves $H_0$ by $-0.66$ [$-0.79$, $-0.53$] km s$^{-1}$ Mpc$^{-1}$, against a 90% half-width of 2.2. The sign of that shift follows the unit: with the densities given in Mpc$^{-3}$ the same doubling moves $H_0$ by $+1.62$ on realization A, which we read as a larger $H_0$ taking up part of the doubled density, since at a fixed density in Mpc$^{-3}$ the number of hosts in a redshift shell falls as $H_0^{-3}$. The fraction of mergers hosted by AGN thus refers to a volume and needs the number of AGN in it [16]."

- Lines 913-915: "a factor of two remains the size of the question for hosts that a catalog holds at no redshift, such as obscured AGN". The reader has to construct the sense, and the factor of two has no source. Proposed: "For hosts that no catalog holds at any redshift, such as obscured AGN, the number itself is uncertain, and $f_{\rm AGN}$ with it." Give the uncertainty with a citation or leave the number out.
- Table IV (lines 917-941) is the one table that reads like a lab report: nine columns in which $H_0$, $f_{\rm AGN}$ and $\mathcal{R}$ are the same to the last digit in three or four of five rows ($68.4^{+1.9}_{-2.0}$ three times, $0.27^{+0.08}_{-0.08}$ four times, $37^{+17}_{-13}$ four times). Fig. 4(a) already shows that nothing moves, and the two numbers that do move (the limits on $\log_{10}n_{\rm gal}$) are in the text at lines 956-961. Cut the table.
- The subsection relaxes two assumptions (complete catalogs, then known number densities) and carries two side arguments (the volume to which the hosts are normalized; the unit of the density). Two short subsections, or one with the side arguments cut to a sentence each, would read as one step.

### S4. One object, several names; one word, two senses
- **"with the populations known" and "with the two populations at their inputs"** are the same analysis. Sec. II A defines the first (line 297). Sec. IV E and IV F use the second at lines 1050, 1083, 1167, 1225, 1231, 1234 and the first at lines 1170 and 1250; the Fig. 3 caption has a third, "both known to the analysis" (line 709), and Sec. IV F a fourth, "known to the analysis" (line 1209). Use the defined name throughout.
- **"share"** carries the coined "cataloged share" $F_k$ (line 278, with "dubbed here as") and also "the AGN share of the detected mergers" (lines 1108, 1129, 1305, 1449), a different quantity that carries an argument, plus "a small share of the hosts" (863) and "the larger share of AGN-hosted mergers" (1185). Keep "share" for $F_k$; write "the AGN fraction of the detected mergers" for the other.
- **"the simulated signals that give the detected fraction"** (lines 313, 395, 1399, 1419, 1536, 1572, 1593) stands for what the field calls injections, and "detected fraction" for the selection term. The Introduction uses the field's word, "selection effects" (lines 135, 164), and the Method then drops it: the symptom the skill names. Gloss once at line 251, "The denominator, the selection term, is the detected fraction of the same mixture", and at line 395, "simulated signals (injections) that give the detected fraction".
- **"population assumed"** is missing from the list of limits in Sec. II A (lines 290-305) and is first defined in the Table III caption (lines 625-627). Add after line 298: "Applied to mergers with host-dependent populations, the analysis that holds one population at the inputs of the galaxy class no longer has the population right; we call it the analysis with the population assumed."
- **"realization A"** (41 occurrences) is a letter label introduced with "dubbed here as" (line 398). `OWNER_STYLE_DETAILS.md` section 6: "No run names, seeds, letters or version tags anywhere a reader can see"; "dubbed here as" is for a handle the physics needs. "The reference realization" does the same work in words.
- **"event" and "merger"**: "detected events" (241), "Event sets" (481, 484, 522), "event $i$" (1547) beside "merger" everywhere else.

### S5. Fig. 9 and Table III: rows of three to twenty realizations, no number for what each assumption costs
**Lines 617-660, 1312-1331.**
- The rows combine twenty, five, five, five, three, ten, ten, ten, ten, five, five, fifteen, ten, five and ten realizations. A reader compares the bars of Fig. 9 from row to row, which is what "one assumption at a time" asks for, and reads differences of precision that are differences in the number of realizations. Neither the figure nor its caption gives the numbers.
- The paper's unit of precision is the 90% half-width from 1000 mergers. Add it to Table III as a column, the mean over the realizations of each row. The text already holds most of the entries, some as means and some for realization A only: 2.0, 3.2, 5.6, 2.2, 2.3, ..., 1.9, 1.6. That column is the story of the paper in numbers, and it makes M2 visible at once.
- The "Realizations" column prints words ("twenty", "five", "fifteen"). A table takes numerals.
- Fig. 9 has rows that Table III lacks ($m<21$, 20, 19; the AGN catalog alone) and line 1286 says both "collect" the same thing.
- Caption, add: "The rows combine between three and twenty realizations (Table III), so the widths of different rows are not to be compared."

### S6. Captions
- **Fig. 7 (lines 1117-1130).** In panel (b) the input sits on the edge of the 90% region, and the closing sentence is silent on it. Add: "In (b) the input lies on the edge of the region: the spin offset is recovered high, with its input at the 98% credible level."
- **Fig. 10 (lines 1383-1389).** No closing sentence and no number of realizations (twenty, ten and five in (a); five, five and twenty in (b)). The two green curves of (a) differ only in line style and their in-figure labels point at nothing. Proposed title and close: "Recovery of the inputs in posteriors combined over realizations. ... Each posterior holds its input inside its 90% interval." (to be checked when the red curve is final).
- **Fig. 8 (lines 1255-1262).** "combined over realizations": give the numbers, as the Fig. 7 caption does.
- **Fig. 1 (lines 402-412).** The markers and colors of (a) are named only by repeating the legend. The four curves of (b) are labeled 100.0%, 81.4%, 31.5% and 9.5%, a third measure of completeness (hosts inside $z=0.31$) of which only the 9.5 appears in the text; Table II and the text use the completeness weighted by the mergers (100, 99, 90, 49) and the redshift of completeness. Label the curves with their flux limits, in the plotting script.
- **Fig. 3 (lines 703-728).** 291 words, the longest caption, with a routing sentence: "The series with host-dependent populations and panel (c) belong to Sec. IV E, and panel (b) to Sec. IV F." A caption that tells the reader where its parts belong marks a figure that serves three subsections (see S8). Line 709: "both known to the analysis and with the host class unknown" should read "both with the populations known and the host class unknown".
- **Fig. 4 (lines 829-844).** The $m<18$ points fall below their curve at both ends and the caption calls the curves "predictions". Add: "the $m<18$ points depart from their curve, where half of the mergers lie beyond the complete part of the catalog."
- **Fig. 9**: see M3 and S5.

### S7. One color per analysis
Green is "population known, both catalogs" in Figs. 2, 6 and 10 and "host-dependent populations" in Fig. 7; in Fig. 10(a) both analyses are green. Dotted is "no catalog" in Figs. 2 and 6 and "population assumed" in Figs. 7 and 8. Fix one color and one line style per analysis in the plotting scripts and regenerate.

### S8. Floats arrive one to three pages after their first citation, and two land in the Conclusions
Measured on the PDF: Fig. 3 is cited on page 6 and printed on page 9; Table I cited on 2, printed on 5; Fig. 4 cited on 7, printed on 10; Fig. 8 cited on 13, printed on 15; Fig. 9 (cited on 14) and Fig. 10 (cited on 14) are printed on pages 16 and 17, inside the Conclusions, which begin on page 15. Ten full-width figures and two full-width tables are more than fourteen pages of text can place. Cutting Table IV, and splitting Fig. 3 so that panel (c) goes to Sec. IV E and panel (b) to Sec. IV F, helps both the layout and the reading.

### S9. "We have not separated the two", four times
**Lines 698, 799, 1216, 1301.** Each is a caveat with no size, bound or test, against the skill's rule, and four of them read as a list of runs not made. Density against bias (698, 799) is one run with the AGN bias set to that of the galaxies; if it is not to be made, say it once, in Sec. IV B, and drop the other three.

### S10. Conventions and caveats said three times
- The meaning of the brackets: lines 690-692, 759-761, 877-878, and again in the Fig. 3 caption. Say it once, in the roadmap paragraph beside the interval convention: "A mean over realizations is followed in brackets by the smallest and the largest value among them."
- "The sets are different mergers": lines 739-741, 1166-1167, 1176-1179. Say it once in Sec. III C: "Sets with different inputs are independent draws; a difference between two of them is compared with the range over the realizations."

### S11. Sec. III C: "two event sets" that are many
**Lines 484, 509-515.** "We use two event sets." is followed by two spectra for each, then by sets with none, one in ten, half and all of the mergers hosted by AGN, then by sets with twice the offsets at three fractions. The last five lines are an inventory. Open with "Every set of mergers has one of two populations and one of two mass spectra." and put the inventory in a block of Table II (rows: population; columns: spectrum; entries: the fractions).

### S12. Proportionality claimed from two spectra
**Lines 1278-1281 and 1464-1466 (both EXPECTED).**

> "an assumed population exposes its $H_0$ to the masses in proportion to how sharp a feature the two classes do not share"
> "the bias of an assumed population and the precision of the mass offset scale with how many mergers sit in a feature that the two classes do not share"

Two points make no scaling, and the two that exist are not proportional: the bias falls by 4 (3.6 to 0.9) while the peak holds 10 times fewer mergers (0.90 to 0.092) and 2.2 times fewer detected ones (0.97 to 0.45). The first sentence also has to be read twice. Proposed:

> "An analysis of this kind therefore learns of a second host class from the positions and the spins first, and the bias of an assumed population is smaller when fewer mergers lie in the feature that the two classes do not share."
> "the bias of an assumed population and the precision of the mass offset both fall when fewer mergers sit in a feature that the two classes do not share (0.9 against 3.6 km s$^{-1}$ Mpc$^{-1}$ for 0.45 against 0.97 of the detected mergers)"

### S13. Conclusions
- **Line 1457:** "These statements depend on named inputs." The word "named" is the skill's instruction showing through. Proposed: "Four inputs set these numbers."
- **Lines 1480-1481:** "The likelihood applies as it stands to the observed mergers, with the Quaia catalog beside a galaxy catalog." Nothing in the body supports "as it stands": the simulated AGN are not entries of the galaxy catalog (lines 436-438), both catalogs share one completeness and one redshift error of $0.003\,(1+z)$, and the Conclusions themselves say that errors above 0.01 limit $f_{\rm AGN}$. The Introduction promises no statement about the observed mergers. Proposed: "The likelihood is not tied to the simulation. Applied to the observed mergers, with the Quaia catalog [14] beside a galaxy catalog, it meets two things that the simulation did not test: AGN that are also entries of the galaxy catalog, and redshift errors above the $0.003\,(1+z)$ used here."
- **Lines 1442-1450:** one sentence of 87 words with a parenthesis in the middle. Split after "between the classes".
- **Lines 1446-1447:** "at the 98% credible level of five realizations" does not parse. Proposed: "(the spin offset is $0.126^{+0.020}_{-0.019}$ for an input of 0.10, with the input at the 98% credible level of the posterior combined over five realizations)". It is odd that the one number of the first paragraph is the parameter that misses; give $H_0$ and the mass offset beside it.
- **Line 1489:** "Two effects stay open at that level": "that level" has no referent.

### S14. Introduction
- **Lines 130-136:** "limit the fraction hosted by unobscured AGN ... to at most 0.21, or to between 0.41 and 0.61" reads as a measured range. Sec. III A and the Conclusions have it right ("upper limits of 0.41 to 0.61"). Proposed: "the observed mergers give an upper limit of 0.21 on the fraction hosted by unobscured AGN with bolometric luminosities above $10^{44.5}$ erg s$^{-1}$ [15], and upper limits of 0.41 to 0.61, depending on the luminosity threshold, once AGN redshift errors and gravitational-wave selection effects are modeled [16] (95% credibility)."
- **Lines 181-191:** one sentence of about 110 words. Proposed: "We then remove one assumption at a time. With a known population and complete catalogs, the proof of principle, we also ask which mergers carry the constraint on $H_0$ and what is lost because the host class of a merger is not known. With flux-limited catalogs the mergers constrain the merger rate per host of one class relative to the other. With an inferred population the mass scale gives back part of its $H_0$ information. With populations that differ between the host classes, an analysis that assumes one population is biased in $H_0$, one that infers a single population is not, and the host-dependent analysis measures the difference. The last step is a mass spectrum like the observed one."
- **Lines 157-176:** the paragraph visits Bom and Palmese three times (157-160, 167-172, 175-176). One pass per paper.
- Count: 976 words, six paragraphs, no headline number. Within the skill's limits.

### S15. Appendix A gives the uncorrected values and not the corrected ones
**Lines 1579-1582.** "Without the term $\sigma_i^2/2$ the median of $f_{\rm AGN}$ is 0.266 at 2000 samples and 0.277 at 32000". The reader cannot see what the term buys. Add the two medians with the term.

### S16. A number of realization A given without saying so
**Lines 1093-1096.** "The mass peak of the single population settles at $\mu_{\rm G}=36.8^{+0.5}_{-0.5}\,M_\odot$ ..." sits between two sentences about ten combined realizations. **[values file]** `\HDSingleMuG` is realization A. Add "on realization A".

### S17. A sentence that records how the runs were laid out
**Lines 1233-1238.** "The five realizations that carry the host-dependent analysis below, and half of the single-population analysis, lie low ..." It is a caveat placed two sentences ahead of the claim it limits. Move it behind the host-dependent result (after line 1248) and word it as a fact about the mergers: "The five realizations of the host-dependent analysis lie low in every analysis: with the populations known they combine to $67.0^{+0.7}_{-0.7}$, the input at the 91% level and outside the 90% interval, where the other ten give $67.7^{+0.6}_{-0.5}$."

### S18. Validation, smaller points
- **Line 1339-1340:** "at each level of freedom". Proposed: "First, $H_0$ is recovered with the population known, with a single population inferred and with a population inferred for each host class [Fig. 10(a)]."
- **Lines 1350-1354:** two spin inputs outside the 90% interval, reported with their levels and no reading. See referee question 4.
- **Lines 1418-1420:** "with 32000 posterior samples per merger and six sets of simulated signals, on five of the realizations" is the setup of a run. Proposed: "With the Monte Carlo variance of $\ln\hat{\mathcal{L}}$ reduced, on five of the realizations, the median rises in each, by 0.39 on average."

### S19. Two sentences of Secs. II and III that a referee will stop at
- **Lines 278-280:** "$z_{\rm max}=1.10$, just beyond the most distant simulated signal that is detected", while the catalogs end at $z=1$ (line 419) and the most distant detected merger is at $z=0.31$ (line 477). Say at which $H_0$ the signal reaches that redshift and what the host density is between $z=1$ and $z_{\rm max}$.
- **Lines 444-446:** "$\sigma_z=0.003\,(1+z)$, so the catalogs are spectroscopic in quality". That is about 1000 km s$^{-1}$, ten times a spectroscopic error. "As good as the best photometric redshifts" or the number alone.

### S20. Sec. IV D (EXPECTED): its opening claim may not survive Sec. IV E
**Lines 988-995.** The section is worded for a cost of inferring the population (2.6 against 1.9). Sec. IV E, with final numbers, says the opposite in means of single realizations (1.6 against 1.6, "no measured cost", line 1194) and agrees with a cost in combined posteriors (M2). Settle M2 first; the opening sentence of Sec. IV D depends on it.

---

## Consider

- **"We read ... as (owed to)"**: 14 uses of "we read", 7 of "owed to", none of "we argue". The register is the right one; the same formula fourteen times is the uniform hedging that the skill warns of. Vary it.
- **"where" for "whereas"** (51 uses of "where", many of them contrasts: lines 74, 767, 890, 957, 1050, 1227) and **"against"** as the comparator (43). At line 1050 "where the same mergers ..." can be read as a place.
- **Fractions in three notations**: "0.092 of the mergers", "0.360 of the detected mergers", "49% of the detected mergers", "90% of the information", "three in ten". One notation per quantity; "0.092 of the mergers" reads better as 9.2%.
- **Sec. IV B relaxes no assumption.** It is 810 words and a three-panel figure between the proof of principle and the first relaxation, and it introduces three notions (host class known, the cost factor, the probability of an AGN host) of which two are used only in Sec. IV E. It could follow Sec. IV E, where the reader needs it, or be announced as the second half of the proof of principle.
- **Subsection titles.** Secs. III D and IV C are both "Flux-limited catalogs". The skill's pattern puts the finding in the title: "Flux-limited catalogs: the merger rate per host", "Populations that depend on the host: the bias of an assumed population".
- **Lines 765-773:** "about 90% of the information ... the percentages of the two classes add to 107%". A number that carries its own disclaimer; "about nine tenths" loses nothing.
- **Method against Data:** 1059 words and 6 display equations in Sec. II, 1071 words and none in Sec. III, 3 display equations in the appendices. Eq. (4) can go inline.
- **Words that encode results**: "seven in ten" (672, 1289), "a hundred times" (427, 697), "half of those detected" (900). They go stale silently if an input changes.
- **Table III:** three of its seven columns are empty in 13 of 15 rows. The two offsets and the Bayes factor are in the text; without those columns there is room for the half-width column of S5.
- **Units and brackets:** "1.6 km s$^{-1}$ Mpc$^{-1}$ [1.4, 1.8]" (1151, 1171) against "$-0.06$ [$-0.09$, $-0.03$] km s$^{-1}$ Mpc$^{-1}$" (880).
- **Credible levels to four digits** ("99.91%", "99.8%", ">99.99%") beside a Monte Carlo scatter of a quarter of a posterior width. ">99.9%" is honest.
- **"holds" in four senses** within Sec. IV C (a catalog holds hosts; a measurement holds; a parameter is held; a realization holds the input).
- **Line 1150-1157:** the correlation coefficient is appended by a semicolon to a sentence about half-widths. New sentence.
- **Fig. 5(a):** the label "constant merger rate per host" is crossed by two contours; the two open regions would read faster with a light fill.
- **Named without a citation:** the Dark Energy Survey (line 116). The reference for the fifth observing run prints the 2016 edition of the observing-scenarios review.
- **`figures/v1/`** holds the first draft's figures inside `figures/`. The skill asks for orphans out of the directory.
- **The motif** "where they are and what they are" lands in the last line of the abstract and the first line of the Conclusions, and the title carries no image. That is fine; I note only that the last line of the Conclusions ends on a different thought, which works.
- **EXPECTED tags on sentences whose numbers are final:** lines 631 and 1307-1308 (the $m<18$ row with the densities inferred is black).

---

## C. Number mismatches

Every number is a macro, so one macro never disagrees with itself. The mismatches are between different macros for what a reader takes to be one quantity, between text and figure, and in arithmetic that a reader can redo.

| # | Quantity | Location 1 | Location 2 | Note |
|---|---|---|---|---|
| 1 | Half-width of $H_0$ with every merger hosted by an AGN | 0.82: abstract l. 84; Validation l. 1378 | 0.81: Sec. IV B l. 686; 0.8: Validation l. 1405 | Three analyses (both catalogs; AGN catalog alone, mean; realization A). The abstract's number is not in the subsection it summarizes. |
| 2 | Precision of the host-dependent analysis against the single population | "1.3 times as many mergers": l. 70, 1154 | $68.2^{+0.6}_{-0.6}$ over ten and $67.9^{+0.9}_{-0.8}$ over five: l. 64, 649-650; Fig. 7(a) | Per realization both combined posteriors give 1.9. See M2. |
| 3 | Half-width of the host-dependent analysis | mean of single realizations 1.6 [1.4, 1.8]: l. 1151 | combined $^{+0.9}_{-0.8}$ over five: l. 1149 | Five posteriors of 1.4 to 1.8 multiply to about 0.71; printed 0.85. Same excess for the mass offset ($\pm1.4$ on A, $\pm0.8$ combined) and the spin offset. Not resolvable from printed numbers. |
| 4 | Cost of inferring the populations | "no measured cost", 1.6 against 1.6: l. 1191-1195 | combined: $0.85\sqrt5=1.9$ against $0.5\sqrt{10}=1.6$: l. 1051, 1149 | Follows from 3. |
| 5 | Cost factors against the printed half-widths | $(1.9/1.6)^2=1.4$, printed 1.3: l. 1151-1154 | $(1.6/1.3)^2=1.5$, printed 1.6: l. 1171-1182; $(1.4/1.1)^2=1.6$, printed 1.5: l. 735, 750, 756 | Rounding of the inputs. Line 759 says "the squared ratio of the two mean half-widths"; add "before rounding". |
| 6 | Single population, no catalog, host-dependent mergers | "from 61 to 94": l. 1111; "$78^{+16}_{-17}$": l. 1241 | "$<66$" over five: Table III l. 651, Fig. 9 | One analysis in three forms; the combined result excludes what realization A suggests. See M3. |
| 7 | Cases in which $H_0$ leaves the input | "two cases": l. 1287; caption l. 1327 | Table III l. 651: 90% upper limit 66, input 67.74 | Three by the paper's convention. |
| 8 | $f_{\rm AGN}$ of one population on host-dependent mergers | "returns the AGN share of the detected mergers": l. 1303-1305 | observed-like, population assumed: $0.306^{+0.017}_{-0.017}$, Table III l. 654; Fig. 8(c) | Detected fraction 0.341 **[values file]**. See M4. |
| 9 | Input of $H_0$ with the population known | "inside the 90% credible intervals": abstract l. 89-91; 47%: l. 589, 1343 | 93% at the finer pixels: l. 1429 | See M1. |
| 10 | Effect of the finer pixels on the width | "narrows by 10%": l. 1413 | combined half-width 0.5 against 0.4: l. 1428-1430 | As printed the combined interval widens. Probably rounding of 0.45; it reads as a contradiction. |
| 11 | Convention for the redraw scatter | "0.23 of its 68% half-width": l. 1087 | "against 90% half-widths": l. 1398 and Appendix A | See M5. |
| 12 | $f_{\rm AGN}$ with the densities inferred, $m<18$ | "$0.4^{+0.4}_{-0.4}$" on realization A: l. 948 | "$0.39^{+0.39}_{-0.35}$" over three: Table III l. 643 | Two roundings of a posterior that follows its prior. |
| 13 | No catalog, population known, realization A | "$72^{+6}_{-6}$", half-width "6": l. 664-665, 1003 | "3.1 times smaller" than 1.9: l. 668; mean over five 5.6: l. 688 | One significant figure beside 3.2 and 1.9; the printed 6 and 1.9 give 3.2. |
| 14 | Number of realizations within one comparison | Fig. 7 and Table III: ten, ten, five; Fig. 10(a): twenty, ten, five | Fig. 8: fifteen, ten, five; Table III top block: twenty, five, five, five, three, ten, ten | Not an error in any one place; every figure that compares analyses compares different numbers of realizations. See S5. |
| 15 | Realization counts in the Validation | "five realizations combined give $f_{\rm AGN}<0.019$": l. 1364 | abstract l. 89-92: the clause follows "twenty realizations" | The abstract reads as twenty. |
| 16 | Name of the analysis with the populations held | "with the populations known": l. 297, 1170, 1250 | "with the two populations at their inputs": l. 1050, 1083, 1167, 1225, 1231, 1234; "known to the analysis": l. 709, 1209 | See S4. |
| 17 | Completeness of the flux limits | 100, 99, 90, 49%: Table II, Fig. 4 top axis | 100.0, 81.4, 31.5, 9.5%: labels of Fig. 1(b) | Two measures; three of the figure's four numbers appear nowhere else. |
| 18 | Event sets | "We use two event sets": l. 484 | l. 509-515 list further sets at four fractions and at twice the offsets | See S11. |
| 19 | Peak fraction of the observed-like spectrum | "fitted to the third gravitational-wave catalog, with 0.092 of the mergers in the peak": l. 502-504 | GWTC-3's peak weight is about 0.04 | **[values file]** line 1501 says 0.092 is the weight after a taper and renormalization. The text mentions no taper. Unverified beyond that comment. |
| 20 | Level 4.1% | single population, equal populations: l. 1345 | host-dependent analysis, observed-like: l. 1246 | Both red; check that they are two numbers when the runs exist. |

Checked and consistent: the three headline values of $H_0$ with their realizations in abstract, Sec. IV E, Table III, Fig. 7 caption and Validation; 3.6 and 0.9 in abstract, Secs. IV E, IV F, IV G; the Bayes factors (2.5 to 8.4 per realization, 27 combined); the predictions of Eq. (5) at $m<20$ and $m<18$ and for the volume to $z=5$ (I recomputed them from $F_{\rm AGN}$: 0.148, $-0.110$, 0.159, 0.132 against the printed 0.145, $-0.106$, 0.154, 0.132); the numbers printed inside Figs. 3(c), 4 and 9 against the text; $\mathcal{R}=42.8$ from the counts of Table II; the 1.6% from 4161 AGN.

---

## E. Figures and tables, one line each

| Item | Readable at the width used | Caption says what is drawn and what to conclude | Intervals | Remark |
|---|---|---|---|---|
| Fig. 1 | yes | closing sentence yes; markers of (a) and curves of (b) not identified | none | relabel (b) by flux limit |
| Fig. 2 | yes | yes | 90% regions, stated | fine |
| Fig. 3 | yes; legend small | yes, but 291 words and a routing sentence | bars are smallest to largest, stated | split (b) and (c) to their sections |
| Fig. 4 | yes | yes; silent on the $m<18$ departure | 90%, stated | fine |
| Fig. 5 | (a) hard: open contours, label crossed | yes | 90%, stated | light fills |
| Fig. 6 | yes | yes (EXPECTED) | 90%, stated | placeholder |
| Fig. 7 | yes | silent on (b), where the input is on the edge | 90%, stated | same realizations for the three curves (M2) |
| Fig. 8 | yes | no realization counts | 90% by reference | placeholder in part |
| Fig. 9 | yes | closing sentence steps around the upper limit; no counts | 90%, stated | widths not comparable (S5) |
| Fig. 10 | yes; labels point at nothing | no closing sentence, no counts | none drawn | one color per analysis |
| Table I | yes | yes | n/a | fine |
| Table II | yes | yes | n/a | three tables in one; add the event sets |
| Table III | yes | yes, long | 90%, stated | words for numerals; add the half-width column |
| Table IV | wide, nine columns | yes | 90%, stated | lab report: cut |

All figures are `figure*` at `\textwidth` and drawn at 7 in, so nothing is scaled. All posterior panels show normalized densities with units. If production sets the two-panel figures at column width, their labels halve; worth asking for full width.

---

## D. Structure and length

- Words of main text, equations and captions stripped: Introduction 976; Method 1059; Simulated catalogs 1071; Results 4520 (IV A 322, IV B 810, IV C 1009, IV D 277, IV E 1249, IV F 598, IV G 257); Validation 758; Conclusions 614; appendices 861.
- One assumption per subsection: IV A yes (the anchor). IV B none (an analysis of where the constraint comes from). IV C two (completeness, then the number densities) plus two side arguments. IV D one. IV E one, and it is the result. IV F one. IV G is a summary.
- Each subsection says what was learned in its last sentence, and most of those sentences are good ("Doing so keeps $H_0$ and the rate per host, and gives up $f_{\rm AGN}$."; "The offsets are not paid for in $H_0$.").
- Weight: the anchor, the host classes and the flux limits take 2140 words before the reader reaches an unknown population; the result of the paper takes 1249. The flux limits are over-weighted for a step that the revision decisions list second of five.
- Paragraphs that can go or shrink without loss: lines 884-915 (to five sentences, S3); 1080-1091 (to two sentences, M5); 1283-1310 (to three sentences, S2); 1355-1359 (M5); 509-515 (to a table block, S11); 765-773 (to one sentence); the bracket and "different mergers" repetitions (S10); Table IV.
- Length: 19 pages is right for the content if about 1000 words and one table go; the cut is what stops Figs. 9 and 10 from landing in the Conclusions.

---

## B. The referee's read

### Claims of the abstract and the Conclusions against the body

| Claim | Number | Figure or table | Status |
|---|---|---|---|
| Assumed population: $71.3^{+0.7}_{-0.6}$ for 67.74 | l. 1048 | Fig. 7(a), Table III | carried |
| Single population: $68.2^{+0.6}_{-0.6}$ | l. 1077, 81% level | Fig. 7(a), Table III | carried; the level is in the body only |
| Host-dependent: $67.9^{+0.9}_{-0.8}$ | l. 1149, 26% level | Fig. 7(a), Fig. 10(a), Table III | carried |
| Preferred with $\log_{10}\mathcal{B}$ 2.5 to 8.4 | l. 1144-1147 | Table III gives the combined 27 only | carried; no prior range in the abstract |
| Single population needs 1.3 times the mergers | l. 1154, [1.0, 1.8] | none; Fig. 7(a) and Table III show the opposite | **not carried** (M2) |
| Observed-like: 0.9 where 3.6 | l. 1224-1227 | Fig. 8(a), Table III | carried; no width beside it |
| Flux limits: rate per host; 0.145 against 0.08 | l. 870-874 | Fig. 4(b) | carried |
| Half-width 3.5 to 0.82; 2.3 times the mergers | l. 737, 1378; l. 755 | Fig. 3(a) | carried; 0.82 is in the Validation only; the $N^{-1/2}$ law is assumed |
| Inputs inside the 90% over twenty; $f_{\rm AGN}<0.019$ | l. 589, 1365 | Fig. 2(a), Fig. 10 | carried at one pixel size (M1) |
| Has to infer where and what together | none | none | **stronger than the result** (M7) |
| Conclusions: returns $H_0$, the fraction and the differences | l. 1136-1150 | Fig. 7 | carried; the spin offset misses at 98%, said |
| Conclusions: a single inferred population returns the detected share | l. 1104 | Fig. 7(c) | carried for one spectrum (M4) |
| Conclusions: most of the constraint from AGN-hosted mergers; positions do not single them out | l. 766-772, 791-792 | Fig. 3(a), (c) | carried |
| Conclusions: bias and mass-offset precision "scale with" the peak | two spectra | Fig. 8 | **two points** (S12) |
| Conclusions: "applies as it stands to the observed mergers" | none | none | **not carried** (S13) |

### Questions a PRD referee in gravitational-wave cosmology would put

1. **Pixel size.** The result moves by 0.3 to 0.4 km s$^{-1}$ Mpc$^{-1}$ between two resolutions, with a sign that depends on the set, and the rise is shown not to be Monte Carlo noise. What is it? Show a third resolution. The pixels are as wide as the best localizations.
2. **Monte Carlo variance and the widths.** The variance of $\ln\hat{\mathcal{L}}$ is 3.6 for the reference set and 10.9 (4.9 at 32000 samples) with every merger hosted by an AGN, against the limit of one that the cited analyses keep. The validation shows the scatter of the *median*. The headline quantities are half-widths (0.82, the cost factors). The finer pixels, with twice the variance, give intervals 10% narrower (line 1413). Show the 90% half-width against the number of posterior samples for the reference set and for the all-AGN set.
3. **Are the single-realization posteriors calibrated for the host-dependent sets?** Three of ten realizations place the input outside their 90% interval in two analyses, one of them at $64.2^{+2.1}_{-1.7}$, stable under redraws; the combined eight-parameter posterior is wider than its five members imply (M2). State the scatter of the ten medians beside the mean posterior width, and carry the excess as an error term if it is real.
4. **The spins.** The spin mean of the galaxy class is recovered low (95% level) and the spin offset high (98% level), together, in the paper's most general analysis. The population width, 0.1, is narrower than the single-merger error, $0.20\times8/\rho_{\rm obs}$, the regime in which sums over posterior samples are least accurate. Is this the estimator, the prior edge at $-0.05$, or five realizations? More samples on one realization would say.
5. **Localization.** Sky errors of $1.0^\circ$ to $2.4^\circ$, distances to 11%, all mergers inside $z=0.31$: 17 AGN in a 90% volume. Which conclusions hold at $10^2$ to $10^3$ AGN per volume? The bias of an assumed population acts through the mass scale and should survive; the cost of the unknown host class and the half-widths will not. One set with wider localizations, or a scaling argument, would turn "not a forecast" into a statement of what carries over.
6. **AGN as a population apart.** Real AGN hosts are also entries of a galaxy catalog. How does Eq. (1) change when the classes overlap, and does the galaxy catalog alone then stay on the input? The catalogs also share one completeness and one redshift error; Quaia shares neither with a galaxy survey.
7. **What "unknown population" leaves known.** The power-law index, both mass limits, the mass-ratio law, the weight of the peak and the evolution of the rate are held at their inputs (lines 352-354). Each carries $H_0$ information in a spectral siren analysis. The statement that a single inferred population removes the bias is conditional on these, and the condition does not travel with the claim in Secs. IV D to IV F or in the abstract.
8. **The form of the host dependence.** The AGN class differs by a shift of the Gaussian peak and of the spin mean, with shared widths, and the analysis is given that form. Disk models predict a tail of repeated mergers and a broader spin distribution. What does the host-dependent analysis return when the model family is not that of the mergers? With the observed-like spectrum the offset touches 9% of the mergers by construction, which makes the 0.9 a lower end, not a typical value.
9. **The volume of $f_{\rm AGN}$.** With catalogs that hold 99% of the hosts of the mergers, $f_{\rm AGN}$ moves by 0.145 for a factor of two in the assumed density because the hosts are normalized to $z_{\rm max}=1.10$, where no merger is detected. Is that sensitivity physics or a convention? If $\mathcal{R}$ is the quantity free of the convention, why is the headline not $\mathcal{R}$, and why not quote $f_{\rm AGN}$ inside the volume that the detected mergers reach?
10. **The direction of the failures.** The AGN catalog alone and the assumed population at twice the offsets both send $H_0$ to the upper edge of the prior; the single population with no catalog sends it to the lower edge. The text gives the size of each and the reason for none. A posterior at a prior edge with no stated mechanism invites the suspicion of a numerical cause.
11. **The $N^{-1/2}$ law** behind every "times as many mergers" is assumed, not tested. With the host class unknown the assignment of mergers to classes improves with their number, so the cost factor may itself depend on $N$. Half the mergers of one realization would test it.
12. **Who assumes the population?** The bias of 3.6 concerns analyses that hold the population fixed. Name them in the Introduction (galaxy-catalog analyses with a fixed population exist and are cited by the paper for other reasons). The analysis closest to current practice, one population inferred with $H_0$, is unbiased in $H_0$ here; say so plainly, since it is good news for that practice and it is what the title's reader will want to know.
13. **Priors.** The prior on the spin offset is $[-0.05, 0.30]$, not symmetric, and the Bayes factors scale with its volume. What is $\log_{10}\mathcal{B}$ for a symmetric prior?
14. **Flux limits and populations together.** Every population result uses complete catalogs with $\sigma_z=0.003\,(1+z)$. The Conclusions should say that the two relaxations were not combined.
15. **Density against bias** is left open four times (S9). One set with equal biases answers it.
16. **Five realizations with a smallest-to-largest range** carry the cost factors (3.4 [1.6, 7.2]) and the comparison of the two spectra. The ranges are honest; a referee will still ask for more than five where the range spans a factor of four.
17. **The observed-like peak:** 0.092 against the published weight of about 0.04 (mismatch 19).
18. **The unit of the density.** The response of $H_0$ changes sign with the unit ($-0.68$ in $h^3$ Mpc$^{-3}$, $+1.62$ in Mpc$^{-3}$). That is a property of the model worth one sentence in the Method, where the unit is chosen, and a warning to anyone who fixes a density in Mpc$^{-3}$.
