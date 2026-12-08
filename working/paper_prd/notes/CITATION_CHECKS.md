# Citation checks for the first draft of `main.tex` (17 Nov 2026)

`main.tex` cites 85 entries of `refs_candidates.bib`; `refs.bib` holds exactly those. Forty of them
carry the note "abstract not read in this session (standard reference): confirm the specific
statement cited before use" (the "record only" entries). This file says, for each of those forty,
what the paper attributes to it and what was opened to confirm it, then lists the statements that
could not be confirmed and how the text was changed, and last the quotations and numbers taken
from entries that were not record-only.

How the checks were made: the arXiv API (`export.arxiv.org/api/query?id_list=...`) for abstracts,
`arxiv.org/html/<id>` and `ar5iv.labs.arxiv.org/html/<id>` for full text, and the INSPIRE API for
the one entry without an arXiv record. Requests carried arXiv numbers or texkeys only. "Abstract"
below means the abstract returned by the arXiv API on 16 Nov 2026; "full text" means the HTML
version was fetched and searched for the statement.

## 1. Record-only entries that the paper cites

### 1a. Confirmed in the full text

| key | statement in the paper | what was found |
|---|---|---|
| `Planck:2015fie` | the input cosmology (H0 = 67.74, Omega_m = 0.3075) is "close to the Planck 2015 values" | full text (ar5iv), parameter table: H0 = 67.74 +- 0.46 and Omega_m = 0.3089 +- 0.0062 in the last column. 0.3075 itself is not in the paper, hence "close to" |
| `Mandel:2018mve` | Eq. (2): likelihood marginalized over the merger rate with a log-uniform prior | full text (ar5iv): "if a prior pi(N) proportional to 1/N is assumed on the intrinsic event number or rate ... can be marginalised over N" |
| `Farr:2019rap` | last term of Eq. (A3) corrects for the uncertainty of the detected fraction | full text (ar5iv), Eq. (15): the term (3 N_obs + N_obs^2) / (2 N_eff). The text also gives N_eff > 4 N_obs; the paper's own requirement (5N) is not attributed to this reference |
| `Farah:2023vsc` | the measurement model of the mock events is "adapted from" it | full text (ar5iv), Appendix: observed signal-to-noise ratio = true value plus unit-variance Gaussian noise, detection when it exceeds 8, other uncertainties scaling inversely with it |
| `Essick:2023upv` | detection must be decided by the observed data on which the posterior is conditioned | abstract and full text (ar5iv): biases are "associated with the assumption that detectability is independent of the observed data given the true source parameters" |
| `LIGOScientific:2025pvj` | analyses of the observed catalogs limit the variance of ln L to one | full text (ar5iv), appendix: "we adopt a threshold on sigma^2_lnL of 1" |
| `Essick:2022ojx` | cited as the basis of that limit ("following Refs.") | full text (ar5iv): precision requirement stated through the variance of the log of the estimator; cited for it by the GWTC-4 population paper |
| `Talbot:2023pex` | same | full text (ar5iv): sets a threshold on the uncertainty of the log-likelihood estimator "above which we expect to see significant biases" |

### 1b. Confirmed from the abstract (general attributions; no number or quotation rests on them)

| key | statement in the paper | abstract says |
|---|---|---|
| `Schutz:1986gp` | a gravitational-wave signal gives the distance without a distance ladder; statistical assignment to galaxies | INSPIRE abstract: the signal "contains enough information to determine the absolute distance to the binary"; H0 from ten events. The statistical use of galaxies is attributed to this paper by the abstract of `Gair:2022zsa` ("as originally proposed by Schutz (1986)") |
| `Holz:2005df` | standard sirens | defines standard sirens, distance without redshift |
| `DelPozzo:2011vcw`, `LIGOScientific:2018gmd`, `DES:2019ccw`, `Gray:2019ksv`, `DES:2020nay`, `Palmese:2021mjm`, `Gair:2022zsa` | the dark siren method assigns each merger to the galaxies of a catalog in its localization volume | each abstract describes a statistical H0 measurement or its method with galaxies in the localization volume as potential hosts |
| `Taylor:2011fs`, `Farr:2019twy`, `Ezquiaga:2022zkx` | the spectral siren method uses features of the source-frame mass distribution | narrow neutron-star mass distribution; the pair-instability mass scale; "spectral sirens" from the full mass distribution |
| `Borghi:2023opd` | dark and spectral sirens combined in one likelihood | CHIMERA, "combining information from the population properties of compact binary mergers and galaxy catalogs" |
| `Dalya:2021ewn` | GLADE+ is the catalog of the GWTC-4 analysis | the GLADE+ catalog paper; the use in GWTC-4 is in the abstract of `LIGOScientific:2025jau` |
| `Bartos:2016dgn`, `Stone:2016wzz`, `Mckernan:2017ssq`, `Tagawa:2019osr` | AGN disks can capture black holes, pair them and drive them to merge | binaries trapped in the disk merge rapidly; hardening by gas and three-body scattering; merger rates, masses and spins in disks; binary formation by gas capture |
| `Yang:2019okq`, `Yang:2019cbr` | orbital alignment and repeated mergers favor heavier black holes | "orbital alignment with the AGN disks preferentially selects heavier black holes"; hierarchical mergers in disks, 40% with a black hole above 50 Msun, spins aligned or anti-aligned with the orbit |
| `Tagawa:2020dxe`, `Tagawa:2021ofj` | mass and spin signatures of mergers in disks | distribution of the effective spin of mergers in AGN disks; spin and chirp-mass signatures of hierarchical mergers |
| `Storey-Fisher:2023gca` | names the Quaia catalog | the Quaia catalog paper |
| `Graham:2020gwr`, `Graham:2022xxu` | flare searches "have found candidates" | a candidate counterpart to S190521g; nine candidate counterparts in the third run |
| `Loredo:2004nn`, `Thrane:2018qnx`, `Vitale:2020aaz` | hierarchical Bayesian population inference | each is a general treatment of it (selection effects in the first and third) |
| `Talbot:2018cva` | primary mass distribution with a power law and a Gaussian peak | parameterized mass spectrum with "an excess of black holes near 40 Msun" from pair-instability supernovae |
| `Speagle:2019ivv` | nested sampling | the dynesty paper; LIKELIHOOD_MATH Sec. 0 names dynesty as the sampler of the runs |
| `Tessore:2023zyk` | the lognormal field is generated with GLASS | GLASS builds a light cone of matter and galaxies in nested shells, with lognormal fields |
| `Lewis:1999bs` | the matter power spectra are computed with CAMB | this is the reference the CAMB code asks for; its abstract concerns the line-of-sight computation of CMB anisotropies and does not mention the nonlinear matter spectrum. Kept as the code citation; add the nonlinear-correction reference that the generator used if the owner wants it (`working/data/README.md` says only "non-linear") |

## 2. Statements that could not be confirmed, and what the text does instead

| statement first intended | problem | text as written |
|---|---|---|
| The AGN class is "log L_X(2-10 keV) above 43.7" with a density of 10^-5 Mpc^-3 from the BASS luminosity function (`Ananna:2022hwn`; `working/data/README.md`, macro `\MockLXcut`) | NOVELTY Sec. 6 and 7: the number was not reproduced from the published function and the mapping between X-ray and bolometric thresholds was not checked; the abstract gives no density | The density and the bias are called design choices. The anchor given is the 10^-4.75 Mpc^-3 of the association studies (`Veronesi:2022hql`, abstract; `Bom:2023zgw`, full text). `Ananna:2022hwn` is not cited and `\MockLXcut` is not used |
| The power-law-plus-peak mass model is that of the GWTC-3 population analysis (`KAGRA:2021duu`) | record-only; the abstract does not name the model and no full-text HTML could be fetched (ar5iv returned "no content") | cited to `Talbot:2018cva` alone; `KAGRA:2021duu` is not in `refs.bib` |
| Rate marginalization with a log-uniform prior, cited to `Mandel:2018mve` and `Vitale:2020aaz` | the full text of Vitale et al. says the number of events "is marginalized using a Jeffreys prior", which is not unambiguous | the statement cites `Mandel:2018mve` only; `Vitale:2020aaz` stays in the general citation of the method |
| The spatial searches compare the AGN with mergers "uniform in comoving volume" (three references) | confirmed in the full text only for `Pouw:2026lar` (their Eq. 11) | "a background of mergers that does not cluster", the wording NOVELTY Sec. 5 checked for all three |
| The measured galaxy sample is what "a spectroscopic survey reaches" | no source | removed; the sentence now says "the bright end of the galaxy population" |

## 3. Quotations and numbers from entries that were not record-only

Opened in full text (arXiv HTML) for this draft:

- `Bom:2023zgw` (v2): the quotations "the advantage of not requiring full galaxy catalogs, but the
  disadvantage of not providing constraining power for events that do not occur in AGNs", "how to
  use AGN hosts in concert with spectral siren analyses" and "one would leave the AGN number density
  free to vary"; the fiducial density 10^-4.75 Mpc^-3; lower AGN density gives tighter H0; the test
  with a free density removing the extra cosmological information.
- `Cross-Parkin:2026pua` (v1): "only a weak correlation", "extending the likelihood to model host
  weights and compact-binary population parameters simultaneously", "potentially degenerate with
  the astrophysical weighting of the host population".
- `Pouw:2026lar` (v1): "defer the inference of intrinsic population hyperparameters to future
  work"; fixed Planck 2015 cosmology; AGN redshift errors below about 0.01 give little further
  gain; "f_agn depends on the maximum redshift at which GWs can be emitted", which changes the two
  normalizations differently; a denser catalog is less able to distinguish the two populations; the
  limits apply to unobscured AGN only; the position-based and spin-based rankings of events
  disagree. The limits 0.52, 0.41, 0.61 (95%) are from the abstract.
- `LIGOScientific:2026uyd` (v2): Table 3, H0 = 71.7 +17.7 -11.4 at 90% with GW170817; "the main
  driver of the Hubble constant measurement remains the presence of features in the mass
  distribution". Source count 236 and the Dark Energy Survey catalog are from the abstract.
- `Zhu:2024qpp` (v2): "the degeneracy between f_agn and f_compl" and the dependence on the AGN
  density; H0 precision from 3.7% to 3.2% with the AGN catalog.
- `Zhu:2025rdv` (v2): Eq. (1), where f_agn multiplies the completeness factor; the value
  0.39 +0.41 -0.32 (90%) is from the abstract.

From abstracts (arXiv API): `LIGOScientific:2025jau` (142 of 218 sources, GLADE+, 90% interval),
`Bartos:2017ggb` (25% with 1000 events), `Veronesi:2023ugk`, `Veronesi:2024tef` (0.21 at 95% above
10^44.5 erg/s, Quaia), `Veronesi:2022hql` (10^-4.75 Mpc^-3), `Veronesi:2024pjq`, `Palmese:2021wcv`,
`Cabrera:2025tzc`, `Gayathri:2021xwb` (25% of the second catalog), `Gayathri:2023bha`,
`Bartos:2026xlt` (about 10%, accretion), `Li:2025iux`, `McKernan:2021nwk`, `Gray:2026loe`,
`Agapito:2026pbb`, `Mastrogiovanni:2023emh`, `Gray:2023wgj`, `Mastrogiovanni:2021wsd`,
`Pierra:2023deu`, `Scarpa:2026piy` (correlation of H0 with the channel fraction),
`Hanselman:2024hqy`, `Perna:2024lod`, `Alfradique:2025tbj`, `Li:2025hrh`, `Borghi:2025pav`
("robust against host weighting mismodeling"; the correlation of H0 with the mass scale grows as
completeness falls), `Kalomenopoulos:2025qpt`, `VanWyngarden:2025ogy`, `Dalang:2023ehp`,
`Leyde:2025rzk`, `Barbieri:2026fdy`, `Tagliazucchi:2026qwy`, `Alves:2020wnl`, `Beirnaert:2025wcx`,
`Powell:2018` (group environments), `Li:2025eig`, `Liodis:2026xvs`, `Finke:2021aom`. `Gehrels:2015uga`
and `Dalya:2018cnd` rest on the full-text notes of the candidate file.

## 4. Entries dropped for length, not for doubt

`Chen:2017rfc`, `Vajpeyi:2021qsw` and `Ghosh:2026qop` were cited in an earlier pass inside long
lists and were removed to shorten the reference list. Each was consistent with its sentence at the
level of the abstract and can be restored.

## 5. Changes made in `refs.bib` against `refs_candidates.bib`

The `note` fields (verification notes) are not carried over, because `apsrev4-2` prints them; the
erratum note of `Thrane:2018qnx` is kept. Thirteen entries without a `journal` field have the entry
type `misc` instead of `article`, as in the lensing drafts, so that BibTeX raises no error. The
underscore in the DOI of `Vitale:2020aaz` is escaped. Nothing else differs.

- 2026-11-17: `Gorski:2004by` (HEALPix) added for the pixelization named in Appendix A; title, authors, journal reference (Astrophys. J. 622, 759-771, 2005) and DOI 10.1086/427976 read from the arXiv record astro-ph/0409513. A software citation; no result of the paper is quoted.

- 2026-11-18: software references added for the acknowledgments: `Harris:2020xlr` (NumPy; Nature 585, 357 (2020)), `Virtanen:2019joe` (SciPy; Nature Methods 17, 261 (2020)) and `Astropy:2022ucr` (ApJ 935, 167; DOI 10.3847/1538-4357/ac7c74) read from the arXiv records 2006.10256, 1907.10121, 2206.14220; `Hunter:2007ouj` (Matplotlib; Comput. Sci. Eng. 9, 90-95 (2007)) and `Zonca:2019vzt` (healpy; JOSS 4, 1298 (2019)) read from their Crossref records; `Bradbury:2018JAX` copied from the bibliography of the first author's arXiv:2610.37617 project. Software citations; no result is quoted. The acknowledgments follow arXiv:2610.37617 (its text read from the arXiv HTML on this date).

- 2026-11-23: `Hesterberg:1995` (Technometrics 37, 185-194; DOI 10.1080/00401706.1995.10484303) and `Owen:2000` (A. Owen and Y. Zhou, J. Am. Stat. Assoc. 95, 135-143; DOI 10.1080/01621459.2000.10473909, the publisher's form; JSTOR lists 10.2307/2669533) added for the mixture proposal of the posterior samples in Appendix A. Checked by web search on 23 Nov 2026: title, author(s), journal, volume and pages of both agree across the journal's own PDF listing and two indexes; the abstract of the first states that including the target distribution as one component of a mixture bounds the weights, which is the property the sentence uses; the second is cited for importance sampling from a mixture density. Full texts not read beyond the abstracts.

- 2026-11-30 (REVIEW_3, "Named without a citation" and referee question 12):
  - `DES:2025key` added (K. Bechtol et al., DES Collaboration, "Dark Energy Survey Year 6 Results: Photometric Dataset for Cosmology",
    arXiv 2501.05739; Astrophys. J. Suppl. 282, 62 (2026), DOI 10.3847/1538-4365/ae18d3: the entry is INSPIRE's, title and first author
    read on the arXiv page). It is cited for "the galaxies of the Dark Energy Survey" in the Introduction: the abstract of
    `LIGOScientific:2026uyd` names "Dark Energy Survey Year 6 (DES-Y6)" (notes/PRIOR_WORK_VERIFIED.md). Whether GWTC-5.0 itself cites this
    paper for the catalog was not checked.
  - `LIGOScientific:2021aug` added (GWTC-3 cosmology; Astrophys. J. 949, 76 (2023), INSPIRE's entry). Abstract read through the arXiv API:
    "Assuming a fixed BBH population, we estimate a value of H0 = 68 +8 -6 ... with the galaxy catalog method ... However, we show that
    this result is strongly impacted by assumptions about the BBH source mass distribution".
  - `Finke:2021aom`, full text (ar5iv), Sec. 3.1: "we fix all parameters related to the underlying astrophysical population to typical
    values suggested by astrophysical models"; "In this paper we will limit ourselves to inference of the cosmological parameters, for
    fixed choices of astrophysical population properties".
  - `Palmese:2021mjm`, full text (ar5iv), Sec. 3: the selection term is computed for mergers whose "BHs follow a mass function described
    by a power-law with index 1.6"; the paper names the simultaneous fit of the mass function and the cosmology as the ideal. The mass
    function is not a fitted parameter.
  These three support the Introduction's sentence that several dark siren analyses take the mass distribution of the mergers as given,
  and the first of them its dependence on that assumption.
  - `KAGRA:2013rdx`: the entry carried the DOI of the 2020 edition with the volume, page and year of the 2016 one. Now Living Rev. Rel.
    23, 3 (2020), as Crossref gives for DOI 10.1007/s41114-020-00026-9 (volume 23, issue 1, article 3, published 28 Sep 2020).
  - `Storey-Fisher:2023gca` for the Conclusions' "two catalogs that differ in completeness and in redshift error": abstract read through
    the arXiv API (2306.17749). Quaia's redshifts are estimates from Gaia's low-resolution BP/RP spectra improved with a k-nearest
    neighbors model trained on SDSS; on the G < 20.0 sample "only 6% (10%) catastrophic errors with |Delta z/(1+z)| > 0.2 (0.1)"; the
    catalog comes with "rigorous selection function models". The simulated catalogs have Gaussian errors of 0.003 (1+z) and one flux
    limit for both classes, so the sentence holds as written; no number was added to it.
- 2026-12-01: THE REFERENCE LIST AGAINST THE RECORDS (new script `scripts/check_references.py`; it edits nothing and can be run again
  before the paper is sent: `python scripts/check_references.py --cache <dir> --out <report>`). The 62 entries that `main.tex` cites
  were compared with their INSPIRE records (fetched by arXiv number, else DOI, else texkey; requests carry nothing else): journal,
  volume, first page or article number, year, DOI, arXiv number, first author, number of authors, title. Both sides had a journal,
  volume and page for 52 entries, a title and authors for 59. Result: 57 agree in every field compared. The other five:
  - `Hesterberg:1995`, `Owen:2000` (statistics journals, not in INSPIRE): agree with Crossref (Technometrics 37, 185-194 (1995);
    J. Am. Stat. Assoc. 95, 135-143 (2000); authors and titles as in the entries).
  - `Tessore:2023zyk`: INSPIRE gives no journal; Crossref gives The Open Journal of Astrophysics, volume 6 (2023), no page, as the
    entry has it since 17 Nov.
  - `Astropy:2022ucr`: the entry's author is "Astropy Collaboration" where INSPIRE lists the first author by name; kept (the
    project's own citation form).
  - `Bradbury:2018JAX`: software, no record; kept as copied on 18 Nov.
  The six cited preprints (`Barbieri:2026fdy`, `Bartos:2026xlt`, `Cross-Parkin:2026pua`, `Kumar:2026bqt`, `LIGOScientific:2026uyd`,
  `Pouw:2026lar`) carry no journal reference and no DOI in the arXiv API on this date, and none in INSPIRE: they stay preprints.
  Ask again when the paper is sent. The checker was tested on a deliberately wrong entry (volume, page, year and title of
  `Planck:2015fie` changed: four differences reported). `refs.bib` holds 38 entries that the text does not cite; BibTeX leaves them out.
- 2026-12-08: REVIEW_4 S28 AND S29 (sources fetched by `curl`; requests carry nothing but the identifier).
  - `KAGRA:2021duu`, published version (Phys. Rev. X 13, 011048; PDF of arXiv:2111.03634, text extracted with `pdftotext`), Sec. VI A:
    "a power-law slope for the primary mass, alpha = 3.5 +0.6 -0.56 ..., supplemented by a Gaussian peak at 34 +2.6 -4.0 Msun"; "the mass
    ratio distribution is modeled as a power law q^beta_q with beta_q = 1.1 +1.7 -1.3"; "a minimum BH mass of m_min = 5.0 +0.86 -1.7 Msun
    ... and a broader turn-on of delta_m = 4.9 +3.4 -3.2 Msun"; mixing fraction "lambda = 0.038 +0.058 ...". These are the values of
    Table II (3.5, 34, 1.1, 5.0, 4.9) and of `\ObsLambdaPeak`. The reviewer's recollection of an index of 3.4 is the first preprint's.
    The width of the peak (3.6) and the maximum mass (87) are not quoted in the text of the published version; they are that fit's
    medians as taken on 17 Nov (first preprint: 3.56 and 86.85, from memory, not re-read). The sentence of Sec. III C stands.
  - New entries: `Dickey:1971` (the Savage-Dickey ratio; Crossref, DOI 10.1214/aoms/1177693507: J. M. Dickey, "The Weighted Likelihood
    Ratio, Linear Hypotheses on Normal Location Parameters", Ann. Math. Stat. 42, issue 1, 204-223, 1971) and `LIGOScientific:2017vwq`
    (GW170817; INSPIRE record: Phys. Rev. Lett. 119, 161101, issue 16, 2017; arXiv:1710.05832).
  - JCAP entries (`Gray:2023wgj`, `Finke:2021aom`, `Dalang:2023ehp`, `Leyde:2025rzk`): the year is now the volume and the month the
    issue number (2023 (12) 023; 2021 (08) 026; 2024 (02) 024; 2026 (01) 013), as the DOIs have them; the reference style then prints
    "JCAP 2023 (12), 023" and BibTeX no longer warns of a missing number (tested in a scratch build).
