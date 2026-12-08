"""Figure style of the PRD paper (REVTeX two-column).

Sizes are the printed sizes: a single-column figure is COL = 3.375 in wide, a full-width
(figure*) one PAGE = 7.0 in. Every figure with more than one panel is full width.

Colours (few, each with one meaning everywhere in the paper)
    GAL    blue         galaxies, the galaxy catalog, galaxy-hosted mergers, an analysis with
                        the galaxy catalog alone
    AGN    vermilion    AGN, the AGN catalog, AGN-hosted mergers, the AGN number density
    BOTH   bluish green the analysis with the population known and both catalogs (ANALYSIS "known_both")
    INPUT  black        input values of the simulated catalogs (lines or markers)
    PRIOR  grey         prior densities and range edges (dotted)
    COMP   four purples completeness of the flux-limited catalogs, light (most complete)
                        to dark (least complete), always with the same marker per level

One colour and one line style per analysis (26 Nov, REVIEW_3 S7): ANALYSIS below is the one mapping, used by every figure that
draws an analysis (fig2_anchor, fig_classes, fig5_population, fig6_host_dependent, fig7_observed_like, fig9_validation; the paper's
Figs. 2, 3, 6, 7, 8, 10). Every analysis has its own line style as well as its own colour, so that the curves of one panel stay
apart in grayscale and a line style has one meaning in the paper. Placeholders keep the red tones of make_figures.RED with the
analysis's line style. The flux limits (Figs. 1(b), 4, 5) have their own mapping, FLUX: the completeness purples COMP, one marker and
one line style per limit. figures/CAPTION_FACTS.md carries both mappings in words (write_style_facts in make_figures.py).

(Until 26 Nov: line styles for the population model of the first-draft figures, kept for figures_v1_unused (until 26 Nov figures/v1): LS_FIXED solid, LS_FREE
dashdot, LS_EIGHT dotted, LS_COMMON dashed.)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL, PAGE = 3.375, 7.0

GAL = "#0072B2"
AGN = "#D55E00"
BOTH = "#009E73"
INPUT = "#000000"
PRIOR = "#8C8C8C"
LIGHTGREY = "#BDBDBD"
# completeness inside the horizon, most complete first (flux limits m < 21, 20, 19, 18)
COMP = ["#B79BD0", "#8C62AA", "#62327F", "#33114A"]
COMP_MARKERS = ["o", "s", "^", "D"]

LS_FIXED, LS_FREE, LS_EIGHT, LS_COMMON = "-", "-.", ":", "--"

# ---- 26 Nov: one colour and one line style per analysis (REVIEW_3 S7); the names are those of the text
# line styles: (name in words for the captions, matplotlib dash pattern in units of the line width)
LS = {"solid": "-",
      "dashed": (0, (5, 2)),
      "dotted": (0, (1, 1.5)),
      "dash-dotted": (0, (5, 1.6, 1, 1.6)),
      "long-dashed": (0, (10, 2.5)),
      "dash-dot-dotted": (0, (5, 1.5, 1, 1.5, 1, 1.5)),
      "short-dashed": (0, (2.4, 1.5)),
      "long-dash-dotted": (0, (10, 2, 1.5, 2)),
      "dash-dash-dotted": (0, (4, 1.3, 4, 1.3, 1, 1.3)),
      "long-and-short-dashed": (0, (10, 2, 3.5, 2))}
ANALYSIS = {
    # key            name in the text (legends and labels)              colour     line style
    # 8 Dec (REVIEW_4 S14, S15): the analysis that infers one population per host class with H0 is "one population per host class"
    # (until 8 Dec "host-dependent populations", which now names only the mergers), the two populations at their inputs "both
    # populations known" (until 8 Dec "populations known")
    "known_both":   ("population known, both catalogs",                  BOTH,      "solid"),
    "known_gal":    ("population known, galaxy catalog alone",           GAL,       "dashed"),
    "known_agn":    ("population known, AGN catalog alone",              AGN,       "dash-dotted"),
    "known_none":   ("population known, no catalog",                     "#4D4D4D", "dotted"),
    "single_both":  ("single population, both catalogs",                 "#CC79A7", "long-dashed"),
    "single_none":  ("single population, no catalog",                    "#7F7F7F", "dash-dot-dotted"),
    "assumed":      ("population assumed, both catalogs",                "#56B4E9", "short-dashed"),
    "host":         ("one population per host class, both catalogs",     "#E69F00", "long-dash-dotted"),
    "pops":         ("both populations known, both catalogs",            "#8C510A", "dash-dash-dotted"),
    "hosts_known":  ("host class known",                                 "#000000", "long-and-short-dashed"),
}
COLOR_WORD = {BOTH: "bluish green", GAL: "blue", AGN: "vermilion", "#4D4D4D": "dark gray", "#CC79A7": "reddish purple", "#7F7F7F": "mid gray",
              "#56B4E9": "sky blue", "#E69F00": "orange", "#8C510A": "brown", "#000000": "black"}
# the analysis of each key of the paper (values/placeholder_results.json); a key not listed draws no curve of its own
KEY_ANALYSIS = {"KnownBoth": "known_both", "CtrlZero": "known_both", "CtrlTenth": "known_both", "KnownGal": "known_gal", "KnownAGN": "known_agn",
                "KnownNone": "known_none", "SingleBoth": "single_both", "HDSingle": "single_both", "ObsSingle": "single_both",
                "SingleNone": "single_none", "HDNone": "single_none", "ObsNone": "single_none", "HDAssumed": "assumed", "ObsAssumed": "assumed",
                "HDHost": "host", "ObsHost": "host", "HDPops": "pops", "ObsPops": "pops"}


def acolor(analysis):
    return ANALYSIS[analysis][1]


def als(analysis):
    """The analysis's matplotlib line style."""
    return LS[ANALYSIS[analysis][2]]


def ls_name(ls):
    """The words of a line style (a key of LS, or its pattern)."""
    for k, v in LS.items():
        if v == ls:
            return k
    return {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dash-dotted"}.get(ls, str(ls))


# the flux limits of Figs. 1(b), 4 and 5: completeness purple (light: most complete), marker and line style per limit, the names of
# Table II (m < 21, 20, 19, 18)
FLUX = {"m21": (COMP[0], COMP_MARKERS[0], LS["dashed"]), "m20": (COMP[1], COMP_MARKERS[1], LS["dash-dotted"]),
        "m19": (COMP[2], COMP_MARKERS[2], LS["dotted"]), "m18": (COMP[3], COMP_MARKERS[3], LS["solid"])}

LW = 1.6          # primary curves (>= 1.5 pt)
LW_THIN = 0.6     # ensemble members (one curve per simulated catalog)
LW_CONTOUR = 1.4  # contour outlines (>= 1.3 pt)
LW_INPUT = 0.9    # input lines
MS = 5.0          # markers (>= 5 pt)

FS_LABEL, FS_TICK, FS_TEXT, FS_PANEL = 9.0, 8.0, 8.0, 9.0


def configure():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS_TEXT,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_TEXT,
        "legend.frameon": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": LW,
        "lines.markersize": MS,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3.2, "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.top": True, "ytick.right": True,
        "axes.labelpad": 2.5,
        "figure.constrained_layout.use": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "path.simplify": False,
        "image.interpolation": "nearest",
    })


def panel_label(ax, text, x=0.03, y=0.96, ha="left", va="top", **kw):
    """Panel letter or simulated-catalog letter inside the axes corner."""
    kw.setdefault("fontsize", FS_PANEL)
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, **kw)


def label(ax, x, y, text, color, ha="left", va="center", transform=None, **kw):
    """Direct label next to a curve, in the curve's colour."""
    kw.setdefault("fontsize", FS_TEXT)
    return ax.text(x, y, text, color=color, ha=ha, va=va,
                   transform=transform if transform is not None else ax.transData, **kw)


def input_vline(ax, x, **kw):
    kw.setdefault("color", INPUT)
    kw.setdefault("lw", LW_INPUT)
    kw.setdefault("ls", "--")
    kw.setdefault("zorder", 1)
    return ax.axvline(x, **kw)


def input_hline(ax, y, **kw):
    kw.setdefault("color", INPUT)
    kw.setdefault("lw", LW_INPUT)
    kw.setdefault("ls", "--")
    kw.setdefault("zorder", 1)
    return ax.axhline(y, **kw)


H0_LABEL = r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]"
H0_DENS = r"$p(H_0)$ [km$^{-1}$ s Mpc]"
F_LABEL = r"$f_{\rm AGN}$"


def save(fig, outdir: Path, stem: str):
    """PDF and PNG with fixed metadata, so that two runs give identical files."""
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None,
                                                    "Producer": None, "Creator": None})
    fig.savefig(outdir / f"{stem}.png", metadata={"Software": None})
    plt.close(fig)
    print(f"wrote figures/{stem}.pdf, .png")

