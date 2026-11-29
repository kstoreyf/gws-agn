#!/usr/bin/env python
"""fig_D_vs_nsamp.{pdf,png}: D = ln L(low) - ln L(input point) of each realization against the number of posterior
samples per merger, relative to its 128000-sample value; points = mean over the disjoint streams of that size, bars =
90% interval of that mean (1.645 sd / sqrt(K)); the production stream (the run's own 8000 samples) as a cross.
Right: the same summed over the ten realizations. From results/summary.json and results/samples_r*_n128000.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())["per_realization"]
sizes = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [2, 1]})
cmap = plt.get_cmap("tab10")
tot = np.zeros(len(sizes))
tot_var = np.zeros(len(sizes))
prod_tot = 0.0
for j, (R, p) in enumerate(sorted(S.items())):
    J = json.loads((HERE / "results" / f"samples_r{R}_n128000.json").read_text())["by_nsamp"]
    ref = J["128000"]["D_mean"]
    m = np.array([J[str(s)]["D_mean"] - ref for s in sizes])
    e = np.array([1.645 * (J[str(s)]["D_sem"] or 0.0) for s in sizes])
    x = np.array(sizes) * (1 + 0.025 * (j - 4.5))
    ax[0].errorbar(x, m, yerr=e, fmt="o-", ms=3, lw=1, color=cmap(j % 10), label=f"{R}")
    ax[0].plot(8000 * (1 + 0.025 * (j - 4.5)), p["D_production_recomputed"] - ref, "x", color=cmap(j % 10), ms=7)
    tot += m
    tot_var += (e / 1.645) ** 2
    prod_tot += p["D_production_recomputed"] - ref
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xscale("log")
ax[0].set_xlabel("posterior samples per merger")
ax[0].set_ylabel(r"$D(n) - D(128000)$  [nats]")
ax[0].legend(fontsize=7, ncol=5, title="realization (x: production stream)", title_fontsize=7)
ax[1].errorbar(sizes, tot, yerr=1.645 * np.sqrt(tot_var), fmt="o-", color="k", ms=4)
ax[1].plot(8000, prod_tot, "x", color="C3", ms=9, label="production streams")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xscale("log")
ax[1].set_xlabel("posterior samples per merger")
ax[1].set_ylabel(r"$\sum_R\,[D(n) - D(128000)]$  [nats]")
ax[1].legend(fontsize=7)
fig.suptitle("Single population, no catalog: D = ln L(H0 near 57) - ln L(H0 near 67.74) against sample number (90% intervals)",
             fontsize=9)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_D_vs_nsamp.{ext}", dpi=150)
print("wrote", HERE / "fig_D_vs_nsamp.pdf")
