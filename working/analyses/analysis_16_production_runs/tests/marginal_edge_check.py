#!/usr/bin/env python
"""Look at a nested run's weighted posterior before its numbers are quoted (runs with one nested part have no
two-part comparison: `summary.json` `convergence` is null).

    python tests/marginal_edge_check.py <run> [<run> ...]        (<run>: a run name under runs/, or a path to it)

Per run and per nested part it prints: the number of samples and the effective number, the H0 median and 90%
interval, the H0 posterior mass in 2 km/s/Mpc bins from 60 to 80 with the mass outside (a second mode or a clump
shows here), the posterior mass below the input of each free parameter, and every parameter that holds more than
0.5% of its mass within 2% of a prior edge (in the unit cube). Reads `nested_*/samples.npz` and `summary.json`
(for the inputs); CPU, seconds. Use it with `tests/nested_diagnostics.py <run>/nested_1` (insertion test, bounds).
"""
import glob
import json
import os
import sys

import numpy as np

A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wq(x, w, q):
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(np.interp(q, c / c[-1], x[i]))


def check(run):
    d = run if os.path.isdir(run) else os.path.join(A, "runs", run)
    parts = sorted(glob.glob(os.path.join(d, "nested_*", "samples.npz")))
    if not parts:
        print(f"== {run}: no nested_*/samples.npz")
        return 1
    truth = {}
    for f in (os.path.join(d, "summary.json"), os.path.join(d, "config.json")):
        if os.path.exists(f):
            truth = json.load(open(f)).get("truth", {}) or truth
            if truth:
                break
    flagged = 0
    edges = np.linspace(50, 100, 26)
    for p in parts:
        z = np.load(p, allow_pickle=True)
        names = [str(n) for n in z["names"]]
        s, w, u = z["samples"], z["weights"] / z["weights"].sum(), z["samples_u"]
        h = s[:, names.index("H0")]
        hist, _ = np.histogram(h, bins=edges, weights=w)
        print(f"== {os.path.relpath(os.path.dirname(p), os.path.join(A, 'runs'))}: n {len(w)}, n_eff {1 / np.sum(w ** 2):.0f}; "
              f"H0 {wq(h, w, .5):.2f} [{wq(h, w, .05):.2f}, {wq(h, w, .95):.2f}]")
        print("   H0 mass per 2 km/s/Mpc, 60 to 80: " + " ".join(f"{v:.3f}" for v in hist[5:15])
              + f" | below 60: {hist[:5].sum():.4f}, above 80: {hist[15:].sum():.4f}")
        if truth:
            print("   posterior mass below the input: " + ", ".join(
                f"{n} {100 * float(np.sum(w[s[:, i] < truth[n]])):.0f}%" for i, n in enumerate(names) if n in truth))
        edge = {n: float(np.sum(w[(u[:, i] < 0.02) | (u[:, i] > 0.98)])) for i, n in enumerate(names)}
        at = {n: v for n, v in edge.items() if v > 0.005}
        print("   mass within 2% of a prior edge: " + (", ".join(f"{n} {v:.3f}" for n, v in at.items()) or "none above 0.005"))
        # a second mode in H0: a bin that rises again after the mass has fallen below a tenth of the peak
        pk = hist.max()
        i0 = int(hist.argmax())
        for side in (hist[i0:], hist[i0::-1]):
            low = False
            for v in side:
                if v < 0.1 * pk:
                    low = True
                elif low and v > 0.2 * pk:
                    at["H0 (second mode)"] = float(v)
        flagged += bool(at)
    return flagged


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    n = sum(check(r) for r in sys.argv[1:])
    print(f"{n} part(s) flagged" if n else "nothing flagged")
    sys.exit(1 if n else 0)
