#!/usr/bin/env python
"""The pixel size of the host-dependent H0 shift (8 Dec; make_runlist.py block (k), X_PIX_HD). CPU only, reads summaries.

    PY=/hildafs/home/magana/tmp_ondemand_hildafs_phy230014p_symlink/magana/.conda/envs/jax/bin/python
    $PY tests/pixel_shift_hd.py            # -> tests/results/pixel_shift_hd.json

The set peak_f0p30_s1 (host-dependent populations, peak-dominated spectrum), realizations 100, 101, 102, 103, 105, 106, 107, 108, 109,
110, two analyses of the same mergers with both complete catalogs:
  assumed  two_tracers_one_population   the galaxy class's population assumed for both classes (paper key HDAssumed)
  pops     two_tracers_two_populations  both populations known, at their inputs (paper key HDPops)
at nside 32 (stage E1's runs .../peak_f0p30_s1/realization_NNN) and nside 64 (stage X's .../realization_NNN_nside64: the E1 run's
arguments plus --nside 64 --variant nside64).

Per realization and nside: each analysis's H0 median and 90% interval (summary.json posterior.H0, the half-variance-corrected
posterior the paper quotes), the shift = assumed minus pops (H0 medians, km/s/Mpc), and the change of the shift = nside 64 minus
nside 32. Over the realizations: n, mean, median, smallest and largest (with the realization) of the shift at each nside and of the
change; the nside-32 shift also over the realizations whose nside-64 pair is complete (like for like). The paper's \\HDAssumedShiftHzero
(3.6) is the MEDIAN of the nside-32 shift over the ten realizations (\\HDAssumedShiftHzeroMin, ...Max: 2.2, 20.2).
Each run's pixelization is checked from its config.json (survey_nside, recorded only off the default 32; the survey file names).
A run without a summary is listed under "missing" (the nside-64 grids run on lane 1 after 9 Dec); the nside-32 part is written
whatever is missing.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

A16 = Path(__file__).resolve().parent.parent
RUNS = A16 / "runs"
SET = "peak_f0p30_s1"
REALIZATIONS = (100, 101, 102, 103, 105, 106, 107, 108, 109, 110)
ANALYSES = {"assumed": "two_tracers_one_population", "pops": "two_tracers_two_populations"}
NSIDES = (32, 64)
H0_INPUT = 67.74
RUNS_DIR = [RUNS]          # --runs (tests of this script on a copy)


def run_name(analysis: str, r: int, nside: int) -> str:
    return f"{analysis}/both_catalogs/complete/{SET}/realization_{r:03d}" + ("" if nside == 32 else f"_nside{nside}")


def read_run(name: str, nside: int):
    """(H0 block, problem): the summary's posterior.H0 with the run's pixelization checked, or None and why."""
    sp = RUNS_DIR[0] / name / "summary.json"
    if not sp.exists():
        return None, "no summary.json"
    s = json.loads(sp.read_text())
    h = (s.get("posterior") or {}).get("H0")
    if not h or h.get("median") is None or not h.get("ci90"):
        return None, "summary.json has no posterior.H0"
    cfg_p = RUNS_DIR[0] / name / "config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    got = int(cfg.get("survey_nside") or 32)
    surveys = cfg.get("surveys") or {}
    files_ok = bool(surveys) and all(str(v).endswith(f"_ns{nside}.h5") for v in surveys.values())
    if got != nside or not files_ok:
        return None, f"pixelization: config.json survey_nside {got}, survey files {sorted(surveys.values())}"
    lo, hi = (float(x) for x in h["ci90"])
    return {"median": float(h["median"]), "ci90": [lo, hi], "half_width_90": 0.5 * (hi - lo),
            "seconds_per_call": s.get("seconds_per_call"), "calls": s.get("calls")}, None


def stats(vals: dict) -> dict | None:
    """n, mean, median, sd (ddof 1), smallest and largest with their realization, of {realization: value}."""
    if not vals:
        return None
    v = list(vals.values())
    lo = min(vals, key=vals.get)
    hi = max(vals, key=vals.get)
    return {"n": len(v), "realizations": sorted(vals), "mean": statistics.fmean(v), "median": statistics.median(v),
            "sd": statistics.stdev(v) if len(v) > 1 else None,
            "smallest": {"value": vals[lo], "realization": lo}, "largest": {"value": vals[hi], "realization": hi}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(A16 / "tests" / "results" / "pixel_shift_hd.json"))
    ap.add_argument("--runs", default=str(RUNS), help="the runs directory (default the analysis's runs/)")
    a = ap.parse_args()
    RUNS_DIR[0] = Path(a.runs)
    per, missing, problems = {}, [], []
    shift = {n: {} for n in NSIDES}
    for r in REALIZATIONS:
        row = {}
        for nside in NSIDES:
            cell = {}
            for key, analysis in ANALYSES.items():
                name = run_name(analysis, r, nside)
                h, why = read_run(name, nside)
                if h is None:
                    (missing if why == "no summary.json" else problems).append({"run": name, "nside": nside, "why": why})
                    cell[key] = {"run": name, "missing": why}
                else:
                    cell[key] = dict(h, run=name)
            if all("median" in cell[k] for k in ANALYSES):
                cell["shift"] = cell["assumed"]["median"] - cell["pops"]["median"]
                shift[nside][r] = cell["shift"]
            row[f"nside{nside}"] = cell
        if r in shift[32] and r in shift[64]:
            row["change_of_shift"] = shift[64][r] - shift[32][r]
        per[str(r)] = row
    change = {r: per[str(r)]["change_of_shift"] for r in REALIZATIONS if "change_of_shift" in per[str(r)]}
    paired = sorted(change)
    over = {"shift_nside32": stats(shift[32]),
            "shift_nside64": stats(shift[64]),
            "change_of_shift": stats(change),
            "shift_nside32_on_paired_realizations": stats({r: shift[32][r] for r in paired})}
    for k in ("assumed", "pops"):          # the per-analysis H0 median change too (where both nsides exist)
        d = {r: per[str(r)]["nside64"][k]["median"] - per[str(r)]["nside32"][k]["median"] for r in REALIZATIONS
             if "median" in per[str(r)]["nside64"][k] and "median" in per[str(r)]["nside32"][k]}
        over[f"H0_median_change_{k}"] = stats(d)
    res = {"what": ("H0 shift between the population assumed (two_tracers_one_population) and both populations known "
                    "(two_tracers_two_populations) on the same host-dependent mergers (set peak_f0p30_s1), at nside 32 and 64; "
                    "shift = assumed minus pops (H0 medians, km/s/Mpc), change = shift at nside 64 minus shift at nside 32"),
           "set": SET, "realizations": list(REALIZATIONS), "analyses": ANALYSES, "nsides": list(NSIDES), "H0_input": H0_INPUT,
           "paper": {"HDAssumedShiftHzero": "median of the nside-32 shift over the ten realizations (3.6; min 2.2, max 20.2)"},
           "complete": {"nside32": len(shift[32]), "nside64": len(shift[64]), "paired": len(paired)},
           "missing": missing, "problems": problems, "over_realizations": over, "per_realization": per,
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"{'real':>4}  {'assumed32':>20} {'pops32':>20} {'shift32':>7}   {'assumed64':>20} {'pops64':>20} {'shift64':>7} {'change':>7}")
    for r in REALIZATIONS:
        row = per[str(r)]

        def fmt(c):
            return f"{c['median']:6.2f} [{c['ci90'][0]:5.2f},{c['ci90'][1]:5.2f}]" if "median" in c else f"{'missing':>20}"

        def num(x):
            return f"{x:+7.2f}" if x is not None else f"{'-':>7}"
        c32, c64 = row["nside32"], row["nside64"]
        print(f"{r:4d}  {fmt(c32['assumed'])} {fmt(c32['pops'])} {num(c32.get('shift'))}   {fmt(c64['assumed'])} {fmt(c64['pops'])} "
              f"{num(c64.get('shift'))} {num(row.get('change_of_shift'))}")
    for k, s in over.items():
        if s:
            print(f"{k}: n {s['n']}, mean {s['mean']:+.2f}, median {s['median']:+.2f}, sd {s['sd'] if s['sd'] is None else round(s['sd'], 2)}, "
                  f"smallest {s['smallest']['value']:+.2f} ({s['smallest']['realization']}), largest {s['largest']['value']:+.2f} "
                  f"({s['largest']['realization']})")
        else:
            print(f"{k}: none")
    if missing:
        by = {}
        for m in missing:
            by.setdefault(m["nside"], []).append(m["run"])
        for n, v in sorted(by.items()):
            print(f"missing at nside {n}: {len(v)} summaries: " + ", ".join(x.split('/')[0].replace('two_tracers_', '') + ':' +
                                                                            x.rsplit('realization_', 1)[1] for x in v))
    if problems:
        print(f"problems: {problems}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
