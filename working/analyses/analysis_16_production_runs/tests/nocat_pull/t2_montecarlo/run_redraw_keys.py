#!/usr/bin/env python
"""D at the production 8000 samples for independent production redraw keys (the driver's --redraw-index k = 1..K:
key [161002026, R, 2, 233592, k]), the run's own injections. -> results/redraw_keys.json (merged per realization)

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH= nice -n 10 <core venv python> run_redraw_keys.py K R [R ...]
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool")
import nocat_eval as NE
import numpy as np
HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "points.json").read_text())
K = int(sys.argv[1])
outp = HERE / "results" / "redraw_keys.json"
for R in map(int, sys.argv[2:]):
    rows = []
    for k in range(1, K + 1):
        ev = NE.Evaluator(R, redraw_index=k, quiet=True)
        r = {nm: ev.at_array(P[str(R)][nm]["x"]) for nm in ("low", "input")}
        D = r["low"]["logl"] - r["input"]["logl"]
        rows.append({"redraw_index": k, "key": ev.cfg["redraw_key"], "D": D,
                     "pe_var_low": r["low"]["pe_var"], "pe_var_input": r["input"]["pe_var"],
                     "ess_min_low": float(r["low"]["ess"].min()), "ess_min_input": float(r["input"]["ess"].min())})
        print(f"[r{R}] redraw_index {k}: D {D:+.4f} pe_var {r['low']['pe_var']:.3f}/{r['input']['pe_var']:.3f}", flush=True)
        del ev
    Ds = np.array([x["D"] for x in rows])
    res = json.loads(outp.read_text()) if outp.exists() else {}
    res[str(R)] = {"rows": rows, "D_mean": float(Ds.mean()), "D_sd": float(Ds.std(ddof=1)), "n": len(rows)}
    outp.write_text(json.dumps(res, indent=1))
    print(f"[r{R}] {len(rows)} keys: D mean {Ds.mean():+.4f} sd {Ds.std(ddof=1):.4f}", flush=True)
