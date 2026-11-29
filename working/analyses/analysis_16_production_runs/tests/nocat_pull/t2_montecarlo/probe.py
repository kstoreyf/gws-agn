import sys, json, time, resource
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool")
import nocat_eval as NE
import numpy as np
P = json.load(open("points.json"))
R = int(sys.argv[1]); ns = int(sys.argv[2]) if len(sys.argv) > 2 else None
t0 = time.time()
ev = NE.Evaluator(R, nsamp=ns, per_sample=bool(ns), quiet=True)
print("setup", ev.setup_seconds, ev, flush=True)
gw = ev.m.b.gw_pe
print("gw_pe fields:", [f for f in dir(gw) if not f.startswith("_")][:60])
for nm in ("low", "input"):
    r = ev.at_array(P[str(R)][nm]["x"], per_sample=bool(ns))
    print(nm, "logl", r["logl"], "stored", P[str(R)][nm]["logl_stored"], "diff", r["logl"] - P[str(R)][nm]["logl_stored"],
          "sec", r["seconds"], "ess min", r["ess"].min(), flush=True)
print("maxrss GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "total s", time.time() - t0)
