#!/usr/bin/env python
"""The two ridge points of every realization from the stored nested samples (both parts pooled):
the highest-logl finite sample with |H0 - 57| < W and the highest with |H0 - 67.74| < W (W = 0.5; widened to
1.0 if a window holds fewer than 20 samples). -> points.json"""
import json, sys
import numpy as np
sys.path.insert(0, "/hildafs/projects/phy230014p/magana/gws-agn/working/analyses/analysis_16_production_runs/tests/nocat_pull/tool")
import nocat_eval as NE

out = {}
for R in NE.REALIZATIONS:
    S, L, B = [], [], []
    for k in (1, 2):
        s = NE.stored(R, k)
        S.append(s["samples"]); L.append(s["logl"]); B.append(s["blob"])
    S, L, B = np.concatenate(S), np.concatenate(L), np.concatenate(B)
    fin = L > -1e299
    rec = {}
    for name, h in (("low", 57.0), ("input", 67.74)):
        for W in (0.5, 1.0, 1.5):
            m = fin & (np.abs(S[:, 0] - h) < W)
            if m.sum() >= 20:
                break
        j = np.where(m)[0][np.argmax(L[m])]
        rec[name] = {"x": S[j].tolist(), "logl_stored": float(L[j]), "blob_stored": B[j].tolist(),
                     "window": W, "n_in_window": int(m.sum())}
    rec["D_stored"] = rec["low"]["logl_stored"] - rec["input"]["logl_stored"]
    out[str(R)] = rec
    print(R, f"D_stored {rec['D_stored']:+.3f}", "low", np.round(rec["low"]["x"], 3), rec["low"]["n_in_window"],
          "input", np.round(rec["input"]["x"], 3), rec["input"]["n_in_window"], flush=True)
json.dump(out, open("points.json", "w"), indent=1)
