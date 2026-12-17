import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "."); import mode2
for wn in ["kkrgt","m55_pbks_dc","t56_gt_srh","t57_kkr_rcb"]:
    w = Path("work")/wn; T = pd.read_csv(w/"deliv_starts.csv"); E = pd.read_csv(w/"scorebar_events.csv")
    wk = [r for r in T.itertuples() if E[(E.t_update == r.t_update) & E.kind.str.startswith("WICKET")].shape[0]]
    C, _ = mode2.run_range(w); D = mode2.segment(w).t_deliv.values; kw = mode2.kw_times(w)
    for r in wk:
        g = C[(C.start_s <= r.start + 2) & (C.end_s >= r.start + 3)]
        if len(g) and (g.kind == "WICKET").any(): continue
        near = D[np.abs(D - r.start) <= 3]; nx = D[D > r.start + 3]
        gap = (nx[0] - r.start) if len(nx) else np.inf
        k = kw[(kw >= r.start) & (kw < r.start + 150)]
        print(f"{wn} over {r.over}: segmented={len(near)>0} clip={list(g.kind)} next_ball_gap={gap:.0f}s kw_hits_150s={len(k)} first={k[:3]-r.start if len(k) else []}")
