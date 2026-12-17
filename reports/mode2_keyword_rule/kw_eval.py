import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, ".")
import mode2 as _m; mode2 = sys.modules["mode2"]
W = {"train": ["rcbmi","m52_gt_srh","m53_csk_lsg","m58_pbks_mi","m59_lsg_csk","m63_csk_srh"], "val": ["kkrgt","m55_pbks_dc"], "test": ["t56_gt_srh","t57_kkr_rcb"]}
rank = {"WICKET": 3, "SIX": 2, "FOUR": 1}; out = {}
for split, ws in W.items():
    agg = {k: [0, 0, 0] for k in rank}; clips = fp = 0
    for wn in ws:
        w = Path("work")/wn; T = pd.read_csv(w/"deliv_starts.csv"); E = pd.read_csv(w/"scorebar_events.csv")
        truth = []
        for r in T.itertuples():
            k = None
            for kind in E[E.t_update == r.t_update].kind:
                b = kind.split("_")[0]
                if b in rank and (k is None or rank[b] > rank[k]): k = b
            truth.append((r.start, k or "BALL"))
        nm = []
        if (w/"m2_balls.csv").exists(): B = pd.read_csv(w/"m2_balls.csv"); nm = list(B[B.label == "NEAR_MISS"].t_deliv)
        C, _ = mode2.run_range(w)
        cov = lambda td: C[(C.start_s <= td + 2) & (C.end_s >= td + 3)]
        for td, k in truth:
            if k in rank: g = cov(td); agg[k][0] += 1; agg[k][1] += len(g) > 0; agg[k][2] += bool((g.kind == k).any())
        keyt = [td for td, k in truth if k in rank] + nm
        for c in C.itertuples(): clips += 1; fp += not any(c.start_s <= td + 2 and c.end_s >= td + 3 for td in keyt)
    out[split] = {k: f"{v[1]}/{v[0]} found, type ok {v[2]}" for k, v in agg.items()} | {"clips": clips, "false": fp}
print(json.dumps(out))
