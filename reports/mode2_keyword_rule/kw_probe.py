import json, re, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, ".")
from mode2 import GFX, BAND
W = ["kkrgt","rcbmi","m52_gt_srh","m53_csk_lsg","m55_pbks_dc","m58_pbks_mi","m59_lsg_csk","m63_csk_srh","t56_gt_srh","t57_kkr_rcb"]
pats = {k: re.compile(v) for k, v in GFX.items()}
rows = []
for wn in W:
    w = Path("work")/wn
    if not (w/"m2_balls.csv").exists(): print("skip", wn); continue
    B = pd.read_csv(w/"m2_balls.csv").sort_values("t_deliv").reset_index(drop=True)
    hits = []
    for line in open(w/"gfx.jsonl"):
        d = json.loads(line); ts = (int(d["f"][:-4]) - 1) / 2
        txt = " ".join(x[0].upper() for x in d["t"] if x[3] >= BAND)
        hits.append((ts, {k: bool(p.search(txt)) for k, p in pats.items()}))
    T = np.array([h[0] for h in hits]); H = pd.DataFrame([h[1] for h in hits])
    nxt = np.r_[B.t_deliv.values[1:], np.inf]
    for (r, n) in zip(B.itertuples(), nxt):
        for win in (20, 40, 60, 90):
            m = (T >= r.t_deliv) & (T < min(r.t_deliv + win, n - 2))
            row = dict(match=wn, label=r.label, win=win)
            row.update({k: bool(H[k][m].any()) for k in pats})
            rows.append(row)
R = pd.DataFrame(rows)
for win in (20, 40, 60, 90):
    g = R[R.win == win]; print(f"\n=== window {win}s after delivery (stop before next ball), balls={len(g)}")
    for k, lab in [("four","FOUR"),("six","SIX"),("wicket","WICKET"),("drop","NEAR_MISS"),("review","NEAR_MISS"),("review","WICKET")]:
        fired = g[g[k]]; tp = (fired.label == lab).sum(); tot = (g.label == lab).sum()
        print(f"  word {k:9s} -> {lab:9s}: fires {len(fired):4d}, right {tp:3d} (precision {tp/max(1,len(fired)):.2f}), recall {tp}/{tot} = {tp/max(1,tot):.2f}")
