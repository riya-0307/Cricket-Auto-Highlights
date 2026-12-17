import json, re, numpy as np, pandas as pd
from pathlib import Path
W = ["kkrgt","rcbmi","m52_gt_srh","m53_csk_lsg","m58_pbks_mi","m59_lsg_csk","m63_csk_srh","t56_gt_srh","t57_kkr_rcb"]
P = {"strict": re.compile(r"\bWICKETS?\b|\bOUT\b|\bCAUGHT\b|\bBOWLED\b|\bLBW\b|\bSTUMPED\b|RUN[- ]OUT"),
     "fuzzy":  re.compile(r"W[I1ÌÍÏIÇ]?[CÇ]?K[LI]?ET|[A-Z]?[NW][I1Ç][CÇ]K[EL]|ICKET|WIC[KN]|\bCAUGHT\b|\bBOWLED\b|\bLBW\b|STUMPED|RUN[- ]?OUT"),
     "card":   re.compile(r"CAREER|CADEER|CAREEK|CARELF")}
rows = []
for wn in W:
    w = Path("work")/wn; B = pd.read_csv(w/"m2_balls.csv").sort_values("t_deliv").reset_index(drop=True)
    T, H = [], []
    for line in open(w/"gfx.jsonl"):
        d = json.loads(line); txt = " ".join(x[0].upper() for x in d["t"] if x[3] >= 0.12)
        T.append((int(d["f"][:-4]) - 1) / 2); H.append({k: bool(p.search(txt)) for k, p in P.items()})
    T = np.array(T); H = pd.DataFrame(H); nxt = np.r_[B.t_deliv.values[1:], np.inf]
    for r, n in zip(B.itertuples(), nxt):
        m = (T >= r.t_deliv) & (T < min(r.t_deliv + 150, n - 2))
        rows.append(dict(label=r.label, gap=n - r.t_deliv, **{k: bool(H[k][m].any()) for k in P}))
R = pd.DataFrame(rows); wk = R.label == "WICKET"; print("balls", len(R), "wickets", wk.sum())
def rep(name, f):
    print(f"{name:38s} fires {f.sum():4d}  wickets hit {(f&wk).sum():3d}/{wk.sum()}  precision {(f&wk).sum()/max(1,f.sum()):.2f}")
g = (R.gap >= 95) & (R.gap <= 200)
rep("gap 95-200 s alone", g)
for k in P: rep(k, R[k]); rep(k + " AND gap 95-200", R[k] & g); rep(k + " AND gap>=60", R[k] & (R.gap >= 60))
rep("fuzzy OR card, AND gap 60-300", (R.fuzzy | R.card) & (R.gap >= 60) & (R.gap <= 300))
