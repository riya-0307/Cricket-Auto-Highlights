"""T-3/T-4/T-5: compare score-bar events with commentary events (per team with commentary).
usage: python eval_events.py <scorebar_events.csv> <commentary events_*.csv>... --out report.json"""
import sys, json, argparse, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("sb"); ap.add_argument("comm", nargs="+"); ap.add_argument("--out")
a = ap.parse_args()
sb = pd.read_csv(a.sb); cm = pd.concat([pd.read_csv(c) for c in a.comm])
def b(o):
    x, y = str(o).replace("+x", "").split("."); return int(x) * 6 + int(y)
res, rows = {}, []
for team in cm.team.unique():
    for kind in ["WICKET", "SIX", "FOUR", "MILESTONE"]:
        g = cm[(cm.team == team) & ((cm.kind == kind) if kind != "MILESTONE" else cm.milestone.notna() & (cm.milestone != ""))]
        p = sb[(sb.team == team) & (sb.kind.str.startswith(kind))].copy()
        used, hit, exact = set(), 0, 0
        for _, e in g.iterrows():
            cand = [(abs(b(r.over) - b(e.over)), i) for i, r in p.iterrows() if i not in used and abs(b(r.over) - b(e.over)) <= 1]
            if cand:
                dd, i = min(cand); used.add(i); hit += 1; exact += dd == 0
                rows.append(dict(team=team, kind=kind, over=e.over, found=True, sb_over=p.loc[i, "over"], t_update=p.loc[i, "t_update"], batter=e.batter))
            else: rows.append(dict(team=team, kind=kind, over=e.over, found=False, batter=e.batter))
        fp = p[~p.index.isin(used)]
        for _, r in fp.iterrows(): rows.append(dict(team=team, kind=kind, over=r.over, found="EXTRA", t_update=r.t_update, batter=r.batter))
        res[f"{team}_{kind}"] = dict(truth=len(g), found=hit, recall=hit / max(1, len(g)), extra=len(fp),
                                     precision=hit / max(1, hit + len(fp)), over_exact=exact / max(1, hit))
for k, v in res.items(): print(f"{k:16s} truth {v['truth']:2d} found {v['found']:2d} recall {v['recall']:.0%} extra {v['extra']} precision {v['precision']:.0%} over-exact {v['over_exact']:.0%}")
D = pd.DataFrame(rows); print(D[D.found != True].to_string())
if a.out: json.dump(dict(summary=res, rows=D.to_dict("records")), open(a.out, "w"), indent=1, default=str)
