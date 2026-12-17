"""QA with FULL ball-by-ball commentary (truth for every ball).
  T-1b  score bar vs commentary after every legal ball: ball seen on the bar, (runs, wkts) correct
  T-3..5 events (four / six / wicket / milestone) via eval_events.py on the full-commentary events
  T-16b near-miss overlays (DROPPED / REVIEW ...) vs commentary near-misses (strong), per type
usage: python eval_full.py <work> --full data/full/<m>_<A>.csv data/full/<m>_<B>.csv --events <ev_A> <ev_B> --out <json>
"""
import argparse, json, subprocess, sys
import numpy as np, pandas as pd
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("--full", nargs="+", required=True)
ap.add_argument("--events", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
W = Path(a.work); H = Path(__file__).resolve().parent
st = pd.read_csv(W / "scorebar_state.csv"); st = st[st.live == True]
ball = lambda o: int(str(o).split(".")[0]) * 6 + int(str(o).split(".")[1])
res = {}
for f in a.full:
    C = pd.read_csv(f, dtype={"over": str}, keep_default_na=False); team = C.team.iloc[0]
    C["cum"] = C.runs.cumsum(); C["wk"] = (C.kind == "WICKET").cumsum()
    S = st[st.team == team]; seen = exact = n = 0; bad = []
    leg = C[C.legal == True].reset_index()
    for i, r in leg.iterrows():
        k = ball(r.over); n += 1
        nxt = leg.loc[i + 1, "index"] if i + 1 < len(leg) else len(C)
        hi = C.loc[r["index"]:nxt - 1]; hi = int(hi.cum.max()); lo = int(r.cum)          # wides before the next ball may show
        g = S[S.balls == k]
        if not len(g): continue
        seen += 1
        rw = g.groupby(["runs", "wkts"]).size().idxmax()
        if lo <= rw[0] <= hi and rw[1] == r.wk: exact += 1
        else: bad.append(f"{r.over}: bar {rw[0]}-{rw[1]} vs commentary {lo}-{r.wk}")
    res[f"{team}_T1b"] = dict(legal_balls=n, seen_on_bar=seen, seen_pct=round(seen / n, 3), correct=exact,
                              correct_pct_of_seen=round(exact / max(seen, 1), 3), mismatches=bad[:10])
ev = subprocess.run([sys.executable, str(H / "eval_events.py"), str(W / "scorebar_events.csv"), *a.events, "--out", str(W / "events_eval_full.json")],
                    capture_output=True, text=True)
res["events"] = json.load(open(W / "events_eval_full.json"))["summary"]
# near-miss overlays vs commentary (strong); an overlay matches a ball of the same innings within [bar ball, bar ball + 2]
ov = pd.read_csv(W / "overlays.csv") if (W / "overlays.csv").exists() else pd.DataFrame(columns=["t", "kind", "text"])
allst = pd.read_csv(W / "scorebar_state.csv"); allst = allst[allst.live == True]
def bar_at(t):
    g = allst[allst.sec <= t]; return (g.iloc[-1].team, int(g.iloc[-1].balls)) if len(g) else (None, -9)
ovb = [(r.kind, *bar_at(r.t), r.t) for r in ov.itertuples()]
truth = pd.concat([pd.read_csv(f, dtype={"over": str}, keep_default_na=False) for f in a.full])
truth = truth[truth.near_miss == "strong"].copy()
truth["type"] = np.where(truth.near_miss_why.str.contains("review|drs|umpire"), np.where(truth.wide == True, "review_wide", "review"), "drop_or_chance")
used = set(); rows = []
for r in truth.itertuples():
    k = ball(r.over); hit = next((j for j, (kd, tm, b, t) in enumerate(ovb) if j not in used and tm == r.team and b <= k <= b + 2), None)
    if hit is not None: used.add(hit)
    rows.append(dict(team=r.team, over=r.over, type=r.type, found=hit is not None, why=r.near_miss_why))
R = pd.DataFrame(rows)
res["T16b_near_miss"] = dict(truth=len(R), found=int(R.found.sum()) if len(R) else 0,
                             by_type={t: f"{int(g.found.sum())}/{len(g)}" for t, g in R.groupby("type")} if len(R) else {},
                             overlays=len(ovb), overlays_unmatched=len(ovb) - len(used),
                             missed=[f"{r.team} {r.over} {r.type} ({r.why})" for r in R[~R.found].itertuples()] if len(R) else [])
json.dump(res, open(a.out, "w"), indent=1)
for k, v in res.items():
    if k == "events": print("events", {kk: f"{vv['found']}/{vv['truth']}" + (f" +{vv['extra']}" if vv['extra'] else "") for kk, vv in v.items()})
    else: print(k, {kk: vv for kk, vv in v.items() if kk != "mismatches"}, ("mismatches: " + "; ".join(v.get("mismatches", [])[:5])) if v.get("mismatches") else "")
