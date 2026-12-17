"""T-17 / T-24: 10-minute window test (Mode 1). Random windows of a processed match are run through the score-bar
reader and rules ON THEIR OWN (nothing from outside the window), and scored against the moments whose delivery
(t_update - 10 s) and score update both lie inside the window. Truth = the full-match score-bar events (verified ball by
ball against full commentary: 240/240, 76/76 on the val match) + commentary near-misses.

  python eval_windows.py <work> --full <full_A.csv> <full_B.csv> [--n 20] [--len 600] [--seed 0] [--out report.json]
"""
import argparse, json, subprocess, sys, shutil
import numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; PY = sys.executable
ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("--full", nargs="+", required=True)
ap.add_argument("--n", type=int, default=20); ap.add_argument("--len", type=float, default=600); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cfg", default=str(H / "configs/round3.json")); ap.add_argument("--out"); ap.add_argument("--fullclips"); a = ap.parse_args()
W = Path(a.work); OUT = H / "work/windows" / W.name; OUT.mkdir(parents=True, exist_ok=True)
EV = pd.read_csv(W / "scorebar_events.csv"); ST = pd.read_csv(W / "scorebar_state.csv")
KEY = r"^(WICKET|SIX|FOUR|MILESTONE)"
truth = EV[EV.kind.str.match(KEY) & ~EV.over.astype(str).str.contains("x|final")].copy()
truth["kind"] = truth.kind.str.replace(r"_50|_100", "", regex=True)
# delivery time of each event = the full-match clip's delivery start (late score updates make t_update - 10 wrong)
_fc = pd.read_csv(a.fullclips) if a.fullclips else None
def _deliv(r):
    if _fc is not None:
        g = _fc[(_fc.t_update == r.t_update) & _fc.deliv_found.astype(bool)]
        if len(g): return float(g.t_deliv.min())
    return r.t_update - 10
truth["t_deliv"] = [_deliv(r) for r in truth.itertuples()]
# near-misses from commentary, timed by the full-match bar (first second the bar shows that ball)
nm = pd.concat([pd.read_csv(f, dtype={"over": str}, keep_default_na=False) for f in a.full]); nm = nm[nm.near_miss == "strong"]
def ball_time(team, over):
    k = int(over.split(".")[0]) * 6 + int(over.split(".")[1]); g = ST[(ST.team == team) & (ST.balls == k) & (ST.live == True)]
    return float(g.sec.min()) if len(g) else np.nan
nm_t = pd.DataFrame(dict(team=nm.team, over=nm.over, t_update=[ball_time(t, o) for t, o in zip(nm.team, nm.over)], kind="NEAR_MISS")).dropna()
lines = open(W / "bar.jsonl").read().splitlines(); sec_of = lambda l: int(json.loads(l)["f"][:-4]) - 1
live = ST[ST.live == True].sec; lo, hi = float(live.min()) - 120, float(live.max()) - a.len + 120
rng = np.random.default_rng(a.seed); starts = np.sort(rng.uniform(lo, hi, a.n))
sh, vw, au = pd.read_csv(W / "shots.csv"), pd.read_csv(W / "views.csv"), pd.read_csv(W / "audio.csv")
rows = []
for i, s0 in enumerate(starts):
    s1 = s0 + a.len; d = OUT / f"w{i:02d}"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
    (d / "bar.jsonl").write_text("\n".join(l for l in lines if s0 <= sec_of(l) < s1) + "\n")
    subprocess.run([PY, str(H / "scorebar.py"), str(d / "bar.jsonl"), str(d) + "/"], capture_output=True, check=True)
    w_sh = sh[(sh.end_s > s0) & (sh.start_s < s1)].copy(); w_sh["start_s"] = w_sh.start_s.clip(lower=s0); w_sh["end_s"] = w_sh.end_s.clip(upper=s1)
    w_sh.to_csv(d / "shots.csv", index=False); vw[(vw.t >= s0) & (vw.t < s1)].to_csv(d / "views.csv", index=False)
    au[(au.t >= s0) & (au.t < s1)].to_csv(d / "audio.csv", index=False)
    r = subprocess.run([PY, str(H / "rules.py"), str(d), "--cfg", a.cfg, "--out", str(d / "clips.csv")], capture_output=True, text=True)
    C = pd.read_csv(d / "clips.csv") if r.returncode == 0 and (d / "clips.csv").exists() else pd.DataFrame(columns=["start_s", "end_s", "t_update", "kind", "team", "over"])
    we = pd.read_csv(d / "scorebar_events.csv"); we = we[we.kind.str.match(KEY) & ~we.over.astype(str).str.contains("x|final")]
    inside = lambda t: (t - 10 >= s0) & (t <= s1)
    T = truth[(truth.t_deliv >= s0) & (truth.t_update <= s1)]; N = nm_t[inside(nm_t.t_update)]
    cov = lambda t: bool(((C.start_s <= t + 1) & (C.end_s >= t - 12)).any())     # a clip shows the delivery..update of t
    def hit(r):   # a clip of this ball: same team and over in the clip's over list, or covering its time
        same = C[(C.team == r.team) & C.over.astype(str).str.split(",").apply(lambda o: str(r.over) in o)] if len(C) else C
        return len(same) > 0 or cov(r.t_update)
    found = {k: (int(sum(hit(r) for r in g.itertuples())), len(g)) for k, g in T.groupby("kind")}
    nm_found = (int(sum(cov(t) for t in N.t_update)), len(N))
    # false events: window events that are not a real event (match by team + over, or update time within 3 s)
    fp = [f"{e.team} {e.over} {e.kind}" for e in we.itertuples()      # an inferred multi-ball event may match any ball it spans
          if not ((truth.team == e.team) & ((truth.over.astype(str) == str(e.over)) | truth.t_update.between(e.t_prev - 1, e.t_update + 3))).any()]
    nclip = int((~C.kind.astype(str).str.contains("REPLAY|RESULT|DECISION")).sum()) if len(C) else 0
    rows.append(dict(window=i, start=round(s0), events_truth=len(T), found=found, near_miss=nm_found, false_events=fp,
                     window_events=len(we), clips=nclip, empty_ok=(len(T) == 0 and len(N) == 0 and nclip == 0) if len(T) + len(N) == 0 else None))
R = pd.DataFrame(rows)
def agg(kind):
    f = sum(r[kind][0] for r in R.found if kind in r); n = sum(r[kind][1] for r in R.found if kind in r); return f, n
summ = {k: "%d/%d" % agg(k) for k in ["WICKET", "SIX", "FOUR", "MILESTONE"]}
summ["NEAR_MISS"] = "%d/%d" % (sum(x[0] for x in R.near_miss), sum(x[1] for x in R.near_miss))
tp = sum(agg(k)[0] for k in ["WICKET", "SIX", "FOUR", "MILESTONE"]); nfp = sum(len(x) for x in R.false_events)
summ["false_events"] = nfp; summ["precision"] = round(tp / max(tp + nfp, 1), 3)
empt = R[R.empty_ok.notna()]; summ["empty_windows"] = f"{int(empt.empty_ok.sum())}/{len(empt)} produced no clip"
print(W.name, json.dumps(summ))
for r in R.itertuples():
    miss = {k: v for k, v in r.found.items() if v[0] < v[1]}
    if miss or r.false_events or (r.near_miss[0] < r.near_miss[1]): print(f"  w{r.window:02d} @{r.start}s miss {miss} nm {r.near_miss} false {r.false_events}")
if a.out: json.dump(dict(summary=summ, windows=rows), open(a.out, "w"), indent=1, default=str)
