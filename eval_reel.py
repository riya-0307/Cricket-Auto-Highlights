"""QA AGENT: clip-level tests on a clip list (BRD section 8).
T-6 delivery in clip, T-7 outcome in clip, T-8 dead-air/ad leakage, T-9 cut snapping, T-10 duration,
EV coverage = every selected event's ball is inside a clip, T-3r = every commentary event is inside the reel.
usage: python eval_reel.py <work> <clips.csv> [--comm events_*.csv ...] [--json out.json]"""
import argparse, json, numpy as np, pandas as pd
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("clips"); ap.add_argument("--comm", nargs="*", default=[])
ap.add_argument("--json"); ap.add_argument("--band", default="8,16"); ap.add_argument("--nearmiss")
a = ap.parse_args(); W = Path(a.work)
C = pd.read_csv(a.clips); st = pd.read_csv(W / "scorebar_state.csv"); vw = pd.read_csv(W / "views.csv")
sh = pd.read_csv(W / "shots.csv"); ev = pd.read_csv(W / "scorebar_events.csv")
live = np.zeros(int(st.sec.max()) + 2, bool); live[st.sec[st.live].astype(int)] = True
cuts = sh.start_s.values[1:]
R = {}
# T-6 delivery in clip: a live bowler_runup frame between clip start and t_update - 2
ball = C[~C.kind.str.startswith("REPLAY") & ~C.kind.str.startswith("RESULT") & ~C.kind.str.startswith("NEAR_MISS") & ~C.kind.str.startswith("DECISION")]   # near-misses: T-16
ok6 = []
for c in ball.itertuples():
    m = (vw.t >= c.start_s) & (vw.t <= c.t_eff - 2) & (vw.label == "bowler_runup")
    ok6.append(bool(m.any()))
R["T6_delivery_in_clip"] = float(np.mean(ok6))
# T-7 outcome in clip: clip end at or after the score-bar update
# outcome shown: the clip runs to t_eff, or (referred wicket) another clip of the same ball covers the score update
cov = lambda t: bool(((C.start_s <= t) & (C.end_s >= t)).any())
R["T7_outcome_in_clip"] = float(np.mean([(c.end_s >= c.t_eff) or cov(c.t_update) for c in ball.itertuples()]))
# T-8 leakage: reel seconds without the score bar, outside replay clips  /  reel seconds classified graphics
sec_all, sec_dead, sec_gfx, sec_ads = 0, 0, 0, 0
for c in C.itertuples():
    t = np.arange(c.start_s, c.end_s, 0.5); sec_all += len(t)
    if "REPLAY" not in c.kind and "WICKET" not in c.kind and "FINISH" not in c.kind:
        sec_dead += int((~live[np.minimum(t.astype(int), len(live) - 1)]).sum())
    m = (vw.t >= c.start_s) & (vw.t < c.end_s); sec_gfx += int((vw.label[m] == "graphics").sum())
    nb = ~live[np.minimum(vw.t[m].astype(int).values, len(live) - 1)]       # ad / studio = no score bar AND graphics/other view
    sec_ads += int((nb & vw.label[m].isin(["graphics", "other"]).values).sum())
R["T8_no_bar_share_info"] = sec_dead / max(1, sec_all)
R["T8_ad_studio_share"] = sec_ads / max(1, sec_all); R["T8_graphics_share_info"] = sec_gfx / max(1, sec_all)
# T-9 cut snapping: share of clip edges within 0.2 s of a TransNetV2 cut
edges = np.concatenate([C.start_s.values, C.end_s.values])
R["T9_edges_on_cut"] = float(np.mean([np.min(np.abs(cuts - e)) <= 0.2 for e in edges]))
# T-10 duration band
lo, hi = map(float, a.band.split(",")); dur = float((C.end_s - C.start_s).sum() / 60)
R["T10_duration_min"] = dur; R["T10_in_band"] = lo <= dur <= hi
# coverage: every P1/P2 score-bar event's ball inside a clip  (delivery ~ t_update-10 .. t_update)
TE = {}
for c in C.itertuples():
    for k in [c.t_update]: TE[k] = min(TE.get(k, 1e9), c.t_eff)
def inside(t):
    # an event is in the reel if a clip covers its effective outcome time (late bar updates) or its score update
    te = TE.get(t + 1, t + 1) - 1
    return any(bool(((C.start_s <= x) & (C.end_s >= x)).any()) for x in (te, t + 1))
key = ev[ev.kind.str.match(r"WICKET|SIX|FOUR|MILESTONE")]
R["EV_events_in_reel"] = float(np.mean([inside(t - 1) for t in key.t_update])) if len(key) else None
R["n_clips"] = len(C); R["mean_clip_s"] = float((C.end_s - C.start_s).mean())
# T-3r commentary events inside the reel (via the matched score-bar event time)
if a.comm:
    cm = pd.concat([pd.read_csv(x) for x in a.comm]); cm = cm[cm.kind.isin(["WICKET", "SIX", "FOUR"])]
    def b(o):
        x, y = str(o).replace("+x", "").split("."); return int(x) * 6 + int(y)
    hits = []
    for e in cm.itertuples():
        m = key[(key.team == e.team) & (key.kind.str.startswith(e.kind))]
        m = m[[abs(b(o) - b(e.over)) <= 1 for o in m.over]]
        hits.append(bool(len(m)) and inside(m.t_update.iloc[0] - 1))
    R["T3r_commentary_events_in_reel"] = float(np.mean(hits)); R["T3r_n"] = len(hits)
# T-16 near-miss recall: each known near-miss ball (commentary) is inside a clip labelled NEAR_MISS
if a.nearmiss:
    nm = pd.read_csv(a.nearmiss); allb = ev[~ev.over.astype(str).str.contains("x")].copy()
    def bb(o):
        x, y = str(o).split("."); return int(x) * 6 + int(y)
    allb["b"] = allb.over.map(bb); hit = []
    for r in nm.itertuples():
        e = allb[(allb.team == r.team) & (allb.b == bb(r.over))]
        nmc = C[C.kind.str.contains("NEAR_MISS")]
        # hit = a NEAR_MISS clip about this ball: the ball's update falls inside it, or the clip sits in the 150 s before
        # the update (a review delays the update until the decision)
        same = nmc[(nmc.team == r.team) & nmc.over.astype(str).str.split(",").apply(lambda L: str(r.over) in L)]
        hit.append(bool(len(same)) or bool(len(e) and any((c.start_s <= t <= c.end_s) or (0 <= t - c.end_s <= 150 and c.over.split(",")[-1] == str(e.over.iloc[0]))
                                       for c in nmc.itertuples() for t in [e.t_update.min()])))
    R["T16_near_miss_recall"] = float(np.mean(hit)); R["T16_n"] = len(hit)
    R["T16_near_miss_clips"] = int(C.kind.str.contains("NEAR_MISS").sum())
for k, v in R.items(): print(f"{k:32s} {v:.3f}" if isinstance(v, float) else f"{k:32s} {v}")
if a.json: json.dump(R, open(a.json, "w"), indent=1)
