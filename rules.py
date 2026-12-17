"""RULES AGENT: event selection (R-E*), clip construction (R-C*), duration (R-D*) -> clips.csv + reel_events.csv

Inputs (from the other agents, all in <work>/):
  scorebar_events.csv  ball events from the score bar        (Scoreboard agent)
  scorebar_state.csv   per-second live flag (bar visible)    (Scoreboard agent)
  shots.csv            TransNetV2 shot boundaries            (Shot agent)
  views.csv            per-0.5 s view label + probabilities  (Vision agent)
  audio.csv            per-0.5 s excitement z-score          (Audio agent)
usage: python rules.py <work_dir> [--cut extended|short] [--round N]
"""
import argparse, json, numpy as np, pandas as pd
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("work"); ap.add_argument("--cut", default="extended"); ap.add_argument("--out", default=None)
ap.add_argument("--cfg", default=None, help="json of rule parameters to override (test rounds)")
a = ap.parse_args(); W = Path(a.work)

P = dict(                      # rule parameters (BRD section 6); test rounds override these
    search_back=45,            # R-C1 look back this far for the delivery shot
    min_lead=3.0,              # delivery shot must start at least this long before t_update
    lead_in=1.0,               # R-C1 seconds kept before the delivery shot starts (taken from the previous shot)
    fallback_back=11.0,        # R-C1 no delivery shot found: start this long before t_update
    after={"FOUR": 9, "SIX": 12, "WICKET": 14, "MILESTONE": 14, "FINISH": 22, "NEAR_MISS": 10},  # R-C2 after delivery
    min_after_update={"FOUR": 1, "SIX": 3, "WICKET": 4, "MILESTONE": 8, "FINISH": 18, "NEAR_MISS": 0},
    cap_after_update={"FOUR": 5, "SIX": 8, "WICKET": 8, "MILESTONE": 12, "FINISH": 30, "NEAR_MISS": 6},
    wicket_replay_max=10.0,    # R-C4 one replay for wickets, up to this long
    replay_window=30.0,        # replay must start within this many s after t_update
    snap=1.5,                  # R-C3 snap edges to a shot cut within +-snap s
    merge_gap=3.0,             # R-C6
    min_len=5.0, max_len=30.0, finish_max=35.0,   # R-C7
    near_miss_z=3.0,           # R-E5 audio z threshold for an unscored delivery
    short_target_min=5.0,      # R-D2
    delivery_p=0.35,           # a shot is a delivery view if mean p(bowler_runup) >= this
    result_before=6.0, result_after=14.0,   # R-E6 result reveal: around the "WIN BY" graphic
    deliv_head_s=0.0,          # score p(delivery) over the first N s of a shot (0 = whole shot)
    near_miss_source="audio",  # R-E5: "audio" (v1) or "ocr" overlays (v2)
    overlay_after=10.0,        # R-E5 v2: keep this long after the DROPPED/REVIEW overlay appears
    review_same_ball_s=20.0,   # R-E5 v2: a review overlay <= this long after an update is about that ball
)
if a.cfg: P.update(json.loads(Path(a.cfg).read_text()))

ev = pd.read_csv(W / "scorebar_events.csv")
st = pd.read_csv(W / "scorebar_state.csv")
live = np.zeros(int(st.sec.max()) + 2, bool); live[st.sec[st.live].astype(int)] = True
sh = pd.read_csv(W / "shots.csv")
vw = pd.read_csv(W / "views.csv")
au = pd.read_csv(W / "audio.csv")
cuts = np.sort(sh.start_s.values[1:])

# ---- per-shot features: delivery-view probability, live fraction, majority view, audio
vt = vw.t.values
def shot_feats(s, e):
    m = (vt >= s) & (vt < e)
    if not m.any(): m = (np.abs(vt - (s + e) / 2) <= 0.5)
    g = vw[m]; sec = np.arange(int(s), max(int(s) + 1, int(np.ceil(e))))
    gh = g[g.t < s + P["deliv_head_s"]] if P["deliv_head_s"] > 0 else g
    if not len(gh): gh = g
    sec = sec[sec < len(live)]
    return dict(p_deliv=float(gh.bowler_runup.mean()), view=g.label.mode().iloc[0] if len(g) else "other",
                live=float(live[sec].mean()) if len(sec) else 0.0)
F = pd.DataFrame([shot_feats(r.start_s, r.end_s) for r in sh.itertuples()])
sh = pd.concat([sh.reset_index(drop=True), F], axis=1)
sh.to_csv(W / "shots_feats.csv", index=False)

def snap(t, lo=None, hi=None):
    """R-C3: move t to the nearest shot cut within +-snap s (respecting lo/hi); unchanged if none."""
    c = cuts[(np.abs(cuts - t) <= P["snap"]) & ((cuts >= lo) if lo is not None else True) & ((cuts <= hi) if hi is not None else True)]
    return float(c[np.argmin(np.abs(c - t))]) if len(c) else float(t)

_upd = {}   # t_update -> t_prev, to find the previous ball's own delivery shot
for _r in ev.itertuples(): _upd.setdefault(float(_r.t_update), float(_r.t_prev))

def delivery_start(t_prev, t_u, _depth=0):
    lo = max(t_prev + 1 - P.get("prev_slack", 0.0), t_u - P["search_back"]); hi = t_u - P["min_lead"]
    if P.get("no_reuse_prev", False) and _depth == 0 and float(t_prev) in _upd:
        # (v1.2) never reuse the previous ball's delivery shot: the slack before a late previous update must not reach it
        # A shot both balls could claim goes to the ball whose delivery->update gap is nearer the typical gap
        # (median 10 s on the training match), compared as a ratio.
        ps, pf = delivery_start(_upd[float(t_prev)], t_prev, 1)
        if pf and ps >= lo:
            typ = P.get("lead_typ", 10.0)
            if abs(np.log(max(t_prev - ps, 0.5) / typ)) < abs(np.log(max(t_u - ps, 0.5) / typ)): lo = max(lo, ps + 0.5)
    c = sh[(sh.start_s >= lo) & (sh.start_s <= hi) & (sh.p_deliv >= P["delivery_p"]) & (sh.live >= 0.5) & (sh.end_s - sh.start_s >= 1.0)]
    if len(c): return float(c.iloc[-1].start_s), True
    if P.get("search_back_ext", 0) > P["search_back"]:   # (r3.1) very late update: widen to 90 s, never before the previous ball
        lo2 = max(t_prev + 5, t_u - P["search_back_ext"])
        c = sh[(sh.start_s >= lo2) & (sh.start_s <= hi) & (sh.p_deliv >= P["delivery_p"]) & (sh.live >= 0.5) & (sh.end_s - sh.start_s >= 1.0)]
        if len(c): return float(c.iloc[-1].start_s), True
    if P.get("deliv_allow_nolive", False):     # bar hidden by a lower-third at the delivery (first balls, team sheets)
        c = sh[(sh.start_s >= lo) & (sh.start_s <= hi) & (sh.p_deliv >= P["delivery_p"]) & (sh.end_s - sh.start_s >= 1.0)]
        if len(c): return float(c.iloc[-1].start_s), True
    return float(t_u - P["fallback_back"]), False

def first_replay(t_u):
    """R-C4: first block of non-live shots after t_update that is cricket (not graphics) = the replay."""
    c = sh[(sh.start_s > t_u) & (sh.start_s < t_u + P["replay_window"]) & (sh.live < 0.3) & (~sh.view.isin(["graphics", "other"]))]
    if not len(c): return None
    s0 = float(c.iloc[0].start_s); e = s0
    for r in sh[sh.start_s >= s0].itertuples():
        if r.live >= 0.3 or r.view in ("graphics",) or r.start_s - s0 > P["wicket_replay_max"]: break
        e = r.end_s
    return s0, min(e, s0 + P["wicket_replay_max"])

# ---- R-E: select events
ev = ev.sort_values("t_update").reset_index(drop=True)
ev["group"] = ev.kind.str.replace(r"_\d+$", "", regex=True)
sel = ev[ev.group.isin(["WICKET", "SIX", "FOUR", "MILESTONE"])].copy()
# R-E6 bookends: first ball of each innings, and the last ball of the match (FINISH)
for team, g in ev.groupby("team", sort=False):   # (v2) only when the innings' first ball is in the input
    if int(g.iloc[0].balls) <= 1: sel = pd.concat([sel, g.iloc[[0]].assign(kind="FIRST_BALL", group="FOUR")])
res = json.loads((W / "result.json").read_text()) if (W / "result.json").exists() else None
if res and res["t_result"] > ev.t_update.max() + 5:
    # the final ball never reached the score bar (broadcast cut to the decision / celebration): the
    # FINISH ball is the next delivery after the last update, and the match ends at the result graphic
    last = ev.iloc[[-1]].assign(kind="FINISH", group="FINISH", t_prev=ev.t_update.max(),
                                t_update=res["t_result"], over="final ball", score=res["text"], unscored=True)
    # (v2.1) R-E6b: what the unseen final ball was, from the match situation (never from commentary)
    import re as _re
    _lr = ev.iloc[-1]; _rw = [int(x) for x in str(_lr.score).split("-")[:2]] if "-" in str(_lr.score) else None
    _txt = res["text"].upper(); last_kind = None
    if _rw and _re.search(r"WIN BY \d+ RUN", _txt) and _rw[1] == 9:
        last_kind = "WICKET"                                   # bowling side won and the chasers were 9 down: all out
    elif _rw and _re.search(r"WIN BY \d+ WICKET", _txt):
        _o = ev[ev.team != _lr.team]
        if len(_o):
            _need = int(str(_o.iloc[-1].score).split("-")[0]) + 1 - _rw[0]
            if _need >= 5: last_kind = "SIX"                   # one ball, 5+ needed: only a six wins it
    if last_kind: last = last.assign(kind="FINISH+" + last_kind)
elif res or int(ev.iloc[-1].balls) >= 120 or str(ev.iloc[-1].score).endswith("-10"):   # (v2) match end is in the input
    last = ev.iloc[[-1]].assign(kind="FINISH", group="FINISH")
else:
    last = ev.iloc[[]]
sel = pd.concat([sel, last])
# R-E5 near-misses. v1 (audio): an unscored ball whose reaction has audio z >= threshold.
# v2 (ocr): first sighting of a DROPPED / REVIEW overlay -> the most recent ball before it (within 90 s)
balls = ev[ev.kind == "BALL"]
if P.get("near_miss_source", "audio") == "audio":
    for r in balls.itertuples():
        m = (au.t >= r.t_update - 12) & (au.t <= r.t_update)
        if m.any() and au.excite[m].rolling(4, min_periods=1).mean().max() >= P["near_miss_z"]:
            sel = pd.concat([sel, pd.DataFrame([r._asdict()]).assign(kind="NEAR_MISS", group="NEAR_MISS")])
elif (W / "overlays.csv").exists():
    for o in pd.read_csv(W / "overlays.csv").itertuples():
        prev = ev[(ev.t_update <= o.t + 2) & (ev.t_update >= o.t - 90)]
        nxt = ev[(ev.t_update > o.t + 2) & (ev.t_update <= o.t + 150)]
        if o.kind == "REVIEW" and len(nxt) and (not len(prev) or o.t - prev.t_update.iloc[-1] > P["review_same_ball_s"]):
            # review of the PENDING ball: the bar waits for the decision, so the ball is the next update;
            # the delivery is searched back from the overlay, not from the (late) update
            r = nxt.iloc[0].to_dict(); r["t_prev"] = prev.t_update.iloc[-1] if len(prev) else o.t - 60; r["t_update"] = float(o.t)
            if r["d_balls"] > 1 and len(prev):       # bar skipped the reviewed ball: it is the one after the previous update
                b1 = int(prev.balls.iloc[-1]) + 1; r["over"] = f"{(b1 - 1) // 6}.{(b1 - 1) % 6 + 1}"
            r["first_delivery"] = True
        elif len(prev): r = prev.iloc[-1].to_dict()
        else: continue
        sel = pd.concat([sel, pd.DataFrame([r]).assign(kind="NEAR_MISS_" + o.kind, group="NEAR_MISS", overlay_t=o.t, overlay=o.text)])
sel = sel.drop(columns=["Index"], errors="ignore").sort_values("t_update").reset_index(drop=True)
PRI = {"WICKET": 1, "SIX": 1, "MILESTONE": 1, "FINISH": 1, "FOUR": 2, "NEAR_MISS": 3}
sel["priority"] = sel.group.map(PRI).fillna(3).astype(int)
sel.loc[sel.kind == "FIRST_BALL", "priority"] = 2

# ---- R-C: build one clip per event
clips = []
for r in sel.itertuples():
    g = r.group; t_u = r.t_update
    if getattr(r, "unscored", False) is True:   # final ball not on the bar: first live delivery after the last update
        c = sh[(sh.start_s > r.t_prev + 5) & (sh.start_s < t_u) & (sh.p_deliv >= P["delivery_p"]) & (sh.live >= 0.5) & (sh.end_s - sh.start_s >= 1.0)]
        if len(c):
            s, found = float(c.iloc[0].start_s), True; t_u = s + P["after"]["FINISH"]
        else:   # (v2.1) no delivery shot shown (e.g. straight from a close-up to the ball in the air): cover the whole
            s, found = max(r.t_prev - 2, t_u - 45), False      # gap from the last update to the result graphic
            t_u = float(r.t_update)
    elif getattr(r, "first_delivery", False) is True:   # pending review: first delivery shot after the previous ball
        c = sh[(sh.start_s > r.t_prev + 5) & (sh.start_s < t_u - P["min_lead"]) & (sh.p_deliv >= P["delivery_p"]) & (sh.end_s - sh.start_s >= 1.0)]
        s, found = (float(c.iloc[0].start_s), True) if len(c) else delivery_start(r.t_prev, t_u)
    else:
        s, found = delivery_start(r.t_prev, t_u)
    s0 = s - P["lead_in"] if found else s
    # effective outcome time: the score update, or (if the broadcaster hides the bar for the reaction/replays and
    # updates it late) the first second after the delivery at which the bar disappears
    t_eff = t_u
    if found and P.get("use_t_eff", True):
        gone = [k for k in range(int(s) + 3, int(t_u)) if k < len(live) and not live[k]]
        if gone: t_eff = min(t_u, float(gone[0]))
    e = max(s + P["after"][g], t_eff + P["min_after_update"][g])
    e = min(e, t_eff + P["cap_after_update"][g])
    review_beat = None
    if g == "NEAR_MISS" and pd.notna(getattr(r, "overlay_t", np.nan)):
        if r.overlay_t + P["overlay_after"] - s <= P["max_len"]:
            e = max(e, r.overlay_t + P["overlay_after"])                    # delivery and overlay fit in one clip
        else:                                                              # two beats: the ball, then the review/drop overlay
            e = min(e, s + 12); review_beat = (snap(r.overlay_t - 4), snap(r.overlay_t + P["overlay_after"], lo=r.overlay_t + 6))
    e = snap(e, lo=t_eff) if e > t_eff else e
    rep = None
    if g in ("WICKET", "FINISH") or (g == "MILESTONE"):
        rep = first_replay(t_eff)
    clips.append(dict(start_s=round(s0, 2), end_s=round(e, 2), t_update=t_u, t_eff=t_eff, t_deliv=s, deliv_found=found, kind=r.kind,
                      group=g, priority=r.priority, team=r.team, over=r.over, score=r.score, batter=r.batter,
                      bowler=r.bowler, out_batter=getattr(r, "out_batter", None)))
    if g == "WICKET" and found and P.get("referral_beat", False) and t_u - s > P["max_len"]:
        # (r3.1) R-C11 referred wicket: the update waits for the third umpire; add the decision beat around it
        review_beat = (snap(t_u - 6), snap(t_u + 4, lo=t_u + 2)); r = r._replace(kind=r.kind) if hasattr(r, "_replace") else r
        clips.append(dict(start_s=round(review_beat[0], 2), end_s=round(review_beat[1], 2), t_update=t_u, t_eff=t_u, t_deliv=s,
                          deliv_found=found, kind="DECISION", group="REPLAY", priority=r.priority, team=r.team, over=r.over,
                          score=r.score, batter=r.batter, bowler=r.bowler, out_batter=getattr(r, "out_batter", None)))
        review_beat = None
    if review_beat:
        clips.append(dict(start_s=round(review_beat[0], 2), end_s=round(review_beat[1], 2), t_update=t_u, t_eff=t_eff, t_deliv=s,
                          deliv_found=found, kind=r.kind + "_OVERLAY", group=g, priority=r.priority, team=r.team, over=r.over,
                          score=r.score, batter=r.batter, bowler=r.bowler, out_batter=getattr(r, "out_batter", None)))
    if rep and g == "WICKET" and a.cut != "short":       # R-D2: the short cut keeps no replays
        clips.append(dict(start_s=round(rep[0], 2), end_s=round(rep[1], 2), t_update=t_u, t_eff=t_eff, t_deliv=s, deliv_found=found,
                          kind="REPLAY", group="REPLAY", priority=r.priority, team=r.team, over=r.over, score=r.score,
                          batter=r.batter, bowler=r.bowler, out_batter=getattr(r, "out_batter", None)))
if res and res["t_result"] > ev.t_update.max() + 5:   # R-E6: the result reveal + celebration
    clips.append(dict(start_s=snap(res["t_result"] - P["result_before"]), end_s=snap(res["t_result"] + P["result_after"]),
                      t_update=res["t_result"], t_eff=res["t_result"], t_deliv=res["t_result"], deliv_found=True, kind="RESULT", group="FINISH", priority=1,
                      team=ev.iloc[-1].team, over="result", score=res["text"], batter=None, bowler=None, out_batter=None))
C = pd.DataFrame(clips).sort_values("start_s").reset_index(drop=True)

# R-D2 short cut: drop P3, then P2 (latest-in-innings first kept) until under target
if a.cut == "short":
    C = C[C.priority <= 2]
    C = C[~C.kind.str.endswith("_OVERLAY")]
    while C.eval("end_s-start_s").sum() > P["short_target_min"] * 60 and (C.priority == 2).any():
        C = C.drop(C[C.priority == 2].index[0])

# R-C7 length bounds, per event clip (before merging, so a merged story is never truncated)
def cap(C):
    d = C.end_s - C.start_s
    C.loc[d < P["min_len"], "end_s"] = C.start_s + P["min_len"]
    mx = np.where(C.kind.str.contains("FINISH"), P["finish_max"], P["max_len"])
    C["end_s"] = np.minimum(C.end_s, C.start_s + mx); return C
if P.get("cap_before_merge", True): C = cap(C)
d = C.end_s - C.start_s
C = C.sort_values("start_s").reset_index(drop=True)
# R-C6 merge overlapping / close clips (keep all their labels)
M = []
for r in C.to_dict("records"):
    if M and r["start_s"] - M[-1]["end_s"] < P["merge_gap"]:
        M[-1]["end_s"] = max(M[-1]["end_s"], r["end_s"]); M[-1]["kind"] += "+" + r["kind"]
        M[-1]["priority"] = min(M[-1]["priority"], r["priority"]); M[-1]["over"] = str(M[-1]["over"]) + "," + str(r["over"])
    else: M.append(dict(r))
C = pd.DataFrame(M)
if not P.get("cap_before_merge", True): C = cap(C)
# R-C8 fade through black at innings change
C["fade_in"] = (C.team != C.team.shift()).astype(int); C.loc[0, "fade_in"] = 1
C["fade_out"] = (C.team != C.team.shift(-1)).astype(int)
C["reel_start"] = (C.end_s - C.start_s).cumsum().shift(fill_value=0).round(2)
out = Path(a.out) if a.out else W / f"clips_{a.cut}.csv"
C.to_csv(out, index=False); sel.to_csv(W / f"selected_events_{a.cut}.csv", index=False)
print(f"{a.cut}: {len(sel)} events -> {len(C)} clips, {C.eval('end_s-start_s').sum()/60:.1f} min; "
      f"delivery found {sel.shape[0] and np.mean([c['deliv_found'] for c in clips]):.0%}")
print(sel.kind.value_counts().to_string())
