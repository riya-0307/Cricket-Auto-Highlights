"""Score-bar OCR (Apple Vision jsonl, 1 sample/s) -> per-second state + ball-by-ball event list.

State per second: team, runs, wkts, overs (balls), striker/non-striker names+runs, bowler.
Events are inferred ONLY from score changes (no commentary), so this works on any match with the
same broadcast graphic:  FOUR / SIX  = striker's own runs +4/+6 on one ball (not byes/overthrows),
WICKET = wickets +1, MILESTONE = a batter crosses 50/100, plus every legal ball as BALL.
usage: python scorebar.py work/<match>/bar.jsonl work/<match>/
"""
import json, re, sys, numpy as np, pandas as pd
from pathlib import Path
src, outd = Path(sys.argv[1]), Path(sys.argv[2])
TEAMS = r"(MI|RCB|CSK|KKR|SRH|DC|PBKS|RR|GT|LSG|IND|AUS|ENG|SA|NZ|PAK|SL|BAN|AFG|WI)"
def ov2b(s):  # "6.5" -> 41 balls, "4" -> 24
    if "." not in s: return int(s) * 6
    a, b = s.split("."); return int(a) * 6 + int(b) if int(b) <= 5 else None
CYR = str.maketrans("МАВСЕНКОРТХЗОрсеаохуі", "MABCEHKOPTX3OpceaoxyI")
def norm(t): return t.translate(CYR).replace("—", "-").replace("–", "-")
rows = []
for line in open(src):
    d = json.loads(line); sec = int(d["f"][:-4]) - 1
    it = [(norm(t), x, y, w, h) for t, c, x, y, w, h in d["t"] if c >= 0.3]
    r = dict(sec=sec, live=False)
    top = [i for i in it if i[2] > 0.4 and i[1] < 0.27]
    team = next((m.group(1) for i in sorted(top, key=lambda i: i[1]) if (m := re.match(TEAMS + r"\b", i[0]))), None)
    sc = next((m for i in top if i[1] < 0.2 and (m := re.search(r"(\d{1,3})-(\d{1,2})\b", i[0]))), None)
    ov = None
    for i in top:   # overs: its own token centred at x~0.215-0.26, or the trailing number of the score token
        cx = i[1] + i[3] / 2
        if 0.205 < cx < 0.265 and re.fullmatch(r"\d{1,2}(\.\d)?", i[0]): ov = i[0]
    if ov is None and sc:
        m2 = re.search(r"\d{1,3}-\d{1,2}\s*P?\s+(\d{1,2}(?:\.\d)?)$", next(i[0] for i in top if sc.group(0) in i[0]))
        if m2: ov = m2.group(1)
    if team and sc and ov and int(sc.group(2)) <= 10 and int(ov.split(".")[0]) <= 20 and ov2b(ov) is not None:
        r.update(live=True, team=team, runs=int(sc.group(1)), wkts=int(sc.group(2)), balls=ov2b(ov))
        bat = sorted([i for i in it if 0.26 < i[1] < 0.5], key=lambda i: -i[2])
        names = [i for i in bat if re.fullmatch(r">?\s*[A-Z][A-Z .'-]{1,20}", i[0])]
        nums = [i for i in bat if re.fullmatch(r"\d{1,3}\s+\d{1,3}", i[0])]
        for k, (nm, nu) in enumerate(zip(names[:2], nums[:2])):
            r[f"b{k}"] = nm[0].lstrip("> ").strip(); r[f"b{k}_r"] = int(nu[0].split()[0]); r[f"b{k}_str"] = nm[0].startswith(">")
        bw = [i for i in it if 0.62 < i[1] < 0.8 and i[2] > 0.4 and re.fullmatch(r"[A-Z][A-Z .'-]{2,20}", i[0])]
        if bw: r["bowler"] = bw[0][0]
    rows.append(r)
st = pd.DataFrame(rows).sort_values("sec").reset_index(drop=True)
# result lower-third ("<TEAM> WIN BY 2 WICKETS"): marks the end of the match when the last ball never reaches the bar
res = None
for line in open(src):
    d = json.loads(line); txt = " ".join(t[0] for t in d["t"])
    m = re.search(r"([A-Z][A-Z ]+?)\s+(WIN|WON) BY (\d+) (WICKETS?|RUNS?)", norm(txt))
    if m and (res is None or int(d["f"][:-4]) - 1 < res["t_result"]):
        res = dict(t_result=int(d["f"][:-4]) - 1, text=m.group(0))
json.dump(res, open(outd / "result.json", "w")); print("result:", res)
# broadcast overlays that flag near-misses (R-E5): first sighting of each distinct DROPPED / REVIEW / DECISION PENDING message
ov = []
for line in open(src):
    d = json.loads(line); t = int(d["f"][:-4]) - 1
    for tok in d["t"]:
        txt = norm(tok[0]).upper().strip()
        m = re.search(r"DROPPED|\bREVIEW\b|DECISION PENDING|UMPIRE'?S CALL", txt)
        if m: ov.append(dict(t=t, kind="DROPPED_CATCH" if m.group(0) == "DROPPED" else "REVIEW", text=txt))
OV = pd.DataFrame(ov, columns=["t", "kind", "text"]).sort_values("t")
inc, sig_seen = [], set()
for k, g in OV.groupby("kind"):
    g = g.sort_values("t"); start = g.t.diff().fillna(1e9) > 60          # a new incident after 60 s without the overlay
    for _, r in g[start.values].iterrows():
        sig = re.search(r"ON (\d+)", r.text)
        key = (k, sig.group(1)) if (k == "DROPPED_CATCH" and sig) else None   # "DROPPED ON 9" reminders later = same drop
        if key and key in sig_seen: continue
        if key: sig_seen.add(key)
        inc.append(r.to_dict())
OV = pd.DataFrame(inc, columns=["t", "kind", "text"]).sort_values("t")
OV.to_csv(outd / "overlays.csv", index=False); print("overlays:", OV.to_dict("records"))
# ---- clean: a reading counts only if the same (team,runs,wkts,balls) appears in >=2 of 3 neighbouring samples
key = st.apply(lambda r: (r.team, r.runs, r.wkts, r.balls) if r.live else None, axis=1)
ok = [bool(key[i]) and (key[i] == key.get(i - 1) or key[i] == key.get(i + 1)) for i in range(len(key))]
if res:   # S-10 (v1.2): the final ball is often on screen only briefly before the result graphic -> any 2 readings in 60 s
    win = st.index[(st.sec >= res["t_result"] - 60) & (st.sec <= res["t_result"])]
    cnt = pd.Series([key[i] for i in win if key[i]]).value_counts()
    for i in win:
        if key[i] and cnt.get(key[i], 0) >= 2: ok[i] = True
st["stable"] = ok
st.to_csv(outd / "scorebar_state.csv", index=False)
L = st[st.stable].copy()
# innings = team. Keep, per innings, the heaviest chain of score states that never goes backwards (runs, wickets,
# balls) and never jumps more than 14 runs / 12 balls, each state weighted by its stable seconds on screen (v3).
# A short OCR misread (e.g. overs 14 read as 16) can then neither lock the innings nor turn a six into a four.
# A decision reversed on review (9-1 back to 9-0, S-12) is handled the same way: the short overturned state drops out.
seg = []
for t in dict.fromkeys(L.team):
    g = L[L.team == t]; k = list(zip(g.runs, g.wkts, g.balls))
    runs = []                                    # consecutive stable seconds with the same state = one segment
    for i, key_ in enumerate(k):
        if runs and runs[-1][0] == key_: runs[-1][2] += 1
        else: runs.append([key_, i, 1])
    n = len(runs); best = [0.0] * n; back = [-1] * n
    for i in range(n):
        (r, w, b), _, c = runs[i]; best[i] = c
        for j in range(i - 1, -1, -1):
            (rj, wj, bj) = runs[j][0]
            if rj <= r and wj <= w and bj <= b and r - rj <= 14 and b - bj <= 12 and best[j] + c > best[i]:
                best[i] = best[j] + c; back[i] = j
    i = max(range(n), key=best.__getitem__) if n else -1; chain = []
    while i >= 0: chain.append(i); i = back[i]
    last = None
    for i in reversed(chain):
        if runs[i][0] != last: seg.append(g.iloc[runs[i][1]]); last = runs[i][0]
S = pd.DataFrame(seg).reset_index(drop=True)
# a confirmed state is dated from its EARLIEST raw reading after the previous state (a lone reading right
# after the ball, then hidden by replays/graphics, would otherwise delay t_update until the bar returns)
raw = st[st.live].copy(); raw["k"] = list(zip(raw.team, raw.runs, raw.wkts, raw.balls))
first_seen = []
for i in range(len(S)):
    k = (S.team[i], S.runs[i], S.wkts[i], S.balls[i]); lo = S.sec[i - 1] if i else -1
    c = raw[(raw.k == k) & (raw.sec > lo) & (raw.sec <= S.sec[i])].sec
    first_seen.append(int(c.min()) if len(c) else S.sec[i])
S["sec"] = first_seen
# every innings starts from 0-0 in 0.0 overs: add that state if the first readable one is later
z = []
for t, g in S.groupby("team", sort=False):
    f = g.iloc[0]
    if (f.runs, f.wkts, f.balls) != (0, 0, 0) and f.balls <= 6:   # (v2) only when the innings start is in the input
        z.append(dict(team=t, runs=0, wkts=0, balls=0, sec=f.sec - 40, live=True, virtual=True))
S = pd.concat([S, pd.DataFrame(z)]).sort_values("sec").reset_index(drop=True)
# batter names/runs per state = most common reading over ALL stable seconds showing that state (kills 1-frame misreads)
L["key"] = list(zip(L.team, L.runs, L.wkts, L.balls))
def mode_batters(g):
    c = {}
    for _, r in g.iterrows():
        for k in (0, 1):
            n, v = r.get(f"b{k}"), r.get(f"b{k}_r")
            if isinstance(n, str) and pd.notna(v): c.setdefault(n, []).append(int(v))
    out = {n: max(set(v), key=v.count) for n, v in c.items() if len(v) >= max(2, 0.3 * len(g))}
    return dict(sorted(out.items(), key=lambda kv: -len(c[kv[0]]))[:2])
BAT = {k: mode_batters(g) for k, g in L.groupby("key")}
def bowler_of(k):
    g = L[L.key == k].bowler.dropna(); return g.mode().iloc[0] if len(g) else None
ev = []
for i in range(1, len(S)):
    a, b = S.iloc[i - 1], S.iloc[i]
    if a.team != b.team: continue
    ka, kb = (a.team, a.runs, a.wkts, a.balls), (b.team, b.runs, b.wkts, b.balls)
    dr, dw, db = int(b.runs - a.runs), int(b.wkts - a.wkts), int(b.balls - a.balls)
    nb_ = int(b.balls); o = f"{(nb_ - 1) // 6}.{(nb_ - 1) % 6 + 1}" if db >= 1 else f"{nb_ // 6}.{nb_ % 6}+x"
    na, nbt = BAT.get(ka, {}), BAT.get(kb, {})
    new_in = dw >= 1 or len(na) < 2
    bat_d = {n: nbt[n] - na.get(n, 0) for n in nbt if n in na or (new_in and nbt[n] <= 6)}
    bat_d = {n: d for n, d in bat_d.items() if 0 <= d <= 6 * max(1, db)}
    base = dict(team=b.team, t_update=float(b.sec), t_prev=float(a.sec), over=o, balls=nb_, d_runs=dr, d_wkts=dw, d_balls=db,
                score=f"{int(b.runs)}-{int(b.wkts)}", bowler=bowler_of(kb) or bowler_of(ka), multi_ball=db > 1)
    kinds = []
    if dw >= 1: kinds.append("WICKET")
    bd = max(bat_d.values()) if bat_d else None
    resid = dr - sum(d for d in bat_d.values() if d > 0)       # runs no visible batter took (gone batter / skipped ball)
    if db == 0 and dr >= 4:                     # non-legal ball (wide / no-ball): a boundary only if a batter scored it
        if bd in (4, 6): kinds.append("SIX" if bd == 6 else "FOUR")
        else: kinds.append("BYES_BOUNDARY") if dr in (5, 7) else None
    elif db == 1 and dr in (4, 5, 6, 7):        # one legal ball: the team total is the reliable signal
        both_zero = len(na) == 2 and len(bat_d) == 2 and all(d == 0 for d in bat_d.values())
        kinds.append("BYES_BOUNDARY" if both_zero else ("SIX" if dr >= 6 else "FOUR"))
    elif db > 1 and dr in (8, 10, 12) and dw == 0:   # skipped balls, all boundaries (e.g. 4,4 -> +8 in 2 balls)
        combo = {8: ["FOUR", "FOUR"], 10: ["FOUR", "SIX"], 12: ["SIX", "SIX"]}[dr]
        kinds += combo; base["inferred"] = True
    elif db > 1 and (bd in (4, 6) or resid in (4, 6) or resid >= 4):   # skipped ball(s): need batter evidence
        kinds.append("SIX" if 6 in (bd, resid) else "FOUR"); base["inferred"] = True
    for n, d in bat_d.items():
        for ms in (50, 100):
            if 1 <= d <= 6 and na.get(n, 0) < ms <= nbt[n]: kinds.append(f"MILESTONE_{ms}"); base["milestone_batter"] = n
    pos = {n: d for n, d in bat_d.items() if d > 0}
    base["batter"] = max(pos, key=pos.get) if pos else None
    if dw >= 1:
        gone = [n for n in na if n not in nbt]; base["out_batter"] = gone[0] if gone else None
        base["batter"] = base["batter"] if "FOUR" in kinds or "SIX" in kinds else base["out_batter"]
    nbd = [k for k in kinds if k in ("FOUR", "SIX")]
    for j, k in enumerate(kinds or ["BALL"]):
        e = base | dict(kind=k)
        if k in ("FOUR", "SIX") and len(nbd) > 1 and db >= len(nbd):
            bb = nb_ - (len(nbd) - 1 - nbd.index(k) if nbd.count(k) == 1 else len(nbd) - 1 - j); e["over"] = f"{(bb - 1) // 6}.{(bb - 1) % 6 + 1}"
        ev.append(e)
E = pd.DataFrame(ev)
E.to_csv(outd / "scorebar_events.csv", index=False)
print("seconds", len(st), "live", int(st.live.sum()), "stable", int(st.stable.sum()), "state changes", len(S))
print(E.kind.value_counts().to_string())
for t, g in S.groupby("team"): print(t, "final", g.iloc[-1].runs, "-", g.iloc[-1].wkts, "balls", g.iloc[-1].balls)
