"""Charts for the QA report (static PNG, light mode, print). Palette: reference dataviz palette,
teams = categorical slots 1-2 (MI blue, RCB orange) with direct labels; rounds = sequential blue steps.
usage: python report_charts.py <work_dir> <rounds.json> <out_dir>"""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
W, R, O = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3]); O.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TEAM = {"MI": "#257de0", "RCB": "#f47230"}
SEQ = ["#84b9f3", "#257de0", "#0f4a96"]           # rounds 1-3, light -> dark
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8})
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)

# 1. worm: cumulative runs by over, both innings; wickets (x) and sixes (^) on the line
ev = pd.read_csv(W / "scorebar_events.csv"); ev = ev[~ev.over.astype(str).str.contains("x|final")]
f, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200)
for team, g in ev.groupby("team", sort=False):
    g = g.drop_duplicates("t_update"); x = np.r_[0, g.balls.values / 6]; y = np.r_[0, g.score.str.split("-").str[0].astype(float).values]
    if team == "RCB": x, y = np.r_[x, 20.0], np.r_[y, 167]      # last ball (2 runs) never reached the bar: from the result
    ax.plot(x, y, color=TEAM[team], lw=2, solid_capstyle="round", zorder=3)
    e = ev[(ev.team == team)]
    for kind, mk, sz in (("WICKET", "X", 55), ("SIX", "^", 38)):
        k = e[e.kind == kind]; ky = k.score.str.split("-").str[0].astype(float)
        ax.scatter(k.balls / 6, ky, marker=mk, s=sz, color=TEAM[team], edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate(f"{team} {'166-7' if team == 'MI' else '167-8'}", (x[-1], y[-1]), xytext=(6, 9 if team == "RCB" else -9), textcoords="offset points",
                va="center", fontsize=9, weight="bold", color=INK)
ax.plot([], [], color=TEAM["MI"], lw=2, label="MI (batted first)"); ax.plot([], [], color=TEAM["RCB"], lw=2, label="RCB (chasing)")
ax.scatter([], [], marker="X", s=55, color=INK2, label="wicket"); ax.scatter([], [], marker="^", s=38, color=INK2, label="six")
ax.legend(frameon=False, loc="upper left", fontsize=8); clean(ax)
ax.set_xlim(0, 21.8); ax.set_ylim(0, 180); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("overs"); ax.set_ylabel("runs")
ax.set_title("RCB chased 167 off the last ball: the run worm read from the score bar", loc="left", fontsize=10.5, weight="bold")
plt.tight_layout(); plt.savefig(O / "worm.png", facecolor="white"); plt.close()

# 2. rounds: key tests per round (horizontal grouped bars, % with value labels)
M = [("delivery_found", "Delivery shot found (R-C1)"), ("T6_delivery_in_clip", "T-6 delivery in clip"),
     ("T7_outcome_in_clip", "T-7 outcome in clip"), ("T9_edges_on_cut", "T-9 edges on a cut"),
     ("EV_events_in_reel", "Events in reel"), ("T16_near_miss_recall", "T-16 near-miss recall")]
f, ax = plt.subplots(figsize=(8.2, 3.9), dpi=200); h = 0.25
for i, (r, col) in enumerate(zip(["round1", "round2", "round3"], SEQ)):
    vals = [100 * R[r].get(k, 0) for k, _ in M]; ys = np.arange(len(M)) - (i - 1) * h
    ax.barh(ys, vals, height=h - 0.03, color=col, label=f"Round {i+1}", zorder=3)
    for y, v in zip(ys, vals): ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=7, color=INK2)
ax.set_yticks(range(len(M))); ax.set_yticklabels([m[1] for m in M]); ax.invert_yaxis(); ax.set_xlim(0, 112)
ax.set_xlabel("% (higher is better)"); clean(ax, "x"); ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("Each test round fixed what the last one exposed (TransNetV2 shots)", loc="left", fontsize=10.5, weight="bold")
plt.tight_layout(); plt.savefig(O / "rounds.png", facecolor="white"); plt.close()

# 3. audio: peak excitement per ball, by what happened (why audio was rejected for near-misses)
au = pd.read_csv(W / "audio.csv"); nm = pd.read_csv(Path(sys.argv[2]).parent / "near_miss_truth.csv") if False else None
E = pd.read_csv(W / "scorebar_events.csv"); E = E[~E.over.astype(str).str.contains("x")]
pk = []
for r in E.itertuples():
    m = (au.t >= r.t_update - 15) & (au.t <= r.t_update + 3); pk.append(au.excite[m].rolling(4, min_periods=1).mean().max())
E["apk"] = pk; E["grp"] = np.where(E.kind == "BALL", "ordinary ball", "four / six / wicket")
nmb = {("MI", "5.5"), ("MI", "19.6"), ("RCB", "18.4")}
E.loc[[(t, str(o)) in nmb for t, o in zip(E.team, E.over)], "grp"] = "known near-miss"
f, ax = plt.subplots(figsize=(8.2, 2.6), dpi=200); rng = np.random.default_rng(0)
for i, g in enumerate(["ordinary ball", "four / six / wicket", "known near-miss"]):
    v = E[E.grp == g].drop_duplicates("t_update").apk.dropna()
    ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=12 if i < 2 else 40, color="#9dc8f7" if i < 2 else "#0f4a96",
               edgecolor="white", linewidth=0.6, zorder=3)
    ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.5, zorder=4)
    ax.text(v.median(), i - 0.36, f"median {v.median():.2f}", ha="center", fontsize=7, color=INK2)
ax.set_yticks(range(3)); ax.set_yticklabels(["ordinary ball", "four / six / wicket", "known near-miss"]); ax.invert_yaxis()
ax.set_xlabel("audio excitement peak (z vs 2-min baseline)"); clean(ax, "x")
ax.set_title("Crowd noise barely separates big moments from ordinary balls", loc="left", fontsize=10.5, weight="bold")
plt.tight_layout(); plt.savefig(O / "audio.png", facecolor="white"); plt.close()

# 4. where the reel comes from: 4.3 h broadcast strip, live play vs not, clip positions
st = pd.read_csv(W / "scorebar_state.csv"); C = pd.read_csv(R["clips_file"])
f, ax = plt.subplots(figsize=(8.2, 1.5), dpi=200)
live = st.live.values.astype(float); T = len(live) / 3600
ax.imshow(live[None, :], aspect="auto", cmap=matplotlib.colors.ListedColormap(["#efefef", "#cce3fd"]), extent=[0, T, 0, 1])
for c in C.itertuples():
    ax.add_patch(plt.Rectangle((c.start_s / 3600, 0.15), max((c.end_s - c.start_s) / 3600, 0.004), 0.7, color=TEAM.get(c.team, INK), lw=0))
ax.set_yticks([]); ax.set_xlabel("hours into the broadcast"); ax.set_xlim(0, T)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.set_title("Clips (MI blue, RCB orange) over live play (light blue) and breaks (grey)", loc="left", fontsize=10, weight="bold")
plt.tight_layout(); plt.savefig(O / "timeline.png", facecolor="white"); plt.close()
print("charts ->", O)
